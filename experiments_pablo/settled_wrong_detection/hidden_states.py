"""Record Route A's vectors and the sample of h^(k), or apply Route B's per-slot models."""

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .features import SLOT_NAMES, pass_grid, slot_signals


ROUTE_A_NAMES = ('mean_slots_mean_layers', 'mean_slots_max_layers',
                 'max_slots_mean_layers', 'max_slots_max_layers')
ROUTE_B_MODELS = ('fold0', 'fold1', 'fold2', 'fold3', 'fold4', 'all')
HORIZONS = ('1', '4', '16', 'ever')
ROUTE_B_NAMES = tuple(f'{pool}_{horizon}' for pool in ('mean', 'max') for horizon in HORIZONS)
LAYER_NORM_EPS = 1e-5
VERSION = 1


def entropy_untempered(logits, chunk=256):
    """Entropy in nats of the softmax of the full, untempered logits, in float32."""
    values = []
    for part in logits.reshape(-1, logits.shape[-1]).split(chunk):
        x = part.float()
        maxval, best = x.max(dim=-1, keepdim=True)
        centered = x - maxval
        weights = centered.exp()
        weights.scatter_(-1, best, 0.0)
        tail = weights.sum(dim=-1)
        values.append(tail.log1p() - (weights * centered).sum(dim=-1) / (1 + tail))
    return torch.cat(values).reshape(logits.shape[:-1])


def argmax_first(scaled_logits, top_id):
    """Put the argmax (lowest id in a tie) first while keeping distinct ids in the top-k."""
    first = scaled_logits.argmax(dim=-1, keepdim=True)
    ids = torch.where(top_id == first, top_id[..., :1], top_id)
    ids[..., :1] = first
    return ids


class RouteB:
    """The six frozen per-slot models of one task, in fold order followed by the fit on all of A."""

    def __init__(self, path, n_layers, d, N, T, device):
        data = path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        with np.load(io.BytesIO(data), allow_pickle=False) as model:
            if tuple(model['models']) != ROUTE_B_MODELS or tuple(model['slot_names']) != SLOT_NAMES:
                raise ValueError(f'{path}: unexpected Route B model or per-slot signal names')
            layer_logits, weight, bias = (model[key] for key in ('layer_logits', 'weight', 'bias'))
        count, outputs = len(ROUTE_B_MODELS), len(HORIZONS)
        if (layer_logits.shape != (count, n_layers) or
                weight.shape != (count, outputs, d + 2 + len(SLOT_NAMES)) or
                bias.shape != (count, outputs) or
                any(not np.isfinite(a).all() for a in (layer_logits, weight, bias))):
            raise ValueError(f'{path}: unexpected Route B parameter shapes or values')
        layer_logits, weight, bias = (torch.as_tensor(a, dtype=torch.float32, device=device)
                                      for a in (layer_logits, weight, bias))
        alpha = layer_logits.softmax(dim=1).T
        # The output layer is linear, so projection commutes with mixing the normalized layers.
        self.hidden_weight = (alpha[:, :, None, None] * weight[None, :, :, :d]).reshape(n_layers, -1, d)
        self.signal_weight = weight[:, :, d + 2:].reshape(count * outputs, len(SLOT_NAMES)).contiguous()
        settings = torch.tensor([math.log(N), math.log(T)], dtype=torch.float32, device=device)
        self.bias = (bias + weight[:, :, d:d + 2] @ settings).flatten()


class HiddenStates:
    def __init__(self, out, backbone, prompt_len, gen_len, N, T, seed, sample, route_b, device):
        self.out = out
        self.prompt_len, self.gen_len = prompt_len, gen_len
        self.passes = pass_grid(N)
        self.columns = {s: i for i, s in enumerate(self.passes)}
        self.n_layers = len(backbone.blocks)
        self.d = backbone.vocab_embed.matrix.shape[-1]
        p, grid = len(prompt_len), len(self.passes)
        self.route_b = RouteB(route_b, self.n_layers, self.d, N, T, device) if route_b else None
        shape = ((p, grid, len(ROUTE_B_MODELS), len(ROUTE_B_NAMES)) if route_b
                 else (p, grid, len(ROUTE_A_NAMES), self.d))
        self.vectors = np.empty(shape, dtype=np.float32)
        self.sample = None
        if sample:
            rng = np.random.default_rng(seed)
            self.sample_passes = np.stack([np.sort(rng.choice(self.passes, 4, replace=False)) for _ in range(p)])
            self.offsets = np.concatenate(([0], np.repeat(gen_len, 4).cumsum()))
            self.sample = np.lib.format.open_memmap(out / 'hidden.npy', mode='w+', dtype=np.float16,
                                                   shape=(self.n_layers, self.offsets[-1], self.d))
        self.column = None
        self.blocks = []
        self.hooks = [block.register_forward_hook(self.capture) for block in backbone.blocks]

    def begin_batch(self, start, stop, device):
        self.rows = slice(start, stop)
        prompts = self.prompt_len[self.rows]
        self.width = int(self.gen_len[self.rows].max())
        self.prefix = int(prompts.min())
        self.columns_by_row = None
        self.row_by_slot = torch.arange(stop - start, device=device)[:, None]
        self.mask = (torch.arange(self.width, device=device)[None, :] <
                     torch.as_tensor(self.gen_len[self.rows], device=device)[:, None])
        if np.any(prompts != self.prefix):
            columns = torch.arange(self.width, device=device)[None, :] + torch.as_tensor(prompts, device=device)[:, None]
            self.columns_by_row = columns.clamp_max(self.prefix + self.width - 1)

    def begin_pass(self, s):
        self.s = s
        self.column = self.columns.get(s)

    def capture(self, module, inputs, output):
        if self.column is not None:
            self.blocks.append(output.detach())

    def end_pass(self, metrics, step0):
        if self.column is None:
            return
        if len(self.blocks) != self.n_layers:
            raise RuntimeError(f'expected {self.n_layers} block outputs on pass {self.s}, got {len(self.blocks)}')
        means, maxima = [], []
        logits = None
        mask = self.mask[..., None]
        length = mask.sum(dim=1)
        sample_rows, sample_columns = (np.where(self.sample_passes[self.rows] == self.s)
                                       if self.sample is not None else ([], []))
        selected_rows = torch.as_tensor(sample_rows, device=mask.device) if len(sample_rows) else None
        for k, h in enumerate(self.blocks):
            h = (h[:, self.prefix:] if self.columns_by_row is None
                 else h[self.row_by_slot, self.columns_by_row])
            layer = F.layer_norm(h.float(), (self.d,), eps=LAYER_NORM_EPS)
            if self.route_b is None:
                means.append(layer.masked_fill(~mask, 0).sum(dim=1) / length)
                maxima.append(layer.masked_fill(~mask, -torch.inf).amax(dim=1))
            else:
                projection = F.linear(layer, self.route_b.hidden_weight[k])
                logits = projection if logits is None else logits.add_(projection)
            if selected_rows is not None:
                selected = h.index_select(0, selected_rows).to(dtype=torch.float16).cpu().numpy()
                if not np.isfinite(selected).all():
                    raise ValueError(f'block {k + 1} output does not fit float16 at pass {self.s}')
                for j, (row, column) in enumerate(zip(sample_rows, sample_columns)):
                    sample_index = 4 * (self.rows.start + row) + column
                    lo, hi = self.offsets[sample_index:sample_index + 2]
                    self.sample[k, lo:hi] = selected[j, :hi - lo]
        if self.route_b is None:
            mean, maximum = torch.stack(means), torch.stack(maxima)
            pooled = torch.stack((mean.mean(dim=0), mean.amax(dim=0),
                                  maximum.mean(dim=0), maximum.amax(dim=0)), dim=1)
        else:
            x = slot_signals(metrics, step0, self.rows, self.s)[:, :self.width]
            signals = torch.as_tensor(x, device=logits.device)
            logits.add_(F.linear(signals, self.route_b.signal_weight, self.route_b.bias))
            shape = (len(x), len(ROUTE_B_MODELS), len(HORIZONS))
            mean = logits.masked_fill(~mask, 0).sum(dim=1) / length
            maximum = logits.masked_fill(~mask, -torch.inf).amax(dim=1)
            pooled = torch.cat((mean.reshape(shape), maximum.reshape(shape)), dim=-1)
        self.vectors[self.rows, self.column] = pooled.cpu().numpy()
        self.blocks.clear()
        self.column = None  # extra backbone calls, such as probes, do not fill a row

    def finish(self):
        for hook in self.hooks:
            hook.remove()
        if self.route_b is None:
            np.savez(self.out / 'route_a.npz', passes=self.passes, names=ROUTE_A_NAMES, vectors=self.vectors)
        else:
            np.savez(self.out / 'route_b.npz', passes=self.passes, names=ROUTE_B_NAMES,
                     models=ROUTE_B_MODELS, vectors=self.vectors)
        if self.sample is not None:
            self.sample.flush()
            self.sample = None
            np.savez(self.out / 'hidden_index.npz', passes=self.sample_passes,
                     offsets=self.offsets)


def trajectory_hashes(arrays):
    """Hashes of the exact arrays collected on both recordings, including shape and dtype."""
    hashes = {}
    for name, values in arrays.items():
        values = np.asarray(values)
        digest = hashlib.sha256(repr((values.shape, values.dtype.str)).encode())
        digest.update(memoryview(np.ascontiguousarray(values)).cast('B'))
        hashes[name] = digest.hexdigest()
    return hashes


def replay_reference(path, settings):
    reference = json.loads((Path(path) / 'meta.json').read_text())
    study = reference.get('settled_wrong_detection', {})
    if (study.get('version') != VERSION or study.get('mode') != 'first' or
            study.get('settings') != settings):
        raise ValueError(f'{path}: the first recording has different settings or format')
    return reference


def check_replay(reference, hashes):
    expected = reference['settled_wrong_detection']['trajectory_hashes']
    differing = [name for name in sorted(hashes.keys() | expected.keys()) if hashes.get(name) != expected.get(name)]
    if differing:
        raise ValueError('the second recording differed from the first in ' + ', '.join(differing))
