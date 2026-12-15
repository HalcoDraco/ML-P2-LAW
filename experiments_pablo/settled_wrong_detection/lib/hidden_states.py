"""Record Route A's vectors and the sample of h^(k), or apply Route B's per-slot models."""

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.registry import checkpoint_identity

from .features import SLOT_NAMES, SLOT_TRANSFORMS, pass_grid, slot_signals, transform_slot_signals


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


def _sampling_identity(settings):
    if settings is None or 'checkpoint_source' not in settings:
        return settings
    return settings | {'checkpoint_source': checkpoint_identity(settings['checkpoint_source'])}


def replay_reference(path, settings, version=VERSION):
    """The first recording to repeat. Part 2's replays (mode 'third') also repeat version-1 first recordings."""
    reference = json.loads((Path(path) / 'meta.json').read_text())
    study = reference.get('settled_wrong_detection', {})
    if (study.get('version') != version or study.get('mode') != 'first' or
            _sampling_identity(study.get('settings')) != _sampling_identity(settings)):
        raise ValueError(f'{path}: the first recording has different settings or format')
    return reference


def check_replay(reference, hashes):
    expected = reference['settled_wrong_detection']['trajectory_hashes']
    differing = [name for name in sorted(hashes.keys() | expected.keys()) if hashes.get(name) != expected.get(name)]
    if differing:
        raise ValueError('the second recording differed from the first in ' + ', '.join(differing))


# Part 2 (PLAN_P2.md §5.3). Everything above keeps part 1's behavior. Part 2's recordings write study blocks of
# VERSION_2, in mode 'third' (a replay of a version-1 first recording) or 'first_v2' (a new recording).

VERSION_2 = 2
POOLS = ('mean', 'max', 'min')
# Slot pool first, as in part 1: part 1's four names are among these nine, computed by the same operations.
ROUTE_A_NAMES_V2 = tuple(f'{slots}_slots_{layers}_layers' for slots in POOLS for layers in POOLS)
ROUTE_B_NAMES_V2 = tuple(f'{pool}_{horizon}' for pool in POOLS for horizon in HORIZONS)
CLOCK_INPUTS = ('ln_s', 't_s', 'ln_N', 'ln_T')
ROUTE_B_VERSIONS = {'plus': SLOT_NAMES, 'minus': ()}  # B+s and B-s: with and without the per-slot signals
# The versions part 2 records and fits from stage 12 on: B+s only (decided at stage 11, 2026-12-06, on Pablo's rule).
# Held out, B-s ranks far below B+s on every task, and B+s, which reads B-s's inputs plus 8 signals, overfits no
# more than B-s. RouteBV2 and the recorder still accept either version.
P2_ROUTE_B_VERSIONS = ('plus',)
ROUTE_B_LOSSES = ('focal', 'logloss')


class RouteBV2:
    """Six frozen part-2 per-slot models of one version and loss, in fold order followed by the fit on all of A.

    A row of `weight` reads the mixed hidden state, then `side_names`: the clock (ln s, t_s, ln N, ln T) and, for
    B+s, the per-slot signals after features.transform_slot_signals. Standardization is folded into the layer.
    """

    def __init__(self, path, n_layers, d, N, T, device):
        path = Path(path)
        data = path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        with np.load(io.BytesIO(data), allow_pickle=False) as model:
            names = {key: tuple(model[key].tolist()) for key in ('models', 'side_names', 'slot_names', 'transform')}
            layer_logits, weight, bias = (model[key] for key in ('layer_logits', 'weight', 'bias'))
        slots = names['slot_names']
        if (names['models'] != ROUTE_B_MODELS or slots not in ROUTE_B_VERSIONS.values()
                or names['side_names'] != CLOCK_INPUTS + slots
                or names['transform'] != tuple(SLOT_TRANSFORMS[name] for name in slots)):
            raise ValueError(f'{path}: unexpected part 2 Route B model, input or transform names')
        count, outputs, side = len(ROUTE_B_MODELS), len(HORIZONS), len(CLOCK_INPUTS) + len(slots)
        if (layer_logits.shape != (count, n_layers) or weight.shape != (count, outputs, d + side)
                or bias.shape != (count, outputs)
                or any(not np.isfinite(a).all() for a in (layer_logits, weight, bias))):
            raise ValueError(f'{path}: unexpected part 2 Route B parameter shapes or values')
        layer_logits, weight, bias = (torch.as_tensor(a, dtype=torch.float32, device=device)
                                      for a in (layer_logits, weight, bias))
        self.slot_names = slots
        alpha = layer_logits.softmax(dim=1).T
        self.hidden_weight = (alpha[:, :, None, None] * weight[None, :, :, :d]).reshape(n_layers, -1, d)
        side_weight = weight[:, :, d:].reshape(count * outputs, side)
        self.signal_weight = side_weight[:, len(CLOCK_INPUTS):].contiguous() if slots else None
        settings = torch.tensor([math.log(N), math.log(T)], dtype=torch.float32, device=device)
        self.static_bias = bias.flatten() + side_weight[:, 2:4] @ settings
        self.pass_weight = side_weight[:, :2].contiguous()
        self.device = device

    def bias_at(self, s, t):
        """The bias at pass s, whose time is t: the clock inputs are the same for every slot of a pass."""
        clock = torch.tensor([math.log(s), t], dtype=torch.float32, device=self.device)
        return self.static_bias + self.pass_weight @ clock


def pool_slots(logits, mask, length, shape, pools):
    """Mean, max (and min) over the generated slots of (row, slot, output) logits, as (row, model, pool x horizon)."""
    out = [(logits.masked_fill(~mask, 0).sum(dim=1) / length).reshape(shape),
           logits.masked_fill(~mask, -torch.inf).amax(dim=1).reshape(shape)]
    if pools == 3:
        out.append(logits.masked_fill(~mask, torch.inf).amin(dim=1).reshape(shape))
    return torch.cat(out, dim=-1)


class HiddenStatesV2(HiddenStates):
    """Part 2: Route A's nine vectors and the Route B features of every given part-2 bundle, in one pass, and,
    for a new recording, part 1's Route B features from part 1's bundle. No sample of the block outputs.

    `bundles` maps a version name (stored in route_b.npz) to a part-2 bundle. The recorder calls set_times with
    the time grid of the batch before its first pass, since the part-2 per-slot models read t_s.
    """

    def __init__(self, out, backbone, prompt_len, gen_len, N, T, bundles, part1, device):
        self.out = Path(out)
        self.prompt_len, self.gen_len = prompt_len, gen_len
        self.passes = pass_grid(N)
        self.columns = {s: i for i, s in enumerate(self.passes)}
        self.n_layers = len(backbone.blocks)
        self.d = backbone.vocab_embed.matrix.shape[-1]
        p, grid = len(prompt_len), len(self.passes)
        self.versions = tuple(bundles)
        self.bundle_paths = {name: Path(path) for name, path in bundles.items()}
        self.route_bs = [RouteBV2(path, self.n_layers, self.d, N, T, device) for path in self.bundle_paths.values()]
        self.part1_path = None if part1 is None else Path(part1)
        self.part1 = None if part1 is None else RouteB(self.part1_path, self.n_layers, self.d, N, T, device)
        self.route_a = np.empty((p, grid, len(ROUTE_A_NAMES_V2), self.d), dtype=np.float32)
        self.route_b_vectors = np.empty((p, grid, len(self.versions), len(ROUTE_B_MODELS), len(ROUTE_B_NAMES_V2)),
                                        dtype=np.float32)
        self.part1_vectors = (None if part1 is None else
                              np.empty((p, grid, len(ROUTE_B_MODELS), len(ROUTE_B_NAMES)), dtype=np.float32))
        self.route_b = None  # part 1's attribute; part 2 keeps its bundles in route_bs and part1
        self.times = None
        self.sample = None
        self.column = None
        self.blocks = []
        self.hooks = [block.register_forward_hook(self.capture) for block in backbone.blocks]

    def set_times(self, t):
        self.times = np.asarray(t, dtype=np.float64)

    def bundles_meta(self):
        """Paths and hashes of the bundles applied, for meta.json."""
        meta = {'route_b_versions': list(self.versions),
                'route_b_bundles': {name: {'path': str(path.resolve()), 'sha256': bundle.sha256}
                                    for (name, path), bundle in zip(self.bundle_paths.items(), self.route_bs)}}
        if self.part1 is not None:
            meta['route_b_part1'] = {'path': str(self.part1_path.resolve()), 'sha256': self.part1.sha256}
        return meta

    def end_pass(self, metrics, step0):
        if self.column is None:
            return
        if len(self.blocks) != self.n_layers:
            raise RuntimeError(f'expected {self.n_layers} block outputs on pass {self.s}, got {len(self.blocks)}')
        if self.route_bs and (self.times is None or len(self.times) < self.s):
            raise RuntimeError('part 2 Route B needs the time grid of the batch (set_times)')
        mask = self.mask[..., None]
        length = mask.sum(dim=1)
        means, maxima, minima = [], [], []
        logits = [None] * len(self.route_bs)
        part1_logits = None
        for k, h in enumerate(self.blocks):
            h = (h[:, self.prefix:] if self.columns_by_row is None
                 else h[self.row_by_slot, self.columns_by_row])
            layer = F.layer_norm(h.float(), (self.d,), eps=LAYER_NORM_EPS)
            # Part 1's two slot pools by part 1's operations, so its four vectors are reproduced bit for bit.
            means.append(layer.masked_fill(~mask, 0).sum(dim=1) / length)
            maxima.append(layer.masked_fill(~mask, -torch.inf).amax(dim=1))
            minima.append(layer.masked_fill(~mask, torch.inf).amin(dim=1))
            for b, bundle in enumerate(self.route_bs):
                projection = F.linear(layer, bundle.hidden_weight[k])
                logits[b] = projection if logits[b] is None else logits[b].add_(projection)
            if self.part1 is not None:
                projection = F.linear(layer, self.part1.hidden_weight[k])
                part1_logits = projection if part1_logits is None else part1_logits.add_(projection)
        pooled = []
        for slots in (torch.stack(means), torch.stack(maxima), torch.stack(minima)):
            pooled += [slots.mean(dim=0), slots.amax(dim=0), slots.amin(dim=0)]
        self.route_a[self.rows, self.column] = torch.stack(pooled, dim=1).cpu().numpy()

        x = slot_signals(metrics, step0, self.rows, self.s)[:, :self.width]
        shape = (len(x), len(ROUTE_B_MODELS), len(HORIZONS))
        if self.route_bs:
            transformed = torch.as_tensor(transform_slot_signals(x), device=mask.device)
            t = float(self.times[self.s - 1])
            features = []
            for bundle, z in zip(self.route_bs, logits):
                bias = bundle.bias_at(self.s, t)
                if bundle.signal_weight is None:
                    z.add_(bias)
                else:
                    z.add_(F.linear(transformed, bundle.signal_weight, bias))
                features.append(pool_slots(z, mask, length, shape, pools=3))
            self.route_b_vectors[self.rows, self.column] = torch.stack(features, dim=1).cpu().numpy()
        if self.part1 is not None:
            signals = torch.as_tensor(x, device=mask.device)
            part1_logits.add_(F.linear(signals, self.part1.signal_weight, self.part1.bias))
            self.part1_vectors[self.rows, self.column] = pool_slots(part1_logits, mask, length, shape,
                                                                    pools=2).cpu().numpy()
        self.blocks.clear()
        self.column = None

    def finish(self):
        for hook in self.hooks:
            hook.remove()
        np.savez(self.out / 'route_a.npz', passes=self.passes, names=ROUTE_A_NAMES_V2, vectors=self.route_a)
        np.savez(self.out / 'route_b.npz', passes=self.passes, versions=np.array(self.versions, dtype=str),
                 models=ROUTE_B_MODELS, names=ROUTE_B_NAMES_V2, vectors=self.route_b_vectors)
        if self.part1 is not None:
            np.savez(self.out / 'route_b_part1.npz', passes=self.passes, names=ROUTE_B_NAMES,
                     models=ROUTE_B_MODELS, vectors=self.part1_vectors)
