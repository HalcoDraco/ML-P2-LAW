"""Fit Route B's per-slot models on the sampled block outputs of half A (part 1's protocol). The final version
reuses its problem folds, data loading and training settings (p2_route_b, pipeline.slots)."""

import argparse
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch import nn
from torch.nn import functional as F

from .features import SLOT_NAMES, pass_grid, slot_signals
from .hidden_states import HORIZONS, LAYER_NORM_EPS, ROUTE_B_MODELS, VERSION, RouteB
from .run_recordings import CHUNKS, DATA, Recording, recordings


SEED = 0
BATCH_SIZE = 16384
MAX_EPOCHS = 24
PATIENCE = 4
MIN_DELTA = 1e-4
VALIDATION_FRACTION = 0.2
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-4
FIXED_HORIZONS = tuple(int(horizon) for horizon in HORIZONS[:-1])
SIDE_INPUTS = ('ln_N', 'ln_T', *SLOT_NAMES)
METRICS = ('top1_id', 'gen_len', 'gen_mask', 'entropy', 'top1_logp', 'top2_logp', 'margin',
           'js_prev', 'tv_prev', 'entropy_untempered')


@dataclass
class Sample:
    recording: Recording
    blocks: np.ndarray
    passes: np.ndarray
    offsets: np.ndarray


def read_sample(recording):
    study = recording.first_metadata()
    if (study is None or study.get('version') != VERSION or study.get('mode') != 'first'
            or not study.get('sample_hidden')):
        raise ValueError(f'{recording.first}: expected a first recording with sampled block outputs')
    with np.load(recording.first / 'hidden_index.npz', allow_pickle=False) as index:
        passes, offsets = index['passes'], index['offsets']
    blocks = np.load(recording.first / 'hidden.npy', mmap_mode='r', allow_pickle=False)
    if (passes.shape != (len(recording.ids), 4) or not np.isin(passes, pass_grid(recording.N)).all()
            or not (np.diff(passes, axis=1) > 0).all() or offsets.shape != (passes.size + 1,)
            or blocks.ndim != 3 or blocks.dtype != np.float16 or offsets[0] != 0
            or offsets[-1] != blocks.shape[1] or not (np.diff(offsets) > 0).all()):
        raise ValueError(f'{recording.first}: invalid index into the sampled block outputs')
    return Sample(recording, blocks, passes, offsets)


def make_folds(samples):
    """Stratify problems by final argmax failure in the base setting."""
    ids, final_wrong = [], []
    for sample in samples:
        r = sample.recording
        if (r.N, r.T) == (r.spec['N'], r.spec['T']):
            with np.load(r.first / 'metrics.npz', allow_pickle=False) as metrics:
                final_wrong.extend(~metrics['correct_argmax'][:, -1].astype(bool))
            ids.extend(r.ids)
    ids, final_wrong = np.asarray(ids), np.asarray(final_wrong)
    if len(ids) != len(set(ids)) or len(ids) != len(final_wrong):
        raise ValueError('the base setting needs one final argmax label per problem')
    folds = np.empty(len(ids), dtype=int)
    splitter = StratifiedKFold(n_splits=len(ROUTE_B_MODELS) - 1, shuffle=True, random_state=SEED)
    for fold, (_, held_out) in enumerate(splitter.split(ids, final_wrong)):
        folds[held_out] = fold
    return ids, final_wrong, folds


def slot_labels(top, passes):
    """Whether an argmax transition occurs through each horizon, and its observation mask."""
    N, slots = top.shape
    windows = np.column_stack((np.broadcast_to(FIXED_HORIZONS, (len(passes), len(FIXED_HORIZONS))),
                               N - passes))
    valid = (windows > 0) & (passes[:, None] + windows <= N)
    changed = top[1:] != top[:-1]
    y = np.zeros((len(passes), slots, len(HORIZONS)), dtype=bool)
    for p, horizon in zip(*np.nonzero(valid)):
        start = passes[p] - 1  # changed[s - 1] compares passes s and s + 1
        y[p, :, horizon] = changed[start:start + windows[p, horizon]].any(axis=0)
    return y, valid


def slot_weights(valid, gen_len):
    """Give each run weight one, shared by its observed horizons, passes and slots."""
    count = valid.sum(axis=0)
    return valid / (np.maximum(count, 1) * np.count_nonzero(count) * gen_len)


@dataclass
class SlotData:
    blocks: torch.Tensor  # (block, packed slot, hidden dimension)
    side: torch.Tensor
    target: torch.Tensor
    weight: torch.Tensor
    problem: np.ndarray
    observed: np.ndarray

    def indices(self, problems):
        keep = np.flatnonzero(self.observed & np.isin(self.problem, problems))
        return torch.as_tensor(keep, device=self.blocks.device)


def load_slots(samples, ids, device):
    """Load one task at a time. Keep the recorded block outputs in float16 until LayerNorm."""
    K, _, d = samples[0].blocks.shape
    slots = sum(sample.blocks.shape[1] for sample in samples)
    blocks = torch.empty((K, slots, d), dtype=torch.float16, device=device)
    side = np.empty((slots, len(SIDE_INPUTS)), dtype=np.float32)
    target = np.empty((slots, len(HORIZONS)), dtype=bool)
    weight = np.empty(target.shape, dtype=np.float32)
    problem = np.empty(slots, dtype=np.int32)
    problem_index = {problem_id: i for i, problem_id in enumerate(ids)}
    start = 0
    for sample in samples:
        r = sample.recording
        print(f'  Reading {r.name}', flush=True)
        with (np.load(r.first / 'metrics.npz', allow_pickle=False) as metrics_file,
              np.load(r.first / 'step0.npz', allow_pickle=False) as step0_file):
            metrics = {name: metrics_file[name] for name in METRICS}
            step0 = {name: step0_file[name] for name in ('top1_id', 'js_step1', 'tv_step1')}
        lengths = metrics['gen_len']
        mask = metrics['gen_mask']
        if (not np.array_equal(mask, np.arange(mask.shape[1]) < lengths[:, None])
                or not np.array_equal(np.diff(sample.offsets), np.repeat(lengths, 4))):
            raise ValueError(f'{r.first}: block outputs and generated slots are misaligned')
        end = start + sample.blocks.shape[1]
        blocks[:, start:end].copy_(torch.from_numpy(np.array(sample.blocks)))
        side[start:end, :2] = (math.log(r.N), math.log(r.T))
        for row, (problem_id, passes, length) in enumerate(zip(r.ids, sample.passes, lengths)):
            y, valid = slot_labels(metrics['top1_id'][row, :, :length], passes)
            if not valid.any():
                raise ValueError(f'{r.first}: no observed target for problem {problem_id}')
            row_weight = slot_weights(valid, length)
            for j, s in enumerate(passes):
                lo, hi = sample.offsets[4 * row + j:4 * row + j + 2] + start
                side[lo:hi, 2:] = slot_signals(metrics, step0, row, s)[:length]
                target[lo:hi] = y[j]
                weight[lo:hi] = row_weight[j]
                problem[lo:hi] = problem_index[problem_id]
        if not np.isfinite(side[start:end]).all():
            raise ValueError(f'{r.first}: a generated slot has a nonfinite signal')
        start = end
    return SlotData(blocks, *(torch.as_tensor(a, device=device) for a in (side, target, weight)),
                    problem, (weight > 0).any(axis=1))


class SlotModel(nn.Module):
    def __init__(self, data, train):
        super().__init__()
        K, _, d = data.blocks.shape
        x = data.side[train]
        w = data.weight[train].sum(dim=1, keepdim=True)
        w = w / w.sum()
        mean = (x * w).sum(dim=0)
        scale = ((x - mean).square() * w).sum(dim=0).sqrt()
        self.register_buffer('mean', mean)
        self.register_buffer('scale', torch.where(scale > 1e-6, scale, 1.0))
        self.layer_logits = nn.Parameter(torch.zeros(K, device=x.device))
        self.linear = nn.Linear(d + x.shape[1], len(HORIZONS), device=x.device)

    def forward(self, blocks, side):
        d = blocks.shape[-1]
        h = F.layer_norm(blocks.float(), (d,), eps=LAYER_NORM_EPS)
        mixed = (self.layer_logits.softmax(dim=0)[None, :] @ h.flatten(1)).reshape(-1, d)
        return self.linear(torch.cat((mixed, (side - self.mean) / self.scale), dim=1))

    @torch.no_grad()
    def parameters_for_replay(self):
        """Fold standardization into the linear layer so the recorder can use raw inputs."""
        hidden, side = self.linear.weight.split_with_sizes(
            [self.linear.in_features - len(SIDE_INPUTS), len(SIDE_INPUTS)], dim=1)
        side = side / self.scale
        return {'layer_logits': self.layer_logits.detach().cpu().numpy(),
                'weight': torch.cat((hidden, side), dim=1).cpu().numpy(),
                'bias': (self.linear.bias - side @ self.mean).cpu().numpy()}


def loss_terms(model, data, batch):
    target = data.target[batch]
    weight = data.weight[batch]
    logits = model(data.blocks.index_select(1, batch), data.side[batch])
    loss = F.binary_cross_entropy_with_logits(logits, target.float(), reduction='none')
    return loss * weight, target, weight


@torch.no_grad()
def score(model, data, indices):
    """Return weighted sums of losses, positive labels and observed targets by horizon."""
    sums = torch.zeros((3, len(HORIZONS)), dtype=torch.float64, device=data.blocks.device)
    for batch in indices.split(BATCH_SIZE):
        loss, target, weight = loss_terms(model, data, batch)
        sums[0] += loss.sum(dim=0, dtype=torch.float64)
        sums[1] += (target * weight).sum(dim=0, dtype=torch.float64)
        sums[2] += weight.sum(dim=0, dtype=torch.float64)
    return sums.cpu().numpy()


def summarize(sums):
    losses, positives, weights = sums
    return dict(log_loss=float(losses.sum() / weights.sum()), horizons={
        h: dict(log_loss=float(loss / w), positive_rate=float(pos / w), weight=float(w)) if w else None
        for h, loss, pos, w in zip(HORIZONS, losses, positives, weights)})


def fit(data, train, epochs, seed, validation=None):
    """With validation, select an epoch count. Without it, fit for that count."""
    torch.manual_seed(seed)
    model = SlotModel(data, train)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    rng = torch.Generator(device=train.device).manual_seed(seed)
    denominator = float(data.weight[train].sum())
    history = []
    best_loss, best_epoch = math.inf, 0
    anchor, last_improvement = math.inf, 0
    for epoch in range(1, epochs + 1):
        order = train[torch.randperm(len(train), device=train.device, generator=rng)]
        total = torch.zeros((), device=train.device)
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            terms, _, _ = loss_terms(model, data, batch)
            loss = terms.sum()
            # Normalize by the expected weight of a uniformly drawn minibatch of slots.
            (loss * (len(train) / (len(batch) * denominator))).backward()
            optimizer.step()
            total += loss.detach()
        train_loss = float(total) / denominator
        if not math.isfinite(train_loss):
            raise RuntimeError(f'nonfinite Route B training loss in epoch {epoch}')
        entry = dict(epoch=epoch, train_log_loss=train_loss)
        history.append(entry)
        if validation is not None:
            sums = score(model, data, validation)
            val_loss = float(sums[0].sum() / sums[2].sum())
            if not math.isfinite(val_loss):
                raise RuntimeError(f'nonfinite Route B validation loss in epoch {epoch}')
            entry['validation_log_loss'] = val_loss
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
            if val_loss < anchor - MIN_DELTA:
                anchor, last_improvement = val_loss, epoch
            if epoch - last_improvement >= PATIENCE:
                break
    return model, history, best_epoch


def fit_task(task, samples, ids, final_wrong, folds, out):
    data = load_slots(samples, ids, torch.device('cuda'))
    params, results, across_folds = [], {}, []
    for i, name in enumerate(ROUTE_B_MODELS):
        train = np.flatnonzero(folds != i)
        held_out = np.flatnonzero(folds == i)
        seed = SEED + i + 1
        split = StratifiedShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=seed)
        early_train, early_val = next(split.split(train, final_wrong[train]))
        _, selection, epochs = fit(data, data.indices(train[early_train]), MAX_EPOCHS, seed,
                                   validation=data.indices(train[early_val]))
        # Restart and use all eligible problems for the selected number of epochs.
        train_rows = data.indices(train)
        model, history, _ = fit(data, train_rows, epochs, seed)
        result = dict(epochs=epochs, selection=selection, refit=history, train_problems=len(train),
                      early_stopping_problem_ids=ids[train[early_val]].tolist(),
                      train=summarize(score(model, data, train_rows)))
        held_out_text = ''
        if len(held_out):
            sums = score(model, data, data.indices(held_out))
            across_folds.append(sums)
            result['held_out'] = summarize(sums)
            result['held_out_problems'] = len(held_out)
            held_out_text = f", held-out loss {result['held_out']['log_loss']:.5f}"
        results[name] = result
        params.append(model.parameters_for_replay())
        print(f"{task} {name}: {epochs} epochs, train loss {result['train']['log_loss']:.5f}"
              f'{held_out_text}', flush=True)
    base = samples[0].recording.spec
    path = out / f"{base['model']}.npz"
    np.savez(path, models=ROUTE_B_MODELS, slot_names=SLOT_NAMES,
             **{key: np.stack([p[key] for p in params]) for key in params[0]})
    K, _, d = data.blocks.shape
    bundle = RouteB(path, K, d, base['N'], base['T'], torch.device('cpu'))
    return dict(fits=results, out_of_fold=summarize(np.sum(across_folds, axis=0)),
                bundle=path.name, sha256=bundle.sha256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true', help='check the sample indexes and folds without fitting')
    parser.add_argument('--output', type=Path, default=DATA / 'route_b_models')
    args = parser.parse_args()
    train_recordings = [r for r in recordings() if r.chunk.startswith('A')]
    inputs, fold_manifest = {}, {}
    for task in CHUNKS:
        samples = [read_sample(r) for r in train_recordings if r.task == task]
        if len({(s.blocks.shape[0], s.blocks.shape[2]) for s in samples}) != 1:
            raise ValueError(f'{task}: recordings disagree on the number or width of blocks')
        ids, final_wrong, folds = make_folds(samples)
        base = samples[0].recording.spec
        fold_manifest[task] = dict(base=dict(N=base['N'], T=base['T']), problem_ids=ids.tolist(),
                                   fold=folds.tolist(), seed=SEED)
        inputs[task] = samples, ids, final_wrong, folds
        sizes = np.bincount(folds).tolist()
        wrong = np.bincount(folds[final_wrong], minlength=len(sizes)).tolist()
        slots = sum(sample.blocks.shape[1] for sample in samples)
        print(f'{task}: {len(samples)} recordings, {slots:,} sampled slots, folds {sizes}, wrong at base {wrong}')
    if args.check_inputs:
        return
    if not torch.cuda.is_available():
        parser.error('training needs a CUDA device in the approved A100 job')
    if args.output.exists():
        parser.error(f'output directory already exists: {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.route_b_', dir=args.output.parent) as tmp:
        out = Path(tmp) / 'models'
        out.mkdir()
        results = {task: fit_task(task, *inputs[task], out) for task in CHUNKS}
        settings = dict(seed=SEED, batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                        min_delta=MIN_DELTA, validation_fraction=VALIDATION_FRACTION,
                        learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        (out / 'folds.json').write_text(json.dumps(fold_manifest, indent=2, allow_nan=False) + '\n')
        (out / 'training.json').write_text(json.dumps(dict(settings=settings, tasks=results),
                                                    indent=2, allow_nan=False) + '\n')
        out.rename(args.output)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
