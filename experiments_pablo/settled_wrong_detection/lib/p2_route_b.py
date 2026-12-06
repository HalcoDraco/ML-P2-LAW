"""Stage 11 (part 2): Route B's per-slot models, B+s and B-s, each fitted with focal loss and with log-loss.

PLAN_P2.md §5.2. Part 1's protocol and data (train_route_b.py), with these changes:
- Side inputs: ln s, t_s, ln N and ln T (CLOCK_INPUTS) for both versions; B+s also reads part 1's 8 per-slot
  signals after features.transform_slot_signals (ln of the value, or of 1 - margin; token change as is). The
  weighted z-score on the training slots is folded into the saved layer, as in part 1.
- Losses: focal, -alpha y (1-p)^gamma ln p - (1-alpha) (1-y) p^gamma ln(1-p) with gamma = 2 and alpha = 0.25
  (Lin et al., 2017), and part 1's log-loss. Every term is multiplied by part 1's slot weights. Early stopping
  watches each fit's own loss, with a minimum improvement relative to that loss (MIN_RELATIVE_DELTA) instead of
  part 1's absolute 1e-4, so that both losses, whose scales differ about tenfold, stop by the same rule.
- Data: the sample of h^(k) of A0 with part 1's problem folds (data/route_b_models/folds.json); the same
  early-stopping problems and seeds as part 1 for every version and loss.
- Fits: 2 versions x 2 losses x 6 (fold0-fold4, all) x 3 tasks = 72.

For Pablo's choice of the loss, training.json holds the held-out AUPRC and AUROC per horizon over A0's five
held-out folds, slot-weighted, and the AUPRC's mean over the 4 horizons, per task, version and loss.

Outputs in data/p2/route_b_models/: <model>_<plus|minus>_<focal|logloss>.npz (models, side_names, slot_names,
transform, layer_logits (6, K), weight (6, 4, d + side inputs), bias (6, 4)) and training.json (settings,
per-fit losses, held-out metrics, checksums). The recorder applies a bundle with hidden_states.RouteBV2.

Run from the repo root, in an approved A100 job (PLAN_P2.md §5.2: one A100, 4 CPUs, 48 GB, about 15 min):
    .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_route_b
    .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_route_b --check-inputs   # login node
    .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_route_b --choose focal   # Pablo's choice
--choose records Pablo's choice of the loss in data/p2/route_b_models/loss.json, which stage 12's queue and the
later stages read; it is written once, after training.json exists.
"""

import argparse
import datetime
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn
from torch.nn import functional as F

from .features import SLOT_NAMES, SLOT_TRANSFORMS, slot_signals, transform_slot_signals
from .hidden_states import (CLOCK_INPUTS, HORIZONS, LAYER_NORM_EPS, ROUTE_B_LOSSES, ROUTE_B_MODELS,
                            ROUTE_B_VERSIONS, RouteBV2)
from .p2_rows import sha256
from .run_recordings import CHUNKS, DATA, recordings
from .train_route_b import (BATCH_SIZE, LEARNING_RATE, MAX_EPOCHS, METRICS, PATIENCE, SEED, VALIDATION_FRACTION,
                            WEIGHT_DECAY, SlotData, make_folds, read_sample, slot_labels, slot_weights)


OUT = DATA / 'p2' / 'route_b_models'
PART1_FOLDS = DATA / 'route_b_models' / 'folds.json'
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.25
# Early stopping's minimum improvement, as a share of the validation loss at the last improvement (decided at stage
# 11, 2026-12-05). Part 1's absolute 1e-4 is about 0.3% of Sudoku's validation log-loss (0.03) but 2-5% of Maze's
# (0.002-0.005), and the focal loss is about ten times smaller than the log-loss: with 1e-4, focal fits would stop
# after about half the epochs, which would bias the choice of the loss toward log-loss.
MIN_RELATIVE_DELTA = 3e-3
SIDE_INPUTS_V2 = CLOCK_INPUTS + SLOT_NAMES  # every side column loaded; B-s reads the clock only


def version_columns(version):
    """The side columns a version reads, in SIDE_INPUTS_V2."""
    return list(range(len(CLOCK_INPUTS) + len(ROUTE_B_VERSIONS[version])))


def bundle_name(model, version, loss):
    return f'{model}_{version}_{loss}.npz'


def load_slots_v2(samples, ids, device):
    """Part 1's load_slots with part 2's side inputs: the clock of each sampled pass and the transformed signals."""
    K, _, d = samples[0].blocks.shape
    slots = sum(sample.blocks.shape[1] for sample in samples)
    blocks = torch.empty((K, slots, d), dtype=torch.float16, device=device)
    side = np.empty((slots, len(SIDE_INPUTS_V2)), dtype=np.float32)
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
            metrics = {name: metrics_file[name] for name in (*METRICS, 't')}
            step0 = {name: step0_file[name] for name in ('top1_id', 'js_step1', 'tv_step1')}
        lengths = metrics['gen_len']
        mask = metrics['gen_mask']
        if (not np.array_equal(mask, np.arange(mask.shape[1]) < lengths[:, None])
                or not np.array_equal(np.diff(sample.offsets), np.repeat(lengths, 4))
                or metrics['t'].shape != (r.N,)):
            raise ValueError(f'{r.first}: block outputs, generated slots or time grid are misaligned')
        end = start + sample.blocks.shape[1]
        blocks[:, start:end].copy_(torch.from_numpy(np.array(sample.blocks)))
        side[start:end, 2:4] = (math.log(r.N), math.log(r.T))
        for row, (problem_id, passes, length) in enumerate(zip(r.ids, sample.passes, lengths)):
            y, valid = slot_labels(metrics['top1_id'][row, :, :length], passes)
            if not valid.any():
                raise ValueError(f'{r.first}: no observed target for problem {problem_id}')
            row_weight = slot_weights(valid, length)
            for j, s in enumerate(passes):
                lo, hi = sample.offsets[4 * row + j:4 * row + j + 2] + start
                side[lo:hi, 0] = math.log(s)
                side[lo:hi, 1] = metrics['t'][s - 1]
                side[lo:hi, len(CLOCK_INPUTS):] = transform_slot_signals(slot_signals(metrics, step0, row, s)[:length])
                target[lo:hi] = y[j]
                weight[lo:hi] = row_weight[j]
                problem[lo:hi] = problem_index[problem_id]
        if not np.isfinite(side[start:end]).all():
            raise ValueError(f'{r.first}: a generated slot has a nonfinite input')
        start = end
    return SlotData(blocks, *(torch.as_tensor(a, device=device) for a in (side, target, weight)),
                    problem, (weight > 0).any(axis=1))


class SlotModelV2(nn.Module):
    """Part 1's SlotModel on a subset of the side columns."""

    def __init__(self, data, train, columns):
        super().__init__()
        K, _, d = data.blocks.shape
        self.register_buffer('columns', torch.as_tensor(columns, dtype=torch.long, device=data.side.device))
        x = data.side[train][:, self.columns]
        w = data.weight[train].sum(dim=1, keepdim=True)
        w = w / w.sum()
        mean = (x * w).sum(dim=0)
        scale = ((x - mean).square() * w).sum(dim=0).sqrt()
        self.register_buffer('mean', mean)
        self.register_buffer('scale', torch.where(scale > 1e-6, scale, 1.0))
        self.layer_logits = nn.Parameter(torch.zeros(K, device=x.device))
        self.linear = nn.Linear(d + len(columns), len(HORIZONS), device=x.device)

    def forward(self, blocks, side):
        d = blocks.shape[-1]
        h = F.layer_norm(blocks.float(), (d,), eps=LAYER_NORM_EPS)
        mixed = (self.layer_logits.softmax(dim=0)[None, :] @ h.flatten(1)).reshape(-1, d)
        return self.linear(torch.cat((mixed, (side[:, self.columns] - self.mean) / self.scale), dim=1))

    @torch.no_grad()
    def parameters_for_replay(self):
        """Fold standardization into the linear layer, so the recorder applies it to the raw (transformed) inputs."""
        n_side = len(self.columns)
        hidden, side = self.linear.weight.split_with_sizes([self.linear.in_features - n_side, n_side], dim=1)
        side = side / self.scale
        return {'layer_logits': self.layer_logits.detach().cpu().numpy(),
                'weight': torch.cat((hidden, side), dim=1).cpu().numpy(),
                'bias': (self.linear.bias - side @ self.mean).cpu().numpy()}


def slot_loss(logits, target, loss):
    """Per-slot, per-horizon loss, before the slot weights."""
    if loss == 'logloss':
        return F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction='none')
    if loss != 'focal':
        raise ValueError(f'unknown loss {loss}')
    log_p, log_q = -F.softplus(-logits), -F.softplus(logits)  # ln p and ln(1 - p)
    positive = FOCAL_ALPHA * torch.exp(FOCAL_GAMMA * log_q) * -log_p
    negative = (1 - FOCAL_ALPHA) * torch.exp(FOCAL_GAMMA * log_p) * -log_q
    return torch.where(target, positive, negative)


def loss_terms(model, data, batch, loss):
    target = data.target[batch]
    weight = data.weight[batch]
    logits = model(data.blocks.index_select(1, batch), data.side[batch])
    return slot_loss(logits, target, loss) * weight, target, weight, logits


@torch.no_grad()
def score(model, data, indices, loss, keep_logits=False):
    """Weighted sums of the fit's own loss, positive labels and observed targets by horizon, and the logits."""
    sums = torch.zeros((3, len(HORIZONS)), dtype=torch.float64, device=data.blocks.device)
    kept = []
    for batch in indices.split(BATCH_SIZE):
        terms, target, weight, logits = loss_terms(model, data, batch, loss)
        sums[0] += terms.sum(dim=0, dtype=torch.float64)
        sums[1] += (target * weight).sum(dim=0, dtype=torch.float64)
        sums[2] += weight.sum(dim=0, dtype=torch.float64)
        if keep_logits:
            kept.append(logits.float().cpu())
    return sums.cpu().numpy(), (torch.cat(kept).numpy() if keep_logits else None)


def summarize(sums):
    losses, positives, weights = sums
    return dict(loss=float(losses.sum() / weights.sum()), horizons={
        h: dict(loss=float(value / w), positive_rate=float(pos / w), weight=float(w)) if w else None
        for h, value, pos, w in zip(HORIZONS, losses, positives, weights)})


def improves(value, anchor):
    """Early stopping's test: the validation loss fell below the anchor, the loss at the last improvement, by at least
    MIN_RELATIVE_DELTA of it. Scale-free, so the focal loss and the log-loss stop by the same rule."""
    return value < anchor * (1 - MIN_RELATIVE_DELTA)


def optimizer_for(model, weight_decay):
    """AdamW with the decay on the linear layer's weights only (hidden and side inputs). The bias, which carries the
    base rate, and the layer mixing stay unpenalized, like the intercept of a penalized logistic regression. (Stage
    11's comparison, job 35625944, decayed every parameter at 1e-4, about 0.2% over a fit.)"""
    return torch.optim.AdamW([dict(params=[model.linear.weight], weight_decay=weight_decay),
                              dict(params=[model.linear.bias, model.layer_logits], weight_decay=0.0)],
                             lr=LEARNING_RATE)


def choose_weight_decay(grid):
    """The grid entry with the lowest best validation loss; among those within MIN_RELATIVE_DELTA of it, the one with
    the largest decay (the simplest model)."""
    best = min(g['best_validation_loss'] for g in grid)
    return max((g for g in grid if g['best_validation_loss'] <= best * (1 + MIN_RELATIVE_DELTA)),
               key=lambda g: g['weight_decay'])


def fit(data, train, epochs, seed, columns, loss, validation=None, weight_decay=WEIGHT_DECAY):
    """Part 1's fit with part 2's inputs and loss. With validation, select an epoch count by the fit's own loss."""
    torch.manual_seed(seed)
    model = SlotModelV2(data, train, columns)
    optimizer = optimizer_for(model, weight_decay)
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
            terms, _, _, _ = loss_terms(model, data, batch, loss)
            value = terms.sum()
            (value * (len(train) / (len(batch) * denominator))).backward()
            optimizer.step()
            total += value.detach()
        train_loss = float(total) / denominator
        if not math.isfinite(train_loss):
            raise RuntimeError(f'nonfinite Route B training loss in epoch {epoch}')
        entry = dict(epoch=epoch, train_loss=train_loss)
        history.append(entry)
        if validation is not None:
            sums, _ = score(model, data, validation, loss)
            val_loss = float(sums[0].sum() / sums[2].sum())
            if not math.isfinite(val_loss):
                raise RuntimeError(f'nonfinite Route B validation loss in epoch {epoch}')
            entry['validation_loss'] = val_loss
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
            if improves(val_loss, anchor):
                anchor, last_improvement = val_loss, epoch
            if epoch - last_improvement >= PATIENCE:
                break
    return model, history, best_epoch


def ranking_metrics(logits, target, weight):
    """Slot-weighted AUPRC (sklearn's average precision) and AUROC per horizon, on the observed slots."""
    out = {}
    for i, horizon in enumerate(HORIZONS):
        observed = weight[:, i] > 0
        y, z, w = target[observed, i], logits[observed, i], weight[observed, i].astype(np.float64)
        both = 0 < y.sum() < len(y)
        out[horizon] = dict(auprc=float(average_precision_score(y, z, sample_weight=w)) if both else None,
                            auroc=float(roc_auc_score(y, z, sample_weight=w)) if both else None,
                            positive_rate=float(np.average(y, weights=w)), weight=float(w.sum()))
    values = [v['auprc'] for v in out.values()]
    return dict(horizons=out, mean_auprc=None if None in values else float(np.mean(values)))


def fit_task(task, samples, ids, final_wrong, folds, out, device=None, versions=tuple(ROUTE_B_VERSIONS),
             losses=ROUTE_B_LOSSES, weight_decays=None, max_epochs=None):
    """All fits of one task, sharing the loaded slots: per version and loss, fold0-fold4 and all. With several weight
    decays, each fit runs early stopping once per decay on its own early-stopping problems, keeps the decay chosen by
    choose_weight_decay (never by the held-out fold), and refits with it for its epoch count."""
    weight_decays = tuple(weight_decays or (WEIGHT_DECAY,))
    max_epochs = max_epochs or MAX_EPOCHS
    data = load_slots_v2(samples, ids, device or torch.device('cuda'))
    target = data.target.cpu().numpy()
    weight = data.weight.cpu().numpy()
    base = samples[0].recording.spec
    K, _, d = data.blocks.shape
    results = {}
    for version in versions:
        columns = version_columns(version)
        for loss in losses:
            params, fits = [], {}
            oof = np.full(target.shape, np.nan, dtype=np.float32)
            for i, name in enumerate(ROUTE_B_MODELS):
                train = np.flatnonzero(folds != i)
                held_out = np.flatnonzero(folds == i)
                seed = SEED + i + 1  # part 1's seed and early-stopping problems for this fit
                split = StratifiedShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=seed)
                early_train, early_val = next(split.split(train, final_wrong[train]))
                grid = []
                for weight_decay in weight_decays:
                    _, selection, epochs = fit(data, data.indices(train[early_train]), max_epochs, seed, columns,
                                               loss, validation=data.indices(train[early_val]),
                                               weight_decay=weight_decay)
                    grid.append(dict(weight_decay=weight_decay, epochs=epochs, epochs_run=len(selection),
                                     best_validation_loss=min(e['validation_loss'] for e in selection),
                                     selection=selection))
                chosen = choose_weight_decay(grid)
                epochs, selection = chosen['epochs'], chosen['selection']
                train_rows = data.indices(train)
                model, history, _ = fit(data, train_rows, epochs, seed, columns, loss,
                                        weight_decay=chosen['weight_decay'])
                result = dict(epochs=epochs, weight_decay=chosen['weight_decay'], selection=selection,
                              refit=history, train_problems=len(train),
                              early_stopping_problem_ids=ids[train[early_val]].tolist(),
                              train=summarize(score(model, data, train_rows, loss)[0]))
                if len(weight_decays) > 1:
                    result['grid'] = grid
                text = ''
                if len(held_out):
                    rows = data.indices(held_out)
                    sums, logits = score(model, data, rows, loss, keep_logits=True)
                    oof[rows.cpu().numpy()] = logits
                    result['held_out'] = summarize(sums)
                    result['held_out_problems'] = len(held_out)
                    text = f", held-out loss {result['held_out']['loss']:.5f}"
                fits[name] = result
                params.append(model.parameters_for_replay())
                decay = (f", weight decay {chosen['weight_decay']:g} (best validation loss by decay: "
                         + ', '.join(f"{g['weight_decay']:g} {g['best_validation_loss']:.5f} at {g['epochs']}/"
                                     f"{g['epochs_run']}" for g in grid) + ')') if len(grid) > 1 else ''
                print(f'{task} {version} {loss} {name}: {epochs} epochs, train loss '
                      f"{result['train']['loss']:.5f}{text}{decay}", flush=True)
            observed = data.observed  # every problem is held out by one of the five fold fits
            if np.isnan(oof[observed]).any():
                raise RuntimeError(f'{task} {version} {loss}: a held-out slot has no out-of-fold logit')
            metrics = ranking_metrics(oof[observed], target[observed], weight[observed])
            slots = ROUTE_B_VERSIONS[version]
            path = out / bundle_name(base['model'], version, loss)
            np.savez(path, models=ROUTE_B_MODELS, side_names=np.array(CLOCK_INPUTS + slots, dtype=str),
                     slot_names=np.array(slots, dtype=str),
                     transform=np.array([SLOT_TRANSFORMS[s] for s in slots], dtype=str),
                     **{key: np.stack([p[key] for p in params]) for key in params[0]})
            bundle = RouteBV2(path, K, d, base['N'], base['T'], torch.device('cpu'))
            results[f'{version}_{loss}'] = dict(version=version, loss=loss, side_names=list(CLOCK_INPUTS + slots),
                                                fits=fits, held_out=metrics, bundle=path.name, sha256=bundle.sha256)
            print(f'{task} {version} {loss}: held-out AUPRC mean {metrics["mean_auprc"]:.4f} '
                  + ' '.join(f'{h} {v["auprc"]:.4f}/{v["auroc"]:.4f}' for h, v in metrics['horizons'].items()),
                  flush=True)
    return results


def task_inputs(task, train_recordings, fold_manifest):
    """The samples of A0 and part 1's folds, recomputed from the recordings and checked against folds.json."""
    samples = [read_sample(r) for r in train_recordings if r.task == task]
    if len({(s.blocks.shape[0], s.blocks.shape[2]) for s in samples}) != 1:
        raise ValueError(f'{task}: recordings disagree on the number or width of blocks')
    ids, final_wrong, folds = make_folds(samples)
    saved = fold_manifest[task]
    if saved['problem_ids'] != ids.tolist() or saved['fold'] != folds.tolist():
        raise ValueError(f'{task}: the recomputed folds differ from part 1\'s folds.json')
    return samples, ids, final_wrong, folds


def table(results):
    """Held-out AUPRC (AUROC) per horizon, and the AUPRC's mean, for Pablo's choice of the loss."""
    lines = ['| Task | Version | Loss | Mean AUPRC | ' + ' | '.join(f'{h}: AUPRC (AUROC)' for h in HORIZONS) + ' |',
             '|' + '---|' * (4 + len(HORIZONS))]
    for task, fits in results.items():
        for result in fits.values():
            m = result['held_out']
            lines.append(f"| {task} | {result['version']} | {result['loss']} | {m['mean_auprc']:.4f} | "
                         + ' | '.join(f"{m['horizons'][h]['auprc']:.4f} ({m['horizons'][h]['auroc']:.4f})"
                                      for h in HORIZONS) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check-inputs', action='store_true', help='check the samples and folds without fitting')
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--choose', choices=ROUTE_B_LOSSES, help="record Pablo's choice of the per-slot loss")
    parser.add_argument('--versions', nargs='+', choices=tuple(ROUTE_B_VERSIONS), default=tuple(ROUTE_B_VERSIONS))
    parser.add_argument('--losses', nargs='+', choices=ROUTE_B_LOSSES, default=ROUTE_B_LOSSES)
    parser.add_argument('--weight-decays', nargs='+', type=float, default=[WEIGHT_DECAY],
                        help='AdamW decay grid of the linear weights, chosen in each fit on its early-stopping problems')
    parser.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    args = parser.parse_args()
    if args.choose:
        choice = args.output / 'loss.json'
        if not (args.output / 'training.json').is_file():
            parser.error(f'{args.output / "training.json"} does not exist yet: fit the models first')
        if choice.exists() and json.loads(choice.read_text())['loss'] != args.choose:
            parser.error(f'{choice} already records another loss; delete it only on Pablo\'s word')
        choice.write_text(json.dumps(dict(loss=args.choose, recorded=f'{datetime.date.today()}',
                                          training_sha256=sha256(args.output / 'training.json')), indent=2) + '\n')
        print(f'Recorded the per-slot loss {args.choose} in {choice}')
        return
    fold_manifest = json.loads(PART1_FOLDS.read_text())
    train_recordings = [r for r in recordings() if r.chunk.startswith('A')]
    inputs = {}
    for task in CHUNKS:
        samples, ids, final_wrong, folds = task_inputs(task, train_recordings, fold_manifest)
        inputs[task] = samples, ids, final_wrong, folds
        slots = sum(sample.blocks.shape[1] for sample in samples)
        print(f'{task}: {len(samples)} recordings, {slots:,} sampled slots, folds {np.bincount(folds).tolist()}, '
              f'wrong at base {np.bincount(folds[final_wrong], minlength=5).tolist()}', flush=True)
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
        results = {task: fit_task(task, *inputs[task], out, versions=tuple(args.versions),
                                  losses=tuple(args.losses), weight_decays=tuple(args.weight_decays),
                                  max_epochs=args.max_epochs) for task in CHUNKS}
        settings = dict(seed=SEED, batch_size=BATCH_SIZE, max_epochs=args.max_epochs, patience=PATIENCE,
                        min_relative_delta=MIN_RELATIVE_DELTA, validation_fraction=VALIDATION_FRACTION,
                        learning_rate=LEARNING_RATE, versions=list(args.versions), losses=list(args.losses),
                        weight_decays=list(args.weight_decays), weight_decay_on='linear weights (not the bias '
                        'or the layer mixing)', focal_gamma=FOCAL_GAMMA, focal_alpha=FOCAL_ALPHA,
                        side_inputs=list(SIDE_INPUTS_V2), transform=SLOT_TRANSFORMS,
                        folds=str(PART1_FOLDS.relative_to(DATA)))
        (out / 'training.json').write_text(json.dumps(dict(settings=settings, tasks=results), indent=2,
                                                      allow_nan=False) + '\n')
        (out / 'choice.md').write_text(table(results) + '\n')
        out.rename(args.output)
    print(table(results))
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
