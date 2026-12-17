"""Stage 6 (part 1 of the original study): compare the two heads on A and refit the candidates on all of A.
Kept for the functions the final version imports (Rows, one_se, diagnostics, ...)."""

import argparse
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from scipy.linalg import eigh
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import CLOCK_NAMES, pass_grid, read_rows
from .hidden_states import ROUTE_A_NAMES, ROUTE_B_MODELS, ROUTE_B_NAMES
from .run_recordings import CHUNKS, DATA, recordings


HEADS = ('W', 'F')
FOLDS = tuple(range(len(ROUTE_B_MODELS) - 1))
PCA_COMPONENTS = 5
FULL_C = (0.001, 0.01, 0.1, 1.0, 10.0)
# The boosted trees' leaf and L2 grid, with the number of trees picked on the problem folds.
TREE_SHAPES = [(leaves, minimum, l2) for leaves in (4, 8) for minimum in (100, 400)
               for l2 in (0.0, 1.0)]
TREE_COUNTS = (50, 100, 200, 400)


@dataclass
class Rows:
    signals: np.ndarray
    signal_names: tuple
    hidden: np.ndarray
    slot_logits: np.ndarray
    y: np.ndarray
    weight: np.ndarray
    fold: np.ndarray
    index: dict
    recordings: list

    @property
    def clock(self):
        return self.signals[:, -len(CLOCK_NAMES):]

    def partitions(self):
        return [(np.flatnonzero(self.fold != f), np.flatnonzero(self.fold == f)) for f in FOLDS]


def task_inputs(task, folds):
    runs = [r for r in recordings(models_dir=DATA / 'route_b_models') if r.task == task and r.chunk.startswith('A')]
    ids, values = folds['problem_ids'], folds['fold']
    assignment = dict(zip(ids, values, strict=True))
    if (len(assignment) != len(ids) or set(values) != set(FOLDS)
            or folds['base'] != {'N': runs[0].spec['N'], 'T': runs[0].spec['T']}):
        raise ValueError(f'{task}: invalid problem fold manifest')
    by_setting = {}
    for r in runs:
        ids_at_setting = by_setting.setdefault((r.N, r.T), set())
        if ids_at_setting.intersection(r.ids) or r.status() != 'done':
            raise ValueError(f'{r.out}: duplicate problems or missing matching replay')
        ids_at_setting.update(r.ids)
    if any(ids_at_setting != assignment.keys() for ids_at_setting in by_setting.values()):
        raise ValueError(f'{task}: the recorded problems and fold manifest disagree')
    return runs, assignment


def load_rows(runs, assignment):
    signals, hidden, slot_logits, y, weight, fold = [], [], [], [], [], []
    index = {key: [] for key in ('recording', 'problem_id', 'pass_s', 'N', 'T')}
    names = None
    for i, run in enumerate(runs):
        rows = read_rows(run.first)
        passes = pass_grid(run.N)
        shape = (len(run.ids), len(passes))
        feature_names = tuple(rows['names'])
        if names is None:
            names = feature_names
        with np.load(run.first / 'route_a.npz', allow_pickle=False) as data:
            vectors = data['vectors']
            if (tuple(data['names']) != ROUTE_A_NAMES or not np.array_equal(data['passes'], passes)
                    or vectors.ndim != 4 or vectors.shape[:3] != (*shape, len(ROUTE_A_NAMES))
                    or not np.isfinite(vectors).all()):
                raise ValueError(f'{run.first}: invalid Route A vectors')
        with np.load(run.out / 'route_b.npz', allow_pickle=False) as data:
            slot = data['vectors']
            if (tuple(data['models']) != ROUTE_B_MODELS or tuple(data['names']) != ROUTE_B_NAMES
                    or not np.array_equal(data['passes'], passes)
                    or slot.shape != (*shape, len(ROUTE_B_MODELS), len(ROUTE_B_NAMES))
                    or not np.isfinite(slot).all()):
                raise ValueError(f'{run.out}: invalid Route B features')
        if (rows['ids'].tolist() != run.ids or not np.array_equal(rows['passes'], passes)
                or rows['X'].shape[:2] != shape or feature_names != names
                or names[-len(CLOCK_NAMES):] != CLOCK_NAMES or not np.isfinite(rows['X']).all()):
            raise ValueError(f'{run.first}: invalid signal rows')

        signals.append(rows['X'].reshape(-1, len(names)))
        hidden.append(vectors.reshape(-1, *vectors.shape[2:]))
        slot_logits.append(slot.reshape(-1, *slot.shape[2:]))
        y.append(np.column_stack((rows['W'].ravel(), np.repeat(rows['F'], len(passes)))))
        weight.append(rows['weights'].ravel())
        fold.append(np.repeat([assignment[p] for p in run.ids], len(passes)))
        index['recording'].append(np.full(np.prod(shape), i))
        index['problem_id'].append(np.repeat(run.ids, len(passes)))
        index['pass_s'].append(np.tile(passes, len(run.ids)))
        index['N'].append(np.full(np.prod(shape), run.N))
        index['T'].append(np.full(np.prod(shape), run.T))
    return Rows(np.concatenate(signals), names, np.concatenate(hidden), np.concatenate(slot_logits), np.concatenate(y),
                np.concatenate(weight), np.concatenate(fold),
                {key: np.concatenate(values) for key, values in index.items()},
                [r.name for r in runs])


def fit_pca(vectors, weight):
    """One run-weighted PCA of standardized inputs, fitted only on the given rows."""
    x = vectors.astype(np.float64, copy=False)
    scaler = StandardScaler().fit(x, sample_weight=weight)
    weighted = scaler.transform(x) * np.sqrt(weight[:, None] / weight.sum())
    covariance = weighted.T @ weighted
    d = x.shape[1]
    _, basis = eigh(covariance, subset_by_index=(d - PCA_COMPONENTS, d - 1))
    return scaler, basis[:, ::-1].copy()


def linear_design(vectors, clock, pcas):
    if pcas is None:
        features = vectors.reshape(len(vectors), -1)
    else:
        features = np.column_stack([scaler.transform(vectors[:, pool, :].astype(np.float64)) @ basis
                                    for pool, (scaler, basis) in enumerate(pcas)])
    return np.column_stack((features, clock)).astype(np.float64, copy=False)


def prepare_linear(vectors, clock, weight, train, held_out=None, use_pca=False):
    pcas = None
    if use_pca:
        pcas = [fit_pca(vectors[train, pool, :], weight[train]) for pool in range(vectors.shape[1])]
    x = linear_design(vectors[train], clock[train], pcas)
    scaler = StandardScaler(copy=False).fit(x, sample_weight=weight[train])
    x = scaler.transform(x)
    test = None
    if held_out is not None:
        test = scaler.transform(linear_design(vectors[held_out], clock[held_out], pcas))
    return x, test, dict(pcas=pcas, scaler=scaler)


def fit_linear(x, y, weight, C):
    model = LogisticRegression(C=C, max_iter=1000, tol=1e-5).fit(x, y, sample_weight=weight)
    if model.n_iter_[0] == model.max_iter:
        raise RuntimeError(f'logistic regression reached {model.max_iter} iterations at C={C:g}')
    return model


def log_loss(z, y, weight):
    return float(np.average(np.logaddexp(0, np.where(y, -z, z)), weights=weight))


def diagnostics(params, losses, fold_weights):
    train, held_out = losses.T
    return dict(params=params, train=train.tolist(), held_out=held_out.tolist(),
                mean=float(np.average(held_out, weights=fold_weights)),
                se=float(held_out.std(ddof=1) / np.sqrt(len(held_out))))


def one_se(candidates, simplicity):
    best = min(candidates, key=lambda c: c['mean'])
    eligible = [c for c in candidates if c['mean'] <= best['mean'] + best['se']]
    chosen = min(eligible, key=lambda c: simplicity(c['params']))
    return candidates.index(chosen), best['mean'] + best['se']


def linear_vectors(rows, route, outer_fold=None):
    if route != 'route_b':
        return rows.hidden
    if outer_fold is not None:
        # This per-slot model, including its early stopping, excluded the entire held-out fold.
        return rows.slot_logits[:, outer_fold]
    # All-A refit. Each training row uses the per-slot model that excluded its own problem.
    return rows.slot_logits[np.arange(len(rows.fold)), rows.fold]


def fit_linear_route(rows, route):
    use_pca = route == 'route_a_pca'
    params = FULL_C if route == 'route_a_full' else (1.0,)
    partitions = rows.partitions()
    losses = np.empty((len(params), len(HEADS), len(FOLDS), 2))
    scores = np.empty((len(params), len(rows.y), len(HEADS)))
    for f, (train, held_out) in enumerate(partitions):
        values = linear_vectors(rows, route, outer_fold=f)
        x, test, _ = prepare_linear(values, rows.clock, rows.weight, train, held_out, use_pca)
        for k, C in enumerate(params):
            for h in range(len(HEADS)):
                y = rows.y[:, h]
                model = fit_linear(x, y[train], rows.weight[train], C)
                pred = model.decision_function(test)
                scores[k, held_out, h] = pred
                losses[k, h, f] = (log_loss(model.decision_function(x), y[train], rows.weight[train]),
                                    log_loss(pred, y[held_out], rows.weight[held_out]))
        print(f'{route}: fold {f} scored', flush=True)

    values = linear_vectors(rows, route)
    x, _, refit = prepare_linear(values, rows.clock, rows.weight, np.arange(len(rows.y)), use_pca=use_pca)
    fold_weights = [rows.weight[held_out].sum() for _, held_out in partitions]
    summaries, models, oof = {}, [], []
    for h, head in enumerate(HEADS):
        candidates = [diagnostics(dict(C=C), losses[k, h], fold_weights) for k, C in enumerate(params)]
        k, limit = one_se(candidates, lambda p: p['C'])
        summaries[head] = dict(selected=candidates[k], one_se_limit=limit, candidates=candidates)
        models.append(fit_linear(x, rows.y[:, h], rows.weight, params[k]))
        oof.append(scores[k, :, h])
    return summaries, dict(**refit, models=models), np.column_stack(oof)


def inner_logits(rows, route, train, held_out, outer_fold=None):
    values = linear_vectors(rows, route, outer_fold)
    x, test, _ = prepare_linear(values, rows.clock, rows.weight, train, held_out,
                                use_pca=(route == 'route_a_pca'))
    return np.column_stack([fit_linear(x, y[train], rows.weight[train], C=1.0).decision_function(test)
                            for y in rows.y.T])


def combined_designs(rows, route, oof):
    """For each outer fold, train the tree on logits cross-fitted within its training problems."""
    partitions = rows.partitions()
    full = np.column_stack((rows.signals, oof))
    designs = [full.copy() for _ in FOLDS]
    for i, j in combinations(FOLDS, 2):
        held_i, held_j = partitions[i][1], partitions[j][1]
        train = np.flatnonzero((rows.fold != i) & (rows.fold != j))
        if route == 'route_a_pca':
            z = inner_logits(rows, route, train, np.concatenate((held_i, held_j)))
            designs[i][held_j, -len(HEADS):] = z[len(held_i):]
            designs[j][held_i, -len(HEADS):] = z[:len(held_i)]
        else:
            designs[i][held_j, -len(HEADS):] = inner_logits(rows, route, train, held_j, outer_fold=i)
            designs[j][held_i, -len(HEADS):] = inner_logits(rows, route, train, held_i, outer_fold=j)
    return full, designs


def boosted(params):
    return HistGradientBoostingClassifier(learning_rate=0.05, early_stopping=False, random_state=0,
                                         **params)


def tree_simplicity(params):
    return (params['max_leaf_nodes'], -params['l2_regularization'], -params['min_samples_leaf'],
            params['max_iter'])


def fit_trees(rows, full, designs, name):
    partitions = rows.partitions()
    fold_weights = [rows.weight[held_out].sum() for _, held_out in partitions]
    iteration_to_index = {n: k for k, n in enumerate(TREE_COUNTS)}
    summaries, models, oof = {}, [], []
    for h, head in enumerate(HEADS):
        candidates, all_scores = [], []
        y = rows.y[:, h]
        for leaves, minimum, l2 in TREE_SHAPES:
            params = dict(max_leaf_nodes=leaves, min_samples_leaf=minimum, l2_regularization=l2)
            losses = np.empty((len(TREE_COUNTS), len(FOLDS), 2))
            scores = np.empty((len(TREE_COUNTS), len(y)))
            for f, (train, held_out) in enumerate(partitions):
                x = designs[f]
                model = boosted(dict(**params, max_iter=TREE_COUNTS[-1]))
                model.fit(x[train], y[train], sample_weight=rows.weight[train])
                for n, z in enumerate(model.staged_decision_function(x), start=1):
                    if n in iteration_to_index:
                        k = iteration_to_index[n]
                        scores[k, held_out] = z[held_out]
                        losses[k, f] = (log_loss(z[train], y[train], rows.weight[train]),
                                         log_loss(z[held_out], y[held_out], rows.weight[held_out]))
            candidates.extend(diagnostics(dict(**params, max_iter=n), losses[k], fold_weights)
                              for k, n in enumerate(TREE_COUNTS))
            all_scores.append(scores)
            print(f'{name} {head}: {leaves} leaves, leaf minimum {minimum}, L2 {l2:g} scored', flush=True)
        k, limit = one_se(candidates, tree_simplicity)
        chosen = candidates[k]
        summaries[head] = dict(selected=chosen, one_se_limit=limit, candidates=candidates)
        models.append(boosted(chosen['params']).fit(full, y, sample_weight=rows.weight))
        group, step = divmod(k, len(TREE_COUNTS))
        oof.append(all_scores[group][step])
    return summaries, dict(models=models), np.column_stack(oof)


def compare(rows):
    fits = {'signals': fit_trees(rows, rows.signals, [rows.signals] * len(FOLDS), 'Signals')}
    for route in ('route_a_pca', 'route_a_full', 'route_b'):
        fits[route] = fit_linear_route(rows, route)
    for combined, route in [('combined_a', 'route_a_pca'), ('combined_b', 'route_b')]:
        full, designs = combined_designs(rows, route, fits[route][2])
        fits[combined] = fit_trees(rows, full, designs, combined)
        fits[combined][1]['source'] = route
    return fits


def save_task(rows, fits, output, folds_hash):
    summaries = {route: fit[0] for route, fit in fits.items()}
    selected = {head: min(fits, key=lambda route: summaries[route][head]['selected']['mean']) for head in HEADS}
    summary = dict(folds_sha256=folds_hash, runs=round(rows.weight.sum()), rows=len(rows.y),
                   selected=selected, routes=summaries)
    with TemporaryDirectory(prefix='.stage6_', dir=output.parent) as temporary:
        folder = Path(temporary) / output.name
        folder.mkdir()
        (folder / 'cv.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        np.savez_compressed(folder / 'oof.npz', **rows.index, recordings=rows.recordings,
                            heads=HEADS, routes=list(fits), W=rows.y[:, 0], F=rows.y[:, 1],
                            fold=rows.fold, weight=rows.weight,
                            logits=np.stack([fit[2] for fit in fits.values()], axis=1))
        joblib.dump(dict(heads=HEADS, signal_names=rows.signal_names,
                         candidates={route: fit[1] for route, fit in fits.items()}), folder / 'models.joblib')
        folder.rename(output)
    print(f'Wrote {output} with leading fitted route per head {selected}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=CHUNKS, action='append')
    parser.add_argument('--output', type=Path, default=DATA / 'stage6')
    parser.add_argument('--check-inputs', action='store_true', help='check the A recording and fold manifests')
    args = parser.parse_args()
    folds_path = DATA / 'route_b_models' / 'folds.json'
    folds_bytes = folds_path.read_bytes()
    folds = json.loads(folds_bytes)
    tasks = args.task or CHUNKS
    inputs = {task: task_inputs(task, folds[task]) for task in tasks}
    for task, (runs, assignment) in inputs.items():
        print(f'{task}: {len(runs)} A recordings, {len(assignment)} problems, '
              f'{sum(len(r.ids) * len(pass_grid(r.N)) for r in runs):,} rows', flush=True)
    if args.check_inputs:
        return
    if any((args.output / task).exists() for task in tasks):
        parser.error('output already exists for a requested task')
    args.output.mkdir(parents=True, exist_ok=True)
    for task, (runs, assignment) in inputs.items():
        print(f'Fitting {task}', flush=True)
        rows = load_rows(runs, assignment)
        fits = compare(rows)
        save_task(rows, fits, args.output / task, hashlib.sha256(folds_bytes).hexdigest())


if __name__ == '__main__':
    main()
