"""Stages 13 and 14 (part 2): complexity and cross-validated fits on A, the choice per head, and refits on all of A.

PLAN_P2.md §5.6-5.11. A configuration is one route, one imbalance-aware option and one head, on one task:
10 routes x 2 options x 4 heads = 80 per task since stage 11 dropped B-s (13 routes and 104 before;
P2_ROUTE_B_VERSIONS sets the versions).
- Routes: Signals (boosted tree on the 42 signals), Route A with PCA and full-vector Route A (logistic), Route B+s
  (logistic on its 12 features), Combined A and B+s (boosted tree on the signals and the source route's three
  cross-fitted binary logits), and Recurrent on each of the 4 base routes (GRU on the base route's three
  cross-fitted binary logits and the clock). Every route reads ln s, t_s, ln N and ln T.
- Options: 'off' (log-loss) and 'on' (focal loss, mapped back to probabilities; p2_models).
- Heads: W, F, F_given_W (fitted and scored on the rows with W = 1) and cases (3 classes).
- Complexity (SKETCH_P2.md): trees 2 or 4 leaves x at least 400 or 1,600 rows per leaf x L2 1 or 10, read at 25-400
  trees; Route A with PCA 3 or 5 components x C 0.01, 0.1, 1; full-vector Route A C 1e-5 to 1e-2; Route B C 0.01,
  0.1, 1; Recurrent 4 or 8 units x weight decay 1e-3, 1e-2. Each configuration keeps the simplest candidate within
  one standard error of its best mean held-out log-loss (part 1's one_se); log-loss of the mapped outputs is the
  criterion of every configuration.
- Folds: data/p2/folds.json. Route B's features in outer fold f come from the per-slot model of fold f, for every
  row of that evaluation (part 1's rule); the refit on all of A gives each row the model of its own fold.
- Stacking (part 1's combined_designs, now also for Recurrent): in outer fold f, a stacked model trains on the
  rows of folds g != f with logits from base fits on the folds outside {f, g} (pair fits at the base route's chosen
  complexity, same option), and is scored on fold f with the base route's out-of-fold logits. F_given_W's pair fits
  train on the W = 1 rows and predict all rows. The final stacked model trains on all of A's out-of-fold logits.

Stage 13 writes data/p2/stage13/<task>/: cv.json (every candidate: per-fold training and held-out log-loss, mean,
standard error, overfitting; the chosen candidate) and oof.npz (row index, labels, folds, weights and every
configuration's out-of-fold outputs at its chosen candidate: binary logits (row, route, option, head) and the
3 cases' log-probabilities (row, route, option, class)). Every unit of work is saved in parts/ as it finishes, so
an interrupted job resumes. Stage 14 (--refit) chooses, per head, the configuration with the lowest mean CV
log-loss among its 20 (10 routes x 2 options) and refits every configuration on all of A:
data/p2/stage14/<task>/selected.json and models.joblib.

Run from the repo root, in approved CPU jobs, one thread per worker (the job's OMP_NUM_THREADS is overridden):
    env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
      .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_heads --task maze --workers 32
    ... --task maze --refit --workers 32
    .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_heads --check-inputs   # login node
"""

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from . import p2_models as m
from .hidden_states import P2_ROUTE_B_VERSIONS, ROUTE_A_NAMES_V2, ROUTE_B_MODELS
from .p2_recordings import chosen_loss
from .p2_rows import (BINARY_HEADS, FOLDS, HEADS, N_FOLDS, P2, base_setting, fold_manifest, inputs_digest,
                      load_rows, route_b_features, sha256, write_json)
from .run_recordings import CHUNKS
from .train_heads import diagnostics, one_se


SEED = 0
STAGE13 = P2 / 'stage13'
STAGE14 = P2 / 'stage14'
ROUTE_B_ROUTES = tuple(f'route_b_{version}' for version in P2_ROUTE_B_VERSIONS)  # B+s only since stage 11
BASE_ROUTES = ('signals', 'route_a_pca', 'route_a_full', *ROUTE_B_ROUTES)
COMBINED = {'combined_a': 'route_a_pca', **{f'combined_b_{v}': f'route_b_{v}' for v in P2_ROUTE_B_VERSIONS}}
RECURRENT = {f'recurrent_{route}': route for route in BASE_ROUTES}
ROUTES = BASE_ROUTES + tuple(COMBINED) + tuple(RECURRENT)
OPTIONS = ('off', 'on')
GRIDS = dict(
    tree_shapes=[(leaves, minimum, l2) for leaves in (2, 4) for minimum in (400, 1600) for l2 in (1.0, 10.0)],
    tree_counts=[25, 50, 100, 200, 400],
    pca=[(components, C) for components in (3, 5) for C in (0.01, 0.1, 1.0)],
    full_C=[1e-5, 1e-4, 1e-3, 1e-2],
    route_b_C=[0.01, 0.1, 1.0],
    gru=[(units, decay) for units in (4, 8) for decay in (1e-3, 1e-2)],
)
PCA_MAX = 5
ES_FRACTION = 0.2


def family(route):
    if route == 'signals' or route in COMBINED:
        return 'tree'
    if route in RECURRENT:
        return 'gru'
    return {'route_a_pca': 'pca', 'route_a_full': 'full'}.get(route, 'route_b')


def candidates(route):
    kind = family(route)
    if kind == 'tree':
        return [dict(leaves=a, min_leaf=b, l2=c, trees=n) for a, b, c in GRIDS['tree_shapes']
                for n in GRIDS['tree_counts']]
    if kind == 'pca':
        return [dict(components=k, C=C) for k, C in GRIDS['pca']]
    if kind == 'full':
        return [dict(C=C) for C in GRIDS['full_C']]
    if kind == 'route_b':
        return [dict(C=C) for C in GRIDS['route_b_C']]
    return [dict(units=u, weight_decay=d) for u, d in GRIDS['gru']]


def simplicity(route):
    """Part 1's orders (PLAN_P2.md §5.10): smaller is simpler."""
    kind = family(route)
    if kind == 'tree':
        return lambda p: (p['leaves'], -p['l2'], -p['min_leaf'], p['trees'])
    if kind == 'pca':
        return lambda p: (p['components'], p['C'])
    if kind == 'gru':
        return lambda p: (p['units'], -p['weight_decay'])
    return lambda p: (p['C'],)


def classes(head):
    return 3 if head == 'cases' else 2


def width(head):
    return 3 if head == 'cases' else 1


def version_of(route):
    return route.removeprefix('route_b_')


# The state shared with forked workers, and the pool.

_STATE = {}


def _init_worker():
    import threadpoolctl
    threadpoolctl.threadpool_limits(1)
    import torch
    torch.set_num_threads(1)


def unit_name(unit):
    return '__'.join(map(str, unit))


def run_units(units, function, parts, workers, signature, log=print):
    """function(*unit) for every unit, in forked workers; each result is saved in parts/ as it finishes and
    reused on a later run with the same signature."""
    parts.mkdir(parents=True, exist_ok=True)
    results, todo = {}, []
    for unit in units:
        path = parts / f'{unit_name(unit)}.joblib'
        if path.is_file():
            saved = joblib.load(path)
            if saved['signature'] != signature:
                raise ValueError(f'{path} was made with other inputs or grids; move the parts aside')
            results[unit] = saved['result']
        else:
            todo.append(unit)

    def save(unit, result):
        path = parts / f'{unit_name(unit)}.joblib'
        temporary = path.with_name(path.name + '.tmp')
        joblib.dump(dict(signature=signature, result=result), temporary)
        temporary.replace(path)
        results[unit] = result

    start = time.time()
    if todo:
        log(f'{parts.name}: {len(todo)} units to run ({len(units) - len(todo)} saved), {workers} workers')
    if workers <= 1:
        for k, unit in enumerate(todo, 1):
            save(unit, function(*unit))
            log(f'  {unit_name(unit)} ({k}/{len(todo)}, {time.time() - start:.0f} s)')
    elif todo:
        context = multiprocessing.get_context('fork')
        with ProcessPoolExecutor(max_workers=min(workers, len(todo)), mp_context=context,
                                 initializer=_init_worker) as pool:
            futures = {pool.submit(function, *unit): unit for unit in todo}
            for k, future in enumerate(as_completed(futures), 1):
                unit = futures[future]
                save(unit, future.result())
                log(f'  {unit_name(unit)} ({k}/{len(todo)}, {time.time() - start:.0f} s)')
    return results


# Rows, designs and sequences.

def head_rows(rows, head, subset):
    """The rows of a subset that a head is fitted or scored on."""
    return subset[rows.mask(head)[subset]]


def run_sequences(rows):
    """(run, position) -> row index, -1 for padding."""
    lengths = np.array([b - a for a, b in rows.runs])
    index = np.full((len(rows.runs), lengths.max()), -1, dtype=np.int64)
    for r, (a, b) in enumerate(rows.runs):
        index[r, :b - a] = np.arange(a, b)
    return index


def run_folds(rows, sequences):
    return rows.fold[sequences[:, 0]]


def run_problems(rows, sequences):
    return rows.index['problem_id'][sequences[:, 0]]


def early_stopping_runs(rows, sequences, train_runs, seed):
    """Split the training runs by problem: a stratified 20% of the problems (by F at the base setting) watch the
    early stopping, as part 1's stage 4 did."""
    problems = np.unique(run_problems(rows, sequences)[train_runs])
    wrong = np.array([rows.base_F[p] for p in problems])
    split = StratifiedShuffleSplit(n_splits=1, test_size=ES_FRACTION, random_state=seed)
    _, held = next(split.split(problems, wrong))
    watched = np.isin(run_problems(rows, sequences)[train_runs], problems[held])
    return train_runs[~watched], train_runs[watched]


def sequence_arrays(rows, sequences, inputs, head):
    """Padded inputs (run, position, 7), labels and weights (zero on padding and outside the head's rows)."""
    valid = sequences >= 0
    safe = np.where(valid, sequences, 0)
    X = inputs[safe]
    y = np.where(valid, rows.labels(head)[safe], 0).astype(np.int64)
    w = np.where(valid & rows.mask(head)[safe], rows.weight[safe], 0.0)
    return X, y, w


def gather_runs(outputs, sequences, runs, n_rows, k):
    """Row outputs (n_rows, k) from run outputs (len(runs), position[, k]); rows of other runs stay NaN."""
    out = np.full((n_rows, k), np.nan)
    index = sequences[runs]
    valid = index >= 0
    out[index[valid]] = outputs.reshape(*index.shape, k)[valid]
    return out


def pca_scores_all(rows, train):
    """Nine PCAs of Route A (5 components each) fitted on the training rows, and every row's scores (n, 9, 5)."""
    scores = np.empty((len(rows), len(ROUTE_A_NAMES_V2), PCA_MAX))
    pcas = []
    for v in range(len(ROUTE_A_NAMES_V2)):
        pca = m.fit_pca(rows.route_a[train, v], rows.weight[train], PCA_MAX)
        pcas.append(pca)
        for start in range(0, len(rows), 32768):
            scores[start:start + 32768, v] = m.pca_scores(rows.route_a[start:start + 32768, v], pca)
    return pcas, scores


def linear_design(rows, route, scores=None, components=None, features=None):
    """The logistic routes' inputs and the clock, as a Design."""
    if route == 'route_a_pca':
        return m.Design([np.ascontiguousarray(scores[:, :, :components]), rows.clock])
    if route == 'route_a_full':
        return m.Design([rows.route_a, rows.clock])
    return m.Design([features, rows.clock])


def tree_design(rows, route, base=None):
    """The signals, and for Combined the source route's three logits."""
    if route == 'signals':
        return rows.signals
    return np.column_stack((rows.signals, base))


def fit_and_score_logistic(design, rows, head, fit, score_sets, C, option, standardizer, start=None):
    """Fit one logistic configuration and return the model and calibrated outputs on each row set."""
    y, w = rows.labels(head), rows.weight
    model = m.fit_logistic(design, fit, y[fit], w[fit], C, option, classes(head), standardizer=standardizer,
                           start=start)
    return model, [m.calibrated(model.raw(design, s), option, classes(head)) for s in score_sets]


# Stage 13: cross-validation units.

def _losses(rows, head, fit, held, out_fit, out_held, option):
    y, w, mask = rows.labels(head), rows.weight, rows.mask(head)
    k = classes(head)
    keep = mask[held]
    return (m.log_loss_of(out_fit, y[fit], w[fit], k),
            m.log_loss_of(out_held[keep] if out_held.ndim > 1 else out_held[keep], y[held][keep], w[held][keep], k))


def tree_cv(rows, route, head, train, held, designs_by_option):
    cands = candidates(route)
    K = width(head)
    fit = head_rows(rows, head, train)
    y, w = rows.labels(head), rows.weight
    pred = np.empty((len(held), len(cands), len(OPTIONS), K))
    losses = np.empty((len(cands), len(OPTIONS), 2))
    counts = GRIDS['tree_counts']
    for o, option in enumerate(OPTIONS):
        X = designs_by_option[option]
        for s, (leaves, min_leaf, l2) in enumerate(GRIDS['tree_shapes']):
            tree = m.fit_tree(X[fit], y[fit], w[fit], leaves, min_leaf, l2, max(counts), option, classes(head))
            for c, n in enumerate(counts):
                k = s * len(counts) + c
                out_fit = m.calibrated(tree.raw(X[fit], n), option, classes(head))
                out_held = m.calibrated(tree.raw(X[held], n), option, classes(head))
                pred[:, k, o] = out_held.reshape(len(held), K)
                losses[k, o] = _losses(rows, head, fit, held, out_fit, out_held, option)
    return dict(pred=pred, losses=losses)


def logistic_cv(rows, route, head, train, held, design_for):
    """design_for(params) -> Design; candidates in grid order, off then on (on starts from off at the same C)."""
    cands = candidates(route)
    K = width(head)
    fit = head_rows(rows, head, train)
    pred = np.empty((len(held), len(cands), len(OPTIONS), K))
    losses = np.empty((len(cands), len(OPTIONS), 2))
    info = []
    standardizers = {}
    for k, params in enumerate(cands):
        design = design_for(params)
        if id(design) not in standardizers:
            standardizers[id(design)] = design.standardizer(fit, rows.weight[fit])
        std = standardizers[id(design)]
        off, (off_fit, off_held) = fit_and_score_logistic(design, rows, head, fit, (fit, held), params['C'], 'off',
                                                          std)
        on, (on_fit, on_held) = fit_and_score_logistic(design, rows, head, fit, (fit, held), params['C'], 'on',
                                                       std, start=off)
        for o, (out_fit, out_held) in enumerate(((off_fit, off_held), (on_fit, on_held))):
            pred[:, k, o] = out_held.reshape(len(held), K)
            losses[k, o] = _losses(rows, head, fit, held, out_fit, out_held, OPTIONS[o])
        info.append(dict(off=off.info, on=on.info))
    return dict(pred=pred, losses=losses, fits=info)


def gru_cv(rows, route, head, f, base_by_option):
    """Recurrent in outer fold f: train on the runs of the other folds, early stopping on 20% of their problems."""
    sequences = _STATE['sequences']
    folds = run_folds(rows, sequences)
    train_runs, held_runs = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
    train, held = rows.partitions()[f]  # the rows of those runs
    fit = head_rows(rows, head, train)
    seed = SEED + f + 1
    es_train, es_watch = early_stopping_runs(rows, sequences, train_runs, seed)
    cands = candidates(route)
    K = width(head)
    pred = np.empty((len(held), len(cands), len(OPTIONS), K))
    losses = np.empty((len(cands), len(OPTIONS), 2))
    epochs = np.zeros((len(cands), len(OPTIONS)), dtype=int)
    for o, option in enumerate(OPTIONS):
        inputs = np.column_stack((base_by_option[option], rows.clock)).astype(np.float64)
        X, y, w = sequence_arrays(rows, sequences, inputs, head)
        for k, params in enumerate(cands):
            _, n_epochs = m.fit_gru(X, y, w, es_train, params['units'], params['weight_decay'], option,
                                    classes(head), seed, validation_runs=es_watch)
            model, _ = m.fit_gru(X, y, w, train_runs, params['units'], params['weight_decay'], option,
                                 classes(head), seed, epochs=n_epochs)
            raw = model.raw(X[np.concatenate((train_runs, held_runs))])
            out = m.calibrated(raw.reshape(-1, raw.shape[-1]) if K == 3 else raw.ravel(), option, classes(head))
            rows_out = gather_runs(out, sequences, np.concatenate((train_runs, held_runs)), len(rows), K)
            out_fit, out_held = rows_out[fit], rows_out[held]
            pred[:, k, o] = out_held
            losses[k, o] = _losses(rows, head, fit, held, out_fit[:, 0] if K == 1 else out_fit,
                                   out_held[:, 0] if K == 1 else out_held, option)
            epochs[k, o] = n_epochs
    return dict(pred=pred, losses=losses, epochs=epochs, held=held)


def base_cv_unit(route, *key):
    """One unit of the base routes' cross-validation: (route, head, fold) for trees and the full vector,
    (route, fold) for Route A with PCA and Route B (all heads, sharing the PCA or the features)."""
    rows = _STATE['rows']
    parts = rows.partitions()
    if family(route) in ('tree', 'full'):
        head, f = key
        train, held = parts[f]
        if family(route) == 'tree':
            X = tree_design(rows, route)
            return {head: tree_cv(rows, route, head, train, held, {o: X for o in OPTIONS})}
        design = linear_design(rows, route)
        return {head: logistic_cv(rows, route, head, train, held, lambda p: design)}
    (f,) = key
    train, held = parts[f]
    if route == 'route_a_pca':
        _, scores = pca_scores_all(rows, train)
        designs = {k: linear_design(rows, route, scores=scores, components=k) for k in (3, 5)}
        return {head: logistic_cv(rows, route, head, train, held, lambda p: designs[p['components']])
                for head in HEADS}
    design = linear_design(rows, route, features=route_b_features(rows, version_of(route), f'fold{f}'))
    return {head: logistic_cv(rows, route, head, train, held, lambda p: design) for head in HEADS}


def stacked_cv_unit(route, head, f):
    """Combined or Recurrent in outer fold f, on the stacked base logits of that fold (both options)."""
    rows = _STATE['rows']
    base = COMBINED.get(route) or RECURRENT[route]
    by_option = {o: _STATE['designs'][base][o][f] for o in OPTIONS}
    if route in COMBINED:
        train, held = rows.partitions()[f]
        designs = {o: tree_design(rows, route, by_option[o]) for o in OPTIONS}
        return {head: tree_cv(rows, route, head, train, held, designs)}
    return {head: gru_cv(rows, route, head, f, by_option)}


def base_units():
    units = [(route, head, f) for route in ('signals', 'route_a_full') for head in HEADS for f in range(N_FOLDS)]
    units += [(route, f) for route in ('route_a_pca', *ROUTE_B_ROUTES) for f in range(N_FOLDS)]
    return units


def collect(results):
    """{(route, head): [fold result, ...]} from the units' results."""
    by_config = {}
    for unit, result in results.items():
        route = unit[0]
        f = unit[-1]
        for head, value in result.items():
            by_config.setdefault((route, head), [None] * N_FOLDS)[f] = value
    return by_config


def choose(rows, route, head, fold_results):
    """Per option: every candidate's diagnostics, the one-SE choice and the out-of-fold outputs at it."""
    cands = candidates(route)
    mask = rows.mask(head)
    parts = rows.partitions()
    fold_weights = [rows.weight[held][mask[held]].sum() for _, held in parts]
    chosen = {}
    for o, option in enumerate(OPTIONS):
        diags = []
        for k, params in enumerate(cands):
            losses = np.array([fold_results[f]['losses'][k, o] for f in range(N_FOLDS)])
            d = diagnostics(params, losses, fold_weights)
            gap = losses[:, 1] - losses[:, 0]
            train_mean = float(np.average(losses[:, 0], weights=fold_weights))
            d['overfitting'] = float(np.average(gap, weights=fold_weights))
            d['overfitting_relative'] = d['overfitting'] / train_mean
            diags.append(d)
        k, limit = one_se(diags, simplicity(route))
        oof = np.full((len(rows), width(head)), np.nan)
        for f, (_, held) in enumerate(parts):
            oof[held] = fold_results[f]['pred'][:, k, o]
        if np.isnan(oof).any():
            raise RuntimeError(f'{route} {option} {head}: missing out-of-fold outputs')
        chosen[option] = dict(index=k, selected=diags[k], one_se_limit=limit, candidates=diags, oof=oof,
                              edge=edge_of(route, cands[k]))
    return chosen


def edge_of(route, params):
    """Which ends of the grid the chosen candidate sits on (the simple end, the complex end, or neither)."""
    kind = family(route)
    if kind == 'tree':
        axes = dict(leaves=(2, 4), min_leaf=(1600, 400), l2=(10.0, 1.0), trees=(25, 400))
    elif kind == 'pca':
        axes = dict(components=(3, 5), C=(0.01, 1.0))
    elif kind == 'full':
        axes = dict(C=(GRIDS['full_C'][0], GRIDS['full_C'][-1]))
    elif kind == 'route_b':
        axes = dict(C=(GRIDS['route_b_C'][0], GRIDS['route_b_C'][-1]))
    else:
        axes = dict(units=(4, 8), weight_decay=(1e-2, 1e-3))
    return {name: ('simple' if params[name] == simple else 'complex' if params[name] == complex_ else 'inside')
            for name, (simple, complex_) in axes.items()}


# Pair fits: the base routes' logits for stacking.

def pair_unit(route, option, i, j):
    """The three binary heads of a base route fitted on the folds outside {i, j}, at their chosen candidates.

    Returns {head: (outputs on fold i, outputs on fold j)}; for Route B the outputs on fold j use the per-slot
    model of fold i and those on fold i the model of fold j (part 1's combined_designs)."""
    rows = _STATE['rows']
    chosen = _STATE['chosen']
    parts = rows.partitions()
    held_i, held_j = parts[i][1], parts[j][1]
    train = np.flatnonzero((rows.fold != i) & (rows.fold != j))
    y, w = None, rows.weight
    out = {}
    kind = family(route)
    scores = pca_scores_all(rows, train)[1] if kind == 'pca' else None
    for head in BINARY_HEADS:
        params = chosen[route, option, head]
        fit = head_rows(rows, head, train)
        y = rows.labels(head)
        if kind == 'tree':
            X = tree_design(rows, route)
            tree = m.fit_tree(X[fit], y[fit], w[fit], params['leaves'], params['min_leaf'], params['l2'],
                              params['trees'], option, 2)
            out[head] = tuple(m.calibrated(tree.raw(X[s], params['trees']), option, 2) for s in (held_i, held_j))
            continue
        if kind == 'route_b':
            results = []
            for model_fold, target in ((j, held_i), (i, held_j)):
                design = linear_design(rows, route, features=route_b_features(rows, version_of(route),
                                                                              f'fold{model_fold}'))
                results.append(_fit_option(design, rows, head, fit, target, params['C'], option))
            out[head] = tuple(results)
            continue
        design = (linear_design(rows, route, scores=scores, components=params['components']) if kind == 'pca'
                  else linear_design(rows, route))
        both = np.concatenate((held_i, held_j))
        z = _fit_option(design, rows, head, fit, both, params['C'], option)
        out[head] = (z[:len(held_i)], z[len(held_i):])
    return out


def _fit_option(design, rows, head, fit, score_rows, C, option):
    """A logistic fit of one option (focal starts from the log-loss fit at the same C) scored on some rows."""
    std = design.standardizer(fit, rows.weight[fit])
    off, (z_off,) = fit_and_score_logistic(design, rows, head, fit, (score_rows,), C, 'off', std)
    if option == 'off':
        return z_off
    _, (z_on,) = fit_and_score_logistic(design, rows, head, fit, (score_rows,), C, 'on', std, start=off)
    return z_on


def stacked_designs(rows, oof, pairs):
    """designs[base][option][f]: (n, 3) binary logits; fold f's rows out of fold, the others from pair fits."""
    parts = rows.partitions()
    designs = {}
    for route in BASE_ROUTES:
        designs[route] = {}
        for option in OPTIONS:
            full = np.column_stack([oof[route, option, head][:, 0] for head in BINARY_HEADS])
            per_fold = [full.copy() for _ in range(N_FOLDS)]
            for i, j in combinations(range(N_FOLDS), 2):
                result = pairs[route, option, i, j]
                for h, head in enumerate(BINARY_HEADS):
                    on_i, on_j = result[head]
                    per_fold[i][parts[j][1], h] = on_j
                    per_fold[j][parts[i][1], h] = on_i
            designs[route][option] = per_fold
    return designs


# Stage 13.

def signature_of(task, rows_digest, loss):
    return dict(task=task, loss=loss, inputs=rows_digest, folds=sha256(FOLDS) if FOLDS.is_file() else None,
                grids=json.loads(json.dumps(GRIDS)), seed=SEED, es_fraction=ES_FRACTION,
                models=dict(gamma=m.GAMMA, gru_batch=m.GRU_BATCH_RUNS, gru_epochs=m.GRU_MAX_EPOCHS,
                            gru_patience=m.GRU_PATIENCE, tol=m.LOGISTIC_TOL))


def stage13(task, rows, out, workers, signature, log=print):
    """Cross-validate every configuration of a task over its candidates; write cv.json and oof.npz."""
    folder = out / task
    parts = folder / 'parts'
    _STATE.clear()
    _STATE.update(rows=rows, sequences=run_sequences(rows))
    base_results = run_units(base_units(), base_cv_unit, parts / 'base', workers, signature, log)
    warnings = convergence_warnings(base_results)
    base = collect(base_results)
    chosen = {}
    for (route, head), fold_results in base.items():
        for option, result in choose(rows, route, head, fold_results).items():
            chosen[route, option, head] = result
    _STATE['chosen'] = {key: value['selected']['params'] for key, value in chosen.items()}
    pair_keys = [(route, option, i, j) for route in BASE_ROUTES for option in OPTIONS
                 for i, j in combinations(range(N_FOLDS), 2)]
    pairs = run_units(pair_keys, pair_unit, parts / 'pairs', workers, signature, log)
    oof = {key: value['oof'] for key, value in chosen.items()}
    _STATE['designs'] = stacked_designs(rows, oof, pairs)
    stacked_keys = [(route, head, f) for route in (*COMBINED, *RECURRENT) for head in HEADS for f in range(N_FOLDS)]
    stacked = collect(run_units(stacked_keys, stacked_cv_unit, parts / 'stacked', workers, signature, log))
    for (route, head), fold_results in stacked.items():
        for option, result in choose(rows, route, head, fold_results).items():
            chosen[route, option, head] = result
    write_stage13(rows, chosen, folder, signature, warnings)
    return chosen


def convergence_warnings(results):
    """Logistic fits that stopped before L-BFGS-B's tolerance (iteration limit or line search)."""
    out = []
    for unit, result in results.items():
        for head, value in result.items():
            for k, fits in enumerate(value.get('fits', [])):
                for option, info in fits.items():
                    if not info['converged']:
                        out.append(dict(unit=unit_name(unit), head=head, candidate=k, option=option, **info))
    return out


def write_stage13(rows, chosen, folder, signature, warnings=()):
    n = len(rows)
    binary = np.full((n, len(ROUTES), len(OPTIONS), len(BINARY_HEADS)), np.nan)
    cases = np.full((n, len(ROUTES), len(OPTIONS), 3), np.nan)
    configs = {}
    for (route, option, head), result in chosen.items():
        r, o = ROUTES.index(route), OPTIONS.index(option)
        if head == 'cases':
            cases[:, r, o] = result['oof']
        else:
            binary[:, r, o, BINARY_HEADS.index(head)] = result['oof'][:, 0]
        configs.setdefault(route, {}).setdefault(option, {})[head] = {
            key: value for key, value in result.items() if key != 'oof'}
    if np.isnan(binary).any() or np.isnan(cases).any():
        raise RuntimeError('a configuration is missing from stage 13')
    summary = dict(signature=signature, runs=round(rows.weight.sum()), rows=n, routes=ROUTES, options=OPTIONS,
                   heads=HEADS, configs=configs, logistic_not_converged=list(warnings))
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / 'cv.json', summary)
    temporary = folder / 'oof.tmp.npz'
    np.savez_compressed(temporary, **rows.index, recordings=np.array(rows.recordings), W=rows.W, F=rows.F,
                        cases_label=rows.labels('cases'), fold=rows.fold, weight=rows.weight,
                        routes=np.array(ROUTES), options=np.array(OPTIONS), binary_heads=np.array(BINARY_HEADS),
                        binary=binary, cases=cases)
    temporary.replace(folder / 'oof.npz')


def read_stage13(task, out=STAGE13):
    folder = out / task
    cv = json.loads((folder / 'cv.json').read_text())
    with np.load(folder / 'oof.npz', allow_pickle=False) as data:
        oof = {key: data[key] for key in data.files}
    if tuple(oof['routes']) != ROUTES or tuple(oof['options']) != OPTIONS or len(oof['weight']) != cv['rows']:
        raise ValueError(f'{folder}: stage 13 outputs do not match')
    return cv, oof


def config_outputs(oof, route, option, head):
    """A configuration's out-of-fold outputs from oof.npz: (n, 1) logits or (n, 3) log-probabilities."""
    r, o = ROUTES.index(route), OPTIONS.index(option)
    if head == 'cases':
        return oof['cases'][:, r, o]
    return oof['binary'][:, r, o, BINARY_HEADS.index(head)][:, None]


# Stage 14: the choice per head and the refits on all of A.

def refit_units():
    units = [(route, head) for route in ('signals', 'route_a_full', *COMBINED, *RECURRENT) for head in HEADS]
    return units + [(route,) for route in ('route_a_pca', *ROUTE_B_ROUTES)]


def refit_unit(route, *key):
    """Every option and head of a unit, refitted on all of A at its chosen candidate."""
    rows = _STATE['rows']
    chosen = _STATE['chosen']
    everything = np.arange(len(rows))
    kind = family(route)
    heads = key or HEADS
    out = {}
    if kind == 'pca':
        pcas, scores = pca_scores_all(rows, everything)
    for head in heads:
        y, w = rows.labels(head), rows.weight
        fit = head_rows(rows, head, everything)
        for option in OPTIONS:
            params = chosen[route, option, head]
            if kind == 'tree':
                X = tree_design(rows, route, None if route == 'signals' else _STATE['oof_base'][COMBINED[route], option])
                tree = m.fit_tree(X[fit], y[fit], w[fit], params['leaves'], params['min_leaf'], params['l2'],
                                  params['trees'], option, classes(head))
                out[route, option, head] = dict(kind=kind, params=params, model=tree, source=COMBINED.get(route))
            elif kind == 'gru':
                base = RECURRENT[route]
                sequences = _STATE['sequences']
                inputs = np.column_stack((_STATE['oof_base'][base, option], rows.clock)).astype(np.float64)
                X, yy, ww = sequence_arrays(rows, sequences, inputs, head)
                runs = np.arange(len(sequences))
                seed = SEED + N_FOLDS + 1
                es_train, es_watch = early_stopping_runs(rows, sequences, runs, seed)
                _, n_epochs = m.fit_gru(X, yy, ww, es_train, params['units'], params['weight_decay'], option,
                                        classes(head), seed, validation_runs=es_watch)
                model, _ = m.fit_gru(X, yy, ww, runs, params['units'], params['weight_decay'], option,
                                     classes(head), seed, epochs=n_epochs)
                out[route, option, head] = dict(kind=kind, params=params, model=model, source=base)
            else:
                if kind == 'pca':
                    design = linear_design(rows, route, scores=scores, components=params['components'])
                elif kind == 'full':
                    design = linear_design(rows, route)
                else:
                    design = linear_design(rows, route, features=route_b_features(rows, version_of(route), 'own'))
                std = design.standardizer(fit, w[fit])
                off = m.fit_logistic(design, fit, y[fit], w[fit], params['C'], 'off', classes(head), standardizer=std)
                model = off if option == 'off' else m.fit_logistic(design, fit, y[fit], w[fit], params['C'], 'on',
                                                                   classes(head), standardizer=std, start=off)
                out[route, option, head] = dict(kind=kind, params=params, model=model,
                                                pcas=pcas if kind == 'pca' else None)
    return out


def base_outputs_from_oof(oof):
    """{(base route, option): (n, 3) binary logits}, the stacked models' inputs on A."""
    return {(route, option): np.column_stack([config_outputs(oof, route, option, head)[:, 0]
                                              for head in BINARY_HEADS])
            for route in BASE_ROUTES for option in OPTIONS}


def select(cv):
    """Per head, the configuration with the lowest mean CV log-loss among its 20 (part 1's rule across routes)."""
    selected = {}
    for head in HEADS:
        table = sorted(((cv['configs'][route][option][head]['selected']['mean'], route, option)
                        for route in ROUTES for option in OPTIONS))
        mean, route, option = table[0]
        selected[head] = dict(route=route, option=option, mean=mean,
                              ranking=[dict(route=r, option=o, mean=v) for v, r, o in table])
    return selected


def stage14(task, rows, workers, signature, stage13_dir=STAGE13, out=STAGE14, log=print):
    cv, oof = read_stage13(task, stage13_dir)
    if cv['signature'] != signature:
        raise ValueError(f'{task}: stage 13 was made with other inputs or grids')
    for key in ('problem_id', 'pass_s', 'N', 'T'):
        if not np.array_equal(oof[key], rows.index[key]):
            raise ValueError(f'{task}: stage 13 rows differ from the recordings')
    folder = out / task
    _STATE.clear()
    _STATE.update(rows=rows, sequences=run_sequences(rows), oof_base=base_outputs_from_oof(oof),
                  chosen={(route, option, head): cv['configs'][route][option][head]['selected']['params']
                          for route in ROUTES for option in OPTIONS for head in HEADS})
    models = {}
    for result in run_units(refit_units(), refit_unit, folder / 'parts', workers, signature, log).values():
        models.update(result)
    selected = select(cv)
    stage13_hashes = {name: sha256(stage13_dir / task / name) for name in ('cv.json', 'oof.npz')}
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(signature=signature, routes=ROUTES, options=OPTIONS, heads=HEADS, models=models,
                     signal_names=rows.signal_names), folder / 'models.joblib')
    write_json(folder / 'selected.json', dict(signature=signature, stage13_sha256=stage13_hashes,
                                              models_sha256=sha256(folder / 'models.joblib'), heads=selected))
    return selected, models


# Scoring new rows with the refits (stage 16).

def score_configs(rows, models, configs=None):
    """Calibrated outputs of every refitted configuration on new rows (B or C): {(route, option, head): (n, k)}.

    Route B reads the features of the per-slot model fitted on all of A, and the stacked routes read their base
    routes' refits."""
    configs = configs or [(r, o, h) for r in ROUTES for o in OPTIONS for h in HEADS]
    needed = set(configs) | {(COMBINED.get(r) or RECURRENT.get(r), o, h)
                             for r, o, _ in configs if r not in BASE_ROUTES for h in BINARY_HEADS}
    outputs = {}
    pca_cache = {}
    everything = np.arange(len(rows))
    for route, option, head in sorted((c for c in needed if c[0] in BASE_ROUTES), key=str):
        entry = models[route, option, head]
        if entry['kind'] == 'tree':
            raw = entry['model'].raw(tree_design(rows, route), entry['params']['trees'])
        else:
            if entry['kind'] == 'pca':
                key = id(entry['pcas'])
                if key not in pca_cache:
                    scores = np.stack([m.pca_scores(rows.route_a[:, v], pca) for v, pca in enumerate(entry['pcas'])],
                                      axis=1)
                    pca_cache[key] = scores
                design = linear_design(rows, route, scores=pca_cache[key], components=entry['params']['components'])
            elif entry['kind'] == 'full':
                design = linear_design(rows, route)
            else:
                design = linear_design(rows, route, features=route_b_features(rows, version_of(route), 'all'))
            raw = entry['model'].raw(design, everything)
        outputs[route, option, head] = m.calibrated(raw, option, classes(head)).reshape(len(rows), width(head))
    sequences = None
    for route, option, head in configs:
        if route in BASE_ROUTES:
            continue
        entry = models[route, option, head]
        base = np.column_stack([outputs[entry['source'], option, h][:, 0] for h in BINARY_HEADS])
        if entry['kind'] == 'tree':
            raw = entry['model'].raw(tree_design(rows, route, base), entry['params']['trees'])
            outputs[route, option, head] = m.calibrated(raw, option, classes(head)).reshape(len(rows), width(head))
        else:
            sequences = run_sequences(rows) if sequences is None else sequences
            inputs = np.column_stack((base, rows.clock)).astype(np.float64)
            X, _, _ = sequence_arrays(rows, sequences, inputs, head)
            raw = entry['model'].raw(X)
            out = m.calibrated(raw.reshape(-1, raw.shape[-1]) if head == 'cases' else raw.ravel(), option,
                               classes(head))
            outputs[route, option, head] = gather_runs(out, sequences, np.arange(len(sequences)), len(rows),
                                                       width(head))
    return {key: outputs[key] for key in configs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', choices=CHUNKS, action='append')
    parser.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    parser.add_argument('--refit', action='store_true', help='stage 14: choose per head and refit on all of A')
    parser.add_argument('--check-inputs', action='store_true', help='check the rows and folds of A (no fits)')
    args = parser.parse_args()
    threads = {key: os.environ.get(key) for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    if args.workers > 1 and any(value != '1' for value in threads.values()):
        parser.error(f'with --workers > 1, run each worker on one thread: env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
                     f'OPENBLAS_NUM_THREADS=1 (now {threads})')
    manifest = fold_manifest(write=not args.check_inputs)
    for task in args.task or CHUNKS:
        if args.check_inputs:
            rows = load_rows(task, 'A', route_a=False, route_b=False, folds=manifest)
            wrong = {f: sum(rows.base_F[p] for p in set(rows.index['problem_id'][rows.fold == f]))
                     for f in range(N_FOLDS)}
            print(f'{task}: {len(rows.recordings)} recordings, {round(rows.weight.sum()):,} runs, {len(rows):,} rows, '
                  f'{len(rows.base_F)} problems, ending wrong at the base setting {base_setting(task)} by fold '
                  f'{wrong}', flush=True)
            continue
        loss = chosen_loss()
        if loss is None:
            parser.error('the per-slot loss is chosen at stage 11 (data/p2/route_b_models/loss.json)')
        rows = load_rows(task, 'A', loss, folds=manifest)
        signature = signature_of(task, inputs_digest(task, 'A', loss), loss)
        print(f'{task}: {len(rows):,} rows of A, {round(rows.weight.sum()):,} runs', flush=True)
        if args.refit:
            selected, _ = stage14(task, rows, args.workers, signature)
            print(json.dumps({head: (s['route'], s['option'], round(s['mean'], 5)) for head, s in selected.items()}),
                  flush=True)
        else:
            stage13(task, rows, STAGE13, args.workers, signature)
            print(f'Wrote {STAGE13 / task}', flush=True)


if __name__ == '__main__':
    main()
