"""Out-of-fold heads for A's fresh runs, for the frontier of passes taken against accuracy (reset_frontier.py;
Pablo's request of 2026-12-12, late evening).

The frontier chooses its cutoffs on A, whose recorded runs carry stage 13's out-of-fold outputs: a run's heads come
from models fitted on the other 4 folds of A (data/p2/folds.json; a problem keeps its fold in every setting). A's
fresh runs are new runs of the same problems, so stage 14's refits on all of A have seen their problems. On those runs
their scores would favour A, most for the full-vector Route A heads, whose held-out log-loss is 19-95% above their
training loss (stage 13). Stage 13 kept only its outputs, not its fold models, so this module refits them for the
configurations the four rules use (reset_policies.frozen_heads), at stage 13's chosen candidates:
- a base route in outer fold f is fitted on the other folds' rows as stage 13's unit did (p2_heads.tree_cv,
  logistic_cv): trees fitted to the grid's most trees and read at the chosen count, the PCAs fitted on the training
  rows, the focal fit started from the log-loss fit, Route B read from the per-slot model of fold f;
- a stacked route (Combined, Recurrent) in outer fold f is trained on the other folds' rows with stage 13's saved
  pair logits (parts/pairs) and read with the fold's base logits (p2_heads.stacked_designs, gru_cv).
check_fold(): fold f's models reproduce stage 13's out-of-fold outputs of every configuration they hold on the
recorded rows of fold f (oof.npz), within TOLERANCE; fit() refuses to save models that do not.
score_rows(): rows of fold f (fresh runs of A) scored with fold f's models, as p2_heads.score_configs scores B with
stage 14's refits, except that Route B reads the per-slot model of fold f.

Outputs: data/p2/reset_frontier/fold_models/<task>.joblib (per fold, the models; the input hashes) and
<task>_check.json (the largest difference from stage 13 per configuration and fold).

Run from the repo root (sciCORE, after `source scripts/scicore/env.sh`), in an approved CPU job, one per task:
    env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
      .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_frontier_heads --task maze --workers 5
"""

import argparse
import json
import time
from itertools import combinations

import joblib
import numpy as np

from . import p2_models as m
from .p2_heads import (BASE_ROUTES, COMBINED, GRIDS, RECURRENT, SEED, STAGE13, _init_worker, classes, early_stopping_runs,
                       family, gather_runs, head_rows, linear_design, pca_scores_all, read_stage13, run_folds,
                       run_sequences, sequence_arrays, tree_design, version_of, width)
from .p2_recordings import chosen_loss
from .p2_rows import BINARY_HEADS, N_FOLDS, P2, Rows2, load_rows, route_b_features, sha256, write_json


FOLD_MODELS = P2 / 'reset_frontier' / 'fold_models'
TOLERANCE = 1e-5  # the largest difference allowed from stage 13's out-of-fold outputs (float32 inputs, GRUs)
_STATE = {}


def frozen_heads(task):
    from .reset_policies import frozen_heads as heads
    return heads(task)


def configs_of(task):
    """(the rules' configurations [(route, option, head)], the base configurations they read or are)."""
    rules = sorted({(c['route'], c['option'], head) for head, c in frozen_heads(task).items()})
    return rules, base_of(rules)


def base_of(rules):
    """The base configurations that some configurations are or read (a stacked route reads its source route's three
    binary heads at its own option)."""
    base = {c for c in rules if c[0] in BASE_ROUTES}
    for route, option, _ in rules:
        if route not in BASE_ROUTES:
            source = COMBINED.get(route) or RECURRENT[route]
            base |= {(source, option, h) for h in BINARY_HEADS}
    return sorted(base)


def chosen_params(cv, configs):
    return {c: cv['configs'][c[0]][c[1]][c[2]]['selected']['params'] for c in configs}


def config_outputs(oof, route, option, head):
    from .p2_heads import config_outputs as outputs
    return outputs(oof, route, option, head)


def pair_outputs(task, signature, base, option, stage13_dir=STAGE13):
    """{(i, j): {head: (outputs on fold i, outputs on fold j)}}: stage 13's saved pair fits of a base route."""
    out = {}
    for i, j in combinations(range(N_FOLDS), 2):
        path = stage13_dir / task / 'parts' / 'pairs' / f'{base}__{option}__{i}__{j}.joblib'
        saved = joblib.load(path)
        if saved['signature'] != signature:
            raise ValueError(f'{path}: made with other inputs than stage 13')
        out[i, j] = saved['result']
    return out


def stacked_design(rows, oof, pairs, base, option, f):
    """Outer fold f's (n, 3) base logits: fold f's rows out of fold, the other folds' rows from the pair fits
    outside {f, g} (p2_heads.stacked_designs)."""
    parts = rows.partitions()
    design = np.column_stack([config_outputs(oof, base, option, h)[:, 0] for h in BINARY_HEADS])
    for (i, j), result in pairs.items():
        if f not in (i, j):
            continue
        g = j if f == i else i
        for h, head in enumerate(BINARY_HEADS):
            on_i, on_j = result[head]
            design[parts[g][1], h] = on_j if f == i else on_i
    return design


def subset(rows, runs):
    """The rows of some runs (indices into rows.runs), as a Rows2 of their own."""
    keep = np.concatenate([np.arange(*rows.runs[r]) for r in runs]) if len(runs) else np.zeros(0, dtype=np.int64)
    lengths = [rows.runs[r][1] - rows.runs[r][0] for r in runs]
    stops = np.cumsum(lengths)
    return Rows2(rows.signals[keep], rows.signal_names, rows.W[keep], rows.F[keep], rows.weight[keep], rows.fold[keep],
                 {key: value[keep] for key, value in rows.index.items()}, rows.recordings, rows.base_F,
                 None if rows.route_a is None else rows.route_a[keep],
                 None if rows.route_b is None else {v: x[keep] for v, x in rows.route_b.items()},
                 np.repeat(np.arange(len(runs)), lengths), list(zip((stops - lengths).tolist(), stops.tolist())))


def fold_runs(rows, f):
    """The runs of fold f (indices into rows.runs)."""
    first = np.array([a for a, _ in rows.runs])
    return np.flatnonzero(rows.fold[first] == f)


# Fits ---------------------------------------------------------------------------------------------------------------

def fit_base(rows, route, option, head, params, train, f, pcas=None):
    """A base configuration fitted on the rows of `train` as in stage 13's fold unit."""
    kind = family(route)
    fit = head_rows(rows, head, train)
    y, w = rows.labels(head), rows.weight
    if kind == 'tree':
        X = tree_design(rows, route)
        tree = m.fit_tree(X[fit], y[fit], w[fit], params['leaves'], params['min_leaf'], params['l2'],
                          max(GRIDS['tree_counts']), option, classes(head))
        return dict(kind=kind, params=params, model=tree)
    if kind == 'pca':
        design = linear_design(rows, route, scores=pcas[1], components=params['components'])
    elif kind == 'full':
        design = linear_design(rows, route)
    else:
        design = linear_design(rows, route, features=route_b_features(rows, version_of(route), f'fold{f}'))
    std = design.standardizer(fit, w[fit])
    off = m.fit_logistic(design, fit, y[fit], w[fit], params['C'], 'off', classes(head), standardizer=std)
    model = off if option == 'off' else m.fit_logistic(design, fit, y[fit], w[fit], params['C'], 'on', classes(head),
                                                       standardizer=std, start=off)
    return dict(kind=kind, params=params, model=model, pcas=pcas[0] if kind == 'pca' else None)


def fit_stacked(rows, route, option, head, params, f, design):
    """A stacked configuration in outer fold f, on that fold's base logits, as stage 13's stacked unit."""
    base = COMBINED.get(route) or RECURRENT[route]
    y, w = rows.labels(head), rows.weight
    if route in COMBINED:
        train, _ = rows.partitions()[f]
        fit = head_rows(rows, head, train)
        X = tree_design(rows, route, design)
        tree = m.fit_tree(X[fit], y[fit], w[fit], params['leaves'], params['min_leaf'], params['l2'],
                          max(GRIDS['tree_counts']), option, classes(head))
        return dict(kind='tree', params=params, model=tree, source=base)
    sequences = _STATE['sequences']
    folds = run_folds(rows, sequences)
    train_runs = np.flatnonzero(folds != f)
    seed = SEED + f + 1
    es_train, es_watch = early_stopping_runs(rows, sequences, train_runs, seed)
    inputs = np.column_stack((design, rows.clock)).astype(np.float64)
    X, yy, ww = sequence_arrays(rows, sequences, inputs, head)
    _, n_epochs = m.fit_gru(X, yy, ww, es_train, params['units'], params['weight_decay'], option, classes(head), seed,
                            validation_runs=es_watch)
    model, _ = m.fit_gru(X, yy, ww, train_runs, params['units'], params['weight_decay'], option, classes(head), seed,
                         epochs=n_epochs)
    return dict(kind='gru', params=params, model=model, source=base, epochs=int(n_epochs))


def fold_unit(f):
    """Every model of outer fold f: the base configurations, then the stacked ones."""
    rows, oof, pairs = _STATE['rows'], _STATE['oof'], _STATE['pairs']
    rules, base = _STATE['configs']
    params = _STATE['params']
    train, _ = rows.partitions()[f]
    start = time.time()
    pcas = pca_scores_all(rows, train) if any(family(c[0]) == 'pca' for c in base) else None
    models = {c: fit_base(rows, *c, params[c], train, f, pcas) for c in base}
    designs = {}
    for route, option, head in rules:
        if route in BASE_ROUTES:
            continue
        source = COMBINED.get(route) or RECURRENT[route]
        if (source, option) not in designs:
            designs[source, option] = stacked_design(rows, oof, pairs[source, option], source, option, f)
        models[route, option, head] = fit_stacked(rows, route, option, head, params[route, option, head], f,
                                                  designs[source, option])
    return dict(models=models, seconds=time.time() - start)


# Scoring ------------------------------------------------------------------------------------------------------------

def score_rows(rows, models, configs, f):
    """Calibrated outputs {(route, option, head): (n, k)} of fold f's models on rows of fold f (p2_heads.score_configs
    with Route B read from the per-slot model of fold f)."""
    outputs = {}
    everything = np.arange(len(rows))
    base = sorted({c for c in models if c[0] in BASE_ROUTES}, key=str)
    pca_cache = {}
    for route, option, head in base:
        entry = models[route, option, head]
        if entry['kind'] == 'tree':
            raw = entry['model'].raw(tree_design(rows, route), entry['params']['trees'])
        else:
            if entry['kind'] == 'pca':
                key = id(entry['pcas'])
                if key not in pca_cache:
                    scores = np.empty((len(rows), len(entry['pcas']), entry['pcas'][0][2].shape[1]))
                    for v, pca in enumerate(entry['pcas']):  # in chunks, as p2_heads.pca_scores_all
                        for at in range(0, len(rows), 32768):
                            scores[at:at + 32768, v] = m.pca_scores(rows.route_a[at:at + 32768, v], pca)
                    pca_cache[key] = scores
                design = linear_design(rows, route, scores=pca_cache[key], components=entry['params']['components'])
            elif entry['kind'] == 'full':
                design = linear_design(rows, route)
            else:
                design = linear_design(rows, route, features=route_b_features(rows, version_of(route), f'fold{f}'))
            raw = entry['model'].raw(design, everything)
        outputs[route, option, head] = m.calibrated(raw, option, classes(head)).reshape(len(rows), width(head))
    sequences = None
    for route, option, head in configs:
        if route in BASE_ROUTES:
            continue
        entry = models[route, option, head]
        logits = np.column_stack([outputs[entry['source'], option, h][:, 0] for h in BINARY_HEADS])
        if entry['kind'] == 'tree':
            raw = entry['model'].raw(tree_design(rows, route, logits), entry['params']['trees'])
            outputs[route, option, head] = m.calibrated(raw, option, classes(head)).reshape(len(rows), width(head))
        else:
            sequences = run_sequences(rows) if sequences is None else sequences
            inputs = np.column_stack((logits, rows.clock)).astype(np.float64)
            X, _, _ = sequence_arrays(rows, sequences, inputs, head)
            raw = entry['model'].raw(X)
            out = m.calibrated(raw.reshape(-1, raw.shape[-1]) if head == 'cases' else raw.ravel(), option,
                               classes(head))
            outputs[route, option, head] = gather_runs(out, sequences, np.arange(len(sequences)), len(rows),
                                                       width(head))
    return outputs


def check_fold(rows, oof, models, f):
    """The largest difference between fold f's models and stage 13's out-of-fold outputs on fold f's rows, per
    configuration."""
    runs = fold_runs(rows, f)
    part = subset(rows, runs)
    keep = np.concatenate([np.arange(*rows.runs[r]) for r in runs])
    configs = sorted(models, key=str)
    mine = score_rows(part, models, configs, f)
    return {'__'.join(c): float(np.abs(mine[c] - config_outputs(oof, *c)[keep]).max()) for c in configs}


# Main ---------------------------------------------------------------------------------------------------------------

def refit_folds(task, rows, cv, oof, rules, base, workers=1, stage13_dir=STAGE13):
    """{f: dict(models, seconds)} for every outer fold, in forked workers (one thread each, as stage 13)."""
    stacked_bases = sorted({(COMBINED.get(r) or RECURRENT[r], o) for r, o, _ in rules if r not in BASE_ROUTES})
    _STATE.clear()
    _STATE.update(rows=rows, oof=oof, configs=(rules, base), params=chosen_params(cv, rules + base),
                  sequences=run_sequences(rows),
                  pairs={key: pair_outputs(task, cv['signature'], *key, stage13_dir=stage13_dir)
                         for key in stacked_bases})
    if workers <= 1:
        _init_worker()
        return {f: fold_unit(f) for f in range(N_FOLDS)}
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(workers, N_FOLDS), mp_context=multiprocessing.get_context('fork'),
                             initializer=_init_worker) as pool:
        return dict(zip(range(N_FOLDS), pool.map(fold_unit, range(N_FOLDS))))


def inputs_of(task):
    return dict(stage13={name: sha256(STAGE13 / task / name) for name in ('cv.json', 'oof.npz')},
                folds=sha256(P2 / 'folds.json'))


def fit(task, workers=1):
    """Refit every fold's models of the rules' configurations, check them against stage 13, save them."""
    out = FOLD_MODELS / f'{task}.joblib'
    if out.exists():
        raise SystemExit(f'{out} exists')
    started = time.time()
    rules, base = configs_of(task)
    cv, oof = read_stage13(task)
    needs_a = any(family(c[0]) in ('pca', 'full') for c in base)
    rows = load_rows(task, 'A', chosen_loss(), route_a=needs_a)
    for key in ('problem_id', 'pass_s', 'N', 'T'):
        if not np.array_equal(oof[key], rows.index[key]):
            raise ValueError(f'{task}: stage 13 rows differ from the recordings')
    if not np.array_equal(oof['fold'], rows.fold):
        raise ValueError(f'{task}: stage 13 folds differ from folds.json')
    print(f'{task}: {len(rows):,} rows of A read in {time.time() - started:.0f} s; rules {rules}; base {base}',
          flush=True)
    results = refit_folds(task, rows, cv, oof, rules, base, workers)
    for f, result in results.items():
        print(f'{task} fold {f}: fitted in {result["seconds"]:.0f} s', flush=True)
    differences = {f: check_fold(rows, oof, results[f]['models'], f) for f in range(N_FOLDS)}
    worst = max(max(d.values()) for d in differences.values())
    report = dict(task=task, rules=['__'.join(c) for c in rules], base=['__'.join(c) for c in base],
                  tolerance=TOLERANCE, largest_difference=worst, differences=differences,
                  seconds={f: r['seconds'] for f, r in results.items()},
                  epochs={f: {'__'.join(c): e['epochs'] for c, e in r['models'].items() if 'epochs' in e}
                          for f, r in results.items()},
                  inputs=inputs_of(task))
    write_json(FOLD_MODELS / f'{task}_check.json', report)
    print(json.dumps(dict(task=task, largest_difference=worst,
                          per_config={c: max(d[c] for d in differences.values()) for c in differences[0]}), indent=1),
          flush=True)
    if not worst <= TOLERANCE:
        raise SystemExit(f'{task}: the refits differ from stage 13 by {worst:.2e} > {TOLERANCE:g}; not saved')
    FOLD_MODELS.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + '.tmp')
    joblib.dump(dict(task=task, rules=rules, base=base, inputs=inputs_of(task),
                     models={f: r['models'] for f, r in results.items()}), temporary)
    temporary.replace(out)
    print(f'{task}: saved {out} ({time.time() - started:.0f} s in all)', flush=True)


def fold_models(task):
    """{f: models} of a task, checked against today's inputs."""
    saved = joblib.load(FOLD_MODELS / f'{task}.joblib')
    if saved['inputs'] != inputs_of(task):
        raise ValueError(f'{task}: the fold models were fitted from other inputs')
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', choices=('sudoku', 'maze', 'gsm8k'), required=True)
    parser.add_argument('--workers', type=int, default=1, help='folds fitted at once (forked processes)')
    args = parser.parse_args()
    fit(args.task, args.workers)


if __name__ == '__main__':
    main()
