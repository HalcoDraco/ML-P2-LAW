"""The frontier of passes taken against accuracy under each reset policy (Pablo's request of 2026-12-12, late
evening).

"Sticking to a certain reset policy on doomed flags, choose the thresholds that, for a given accuracy between 0 and the
maximum achieved, save the maximum number of passes." For each task, rule (AND, Product, Chain, 3 cases, with stage
14's heads as in the reset report) and policy k = 1..5 (reset_policies.UP_TO; policy 1 (full run) is left out at his
request):
- Every pair of cutoffs (done, doomed) on a grid is replayed on A: a rule's first flag decides as in the reset report
  (done stops the run and keeps its answer, doomed resets it, done wins a tie, an unflagged run keeps its answer at
  N); a reset takes the run's fresh runs in turn, with done and doomed at the same cutoffs (policy k: at most k
  resets, then doomed is ignored), and every outcome is averaged over the 5 starting fresh runs (reset_policies.chain).
  Accuracy and passes are pooled over A's settings; passes are counted as in the reset report, the recorded run's up to
  its flag and then the fresh runs', over the full runs' passes (sum of N).
- The choices are the corners of A's staircase: for each accuracy on A, the pair with the fewest passes among those
  that reach it (ties to the first pair on the grid, done then doomed from strict to loose). The highest one is the
  most accurate pair, whatever its passes.
- Each choice is replayed once on B and C (GSM8K's two test sets also pooled), with the same machinery.
Grids (cutoffs of each rule's done and doomed scores, reset_policies' scores): GRID values per axis at probit-spaced
quantiles of the running maxima of A's scores (recorded and fresh runs), denser in both tails, plus never and always.

Inputs: A's recorded runs' heads from stage 13 (out of fold); A's fresh runs (reset_runs_a.py's replica 1 and
reset_frontier_runs.py's replicas 2-5) scored with fold models (reset_frontier_heads.py); B's and C's recorded runs
from stage 16's archive and their fresh runs (reset_runs.py's for the runs selected on 2026-12-10, reset_frontier_runs.py's
for the others) scored with stage 14's refits (reset_policies.score_heads).
Outputs in data/p2/reset_frontier/: scores/<task>_<split>.npz (the fresh runs' head outputs), tables/<task>.npz (the
grids and every pair's correct answers and passes on each split), results.json (per task, rule and policy: the
corners, their cutoffs and their replays on B and C; the full runs' accuracy; and two corners, the most accurate on A
and the cheapest on A at least as accurate on A as the full runs, replayed run by run on the test set shown, with 95%
intervals over problem resamples of the accuracy minus the full runs').

Run from the repo root (sciCORE, after `source scripts/scicore/env.sh`), in an approved CPU job, after the
recordings' check and the fold refits:
    .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_frontier --score --task sudoku
    .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_frontier --tables --task sudoku
    .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_frontier --results
"""

import argparse
import json
import time
from functools import cache

import numpy as np
from scipy.special import ndtr

from .p2_decisions import WAYS, way_scores
from .p2_evaluate import SPLITS, read_split
from .p2_rows import HEADS, P2, sha256, write_json
from .reset_frontier_runs import FRONTIER, frontier_recordings
from .reset_policies import (DRAW_SEED, DRAWS, RESULTS as RESET_RESULTS, SCORES as RESET_SCORES, SELECTION, UP_TO,
                             chain, fresh as selected_fresh, frozen_heads, recorded as recorded_test, save_npz,
                             score_heads, settings_of, way_cutoffs)


SCORES = FRONTIER / 'scores'
TABLES = FRONTIER / 'tables'
RESULTS = FRONTIER / 'results.json'
POLICIES = tuple(UP_TO)           # 'reset_done' (policy 1), 'resets_up_to_2' ... 'resets_up_to_5'
KS = tuple(UP_TO.values())        # their most resets: 1..5
M = 5                             # fresh runs per run
GRID = 256                        # cutoffs per axis, before never and always
CRITERION = ("For each accuracy on A (pooled over its settings), the pair of cutoffs with the fewest passes on A "
             "among those that reach it, ties to the first pair on the grid; the corners of A's staircase, replayed "
             "on B and C.")
TESTS_SHOWN = {task: ''.join(splits) for task, splits in SPLITS.items()}
TEST_TEXT = 'B and C' if 'BC' in TESTS_SHOWN.values() else 'B'
if TEST_TEXT == 'B':
    CRITERION = CRITERION.replace('B and C', 'B')
POINTS = ('top', 'full')  # the most accurate corner on A; the cheapest on A at least as accurate on A as the full runs


# --- the fresh runs' scores ------------------------------------------------------------------------------------

def sources_of(pairs):
    from .p2_rows import Source

    return [Source(r.task, r.chunk, r.N, r.T, list(r.ids), r.name, r.out, r.out, r.out / 'route_b_part1.npz', True)
            for r in pairs]


def a_replicas(task):
    """{replica: [fresh recording]} of A: reset_runs_a.py's replica 1 and this study's replicas 2-5."""
    from .reset_runs_a import fresh_recordings

    out = {1: [run for run, _ in fresh_recordings(tasks=(task,))]}
    for run, _ in frontier_recordings(tasks=(task,), splits=('A',)):
        out.setdefault(run.replica, []).append(run)
    if sorted(out) != list(range(1, M + 1)):
        raise ValueError(f'{task}: A has replicas {sorted(out)}')
    return out


def score_a(task):
    """A's fresh runs scored with fold models: every replica's rows, each fold with its own models."""
    from .p2_recordings import chosen_loss
    from .p2_rows import load_rows
    from .reset_frontier_heads import configs_of, fold_models, fold_runs, score_rows, subset

    path = SCORES / f'{task}_A.npz'
    if path.exists():
        return path
    saved = fold_models(task)
    rules, _ = configs_of(task)
    if saved['rules'] != rules:
        raise ValueError(f'{task}: the fold models hold other configurations')
    heads = frozen_heads(task)
    parts = []
    for replica, runs in a_replicas(task).items():
        started = time.time()
        rows = load_rows(task, 'A', chosen_loss(), srcs=sources_of(runs),
                         route_a=any(c['route'].startswith(('route_a', 'combined_a', 'recurrent_route_a'))
                                     for c in heads.values()))
        outputs = {h: np.full((len(rows), 3 if h == 'cases' else 1), np.nan) for h in HEADS}
        for f in range(5):
            runs_f = fold_runs(rows, f)
            keep = np.concatenate([np.arange(*rows.runs[r]) for r in runs_f])
            scored = score_rows(subset(rows, runs_f), saved['models'][f], rules, f)
            for head, c in heads.items():
                outputs[head][keep] = scored[c['route'], c['option'], head]
        if any(not np.isfinite(v).all() for v in outputs.values()):
            raise RuntimeError(f'{task} A replica {replica}: a head has no output')
        parts.append(dict(index=rows.index, W=rows.W, F=rows.F, outputs=outputs,
                          recordings=rows.recordings, replica=np.full(len(rows), replica)))
        print(f'{task} A replica {replica}: {len(runs)} recordings, {len(rows):,} rows scored with fold models in '
              f'{time.time() - started:.0f} s', flush=True)
    write_scores(path, parts, inputs=dict(fold_models=sha256(FOLD_MODELS_DIR() / f'{task}.joblib')))
    return path


def FOLD_MODELS_DIR():
    from .reset_frontier_heads import FOLD_MODELS
    return FOLD_MODELS


def score_test(task, split):
    """The fresh runs of B or C that this study recorded, scored with stage 14's refits (as reset_policies)."""
    from .p2_recordings import chosen_loss
    from .p2_rows import load_rows

    path = SCORES / f'{task}_{split}.npz'
    if path.exists():
        return path
    runs = [run for run, _ in frontier_recordings(tasks=(task,), splits=(split,))]
    parts = []
    for replica in range(1, M + 1):
        started = time.time()
        rows = load_rows(task, split, chosen_loss(), srcs=sources_of([r for r in runs if r.replica == replica]))
        outputs = score_heads(task, rows)
        if any(not np.isfinite(v).all() for v in outputs.values()):
            raise RuntimeError(f'{task} {split} replica {replica}: a head has no output')
        parts.append(dict(index=rows.index, W=rows.W, F=rows.F, outputs=outputs, recordings=rows.recordings,
                          replica=np.full(len(rows), replica)))
        print(f'{task} {split} replica {replica}: {len(rows):,} rows scored in {time.time() - started:.0f} s',
              flush=True)
    write_scores(path, parts, inputs=dict(selection=sha256(SELECTION)))
    return path


def write_scores(path, parts, inputs):
    keys = [key for key in parts[0]['index'] if key != 'recording']
    names = [name for p in parts for name in p['recordings']]
    offsets = np.cumsum([0] + [len(p['recordings']) for p in parts])[:-1]
    save_npz(path, **{key: np.concatenate([p['index'][key] for p in parts]) for key in keys},
             recording=np.concatenate([p['index']['recording'] + o for p, o in zip(parts, offsets)]),
             recordings=np.array(names), replica=np.concatenate([p['replica'] for p in parts]),
             W=np.concatenate([p['W'] for p in parts]), F=np.concatenate([p['F'] for p in parts]),
             heads=np.array(HEADS), **{f'head_{h}': np.concatenate([p['outputs'][h] for p in parts]) for h in HEADS},
             inputs=np.array(json.dumps(inputs, sort_keys=True)))


# --- runs by setting ---------------------------------------------------------------------------------------------

class Runs:
    """One setting's runs: ids (R,), wrong (R, K), scores[way] = (done, doomed) (R, K); and their fresh runs, aligned:
    fresh_wrong (R, M, K), fresh_scores[way] = (done, doomed) (R, M, K)."""

    def __init__(self, N, T, passes, ids, wrong, scores, fresh_wrong, fresh_scores):
        self.N, self.T, self.passes, self.ids = int(N), float(T), passes, ids
        self.wrong, self.scores, self.fresh_wrong, self.fresh_scores = wrong, scores, fresh_wrong, fresh_scores
        R, K = wrong.shape
        if fresh_wrong.shape != (R, M, K) or any(s.shape != (R, K) for v in scores.values() for s in v) or any(
                s.shape != (R, M, K) for v in fresh_scores.values() for s in v):
            raise ValueError(f'N={N}, T={T:g}: misaligned runs')


def fresh_by_setting(data):
    """{(N, T): (ids (R,), wrong (R, M, K), {way: (done, doomed)} (R, M, K))} from a scores file's arrays, each
    replica's runs sorted by problem."""
    outputs = {h: data[f'head_{h}'] for h in HEADS}
    scores = {way: way_scores(outputs, way) for way in WAYS}
    from .features import pass_grid

    out = {}
    for N, T in sorted(set(zip(data['N'].tolist(), data['T'].tolist()))):
        K = len(pass_grid(N))
        per = []
        for r in range(1, M + 1):
            at = (data['N'] == N) & (data['T'] == T) & (data['replica'] == r)
            ids = data['problem_id'][at].reshape(-1, K)
            if not np.all(ids == ids[:, :1]) or not np.all(data['pass_s'][at].reshape(-1, K) == pass_grid(N)):
                raise ValueError(f'N={N}, T={T:g}, replica {r}: invalid grid rows')
            order = np.argsort(ids[:, 0], kind='stable')
            per.append((ids[order, 0], data['W'][at].reshape(-1, K)[order].astype(bool),
                        {way: tuple(s[at].reshape(-1, K)[order] for s in scores[way]) for way in WAYS}))
        ids = per[0][0]
        if any(not np.array_equal(p[0], ids) for p in per) or len(np.unique(ids)) != len(ids):
            raise ValueError(f'N={N}, T={T:g}: the replicas hold other problems')
        out[N, T] = (ids, np.stack([p[1] for p in per], axis=1),
                     {way: tuple(np.stack([p[2][way][k] for p in per], axis=1) for k in range(2)) for way in WAYS})
    return out


def align(settings, sets_of_fresh):
    """[Runs] of each recorded setting, with every run's 5 fresh runs taken from whichever fresh set holds it."""
    out = []
    for key, s in settings.items():
        R, K = s.wrong.shape
        wrong = np.zeros((R, M, K), dtype=bool)
        scores = {way: tuple(np.full((R, M, K), np.nan) for _ in range(2)) for way in WAYS}
        found = np.zeros(R, dtype=int)
        for fresh in sets_of_fresh:
            if key not in fresh:
                continue
            ids, f_wrong, f_scores = fresh[key]
            if len(np.unique(ids)) != len(ids):
                raise ValueError(f'N={s.N}, T={s.T:g}: a set of fresh runs holds a problem twice')
            order = np.argsort(ids, kind='stable')
            where = np.searchsorted(ids[order], s.ids)
            inside = where < len(ids)
            hit = np.zeros(R, dtype=bool)
            hit[inside] = ids[order][where[inside]] == s.ids[inside]
            found += hit
            source = order[where[hit]]
            wrong[hit] = f_wrong[source]
            for way in WAYS:
                for k in range(2):
                    scores[way][k][hit] = f_scores[way][k][source]
        if not np.all(found == 1):
            raise ValueError(f'N={s.N}, T={s.T:g}: {int((found == 0).sum())} runs without fresh runs, '
                             f'{int((found > 1).sum())} with two sets')
        out.append(Runs(s.N, s.T, s.passes, s.ids, s.wrong, s.scores, wrong, scores))
    return out


@cache
def recorded_a(task):
    """A's recorded runs with every way's scores from stage 13's out-of-fold outputs."""
    from .p2_heads import config_outputs, read_stage13

    _, oof = read_stage13(task)
    outputs = {head: config_outputs(oof, c['route'], c['option'], head) for head, c in frozen_heads(task).items()}
    return settings_of(oof, oof['W'], {way: way_scores(outputs, way) for way in WAYS})


@cache
def runs_of(task, split):
    """[Runs] of a split, each with its 5 fresh runs."""
    if split == 'A':
        return align(recorded_a(task), [fresh_by_setting(read_split(SCORES / f'{task}_A.npz'))])
    if not has_earlier_resets():
        return align(recorded_test(task, split), [fresh_by_setting(read_split(SCORES / f'{task}_{split}.npz'))])
    old = {key: (s.ids, s.wrong, s.scores) for key, s in selected_fresh(task, split).items()}
    return align(recorded_test(task, split), [old, fresh_by_setting(read_split(SCORES / f'{task}_{split}.npz'))])


# --- the tables: every pair of cutoffs ----------------------------------------------------------------------------

def hits(scores, cutoffs, chunk=2048):
    """First grid index at which each run's score exceeds each cutoff, K if never: scores (..., K), cutoffs (G,)
    increasing -> (..., G). It equals the number of passes whose running maximum is at most the cutoff."""
    running = np.maximum.accumulate(scores, axis=-1)
    flat = running.reshape(-1, running.shape[-1])
    out = np.empty((len(flat), len(cutoffs)), dtype=np.int16)
    for start in range(0, len(flat), chunk):
        block = flat[start:start + chunk]
        out[start:start + chunk] = (block[:, :, None] <= cutoffs[None, None, :]).sum(axis=1)
    return out.reshape(*scores.shape[:-1], len(cutoffs))


def setting_table(passes, wrong, done_hit, doomed_hit, f_wrong, f_done_hit, f_doomed_hit, ks=KS):
    """Correct answers and passes made, summed over one setting's runs, for every pair of cutoffs and policy:
    (len(ks), G1, G2) each. done_hit (R, G1), doomed_hit (R, G2) of the recorded runs; f_wrong (R, M, K),
    f_done_hit (R, M, G1), f_doomed_hit (R, M, G2) of their fresh runs; every outcome averaged over the M starts.
    The same replay as reset_policies.outcomes and chain, for all pairs at once."""
    K = len(passes)
    R = len(wrong)
    G1, G2 = done_hit.shape[1], doomed_hit.shape[1]
    rows = np.arange(R)
    passes = passes.astype(np.float64)
    correct = np.zeros((len(ks), G1, G2))
    made = np.zeros((len(ks), G1, G2))
    last = max(ks)
    doomed_at = passes[np.minimum(doomed_hit, K - 1)]                       # (R, G2)
    f_doomed_at = passes[np.minimum(f_doomed_hit, K - 1)]                   # (R, M, G2)
    for a in range(G1):
        d = done_hit[:, a].astype(np.int64)
        at = np.minimum(d, K - 1)
        c_kept = (~wrong[rows, at]).astype(np.float64)                     # no reset: the stop or N
        m_kept = passes[at]
        reset = doomed_hit < d[:, None]                                     # (R, G2)
        base_c = c_kept.sum() - c_kept @ reset
        base_m = m_kept.sum() - m_kept @ reset + (reset * doomed_at).sum(axis=0)
        fd = f_done_hit[:, :, a].astype(np.int64)                           # (R, M)
        f_at = np.minimum(fd, K - 1)
        f_c = (~f_wrong[rows[:, None], np.arange(M)[None, :], f_at]).astype(np.float64)
        f_m = passes[f_at]
        chain_c = np.zeros((len(ks), G2))
        chain_m = np.zeros((len(ks), G2))
        for s in range(M):
            active = reset.copy()
            spent = np.zeros((R, G2))
            stopped_c = np.zeros(G2)
            stopped_m = np.zeros(G2)
            for j in range(last):
                m = (s + j) % M
                if j + 1 in ks:                       # policy j + 1 ends every active chain here, doomed ignored
                    k = ks.index(j + 1)
                    chain_c[k] += stopped_c + f_c[:, m] @ active
                    chain_m[k] += stopped_m + (active * (spent + f_m[:, m][:, None])).sum(axis=0)
                if j + 1 == last:
                    break
                again = active & (f_doomed_hit[:, m, :] < fd[:, m][:, None])
                stop = active & ~again
                stopped_c += f_c[:, m] @ stop
                stopped_m += (stop * (spent + f_m[:, m][:, None])).sum(axis=0)
                spent += np.where(again, f_doomed_at[:, m, :], 0.0)
                active = again
        correct[:, a] = base_c + chain_c / M
        made[:, a] = base_m + chain_m / M
    return correct, made


def grid_of(values, size=GRID, extra=()):
    """Increasing cutoffs (a low cutoff fires early): below every finite value (always), probit-spaced quantiles of
    the finite values, the extra cutoffs (stage 15's), and +inf (never)."""
    finite = values[np.isfinite(values)]
    levels = ndtr(np.linspace(-4, 4, size))
    cuts = np.unique(np.r_[np.quantile(finite, levels), [c for c in extra if np.isfinite(c)]])
    return np.r_[np.nextafter(finite.min(), -np.inf), cuts, np.inf]


def running_values(runs, way, which):
    """The running maxima of one score of a way over every run of a split, recorded and fresh."""
    parts = []
    for r in runs:
        parts.append(np.maximum.accumulate(r.scores[way][which], axis=-1).ravel())
        parts.append(np.maximum.accumulate(r.fresh_scores[way][which], axis=-1).ravel())
    return np.concatenate(parts)


def split_table(runs, way, done_cuts, doomed_cuts):
    """Correct answers and passes on a split, summed over its settings: (len(KS), G1, G2) each; and its runs, sum of
    N and the full runs' correct answers."""
    correct = made = 0
    for r in runs:
        tables = setting_table(r.passes, r.wrong, hits(r.scores[way][0], done_cuts), hits(r.scores[way][1], doomed_cuts),
                               r.fresh_wrong, hits(r.fresh_scores[way][0], done_cuts),
                               hits(r.fresh_scores[way][1], doomed_cuts))
        correct = correct + tables[0]
        made = made + tables[1]
    runs_count = sum(len(r.ids) for r in runs)
    budget = sum(len(r.ids) * r.N for r in runs)
    full = sum(int((~r.wrong[:, -1]).sum()) for r in runs)
    return correct, made, runs_count, budget, full


def corners(correct, made):
    """The corners of the staircase of one policy's grid: [(a, b)] grid indices, in decreasing accuracy, each with
    fewer passes than every pair at least as accurate (ties: the first on the grid, done from strict to loose, then
    doomed from strict to loose)."""
    G1, G2 = correct.shape
    a_index, b_index = np.meshgrid(np.arange(G1), np.arange(G2), indexing='ij')
    # strict first: high cutoff index first on both axes
    order = np.lexsort((G2 - 1 - b_index.ravel(), G1 - 1 - a_index.ravel(), made.ravel(), -correct.ravel()))
    best = np.inf
    out = []
    for i in order:
        if made.flat[i] < best - 1e-9:
            best = made.flat[i]
            out.append((int(a_index.flat[i]), int(b_index.flat[i])))
    return out


def way_tables(job):
    """One way's grids and tables on every split of a task (a worker's unit)."""
    task, way = job
    started = time.time()
    a_runs = runs_of(task, 'A')
    stage15 = way_cutoffs(task, 'per_action', way)
    done_cuts = grid_of(running_values(a_runs, way, 0), extra=stage15[:1])
    doomed_cuts = grid_of(running_values(a_runs, way, 1), extra=stage15[1:])
    arrays = {f'{way}_done_cuts': done_cuts, f'{way}_doomed_cuts': doomed_cuts}
    for split in ('A', *SPLITS[task]):
        correct, made, count, budget, full = split_table(runs_of(task, split), way, done_cuts, doomed_cuts)
        arrays[f'{way}_{split}_correct'] = correct
        arrays[f'{way}_{split}_made'] = made
        arrays[f'{way}_{split}_size'] = np.array([count, budget, full])
        print(f'{task} {way} {split}: {len(done_cuts)} x {len(doomed_cuts)} pairs, {time.time() - started:.0f} s',
              flush=True)
    return arrays


def tables(task, workers=1):
    """Every split's tables of every way, saved in tables/<task>.npz; the ways in `workers` forked processes."""
    path = TABLES / f'{task}.npz'
    if path.exists():
        return path
    for split in ('A', *SPLITS[task]):
        runs_of(task, split)  # read once, before the workers fork
    jobs = [(task, way) for way in WAYS]
    if workers <= 1:
        parts = [way_tables(job) for job in jobs]
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                                 mp_context=multiprocessing.get_context('fork')) as pool:
            parts = list(pool.map(way_tables, jobs))
    arrays = {key: value for part in parts for key, value in part.items()}
    save_npz(path, **arrays, policies=np.array(POLICIES), inputs=np.array(json.dumps(inputs_of(task), sort_keys=True)))
    return path


def has_earlier_resets():
    # The original study filled gaps in earlier recordings. A new replication
    # records every fresh run in the frontier queue.
    return json.loads(SELECTION.read_text()).get('recorded_before_frontier') != 0


def inputs_of(task):
    return dict(scores={split: sha256(SCORES / f'{task}_{split}.npz') for split in ('A', *SPLITS[task])},
                reset_scores={split: sha256(RESET_SCORES / f'{task}_{split}.npz') for split in SPLITS[task]}
                if has_earlier_resets() else {}, selection=sha256(SELECTION))


def check_stage15(task, way, data, done_cuts, doomed_cuts):
    """The tables at stage 15's per-action cutoffs equal the reset report's results (data/p2/resets/results.json) on
    B and C, policy by policy: every run those cutoffs reset has the fresh runs of 2026-12-10."""
    from .reset_policies import results as reset_results

    done, doomed = way_cutoffs(task, 'per_action', way)
    a, b = int(np.flatnonzero(done_cuts == done)[0]), int(np.flatnonzero(doomed_cuts == doomed)[0])
    for split in SPLITS[task]:
        n, budget, _ = data[f'{way}_{split}_size']
        total = reset_results(RESET_RESULTS)['tasks'][task][split]['per_action'][way]['total']
        for k, policy in enumerate(POLICIES):
            accuracy = data[f'{way}_{split}_correct'][k, a, b] / n
            passes = data[f'{way}_{split}_made'][k, a, b] / budget
            if abs(accuracy - total[policy]['accuracy']) > 1e-12 or abs(passes - total[policy]['passes']) > 1e-12:
                raise ValueError(f'{task} {split} {way} {policy}: the table at stage 15 cutoffs differs from '
                                 f'{RESET_RESULTS}')


def per_run(runs, way, cuts, k):
    """Each run's outcome at one pair of cutoffs under policy k (at most k resets), as reset_policies.outcomes but
    with every run's fresh runs: correct (R,) and passes made (R,), averaged over the M starts, and the runs'
    problems, N and correctness at N, in the order of runs."""
    cutoffs = [np.array([c], dtype=np.float64) for c in cuts]
    parts = []
    for r in runs:
        K, R = len(r.passes), len(r.ids)
        done, doomed = (hits(r.scores[way][i], cutoffs[i])[:, 0].astype(np.int64) for i in range(2))
        reset = doomed < done
        at = np.minimum(done, K - 1)
        correct = (~r.wrong[np.arange(R), at]).astype(np.float64)
        made = r.passes[at].astype(np.float64)
        if reset.any():
            fresh_hits = [hits(r.fresh_scores[way][i][reset], cutoffs[i])[..., 0].astype(np.int64) for i in range(2)]
            chains = [chain(*fresh_hits, r.fresh_wrong[reset], r.passes, start, True, k) for start in range(M)]
            correct[reset] = np.mean([c[0] for c in chains], axis=0)
            made[reset] = r.passes[doomed[reset]] + np.mean([c[1] for c in chains], axis=0)
        parts.append((correct, made, r.ids, np.full(R, float(r.N)), (~r.wrong[:, -1]).astype(np.float64)))
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(5))


@cache
def shown_runs(task):
    """The runs of the test set shown for a task (GSM8K: B, then C), its splits, and each run's problem index for
    the resamples (a problem of B and one of C are different problems)."""
    test = TESTS_SHOWN[task]
    splits = ('B', 'C') if test == 'BC' else (test,)
    runs, keys = [], []
    for i, split in enumerate(splits):
        for r in runs_of(task, split):
            runs.append(r)
            keys.append(np.stack([np.full(len(r.ids), i), r.ids.astype(np.int64)], axis=1))
    _, problem = np.unique(np.concatenate(keys), axis=0, return_inverse=True)
    return splits, runs, problem.ravel()


def point_on_test(task, way, k, cuts, totals, draws):
    """One pair of cutoffs replayed run by run on the test set shown under policy k: accuracy, the full runs',
    accuracy minus the full runs' with its 95% interval over problem resamples (draws: (DRAWS, problems)), and passes
    taken with its interval. totals: the tables' correct answers and passes there, which the replay must equal."""
    _, runs, problem = shown_runs(task)
    correct, made, _, budget, full = per_run(runs, way, cuts, k)
    if abs(correct.sum() - totals[0]) > 1e-6 or abs(made.sum() - totals[1]) > 1e-6 * max(1.0, totals[1]):
        raise ValueError(f'{task} {way} policy {k}: the run-by-run replay differs from the tables')
    size = draws.shape[1]

    def sums(values):
        return draws @ np.bincount(problem, weights=values, minlength=size)

    difference = sums(correct - full) / sums(np.ones(len(correct)))
    passes = sums(made) / sums(budget)

    def interval(x):
        return [float(v) for v in np.percentile(x, [2.5, 97.5])]

    return dict(accuracy=float(correct.mean()), full_run_accuracy=float(full.mean()),
                accuracy_minus_full=float((correct - full).mean()), accuracy_minus_full_95=interval(difference),
                passes=float(made.sum() / budget.sum()), passes_95=interval(passes), runs=len(correct))


def results():
    """results.json from the tables: per task, way and policy, the corners on A and their replays, and the two points
    of the report's tables replayed run by run on the test set shown. A cutoff of None (null) is +inf, never, as in
    stage 15's files."""
    out = {}
    for task in SPLITS:
        data = read_split(TABLES / f'{task}.npz')
        splits = ('A', *SPLITS[task])
        entry = dict(splits={}, ways={}, test_shown=TESTS_SHOWN[task])
        for split in splits:
            count, budget, full = data[f'and_{split}_size'].tolist()
            entry['splits'][split] = dict(runs=count, budget=budget, full_run_accuracy=full / count)
        shown, _, problem = shown_runs(task)
        size = int(problem.max()) + 1
        draws = np.random.default_rng(DRAW_SEED).multinomial(size, np.full(size, 1 / size), size=DRAWS)
        for way in WAYS:
            done_cuts, doomed_cuts = data[f'{way}_done_cuts'], data[f'{way}_doomed_cuts']
            check_stage15(task, way, data, done_cuts, doomed_cuts)
            policies = {}
            for k, policy in enumerate(POLICIES):
                tables = {split: (data[f'{way}_{split}_correct'][k], data[f'{way}_{split}_made'][k]) for split in splits}
                count, budget, full_a = data[f'{way}_A_size']
                points = corners(*tables['A'])
                reach = [i for i, (a, b) in enumerate(points) if tables['A'][0][a, b] >= full_a - 1e-9]
                chosen = {}
                for name, i in zip(POINTS, (0, reach[-1] if reach else None)):
                    if i is None:
                        chosen[name] = None
                        continue
                    a, b = points[i]
                    totals = [sum(tables[s][j][a, b] for s in shown) for j in range(2)]
                    chosen[name] = dict(corner=i, **point_on_test(task, way, KS[k], (done_cuts[a], doomed_cuts[b]),
                                                                  totals, draws))
                rows = []
                for a, b in points:
                    row = dict(zip(('done_cut', 'doomed_cut'), (float(c) if np.isfinite(c) else None
                                                                for c in (done_cuts[a], doomed_cuts[b]))))
                    for split in splits:
                        n, total, _ = data[f'{way}_{split}_size']
                        row[split] = dict(accuracy=float(tables[split][0][a, b] / n),
                                          passes=float(tables[split][1][a, b] / total))
                    if len(splits) == 3:
                        n = sum(data[f'{way}_{s}_size'][0] for s in splits[1:])
                        total = sum(data[f'{way}_{s}_size'][1] for s in splits[1:])
                        row['BC'] = dict(accuracy=float(sum(tables[s][0][a, b] for s in splits[1:]) / n),
                                         passes=float(sum(tables[s][1][a, b] for s in splits[1:]) / total))
                    rows.append(row)
                policies[policy] = dict(corners=rows, points=chosen)
            entry['ways'][way] = policies
        out[task] = entry
    write_json(RESULTS, dict(request="Pablo, 2026-12-12: passes taken against accuracy, per task and policy",
                             criterion=CRITERION, grid=GRID, policies=POLICIES, ways=WAYS,
                             inputs={task: inputs_of(task) for task in SPLITS}, tasks=out))
    print(f'Wrote {RESULTS}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', choices=tuple(SPLITS), action='append')
    parser.add_argument('--score', action='store_true', help="score the fresh runs (A with fold models)")
    parser.add_argument('--tables', action='store_true', help='every pair of cutoffs on every split')
    parser.add_argument('--results', action='store_true', help='the corners and their replays -> results.json')
    parser.add_argument('--workers', type=int, default=1, help='ways computed at once (forked processes)')
    args = parser.parse_args()
    for task in args.task or SPLITS:
        if args.score:
            score_a(task)
            for split in SPLITS[task]:
                score_test(task, split)
        if args.tables:
            tables(task, args.workers)
    if args.results:
        results()


if __name__ == '__main__':
    main()


# --- report: the top of reset_policies.ipynb -------------------------------------------------------------------------

TEST_NAMES = {'B': 'B', 'BC': 'B and C'}


@cache
def frontier_results():
    """results.json, checked against today's tables' inputs."""
    data = json.loads(RESULTS.read_text())
    for task in SPLITS:
        if data['inputs'][task] != inputs_of(task):
            raise ValueError(f'{RESULTS}: made from other scores than today\'s')
    return data


def curve(task, way, policy, test):
    """A rule's choices on A replayed on a test set, in increasing accuracy on A: accuracy (%), passes taken (share of
    the full runs' passes), and the same on A."""
    rows = frontier_results()['tasks'][task]['ways'][way][policy]['corners'][::-1]
    return (100 * np.array([r[test]['accuracy'] for r in rows]), np.array([r[test]['passes'] for r in rows]),
            100 * np.array([r['A']['accuracy'] for r in rows]), np.array([r['A']['passes'] for r in rows]))


def full_run_accuracy(task, test):
    splits = frontier_results()['tasks'][task]['splits']
    names = ('B', 'C') if test == 'BC' else (test,)
    return 100 * sum(splits[s]['full_run_accuracy'] * splits[s]['runs'] for s in names) / sum(
        splits[s]['runs'] for s in names)


SETTLED_RULE = 'chain_risk'       # settled detection's rule drawn beside the frontier: Chain, its largest area
SETTLED_TARGETS = (100, 99, 95)   # its targets drawn (% of A's correct answers at N kept; Pablo, 2026-12-13)


@cache
def settled_points(task):
    """Settled detection's Chain (settled_detection.ipynb: the first flag stops the run and keeps its answer, no
    reset), at its cutoffs chosen on A for each of SETTLED_TARGETS, replayed on the test set shown (GSM8K's B and C
    pooled): accuracy (%) and passes taken (share of the full runs' passes), in the targets' order. Its passes saved
    are counted on the same pass grid, so passes taken = 1 - passes saved. Stops unless its runs and full runs'
    accuracy are the frontier's."""
    from . import settled_detection as sd

    test = TESTS_SHOWN[task]
    picks = sd.target_choices(task, SETTLED_RULE)[[sd.TARGETS.index(t) for t in SETTLED_TARGETS]]
    correct = saved = 0
    runs = budget = full = 0
    for split in ('B', 'C') if test == 'BC' else (test,):
        c, s = sd.replayed(task, split, SETTLED_RULE)
        correct, saved = correct + c[picks], saved + s[picks]
        for g, _ in sd.score_rows(task, split)[0]:
            runs, budget, full = runs + g.runs, budget + g.runs * g.N, full + int((~g.wrong[:, -1]).sum())
    names = ('B', 'C') if test == 'BC' else (test,)
    splits = frontier_results()['tasks'][task]['splits']
    if (runs != sum(splits[s]['runs'] for s in names) or budget != sum(splits[s]['budget'] for s in names)
            or abs(100 * full / runs - full_run_accuracy(task, test)) > 1e-9):
        raise ValueError(f'{task} {test}: settled detection replays other runs than the frontier')
    return 100 * correct / runs, 1 - saved / budget


def operating_points(task, way, policy):
    """The two choices of the report's tables, replayed run by run on the test set shown: {'top': the most accurate
    pair on A, 'full': the pair with the fewest passes on A among those at least as accurate on A as the full runs};
    each a dict (accuracy, accuracy_minus_full and its 95% interval, passes, ...) or None."""
    return frontier_results()['tasks'][task]['ways'][way][policy]['points']


def frontier_table(point):
    """A table: per test set and rule, each policy's accuracy minus the full runs' (points, with its 95% interval over
    problem resamples, in bold when it excludes 0) and passes taken (share of the full runs') on the test set, at one
    choice on A: point 'top' (the most accurate pair) or 'full' (the fewest passes at the full runs' accuracy on A)."""
    import pandas as pd

    from . import report as rpt

    table, bold = {}, {}
    for task, test in TESTS_SHOWN.items():
        label = f'{rpt.TASKS[task]} {TEST_NAMES[test]} (full run {full_run_accuracy(task, test):.2f}%)'
        for way in WAYS:
            row, strong = {}, {}
            for policy in POLICIES:
                value = operating_points(task, way, policy)[point]
                name = f'Policy {UP_TO[policy]}'
                if value is None:
                    row[name, 'Accuracy − full run'] = row[name, 'Passes'] = '–'
                    strong[name, 'Accuracy − full run'] = False
                else:
                    low, high = (100 * v for v in value['accuracy_minus_full_95'])
                    row[name, 'Accuracy − full run'] = (f"{100 * value['accuracy_minus_full']:+.2f} "
                                                        f"({low:+.2f}, {high:+.2f})")
                    strong[name, 'Accuracy − full run'] = low > 0 or high < 0
                    row[name, 'Passes'] = f"{value['passes']:.3f}"
                strong[name, 'Passes'] = False
            table[label, rpt.METHODS[way]] = row
            bold[label, rpt.METHODS[way]] = strong
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Test set', 'Rule'])
    css = pd.DataFrame.from_dict(bold, orient='index').reindex(columns=frame.columns.to_flat_index())
    css = pd.DataFrame(np.where(css.to_numpy(dtype=bool), 'font-weight: bold', ''), index=frame.index,
                       columns=frame.columns)
    caption = ('the most accurate cutoffs on A' if point == 'top' else
               "the cutoffs with the fewest passes on A among those at least as accurate on A as the full runs")
    return frame.style.apply(lambda _: css, axis=None).set_caption(
        f"Accuracy minus the full runs' (points; 95% interval over problem resamples, in bold when it excludes 0) and "
        f"passes taken (share of the full runs') on the test set, at {caption}")


def passes_against_accuracy(zoom=None):
    """One figure: per task (rows) and policy 1 to 5 (columns), each rule's passes taken against accuracy on the test
    set, its cutoffs chosen on A for every accuracy; the dashed line is the full run's accuracy and the gray one its
    passes. In every panel of a row, the same three joined marks: settled detection's Chain, no reset, at its cutoffs
    for 100, 99 and 95% of A's correct answers (settled_points; Pablo's request of 2026-12-13). zoom: points of
    accuracy below the full run's where the x axis starts (None: the whole curve); the marks never widen it."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from . import report as rpt

    settled_style = dict(color=rpt.INK, linewidth=0.9, marker='o', markersize=5, markeredgecolor=rpt.SURF,
                         markeredgewidth=0.8, zorder=3)

    fig, axes = plt.subplots(len(SPLITS), len(POLICIES), figsize=(16, 3.2 * len(SPLITS) + 0.8), layout='constrained',
                             sharex='row', sharey='row')
    for row, task in enumerate(SPLITS):
        test = TESTS_SHOWN[task]
        full = full_run_accuracy(task, test)
        top = 1.0
        for col, policy in enumerate(POLICIES):
            ax = axes[row, col]
            for way in WAYS:
                x, y, _, _ = curve(task, way, policy, test)
                keep = x >= full - zoom if zoom is not None else np.ones(len(x), dtype=bool)
                ax.plot(x[keep], y[keep], color=rpt.METHOD_STYLES[way]['color'], linewidth=1.3)
                top = max(top, y[keep].max())
            ax.axvline(full, color=rpt.INK2, linestyle='--', linewidth=1)
            ax.axhline(1, color=rpt.MUTED, linewidth=1.2, zorder=1)
            if row == 0:
                ax.set_title(f'Policy {UP_TO[policy]}', loc='left')
        limits = axes[row, 0].get_xlim()  # the curves' own range, shared by the row
        x, y = settled_points(task)
        for ax in axes[row]:
            ax.plot(x, y, **settled_style)
        if zoom is not None:  # the zoom keeps the curves' range: a point outside it is not shown
            axes[row, 0].set_xlim(limits)
        axes[row, 0].set_ylabel(f"{rpt.TASKS[task]} {TEST_NAMES[test]}\nPasses taken (share of the full runs')")
        axes[row, 0].set_ylim(0, top * 1.05)
    fig.supxlabel('Accuracy (%) on the test set; for every accuracy on A, the cutoffs with the fewest passes on A',
                  color=rpt.INK2, fontsize=9.5)
    handles = [Line2D([], [], color=rpt.METHOD_STYLES[w]['color'], linewidth=1.6) for w in WAYS]
    handles.append(Line2D([], [], color=rpt.INK2, linestyle='--', linewidth=1))
    handles.append(Line2D([], [], color=rpt.MUTED, linewidth=1.2))
    handles.append(Line2D([], [], **settled_style))
    settled = (f"Settled detection, Chain: {', '.join(map(str, SETTLED_TARGETS))}% of accuracy preserved "
               "(right to left)")
    title = f'Passes taken against accuracy, by policy (at most k resets): cutoffs chosen on A, replayed on {TEST_TEXT}'
    if zoom is not None:
        title += f"; from {zoom:g} points below the full run's accuracy"
    fig.legend(handles, [rpt.METHODS[w] for w in WAYS] + ["Full run's accuracy", "Full run's passes", settled],
               loc='outside upper center',
               ncols=len(handles), title=title, title_fontproperties=rpt.TITLE_FONT)
    plt.show()
