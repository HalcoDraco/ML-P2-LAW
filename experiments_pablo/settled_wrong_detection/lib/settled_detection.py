"""Settled detection: passes saved against accuracy preserved (Pablo's requests of 2026-12-09 and 2026-12-10).

A run has settled at a pass when its answer's correctness there equals its correctness at N (W = F): right now and
ends right, or wrong now and ends wrong. Here the two are not told apart: a rule's first flag stops the run and keeps
its argmax answer at that pass, and only the pass of the first flag matters. An unflagged run returns its answer at
N. Accuracy preserved is the test set's correct answers at the stops over its correct answers at N; passes saved are
the passes skipped over the full pass budget, both pooled over every run and setting of the test set. The only stop
that loses an answer is one while wrong now and ending right (W = 1, F = 0); one while right now and ending wrong
gains one.

The learned rules (Pablo's re-choice of 2026-12-10, from the heads' saved outputs, with no new training):
- Chain: stop when p(W) (1 - p(F | W)) < cutoff, the chain's estimate of p(W = 1, F = 0). Heads W and F|W.
- 3 cases: stop when the 3-case head's p(wrong now, ends right) < cutoff, one output of that head.
- OR rule: stop when p(W) < cutoff 1 (done) or p(W) p(F) > cutoff 2 (doomed). Heads W and F.
A single-cutoff rule is a done score with doomed off (-inf scores, never above a cutoff). Each head can come from any
of its 20 configurations (stage 13: 10 routes, log-loss or focal), so a task has 400, 20 and 400 combinations. The
combination kept is the one with the largest area above 95% (area_above, as in the figure) cross-validated over A's 5
folds (Pablo's request of 2026-12-10, late evening; cv_points, combination_areas), ties to the first in route order:
for each fold, the cutoffs are chosen on the other 4 folds (stage 13's out-of-fold outputs) at every target as below,
tightened there, and replayed on the fold; at each target the 5 held-out folds are pooled into one point. Targets
under CV_LOWEST (85%) of the training folds' correct answers are left out, since they keep far less than 95% (main()
checks the lowest target's). The kept combination's cutoffs are then chosen on all of A, and B and C replay its
refits (stage 14's, scored at stage 16). Until then (2026-12-10 evening, git commit 9c80fcd) the combination was
chosen by the area of its staircase on all of A, in sample; the four ways with stage 14's heads, this report's rules
before that, are kept with that version of the report in data/p2/settled_detection/four_ways_2026-12-10/.

For each target, a share of A's correct answers at N, a rule's cutoffs are chosen together on A to save the most
passes while keeping at least that share, pooled over A's settings; ties go to more correct answers on A. Every target
is used, so the choices are the corners of A's staircase of passes saved against correct answers kept. Each choice is
then tightened to the strictest cutoffs with the same stops on A (p2_cutoffs.tighten_accuracy_pair), and replayed once
on B and C.

The two one-signal baselines over part 1's 15 signals (baseline_rules.SPECS, q = +-log10 x, high when unsettled), as
on 2026-12-09: a baseline's first flag comes from one signal on its settled side or one signal on its unsettled side,
as in p2_baselines; every ordered pair of signals is tried at every target, and either flag may be off.
- One signal across settings: one pair of signals and one pair of cutoffs for all settings of a task.
- One signal per setting: a pair of signals and of cutoffs in each setting, chosen together so that the pooled share
  of A's correct answers holds (each setting's staircase, then an exact max-plus combination over the settings).

The search is exact. A stop changes a run's correctness only when it crosses a pass where W changes, and it can do so
only when a cutoff crosses the running maximum of the run's score at that pass. Between two such values the
correctness of every run is fixed and loosening only saves passes, so each axis needs only those values (plus never
and always); test_settled_detection checks the search against an exhaustive one.

The report (2026-12-10, Pablo's request) adds two references and intervals:
- Fixed truncation, the rule without a signal: every run stops at grid pass k (one k for all settings), k chosen on
  A for every target like the other rules' cutoffs.
- The oracle, which knows every pass's correctness: the most passes saved for each number of correct answers, read
  on the test set itself (exact; oracle_options).
- Each rule is summed up by its area above 95%: the passes saved averaged over accuracy preserved from 95 to 100%,
  and read at the targets 100, 99, 98 and 95% (the choice made on A for each, replayed on the test set).
- Intervals and bands: 2.5-97.5 percentiles over report.problem_draws' 2,000 resamples of the test set's problems
  (a problem's runs in every setting move together), the same resamples for every rule. They cover the test set's
  sampling only; the choices on A, heads and cutoffs, stay fixed.

Run from the repo root, once, to choose on A (workers: processes for the combinations; see AGENTS.md for the time):
    OMP_NUM_THREADS=1 .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.settled_detection --workers 4
settled_detection.ipynb then calls setup(), the tables and the figure, which replay B and C from
data/p2/settled_detection/ (about 2 minutes).
"""

import argparse
import json
import multiprocessing
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.special import expit, log_expit

from . import baseline_rules as br
from .p2_cutoffs import _events, tighten_accuracy_pair
from .p2_decisions import THRESHOLDS, grids_of
from .p2_heads import OPTIONS, ROUTES
from .p2_rows import BINARY_HEADS, P2, sha256
from .replay_rules import RunGrid, first_hit
from . import report as rp


TEST_TEXT = 'B and C' if 'C' in rp.SPLITS['gsm8k'] else 'B'
OUT = P2 / 'settled_detection'
CHOICES = OUT / 'choices.npz'
LEARNED = {'chain_risk': ('W', 'F_given_W'), 'cases_risk': ('cases',), 'or_rule': ('W', 'F')}  # the heads each reads
MODELS = (*LEARNED, 'baseline_setting', 'baseline_all')
CONFIGS = tuple(product(range(len(ROUTES)), range(len(OPTIONS))))  # a head's 20 configurations, (route, option)
FIELDS = ('done_scores', 'doomed_scores')
CRITERION = ('The first flag stops the run and keeps its answer. For each target share of A correct answers at N, '
             'pooled over the settings of A, the cutoffs (and a baseline its two signals) are chosen together on A to '
             'save the most passes; ties go to more correct answers on A. Each choice is tightened to the strictest '
             'cutoffs with the same stops on A.')
CV_LOWEST = 85  # %: the lowest target, of the training folds' correct answers at N, replayed on a held-out fold
HEADS_CRITERION = ('A learned rule reads each of its heads from any of the 20 configurations of stage 13 (route and '
                   'option); of all combinations, the one with the largest area above 95% of accuracy preserved, '
                   "cross-validated over A's 5 folds (stage 13's, out-of-fold outputs): cutoffs chosen on 4 folds at "
                   f'every target from {CV_LOWEST}% of their correct answers up, tightened, replayed on the fifth, '
                   'pooled over the folds at each target; ties to the first in route order.')
OFF = -1  # a learned rule's signal index: the rule reads its heads, not a signal


# --- the exact joint search on A -------------------------------------------------------------------------------------

def candidates(grids, field):
    """Cutoffs of one action from strict to loose: never (inf), each distinct running maximum at a pass where W
    changes (the loosest cutoff before that run's correctness can change), and always (below every finite score)."""
    values, lowest = [], np.inf
    for g in grids:
        scores = getattr(g, field)
        running = np.maximum.accumulate(scores, axis=1)
        values.append(running[:, :-1][g.wrong[:, :-1] != g.wrong[:, 1:]])
        lowest = min(lowest, np.min(scores, where=np.isfinite(scores), initial=np.inf))
    if not np.isfinite(lowest):
        return np.array([np.inf])
    values = np.unique(np.concatenate(values))[::-1]
    floor = np.nextafter(lowest, -np.inf)
    return np.r_[np.inf, values[np.isfinite(values) & (values > floor)], floor]


def _ranked_events(grid, field, cuts):
    """The record highs of a run's scores (p2_cutoffs._events), each with the first candidate at which it fires."""
    run, new, old, value = _events(getattr(grid, field))
    ascending = cuts[::-1]
    rank = len(cuts) - np.searchsorted(ascending, value, side='left')  # candidates at or above the score
    return run, new, old, rank


def pair_staircase(grids, block=128, outer=None):
    """The staircase of one pair of scores over every pair of candidate cutoffs, pooled over grids.

    Returns (cuts, a, b, correct, saved), one entry per corner, where cuts holds both actions' candidates
    (candidates()) and a, b index them. One action's cutoffs (outer) are walked from strict to loose; at each, the
    other's (inner) are swept by prefix sums over its record highs: as its cutoff loosens past one, that run's inner
    hit moves to it and the run's stop to the earlier of its two hits. The prefix sums are kept as differences by
    inner candidate, and a step of the outer cutoff updates only the runs whose outer hit moved. A block of outer
    steps enters the staircase only through points that no point found so far beats: as many passes saved with at
    least as many correct answers.
    """
    grids = tuple(grids)
    cuts = [candidates(grids, f) for f in FIELDS]
    events = [[_ranked_events(g, f, c) for g in grids] for f, c in zip(FIELDS, cuts, strict=True)]
    # Work grows with the outer cutoffs times the inner candidates, and with the outer events times their runs'
    # inner events: take the cheaper way.
    counts = [sum(len(e[0]) for e in events[k]) for k in (0, 1)]
    work = [len(cuts[k]) * len(cuts[1 - k]) + counts[k] * (1 + counts[1 - k] / sum(g.runs for g in grids))
            for k in (0, 1)]
    outer = int(np.argmin(work)) if outer is None else outer  # the tests force either way
    inner = 1 - outer
    n_outer, n_inner = len(cuts[outer]), len(cuts[inner])

    # Every run of every grid in one index: its passes' cost and correctness (index P: no stop, so N and the final
    # answer) are stored from start[run] on.
    first_run = np.cumsum([0] + [g.runs for g in grids])
    width = [len(g.passes) + 1 for g in grids]
    start = np.concatenate([o + w * np.arange(g.runs) for o, w, g in zip(
        np.cumsum([0] + [g.runs * w for g, w in zip(grids, width)]), width, grids)])
    cost = np.concatenate([np.tile(np.r_[g.passes, g.N], g.runs) for g in grids]).astype(np.int64)
    right = np.concatenate([np.c_[~g.wrong, ~g.wrong[:, -1]].ravel() for g in grids]).astype(np.int64)
    hit = np.concatenate([np.full(g.runs, len(g.passes)) for g in grids]).astype(np.int64)

    def merged(k):
        run, new, old, rank = (np.concatenate(x) for x in zip(*[
            (e[0] + o, e[1], e[2], e[3]) for e, o in zip(events[k], first_run)]))
        return run, new, old, rank

    o_run, o_new, _, o_rank = merged(outer)
    order = np.argsort(o_rank, kind='stable')
    o_run, o_new = o_run[order], o_new[order]
    bounds = np.searchsorted(o_rank[order], np.arange(n_outer + 1))
    i_run, i_new, i_old, i_rank = merged(inner)
    order = np.argsort(i_run, kind='stable')  # each run's inner events together
    i_run, i_new, i_old, i_rank = i_run[order], i_new[order], i_old[order], i_rank[order]
    i_first = np.searchsorted(i_run, np.arange(len(hit) + 1))

    def inner_deltas(where, h):
        """Each inner event's change of (passes saved, correct answers) when it fires, with the outer hit h."""
        now = start[i_run[where]] + np.minimum(h, i_new[where])
        before = start[i_run[where]] + np.minimum(h, i_old[where])
        return cost[before] - cost[now], right[now] - right[before]

    diff_saved = np.zeros(n_inner, dtype=np.int64)
    diff_correct = np.zeros(n_inner, dtype=np.int64)
    every = np.arange(len(i_run))
    d_saved, d_correct = inner_deltas(every, hit[i_run])
    np.add.at(diff_saved, i_rank, d_saved)
    np.add.at(diff_correct, i_rank, d_correct)
    base_saved = 0  # passes saved and correct answers with the inner action off
    base_correct = int(right[start + hit].sum())

    runs = len(hit)
    best = np.full(runs + 1, -1, dtype=np.int64)  # the most passes saved with exactly k correct answers, so far
    best_a = np.zeros(runs + 1, dtype=np.int64)
    best_b = np.zeros(runs + 1, dtype=np.int64)
    for first in range(0, n_outer, block):
        rows = np.arange(first, min(first + block, n_outer))
        saved = np.empty((len(rows), n_inner), dtype=np.int64)
        correct = np.empty_like(saved)
        for r, a in enumerate(rows):
            lo, hi = bounds[a], bounds[a + 1]
            if hi > lo:
                moved = np.unique(o_run[lo:hi])
                was = hit[moved].copy()
                np.minimum.at(hit, o_run[lo:hi], o_new[lo:hi])
                now = hit[moved]
                base_saved += int((cost[start[moved] + was] - cost[start[moved] + now]).sum())
                base_correct += int((right[start[moved] + now] - right[start[moved] + was]).sum())
                n = i_first[moved + 1] - i_first[moved]
                where = np.repeat(i_first[moved] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
                s1, c1 = inner_deltas(where, np.repeat(now, n))
                s0, c0 = inner_deltas(where, np.repeat(was, n))
                np.add.at(diff_saved, i_rank[where], s1 - s0)
                np.add.at(diff_correct, i_rank[where], c1 - c0)
            saved[r] = diff_saved
            correct[r] = diff_correct
            saved[r, 0] += base_saved
            correct[r, 0] += base_correct
        saved, correct = saved.cumsum(axis=1), correct.cumsum(axis=1)
        gate = np.maximum.accumulate(best[::-1])[::-1]  # the most passes saved with at least k correct answers
        r, b = np.nonzero(saved > gate[correct])
        if len(r):
            k, s = correct[r, b], saved[r, b]
            order = np.lexsort((np.arange(len(k)), -s, k))
            first_of_k = order[np.r_[True, k[order][1:] != k[order][:-1]]]  # each k's best point, earliest on ties
            better = first_of_k[s[first_of_k] > best[k[first_of_k]]]
            best[k[better]] = s[better]
            best_a[k[better]], best_b[k[better]] = rows[r[better]], b[better]
    ks = np.flatnonzero(best >= 0)
    corner = ks[staircase(ks, best[ks])]
    a, b = best_a[corner], best_b[corner]
    if outer == 1:
        a, b = b, a
    return cuts, a, b, corner, best[corner]


def staircase(correct, saved):
    """Indices of A's staircase: from the most correct answers down, each point that saves more passes than every
    point with at least as many correct answers. A target maps to the first corner at or above it."""
    order = np.lexsort((np.arange(len(correct)), -saved, -correct))
    best_before = np.r_[-1, np.maximum.accumulate(saved[order])[:-1]]
    return order[saved[order] > best_before]


def search(grid_sets):
    """The staircase of a rule over all its pairs of scores: grid_sets maps a pair id to the pair's grids.

    Returns a dict of arrays, one entry per corner: pair id, done and doomed cutoffs (not yet tightened), correct
    answers and passes saved on A.
    """
    pieces = []
    for pair, grids in grid_sets.items():
        cuts, a, b, correct, saved = pair_staircase(grids)
        pieces.append(dict(pair=np.full(len(a), pair), done=cuts[0][a], doomed=cuts[1][b], correct=correct,
                           saved=saved))
    merged = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
    corner = staircase(merged['correct'], merged['saved'])
    return {key: value[corner] for key, value in merged.items()}


def combine_settings(stairs):
    """The per-setting rule: one corner of each setting's staircase, chosen together to save the most passes with at
    least K correct answers in total, for every K. Returns the corners over K as (choices per setting, correct,
    saved), the choices indexing each setting's staircase.

    Each setting's staircase gives E_s(k), the most passes saved with at least k correct answers in that setting. Its
    max-plus convolution over the settings gives H(K) for sum k_s = K, which is the most with at least K, since each
    E_s is non-increasing; the corners of H are those of the combined rule.
    """
    tables = []
    for stair in stairs:
        correct = stair['correct']  # decreasing along the staircase, saved increasing
        k = np.arange(correct.max() + 1)
        at = len(correct) - np.searchsorted(correct[::-1], k, side='left') - 1  # the last corner with >= k
        tables.append((stair['saved'][at].astype(float), at))
    total = tables[0][0]
    parts = []  # parts[s - 1][K]: setting s's k at the best split of K over settings 0..s
    for values, _ in tables[1:]:
        size = len(total) + len(values) - 1
        best = np.full(size, -np.inf)
        arg = np.zeros(size, dtype=np.int64)
        for k, v in enumerate(values):
            candidate = total + v
            window = slice(k, k + len(total))
            better = candidate > best[window]
            best[window] = np.where(better, candidate, best[window])
            arg[window] = np.where(better, k, arg[window])
        parts.append(arg)
        total = best
    K = np.arange(len(total))
    corners = []
    best_above = -np.inf
    for k_total in K[::-1]:  # from the most correct answers down: strict improvements only
        if total[k_total] > best_above:
            corners.append(k_total)
            best_above = total[k_total]
    picks = np.empty((len(corners), len(stairs)), dtype=np.int64)
    for c, k_total in enumerate(corners):
        remaining = k_total
        for s in range(len(stairs) - 1, 0, -1):
            k_s = parts[s - 1][remaining]
            picks[c, s] = tables[s][1][k_s]
            remaining -= k_s
        picks[c, 0] = tables[0][1][remaining]
    correct = np.array([[stairs[s]['correct'][p] for s, p in enumerate(row)] for row in picks]).sum(axis=1)
    saved = np.array([[stairs[s]['saved'][p] for s, p in enumerate(row)] for row in picks]).sum(axis=1)
    if not np.array_equal(saved, total[corners].astype(np.int64)):
        raise RuntimeError('per-setting combination disagrees with its own staircases')
    return picks, correct, saved


# --- grids from saved scores -----------------------------------------------------------------------------------------

def layout(rows):
    """Each setting's checked RunGrid (scores zero) and its rows, (runs, grid passes), for building grids quickly."""
    index = {key: rows[key] for key in ('problem_id', 'pass_s', 'N', 'T')}
    zeros = np.zeros(len(rows['W']))
    out = []
    for g in grids_of(index, rows['W'], rows['F'], rows['weight'], zeros, zeros):
        at = np.flatnonzero((rows['N'] == g.N) & (rows['T'] == g.T)).reshape(g.runs, -1)
        out.append((g, at))
    return out


def grids_with(settings, done, doomed):
    return [RunGrid(g.N, g.T, g.passes, g.wrong, done[at], doomed[at]) for g, at in settings]


@cache
def score_rows(task, split):
    """(settings, score rows, q of the 15 signals) on A, B or C. The score rows hold every configuration's outputs:
    on A stage 13's out-of-fold ones, on B and C those of stage 14's refits, scored at stage 16."""
    rows = rp.training_rows(task) if split == 'A' else rp.evaluated_rows(task, split)
    if (list(rows['routes']) != list(ROUTES) or list(rows['options']) != list(OPTIONS)
            or list(rows['binary_heads']) != list(BINARY_HEADS)):
        raise ValueError(f'{task} {split}: other configurations than stage 13')
    signals = rp.signal_rows(task, split)
    # Different CPU implementations of log10 can round the same signal to
    # opposite sides of a strict cutoff. Replay the exact archived scores
    # after checking the source signals. Older choice files have no archive.
    if split == 'A' and CHOICES.is_file():
        saved = choices()[1].get(f'{task}/signals')
        if saved is not None:
            np.testing.assert_allclose(signals, saved, rtol=2e-15, atol=1e-15)
            signals = saved
    return layout(rows), rows, signals


def rule_scores(rows, rule, combination):
    """A learned rule's (done, doomed) scores of every row, from one configuration (route, option) per head it reads,
    in LEARNED's order. A flag fires when its score is above its cutoff. The single-cutoff rules stop on a low
    p(W = 1, F = 0), so their done score is minus its log; their doomed score is -inf and never fires."""
    if len(combination) != len(LEARNED[rule]):
        raise ValueError(f'{rule}: one configuration per head {LEARNED[rule]}')
    never = np.full(len(rows['W']), -np.inf)
    if rule == 'cases_risk':
        (r, o), = combination
        return -rows['cases'][:, r, o, 2], never  # class 2: wrong now, ends right (log-probabilities)
    (r_W, o_W), (r, o) = combination
    u_W = rows['binary'][:, r_W, o_W, BINARY_HEADS.index('W')]
    if rule == 'chain_risk':
        u = rows['binary'][:, r, o, BINARY_HEADS.index('F_given_W')]
        return -(log_expit(u_W) + log_expit(-u)), never
    if rule == 'or_rule':
        u_F = rows['binary'][:, r, o, BINARY_HEADS.index('F')]
        return -u_W, log_expit(u_W) + log_expit(u_F)
    raise ValueError(rule)


def cutoff_probabilities(rule, done_cut, doomed_cut):
    """A learned rule's cutoffs on its scores (rule_scores) as bounds on the probabilities its flags read, in
    STOPS_WHEN's order. Chain and 3 cases stop when their p(W = 1, F = 0) < exp(-cut), their score being minus its
    log; the OR rule's done flag fires when p(W) < sigmoid(-cut) (its score is -u_W), its doomed flag when
    p(W) p(F) > exp(cut). A cutoff of +inf (the flag is off) gives 0 for a < bound and +inf for a > bound."""
    done_cut, doomed_cut = np.asarray(done_cut, dtype=float), np.asarray(doomed_cut, dtype=float)
    if rule == 'or_rule':
        return expit(-done_cut), np.exp(doomed_cut)
    if rule in LEARNED:
        return (np.exp(-done_cut),)
    raise ValueError(rule)


def model_grids(task, split, model, choice):
    """A rule's grids: a learned rule's for a combination (one configuration per head), a baseline's for a pair of
    signals (done signal, doomed signal)."""
    settings, rows, q = score_rows(task, split)
    if model in LEARNED:
        return grids_with(settings, *rule_scores(rows, model, choice))
    i, j = choice
    return grids_with(settings, -q[i], q[j])


def replay(grid, done_cut, doomed_cut):
    """(correct answers, passes saved) when the first flag stops each run and keeps its answer."""
    stop = np.minimum(np.minimum(first_hit(grid.done_scores, done_cut), first_hit(grid.doomed_scores, doomed_cut)),
                      len(grid.passes) - 1)
    return int((~grid.wrong[np.arange(grid.runs), stop]).sum()), int((grid.N - grid.passes[stop]).sum())


# --- choosing on A ---------------------------------------------------------------------------------------------------

PAIRS = [(i, j) for i in range(len(br.SPECS)) for j in range(len(br.SPECS))]


def tightened(grids, done, doomed, correct, saved):
    """Tighten one choice and check that its replay on A is unchanged."""
    cuts = tighten_accuracy_pair(grids, (float(done), float(doomed)))
    got = np.sum([replay(g, *cuts) for g in grids], axis=0)
    if tuple(got) != (correct, saved):
        raise RuntimeError(f'search {(correct, saved)} differs from the replay {tuple(got)} on A')
    return cuts


def ends_of(settings):
    """A split's totals for a curve's two ends: correct answers at N and at the first grid pass, the pass budget, and
    the passes saved when every run stops at its first grid pass."""
    grids = [g for g, _ in settings]
    return dict(full=int(sum((~g.wrong[:, -1]).sum() for g in grids)),
                first=int(sum((~g.wrong[:, 0]).sum() for g in grids)), budget=int(sum(g.runs * g.N for g in grids)),
                stop_all=int(sum(g.runs * (g.N - g.passes[0]) for g in grids)))


def area_of(correct, saved, ends):
    """The area above FLOOR of a staircase's curve on A (its corners from the most correct answers down), drawn as on
    B and C: from no pass saved, through the corners, to every run stopped at its first grid pass."""
    x, y = trace(np.asarray(correct, dtype=np.float64), np.asarray(saved, dtype=np.float64), ends)
    return float(area_above(x, y))


def first_hits(scores, cuts):
    """Each run's first grid pass with a score above each cutoff, the number of grid passes when none: (cuts, runs).
    The first pass whose score exceeds a cutoff is the first where the score's running maximum does, so one sorted
    search per run serves every cutoff."""
    if np.isnan(scores).any():
        raise ValueError('a score is NaN')
    if np.isneginf(scores).all():  # a flag that is off (the single-cutoff rules' doomed) never fires
        return np.full((len(cuts), len(scores)), scores.shape[1], dtype=np.int64)
    running = np.maximum.accumulate(scores, axis=1)
    hits = np.empty((len(cuts), len(scores)), dtype=np.int64)
    for r, values in enumerate(running):
        hits[:, r] = np.searchsorted(values, cuts, 'right')
    return hits


def subset(grids, keep):
    """The grids' runs where keep (one boolean array per grid) holds."""
    return [RunGrid(g.N, g.T, g.passes, g.wrong[m], g.done_scores[m], g.doomed_scores[m])
            for g, m in zip(grids, keep, strict=True)]


def tightened_many(grids, done_cuts, doomed_cuts):
    """tighten_accuracy_pair for many pairs of cutoffs at once: each flag just below its lowest score at a stop it
    makes before the last grid pass (done wins a tie), or never (inf) when it makes none."""
    low = np.full((2, len(done_cuts)), np.inf)
    used = np.zeros((2, len(done_cuts)), dtype=bool)
    for g in grids:
        done, doomed = first_hits(g.done_scores, done_cuts), first_hits(g.doomed_scores, doomed_cuts)
        last, runs = len(g.passes) - 1, np.arange(g.runs)
        for k, (hit, scores, use) in enumerate(((done, g.done_scores, (done <= doomed) & (done < last)),
                                                (doomed, g.doomed_scores, (doomed < done) & (doomed < last)))):
            if not use.any():
                continue
            value = scores[runs, np.minimum(hit, last)]
            low[k] = np.minimum(low[k], np.where(use, value, np.inf).min(axis=1, initial=np.inf))
            used[k] |= use.any(axis=1)
    return tuple(np.where(used[k], np.nextafter(low[k], -np.inf), np.inf) for k in (0, 1))


def replayed_many(grids, done_cuts, doomed_cuts):
    """Correct answers and passes saved over the grids' runs at each pair of cutoffs (replay's, vectorized)."""
    correct = saved = 0
    for g in grids:
        stop = stop_passes(g, done_cuts, doomed_cuts)
        correct = correct + (~g.wrong[np.arange(g.runs), stop]).sum(axis=1)
        saved = saved + (g.N - g.passes[stop]).sum(axis=1)
    return correct, saved


def run_folds(task):
    """Each setting's fold of every run of A: stage 13's folds, by problem (data/p2/folds.json)."""
    settings, rows, _ = score_rows(task, 'A')
    folds = [rows['fold'][at] for _, at in settings]
    if any((f != f[:, :1]).any() or (f < 0).any() for f in folds):
        raise ValueError(f'{task}: a run of A without one fold')
    return [f[:, 0] for f in folds]


def cv_points(grids, folds, lowest=CV_LOWEST):
    """A rule's cross-validated curve on A: (correct answers, passes saved) pooled over the held-out folds, one point
    per target from the highest down, and A's correct answers at N.

    For each fold, the corners of the staircase of the other folds' runs keeping at least `lowest` % of their correct
    answers at N are tightened on those runs (tighten_accuracy_pair) and replayed on the fold. The targets are every
    such corner's share of its training runs' correct answers at N. At each target, each fold takes the corner of its
    own staircase that saves the most passes with at least that share (none: no pass saved), and its held-out
    correct answers and passes saved are summed over the folds. Shares are compared exactly, as integers."""
    parts = []
    for k in np.unique(np.concatenate(folds)):
        train, test = subset(grids, [f != k for f in folds]), subset(grids, [f == k for f in folds])
        full = sum(int((~g.wrong[:, -1]).sum()) for g in train)
        if full == 0 or not any(g.runs for g in test):
            raise ValueError(f'fold {k}: no correct answer to train on, or no run held out')
        cuts, a, b, correct, saved = pair_staircase(train)  # most correct answers first
        keep = 100 * correct >= lowest * full
        held = replayed_many(test, *tightened_many(train, cuts[0][a[keep]], cuts[1][b[keep]]))
        never = (sum(int((~g.wrong[:, -1]).sum()) for g in test), 0)
        parts.append((correct[keep].astype(np.int64), full, *(np.r_[n, h] for n, h in zip(never, held, strict=True))))
    targets = [(c, full) for correct, full, _, _ in parts for c in correct]
    targets = sorted(targets, key=lambda t: -t[0] / t[1])  # ties are equal shares: the same choices
    c_t, full_t = (np.array(v, dtype=np.int64) for v in zip(*targets))
    pooled_correct = pooled_saved = 0
    for correct, full, held_correct, held_saved in parts:
        need = -((-c_t * full) // full_t)  # the fewest correct answers of this fold's runs meeting each share
        pick = np.searchsorted(-correct, -need, 'right')  # corners meeting it; 0: none, the run is never stopped
        pooled_correct = pooled_correct + held_correct[pick]
        pooled_saved = pooled_saved + held_saved[pick]
    return pooled_correct, pooled_saved, sum(int(held_correct[0]) for _, _, held_correct, _ in parts)


def combination_area(task, rule, combination):
    """One combination's area above FLOOR on A, cross-validated over A's folds (cv_points), and the accuracy preserved
    (%) at its lowest target, which must stay under FLOOR for the targets left out not to matter."""
    settings = score_rows(task, 'A')[0]
    correct, saved, full = cv_points(model_grids(task, 'A', rule, combination), run_folds(task))
    ends = ends_of(settings)
    if full != ends['full']:
        raise RuntimeError(f'{task}: the held-out folds do not cover A')
    return area_of(correct, saved, ends), 100 * correct[-1] / full


def _area_job(job):
    return combination_area(*job)


def combination_areas(task, rule, workers=1):
    """Every combination of a learned rule's heads, (combinations, heads, 2) as (route, option), its cross-validated
    area above FLOOR on A and the accuracy preserved at its lowest target. With several workers, the score rows are
    loaded first and the worker processes fork with them."""
    combinations = list(product(CONFIGS, repeat=len(LEARNED[rule])))
    jobs = [(task, rule, c) for c in combinations]
    score_rows(task, 'A')
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork')) as pool:
            results = list(pool.map(_area_job, jobs, chunksize=4))
    else:
        results = [_area_job(job) for job in jobs]
    areas, lowest = (np.array(v) for v in zip(*results))
    return np.array(combinations, dtype=np.int64), areas, lowest


def choose_shared(task, model, combination=None):
    """A learned rule, for one combination of its heads, or the across-settings baseline, over every pair of
    signals: one pair of cutoffs (and of signals) for all settings."""
    if model in LEARNED:
        grid_sets = {0: model_grids(task, 'A', model, combination)}
        signals = [(OFF, OFF)]
    else:
        grid_sets = {p: model_grids(task, 'A', model, pair) for p, pair in enumerate(PAIRS)}
        signals = PAIRS
    stair = search(grid_sets)
    n_settings = len(next(iter(grid_sets.values())))
    out = {key: np.empty((len(stair['pair']), n_settings), dtype=dtype)
           for key, dtype in (('done_cut', float), ('doomed_cut', float), ('done_signal', int),
                              ('doomed_signal', int))}
    for c, (pair, done, doomed, correct, saved) in enumerate(zip(*(stair[k] for k in (
            'pair', 'done', 'doomed', 'correct', 'saved')), strict=True)):
        cuts = tightened(grid_sets[pair], done, doomed, correct, saved)
        out['done_cut'][c], out['doomed_cut'][c] = cuts
        out['done_signal'][c], out['doomed_signal'][c] = signals[pair]
    return out | dict(correct=stair['correct'], saved=stair['saved'])


def choose_per_setting(task):
    """The per-setting baseline: each setting's staircase over all pairs of signals, then their combination."""
    settings, _, q = score_rows(task, 'A')
    stairs, sets = [], []
    for s, (g, at) in enumerate(settings):
        grid_sets = {p: grids_with([(g, at)], -q[i], q[j]) for p, (i, j) in enumerate(PAIRS)}
        stairs.append(search(grid_sets))
        sets.append(grid_sets)
    picks, correct, saved = combine_settings(stairs)
    out = {key: np.empty(picks.shape, dtype=dtype) for key, dtype in (
        ('done_cut', float), ('doomed_cut', float), ('done_signal', int), ('doomed_signal', int))}
    cache_tight = {}
    for s, stair in enumerate(stairs):
        for c, pick in enumerate(picks[:, s]):
            if (s, pick) not in cache_tight:
                pair = stair['pair'][pick]
                cache_tight[s, pick] = (tightened(sets[s][pair], stair['done'][pick], stair['doomed'][pick],
                                                  stair['correct'][pick], stair['saved'][pick]), PAIRS[pair])
            (out['done_cut'][c, s], out['doomed_cut'][c, s]), (out['done_signal'][c, s],
                                                                 out['doomed_signal'][c, s]) = cache_tight[s, pick]
    return out | dict(correct=correct, saved=saved)


def inputs_hash(task):
    frozen = json.loads(THRESHOLDS.read_text())[task]
    return dict(stage15_thresholds=sha256(THRESHOLDS), **{f'stage13_{k}': v for k, v in frozen['stage13_sha256'].items()})


def describe_combination(rule, combination):
    """A combination in words, head by head: route and option."""
    return ', '.join(f'{head} {ROUTES[r]}/{OPTIONS[o]}' for head, (r, o) in zip(LEARNED[rule], combination,
                                                                                strict=True))


def main(workers=1, *, archive_signals=False):
    arrays, meta = {}, dict(criterion=CRITERION, heads_criterion=HEADS_CRITERION, specs=list(br.SPECS),
                            models=list(MODELS), routes=list(ROUTES), options=list(OPTIONS), tasks={})
    for task in rp.TASKS:
        settings, _, signals = score_rows(task, 'A')
        if archive_signals:
            arrays[f'{task}/signals'] = signals
        ends = ends_of(settings)
        info = dict(inputs=inputs_hash(task), settings=[[g.N, g.T] for g, _ in settings],
                    full_correct=ends['full'], budget=ends['budget'], seconds={}, area_on_A={}, cv_area_on_A={},
                    cv_lowest_accuracy={})
        for model in MODELS:
            start = time.time()
            chosen = ''
            if model in LEARNED:
                combinations, areas, lowest = combination_areas(task, model, workers)
                if lowest.max() >= FLOOR:  # a target left out could then reach the area
                    raise RuntimeError(f'{task} {model}: accuracy preserved {lowest.max():.2f}% at the lowest target')
                best = int(np.argmax(areas))  # the first of the largest
                combination = tuple(tuple(int(v) for v in c) for c in combinations[best])
                out = choose_shared(task, model, combination) | dict(
                    combinations=combinations, cv_areas=areas, cv_lowest=lowest, chosen=combinations[best])
                info['cv_area_on_A'][model] = float(areas[best])
                info['cv_lowest_accuracy'][model] = float(lowest.max())
                chosen = (f'; {len(areas)} combinations, chose {describe_combination(model, combination)}, '
                          f'cross-validated {areas[best]:.2f} (at most {lowest.max():.1f}% kept at the lowest target)')
            elif model == 'baseline_setting':
                out = choose_per_setting(task)
            else:
                out = choose_shared(task, model)
            info['seconds'][model] = round(time.time() - start, 1)
            info['area_on_A'][model] = area_of(out['correct'], out['saved'], ends)
            for key, value in out.items():
                arrays[f'{task}/{model}/{key}'] = value
            keep = out['correct'] >= info['full_correct']
            saved = out['saved'][keep].max() / info['budget'] if keep.any() else 0.0
            print(f'{task} {model}: {len(out["correct"])} corners on A, area above {FLOOR}% in sample '
                  f'{info["area_on_A"][model]:.2f}, {saved:.1%} of passes saved at full accuracy{chosen} '
                  f'({info["seconds"][model]} s)', flush=True)
        meta['tasks'][task] = info
    OUT.mkdir(parents=True, exist_ok=True)
    temporary = OUT / 'choices.tmp.npz'
    np.savez_compressed(temporary, meta=np.array(json.dumps(meta)), **arrays)
    temporary.replace(CHOICES)
    print(f'Wrote {CHOICES} ({sha256(CHOICES)})', flush=True)


# --- the report ------------------------------------------------------------------------------------------------------

TARGETS = (100, 99, 98, 95)  # accuracy preserved (%) at which the table reads each rule
FLOOR = 95  # the lower edge of the area: accuracy preserved from FLOOR to 100%
GRID = np.linspace(0, 100, 801)  # passes saved (%) at which the bands are read
RULES = (*MODELS, 'truncation')  # the rules whose choices are made on A
LABELS = {'chain_risk': 'Chain', 'cases_risk': '3 cases', 'or_rule': 'OR rule',
          'baseline_setting': rp.METHODS['baseline_setting'], 'baseline_all': rp.METHODS['baseline_all'],
          'oracle': 'Oracle', 'truncation': 'Fixed truncation'}
STYLES = {'chain_risk': rp.METHOD_STYLES['chain'], 'cases_risk': rp.METHOD_STYLES['cases'],
          'or_rule': rp.METHOD_STYLES['product'], 'baseline_setting': rp.METHOD_STYLES['baseline_setting'],
          'baseline_all': rp.METHOD_STYLES['baseline_all'], 'oracle': {'color': rp.INK, 'linewidth': 1.1},
          'truncation': {'color': rp.MUTED, 'linestyle': '--'}}
HEAD_LABELS = {'W': 'W', 'F': 'F', 'F_given_W': 'F|W', 'cases': '3 cases'}
STOPS_WHEN = {'chain_risk': ('p(W)·(1 − p(F|W)) <',), 'cases_risk': ('p(wrong now, ends right) <',),
              'or_rule': ('p(W) <', 'or p(W)·p(F) >')}  # what each flag's cutoff bounds (cutoff_probabilities)
BLOCK = 250  # resamples handled at once


@cache
def choices():
    with np.load(CHOICES, allow_pickle=False) as data:
        meta = json.loads(data['meta'].item())
        arrays = {key: data[key] for key in data.files if key != 'meta'}
    if (meta['criterion'] != CRITERION or meta.get('heads_criterion') != HEADS_CRITERION
            or meta['specs'] != list(br.SPECS) or meta['models'] != list(MODELS) or meta['routes'] != list(ROUTES)
            or meta['options'] != list(OPTIONS)):
        raise ValueError(f'{CHOICES}: written for another criterion, other rules or other signals')
    for task, info in meta['tasks'].items():
        if info['inputs'] != inputs_hash(task):
            raise ValueError(f'{CHOICES}: {task} was chosen on other scores of A')
    return meta, arrays


def chosen_combination(task, rule):
    """A learned rule's heads chosen on A: one (route, option) per head, in LEARNED's order."""
    return tuple(tuple(int(v) for v in c) for c in choices()[1][f'{task}/{rule}/chosen'])


def stop_passes(grid, done_cuts, doomed_cuts):
    """Each run's stop (grid pass index) at each pair of cutoffs, (pairs, runs): the earlier of its flags' first hits
    (first_hits), at most the last grid pass."""
    stop = np.minimum(first_hits(grid.done_scores, done_cuts), first_hits(grid.doomed_scores, doomed_cuts))
    return np.minimum(stop, len(grid.passes) - 1)


@cache
def truncation_choices(task):
    """Fixed truncation, the rule without a signal: every run stops at grid pass k (or at N when N < k), one k for
    all settings. Its choices are the corners of A's staircase over k, as for the other rules."""
    settings, _, _ = score_rows(task, 'A')
    ks = np.unique(np.concatenate([g.passes for g, _ in settings]))
    correct, saved = np.zeros(len(ks), dtype=np.int64), np.zeros(len(ks), dtype=np.int64)
    for g, _ in settings:
        stop = np.searchsorted(g.passes, ks, 'right') - 1
        correct += (~g.wrong[:, stop]).sum(axis=0)
        saved += g.runs * (g.N - g.passes[stop])
    keep = staircase(correct, saved)
    return {'pass': ks[keep], 'correct': correct[keep], 'saved': saved[keep]}


def rule_stops(task, split, rule):
    """For each setting: its grid (scores unused) and its runs' stops at each of the rule's choices, (choices, runs),
    from the strictest target down."""
    settings, _, _ = score_rows(task, split)
    if rule == 'truncation':
        ks = truncation_choices(task)['pass']
        for g, _ in settings:
            stop = np.searchsorted(g.passes, ks, 'right') - 1
            yield g, np.broadcast_to(stop[:, None], (len(ks), g.runs))
        return
    meta, arrays = choices()
    if [[g.N, g.T] for g, _ in settings] != meta['tasks'][task]['settings']:
        raise ValueError(f'{task} {split}: other settings than on A')
    get = {key: arrays[f'{task}/{rule}/{key}'] for key in ('done_cut', 'doomed_cut', 'done_signal', 'doomed_signal')}
    if rule in LEARNED:  # the heads chosen on A, the same at every target
        grids = model_grids(task, split, rule, chosen_combination(task, rule))
        for s, ((g, _), scored) in enumerate(zip(settings, grids, strict=True)):
            yield g, stop_passes(scored, get['done_cut'][:, s], get['doomed_cut'][:, s])
        return
    for s, (g, _) in enumerate(settings):
        pairs = np.c_[get['done_signal'][:, s], get['doomed_signal'][:, s]]
        stop = np.empty((len(pairs), g.runs), dtype=np.int64)
        for pair in np.unique(pairs, axis=0):  # the baselines' choices change signals from one target to the next
            at = np.flatnonzero((pairs == pair).all(axis=1))
            scored = model_grids(task, split, rule, tuple(int(v) for v in pair))[s]
            stop[at] = stop_passes(scored, get['done_cut'][at, s], get['doomed_cut'][at, s])
        yield g, stop


def replayed(task, split, rule):
    """Correct answers and passes saved at each of the rule's choices, over all runs of a split."""
    correct = saved = 0
    for g, stop in rule_stops(task, split, rule):
        correct = correct + (~g.wrong[np.arange(g.runs), stop]).sum(axis=1)
        saved = saved + (g.N - g.passes[stop]).sum(axis=1)
    return correct, saved


def setup():
    """Apply the reports' style, and check the saved choices: their inputs, and their replay of A."""
    plt.rcParams.update(rp.STYLE)
    meta, arrays = choices()
    for task in meta['tasks']:
        for model in MODELS:
            correct, saved = replayed(task, 'A', model)
            if (not np.array_equal(correct, arrays[f'{task}/{model}/correct'])
                    or not np.array_equal(saved, arrays[f'{task}/{model}/saved'])):
                raise ValueError(f'{task} {model}: the saved choices no longer replay A as chosen')


# --- test sets: problems and their resamples -------------------------------------------------------------------------

@cache
def resampling(task, split):
    """Each setting's problem (index) of every run, and the resamples of problems (report.problem_draws: 2,000,
    the same for every rule of a test set). A problem appears once in each setting, so a resample draws all its runs."""
    rows = rp.evaluated_rows(task, split)
    group, draws = rp.problem_draws(rows['problem_id'])
    settings, _, _ = score_rows(task, split)
    problems = [group[at[:, 0]] for _, at in settings]
    if any(len(np.unique(p)) != len(p) for p in problems):
        raise ValueError(f'{task} {split}: a problem repeats within a setting')
    return problems, draws.astype(np.float32)


@cache
def problem_ends(task, split):
    """Per problem, over the settings: correct answers at N and at the first grid pass, its pass budget, and the
    passes saved when every run stops at its first grid pass."""
    settings, _, _ = score_rows(task, split)
    problems, draws = resampling(task, split)
    ends = {key: np.zeros(draws.shape[1], dtype=np.float32) for key in ('full', 'first', 'budget', 'stop_all')}
    for (g, _), p in zip(settings, problems, strict=True):
        ends['full'][p] += ~g.wrong[:, -1]
        ends['first'][p] += ~g.wrong[:, 0]
        ends['budget'][p] += g.N
        ends['stop_all'][p] += g.N - g.passes[0]
    return ends


def outcomes(task, split, rule):
    """Correct answers and passes saved per problem, summed over the settings, at each choice: (choices, problems)."""
    problems, draws = resampling(task, split)
    correct = saved = None
    for (g, stop), p in zip(rule_stops(task, split, rule), problems, strict=True):
        if correct is None:
            correct, saved = (np.zeros((len(stop), draws.shape[1]), dtype=np.float32) for _ in range(2))
        correct[:, p] += ~g.wrong[np.arange(g.runs), stop]
        saved[:, p] += g.N - g.passes[stop]
    return correct, saved


def trace(correct, saved, ends):
    """(passes saved %, accuracy preserved %) along a curve: no pass saved, the choices from the strictest target
    down, and every run stopped at its first grid pass. correct and saved: (..., choices); ends: totals (...)."""
    def column(key):
        return np.asarray(ends[key], dtype=np.float64)[..., None]
    x = np.concatenate([0 * column('budget'), saved, column('stop_all')], axis=-1) / column('budget')
    y = np.concatenate([column('full'), correct, column('first')], axis=-1) / column('full')
    return 100 * x, 100 * y


def area_above(x, y, floor=FLOOR):
    """The area between the curve, clipped to accuracy preserved from floor to 100%, and floor, over 100 - floor:
    the passes saved (%) averaged over accuracy preserved from floor to 100%. Exact for the piecewise-linear curve;
    the segments follow the targets' order, so a step back along x is subtracted. Along the last axis."""
    def integral(v):  # of clip(v, floor, 100) - floor from floor to v
        top = 100 - floor
        return np.where(v <= floor, 0, np.where(v <= 100, (v - floor) ** 2 / 2, top ** 2 / 2 + top * (v - 100)))
    y0, y1 = y[..., :-1], y[..., 1:]
    flat = np.abs(y1 - y0) < 1e-12
    mean = np.where(flat, np.clip(y0, floor, 100) - floor,
                    (integral(y1) - integral(y0)) / np.where(flat, 1, y1 - y0))
    return np.sum(np.diff(x, axis=-1) * mean, axis=-1) / (100 - floor)


def first_reach(x, y, grid=GRID):
    """Each curve's accuracy preserved where it first reaches each passes saved of the grid, NaN beyond its end:
    (curves, grid) from x, y (curves, points). Along a curve that never steps back, plain interpolation."""
    reach = np.maximum.accumulate(x, axis=1)
    out = np.full((len(x), len(grid)), np.nan)
    for r in range(len(x)):
        i = np.searchsorted(reach[r], grid, 'left')
        inside = i < x.shape[1]
        i = np.minimum(i, x.shape[1] - 1)
        before = np.maximum(i - 1, 0)
        x0, x1, y0, y1 = x[r, before], x[r, i], y[r, before], y[r, i]
        step = np.where(x1 > x0, (grid - x0) / np.where(x1 > x0, x1 - x0, 1), 1.0)
        out[r] = np.where(inside, np.where(i == 0, y[r, 0], y0 + step * (y1 - y0)), np.nan)
    return out


def interval(values, axis=0):
    """2.5 and 97.5 percentiles over resamples, NaN where no resampled curve reaches."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanpercentile(values, [2.5, 97.5], axis=axis)


def target_choices(task, rule):
    """For each target, the choice made on A: the most passes saved while keeping at least that share of A's correct
    answers at N."""
    meta, arrays = choices()
    full = meta['tasks'][task]['full_correct']
    correct = truncation_choices(task)['correct'] if rule == 'truncation' else arrays[f'{task}/{rule}/correct']
    return np.array([np.flatnonzero(100 * correct >= t * full)[-1] for t in TARGETS])


# --- the oracle ------------------------------------------------------------------------------------------------------

def oracle_options(grids, problems):
    """The oracle knows every pass's correctness. Per run, only two stops can be best: the first grid pass (most
    passes saved, its correctness there) or the first right pass (one correct answer). Starting from every run at its
    first grid pass, the most passes saved for each number of correct answers moves runs wrong there and right later
    to their first right pass, cheapest first: each move adds one correct answer."""
    problem, c0, s0, cost = [], [], [], []
    for g, p in zip(grids, problems, strict=True):
        right = ~g.wrong
        problem.append(p)
        c0.append(right[:, 0])
        s0.append(np.full(g.runs, g.N - g.passes[0]))
        cost.append(np.where(right.any(axis=1) & ~right[:, 0], g.passes[right.argmax(axis=1)] - g.passes[0], np.inf))
    problem, cost = np.concatenate(problem), np.concatenate(cost)
    movable = np.flatnonzero(np.isfinite(cost))
    order = movable[np.argsort(cost[movable], kind='stable')]
    return dict(problem=problem, c0=np.concatenate(c0).astype(np.float64), s0=np.concatenate(s0).astype(np.float64),
                moved_problem=problem[order], moved_cost=cost[order])


def oracle_steps(options, weights):
    """For problem weights (resamples, problems): correct answers and passes saved with every run at its first grid
    pass, and the cumulative correct answers added and passes spent by the moves, cheapest first, 0 included."""
    w = np.atleast_2d(weights).astype(np.float64)
    base_correct = w[:, options['problem']] @ options['c0']
    base_saved = w[:, options['problem']] @ options['s0']
    moved = w[:, options['moved_problem']]
    zero = np.zeros((len(w), 1))
    added = np.concatenate([zero, np.cumsum(moved, axis=1)], axis=1)
    spent = np.concatenate([zero, np.cumsum(moved * options['moved_cost'], axis=1)], axis=1)
    return base_correct, base_saved, added, spent


def oracle_points(base_correct, base_saved, added, spent):
    """(correct answers, passes saved) along the oracle's curve, in increasing passes saved: its most correct answers
    from no pass saved on, then the moves undone from the costliest, down to every run at its first grid pass."""
    correct = np.concatenate([(base_correct + added[:, -1])[:, None], (base_correct[:, None] + added)[:, ::-1]], axis=1)
    saved = np.concatenate([np.zeros((len(added), 1)), (base_saved[:, None] - spent)[:, ::-1]], axis=1)
    return correct, saved


def oracle_saved_at(base_correct, base_saved, added, spent, need):
    """The oracle's most passes saved with at least `need` correct answers (NaN when out of reach). The moves of one
    run's copies in a resample cost the same, so the passes spent are linear between steps."""
    out = np.empty(len(added))
    for r in range(len(added)):
        more = need[r] - base_correct[r]
        out[r] = np.nan if more > added[r, -1] else base_saved[r] - np.interp(max(more, 0), added[r], spent[r])
    return out


# --- per rule and test set -------------------------------------------------------------------------------------------

@cache
def summary(task, split, rule):
    """A rule's curve on a test set, with its band (2.5-97.5 percentiles of the resampled curves where they first
    reach each passes saved), its area above FLOOR and, at each target, its passes saved and accuracy preserved, each
    with its interval over the resamples. The oracle is read on the test set itself, at each target's share of its
    correct answers at N."""
    problems, draws = resampling(task, split)
    ends = problem_ends(task, split)
    point_ends = {key: value.sum(dtype=np.float64) for key, value in ends.items()}
    if rule == 'oracle':
        settings, _, _ = score_rows(task, split)
        options = oracle_options([g for g, _ in settings], problems)
    else:
        correct, saved = outcomes(task, split, rule)
        picks = target_choices(task, rule) + 1  # the curve starts at no pass saved

    def read(weights, block_ends):
        """x, y (resamples, points) and, at each target, passes saved and accuracy preserved (resamples, 2, targets)."""
        if rule == 'oracle':
            steps = oracle_steps(options, weights)
            c, s = oracle_points(*steps)
            x, y = 100 * s / block_ends['budget'][:, None], 100 * c / block_ends['full'][:, None]
            need = [np.ceil(t * block_ends['full'] / 100 - 1e-9) for t in TARGETS]
            at = np.stack([np.stack([100 * oracle_saved_at(*steps, n) / block_ends['budget'] for n in need], axis=1),
                           np.stack([100 * n / block_ends['full'] for n in need], axis=1)], axis=1)
            return x, y, at
        x, y = trace(weights @ correct.T, weights @ saved.T, block_ends)
        return x, y, np.stack([x[:, picks], y[:, picks]], axis=1)

    ones = np.ones((1, draws.shape[1]), dtype=np.float32)
    x, y, at = read(ones, {key: np.atleast_1d(v) for key, v in point_ends.items()})
    x, y, at = x[0], y[0], at[0]
    reached, areas, at_resampled = [], [], []
    for start in range(0, len(draws), BLOCK):
        block = draws[start:start + BLOCK]
        block_ends = {key: block.astype(np.float64) @ value for key, value in ends.items()}
        bx, by, bat = read(block, block_ends)
        if rule != 'oracle':  # the oracle is drawn without a band
            reached.append(first_reach(bx, by))
        areas.append(area_above(bx, by))
        at_resampled.append(bat)
    at_resampled, areas = np.concatenate(at_resampled), np.concatenate(areas)
    return dict(x=x, y=y, band=interval(np.concatenate(reached)) if reached else None,
                area=float(area_above(x, y)), area_interval=interval(areas), area_resampled=areas,
                saved=at[0], kept=at[1], saved_interval=interval(at_resampled[:, 0]),
                kept_interval=interval(at_resampled[:, 1]))


def zoom_start(curves, floor=99.0):
    """The lower panels' left edge: 10 points of passes saved before the first curve falls under 99% of the
    accuracy, rounded down to a multiple of 5."""
    first = min(x[np.argmax(y < floor)] if (y < floor).any() else 100.0 for x, y in curves)
    return max(0.0, 5 * np.floor((first - 10) / 5))


@cache
def area_on_A(task, rule):
    """A rule's area above FLOOR on A, in-sample: its staircase on A, from choices.npz or truncation_choices."""
    if rule == 'truncation':
        stair = truncation_choices(task)
        return area_of(stair['correct'], stair['saved'], ends_of(score_rows(task, 'A')[0]))
    return choices()[0]['tasks'][task]['area_on_A'][rule]


def chosen_on_A():
    """A table: per task and rule, the learned rules' area above FLOOR on A cross-validated over A's folds (the
    criterion of their heads, shown by chosen_heads), and every rule's area above FLOOR on A in sample, with, for the
    learned rules, the cross-validated area of stage 14's heads (the lowest CV log-loss per head) and its rank among
    the combinations. Until 2026-12-12 it also gave the heads chosen on A."""
    import pandas as pd

    meta, arrays = choices()
    table = {}
    for task in meta['tasks']:
        frozen = rp.frozen_heads(task)
        for rule in RULES:
            row = {'Cross-validated': '–', 'In sample': f'{area_on_A(task, rule):.1f}',
                   "Stage 14's heads, cross-validated": '–'}
            if rule in LEARNED:
                heads = LEARNED[rule]
                combinations, areas = arrays[f'{task}/{rule}/combinations'], arrays[f'{task}/{rule}/cv_areas']
                row['Cross-validated'] = f"{meta['tasks'][task]['cv_area_on_A'][rule]:.1f}"
                stage14 = np.array([[ROUTES.index(frozen[h]['route']), OPTIONS.index(frozen[h]['option'])]
                                    for h in heads])
                at = np.flatnonzero((combinations == stage14).all(axis=(1, 2)))[0]
                rank = 1 + int((areas > areas[at]).sum())
                row["Stage 14's heads, cross-validated"] = f'{areas[at]:.1f} (rank {rank} of {len(areas)})'
            table[rp.TASKS[task], LABELS[rule]] = row
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Task', 'Rule'])
    frame.columns = pd.MultiIndex.from_tuples(
        [*((f'Area above {FLOOR}% on A', c) for c in frame.columns[:2]), ('', frame.columns[2])])
    return frame.style.set_caption(
        f"Area above {FLOOR}% on A: cross-validated over A's 5 folds (learned rules: the criterion of their heads) and "
        f"in sample (all rules, their cutoffs chosen on all of A); for the learned rules also the cross-validated area "
        f"of stage 14's heads (lowest CV log-loss per head) and its rank")


def accuracy_preserved_against_passes_saved():
    """One figure: each test set's curves, the oracle and fixed truncation, the whole range above and below a zoom on
    accuracy preserved from 90%, with each rule's band."""
    tests = rp.TESTS
    fig, axes = plt.subplots(2, len(tests), figsize=(15, 8.4), layout='constrained', sharey='row')
    top = 100.0
    for (task, split), (full, zoom) in zip(tests, axes.T, strict=True):
        shown = {rule: summary(task, split, rule) for rule in ('oracle', *RULES)}
        for rule, s in shown.items():
            if s['band'] is not None:
                zoom.fill_between(GRID, *s['band'], color=STYLES[rule]['color'], alpha=0.12, linewidth=0)
            for ax in (full, zoom):
                ax.plot(s['x'], s['y'], **({'linewidth': 1.6} | STYLES[rule]))
        ranked = sorted(shown, key=lambda rule: -shown[rule]['area'])
        full.legend([Line2D([], [], **({'linewidth': 1.6} | STYLES[r])) for r in ranked],
                    [f'{shown[r]["area"]:.1f}  {LABELS[r]}' for r in ranked], loc='lower left',
                    title=f'Area above {FLOOR}%', title_fontsize=9, fontsize=8.5, handlelength=2.2)
        full.set_title(f'{rp.TASKS[task]} {split}', loc='left')
        full.set(xlim=(0, 100), xticks=np.arange(0, 101, 20))
        zoom.set(xlim=(zoom_start([(shown[m]['x'], shown[m]['y']) for m in MODELS]), 100))
        for ax in (full, zoom):
            ax.axhline(100, **rp.CHANCE)
            ax.axhline(FLOOR, **rp.CHANCE)
        top = max(top, *(shown[r]['y'].max() for r in RULES))
    oracle_top = max(summary(task, split, 'oracle')['y'].max() for task, split in tests)
    axes[0, 0].set(ylim=(-3, max(105, top + 3, oracle_top + 3)), yticks=np.arange(0, oracle_top + 3, 25))
    axes[1, 0].set(ylim=(90, max(101, np.ceil(top + 0.5))))
    fig.supxlabel('Passes saved (% of the full pass budget)', color=rp.INK2)
    fig.supylabel('Accuracy preserved (% of the correct answers at $N$)', color=rp.INK2)
    order = (*RULES, 'oracle')
    handles = [Line2D([], [], **({'linewidth': 1.6} | STYLES[r])) for r in order]
    fig.legend(handles, [LABELS[r] for r in order], loc='outside upper center', ncols=len(order),
               title=f'Accuracy preserved against passes saved on {TEST_TEXT}, heads and cutoffs chosen on A',
               title_fontproperties=rp.TITLE_FONT)
    plt.show()


def chosen_heads():
    """A table: the configuration (route and loss) of every head each learned rule reads, chosen on A, per task."""
    import pandas as pd
    from .W_F_report import LOSS_NAMES, NAMES

    meta, _ = choices()
    table = {}
    for task in meta['tasks']:
        for rule, heads in LEARNED.items():
            for head, (r, o) in zip(heads, chosen_combination(task, rule), strict=True):
                table.setdefault((LABELS[rule], HEAD_LABELS[head]), {})[rp.TASKS[task]] = (
                    f'{NAMES[ROUTES[r]]}, {LOSS_NAMES[OPTIONS[o]].lower()}')
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Rule', 'Head'])
    return frame.style.set_caption(f"Heads chosen on A: route and loss of each, the combination with the largest "
                                   f"area above {FLOOR}% cross-validated over A's 5 folds")


def cutoffs_at_targets():
    """A table: each learned rule's cutoffs chosen on A at the targets of passes_saved_at_targets, as bounds on the
    probabilities its flags read (cutoff_probabilities). A learned rule has one cutoff per flag for all settings."""
    import pandas as pd

    meta, arrays = choices()
    table = {}
    for task in meta['tasks']:
        for rule in LEARNED:
            cuts = [arrays[f'{task}/{rule}/{key}'][target_choices(task, rule)] for key in ('done_cut', 'doomed_cut')]
            if any((c != c[:, :1]).any() for c in cuts):
                raise ValueError(f'{task} {rule}: the cutoffs differ between settings')
            cuts = [c[:, 0] for c in cuts]
            for cut, label, bound in zip(cuts, STOPS_WHEN[rule], cutoff_probabilities(rule, *cuts)):
                table[rp.TASKS[task], LABELS[rule], label] = {
                    ('Target on A', f'{t}%'): 'off' if np.isposinf(cut[k]) else f'{bound[k]:.3g}'
                    for k, t in enumerate(TARGETS)}
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Task', 'Rule', 'Stops when'])
    return frame.style.set_caption('Cutoffs chosen on A for each target, on the probabilities the flags read: one '
                                   f'for all settings of a task, applied unchanged on {TEST_TEXT}; off: the flag never '
                                   'fires')


def passes_saved_at_targets():
    """A table: per test set and rule, the passes saved and accuracy preserved on the test set at the choice made on
    A for each target (the oracle: on the test set itself), and the area above FLOOR, with 95% intervals over the
    problem resamples."""
    import pandas as pd

    def cell(value, bounds, digits):
        return f'{value:.{digits}f} [{bounds[0]:.{digits}f}, {bounds[1]:.{digits}f}]'

    table = {}
    for task, split in rp.TESTS:
        for rule in ('oracle', *RULES):
            s = summary(task, split, rule)
            row = {}
            for k, t in enumerate(TARGETS):
                row[f'{t}%', 'Passes saved'] = cell(s['saved'][k], s['saved_interval'][:, k], 1)
                row[f'{t}%', 'Accuracy preserved'] = cell(s['kept'][k], s['kept_interval'][:, k], 2)
            row[f'Area above {FLOOR}%', ''] = cell(s['area'], s['area_interval'], 1)
            table[f'{rp.TASKS[task]} {split}', LABELS[rule]] = row
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=['Target on A', ''])
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Test set', 'Rule'])
    return frame.style.set_caption('Passes saved and accuracy preserved (%) on the test set at the heads and cutoffs '
                                   'chosen on A for each target, and the area above 95%, with 95% intervals over '
                                   'problem resamples')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Choose every rule on A into data/p2/settled_detection/choices.npz')
    parser.add_argument('--workers', type=int, default=1, help='processes for the learned rules\' combinations')
    main(parser.parse_args().workers)
