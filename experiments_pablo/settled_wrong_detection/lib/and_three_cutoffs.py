"""The AND rule with three cutoffs, chosen on A for the decisions report (2026-12-12, Pablo's request).

    Done:   p(W) < tau_1
    Doomed: p(W) > tau_2 and p(F) > tau_3

Until 2026-12-12 the AND rule had one doomed cutoff, min{p(W), p(F)} > 1 - tau_D (tau_2 = tau_3 = 1 - tau_D). Only
report.ipynb used the three cutoffs, and since 2026-12-13 only report.py's views do: the decisions report,
models_report.ipynb, reads the reset report's most accurate cutoffs. Stage 15's per-action cutoffs (data/p2/stage15/), the keep-answer cutoffs of
2026-12-07 (data/p2/stage15_accuracy/, read by the reset report and the heads report) and part 1's reference keep the
one doomed cutoff.

Heads and scores: the AND way's heads frozen at stage 15 (p2_decisions), with A's out-of-fold logits u_W and u_F from
stage 13's oof.npz, as p2_accuracy uses them. Done fires when -u_W > c_1, doomed when u_W > c_2 and u_F > c_3, that
is when min(u_W - c_2, u_F - c_3) > 0 (doomed_score(), the doomed score of the replays, with cutoff 0). In
probabilities tau_1 = sigma(-c_1), tau_2 = sigma(c_2), tau_3 = sigma(c_3).

Criterion: the decisions report's, p2_accuracy.CRITERION: keep the answer at the first done or doomed flag (done wins
a tie), minimize the net correct answers lost on A with at most floor(runs / 100) of them in every setting, then save
the most passes.

The search is exact. For a fixed c_3, doomed is one score, u_W where u_F > c_3 and -inf elsewhere, so p2_cutoffs'
exact pair search (accuracy_candidates, best_accuracy_pair) gives the best c_1 and c_2. A run's correctness at its
stop changes with c_3 only when, at a pass where W changes next, the largest u_F among that pass and the earlier ones
with u_W > c_2 crosses c_3. For every c_2 that value is the u_F of a point of those passes that no other point beats
on both u_W and u_F (front_values()). c_3 takes each such value, exactly (a point at c_3 does not fire), and -inf
(doomed reads p(W) alone): between two of them every run's correctness at its stop is the same for every c_1 and c_2,
and the looser c_3 only moves stops earlier, so it saves at least as many passes. Ties: the first c_3 from strict to
loose, and best_accuracy_pair's order for c_1 and c_2. Then tighten(): the strictest cutoffs with the same early
stops and actions.

Grids: replay_rules.RunGrid with done_scores = -u_W and doomed_scores = u_F, the F head's logits (and_grids());
rule_grid() gives the grid of the replay, whose doomed scores are doomed_score().

Run from the repo root (a few minutes on one login CPU); it refuses to overwrite its output:
    .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.and_three_cutoffs
"""

import json
from dataclasses import replace
from functools import cache

import numpy as np
from scipy.special import expit

from .p2_accuracy import ACCURACY_THRESHOLDS, CRITERION
from .p2_cutoffs import (DONE_RATE, accuracy_candidates, best_accuracy_pair, limit, replay_actions)
from .p2_decisions import THRESHOLDS, grids_of, selected_outputs
from .p2_heads import STAGE13, read_stage13
from .p2_rows import P2, sha256, write_json
from .replay_rules import first_hit


AND_THRESHOLDS = P2 / 'and_three_cutoffs' / 'thresholds.json'
RULE = dict(done='p(W) < tau_1', doomed='p(W) > tau_2 and p(F) > tau_3',
            scores='done -u_W > c_1; doomed min(u_W - c_2, u_F - c_3) > 0; tau_1 = sigma(-c_1), tau_2 = sigma(c_2), '
                   'tau_3 = sigma(c_3)',
            until_2026_12_12='doomed min{p(W), p(F)} > 1 - tau_D, one doomed cutoff')


def doomed_score(u_W, u_F, c_2, c_3):
    """Doomed fires where this is above 0: u_W > c_2 and u_F > c_3 (exact in floating point, also at c = +-inf)."""
    return np.minimum(u_W - c_2, u_F - c_3)


def and_grids(index, W, F, weight, u_W, u_F):
    """The settings' grids of A, B or C: done_scores -u_W and doomed_scores u_F."""
    return list(grids_of(index, W, F, weight, -np.asarray(u_W, dtype=np.float64), np.asarray(u_F, dtype=np.float64)))


def rule_grid(grid, cuts):
    """The grid to replay at cuts = (c_1, c_2, c_3) with cutoffs (c_1, 0)."""
    _, c_2, c_3 = cuts
    return replace(grid, doomed_scores=doomed_score(-grid.done_scores, grid.doomed_scores, c_2, c_3))


def masked(grid, c_3):
    """The grid whose doomed score is u_W where u_F > c_3, and -inf elsewhere: doomed at c_2 for this c_3."""
    return replace(grid, doomed_scores=np.where(grid.doomed_scores > c_3, -grid.done_scores, -np.inf))


def front_values(w, f):
    """Every value of max{f_j : w_j > c} as c falls: f's record highs over the points in decreasing w (rising)."""
    order = np.lexsort((-f, -w))
    w, f = w[order], f[order]
    f = f[np.r_[True, w[1:] != w[:-1]]]  # tied w enter together: the first has their highest f
    return f[np.r_[True, f[1:] > np.maximum.accumulate(f)[:-1]]]


def c3_candidates(grids):
    """c_3's candidates from strict to loose: every front value at a pass where W changes next, then -inf."""
    values = []
    for grid in grids:
        u_W, u_F = -grid.done_scores, grid.doomed_scores
        for run, k in zip(*np.nonzero(grid.wrong[:, :-1] != grid.wrong[:, 1:])):
            values.append(front_values(u_W[run, :k + 1], u_F[run, :k + 1]))
    values = np.unique(np.concatenate(values)) if values else np.empty(0)
    return np.r_[values[::-1], -np.inf]


def search(grids, rate=DONE_RATE):
    """The best (c_1, c_2, c_3) before tighten(): (cuts, passes saved, net correct answers lost)."""
    grids = tuple(grids)
    done = accuracy_candidates(grids, 'done_scores')
    best = None
    for c_3 in c3_candidates(grids):
        here = [masked(grid, c_3) for grid in grids]
        (c_1, c_2), saved, lost = best_accuracy_pair(here, done, accuracy_candidates(here, 'doomed_scores'), rate)
        if best is None or (lost, -saved) < (best[2], -best[1]):
            best = ((c_1, c_2, float(c_3)), saved, lost)
    return best


def tighten(grids, cuts):
    """The strictest cutoffs with the same early stops (before the last grid pass) and their actions."""
    c_1, _, _ = cuts
    lowest = np.full(3, np.inf)  # the lowest -u_W at done's early stops, and u_W and u_F at doomed's
    used = np.zeros(2, dtype=bool)
    for grid in grids:
        done = first_hit(grid.done_scores, c_1)
        doomed = first_hit(rule_grid(grid, cuts).doomed_scores, 0.0)
        last = len(grid.passes) - 1
        use_done = (done <= doomed) & (done < last)
        use_doomed = (doomed < done) & (doomed < last)
        runs = np.arange(grid.runs)
        at_doomed = runs[use_doomed], doomed[use_doomed]
        u_W = -grid.done_scores
        lowest = np.minimum(lowest, [grid.done_scores[runs[use_done], done[use_done]].min(initial=np.inf),
                                     u_W[at_doomed].min(initial=np.inf),
                                     grid.doomed_scores[at_doomed].min(initial=np.inf)])
        used |= [use_done.any(), use_doomed.any()]
    below = [float(np.nextafter(value, -np.inf)) for value in lowest]
    return (below[0] if used[0] else np.inf, *(below[1:] if used[1] else (np.inf, np.inf)))


def describe(cuts):
    """The cutoffs in the probabilities' units; None for a rule that never fires."""
    c_1, c_2, c_3 = cuts
    off = not np.isfinite(c_2) and c_2 > 0
    return dict(tau_1=float(expit(-c_1)) if np.isfinite(c_1) else None,
                tau_2=None if off else float(expit(c_2)), tau_3=None if off else float(expit(c_3)))


def score_cutoffs(entry):
    """(c_1, c_2, c_3) of a saved entry, with inf for a rule that never fires."""
    return tuple(np.inf if c is None else c for c in entry['score_cutoffs'])


def choose(grids, rate=DONE_RATE):
    """The tightened cutoffs and their replay of every setting, checked against the search and the cap."""
    grids = tuple(grids)
    cuts, saved, lost = search(grids, rate)
    cuts = tighten(grids, cuts)
    replay = [replay_actions(rule_grid(grid, cuts), cuts[0], 0.0) for grid in grids]
    net = [row['full_correct'] - row['replay_correct'] for row in replay]
    if (sum(row['passes_saved'] for row in replay), sum(net)) != (saved, lost):
        raise RuntimeError('the three-cutoff search disagrees with the first-stop replay')
    if any(n > limit(grid.runs, rate) for n, grid in zip(net, grids, strict=True)):
        raise RuntimeError("the chosen cutoffs exceed a setting's cap on A")
    return cuts, replay


def a_totals(replay):
    budget = sum(row['budgeted_passes'] for row in replay)
    return dict(passes_saved=sum(row['passes_saved'] for row in replay) / budget,
                net_lost=sum(row['full_correct'] - row['replay_correct'] for row in replay),
                doomed_flags=sum(row['doomed']['flags'] for row in replay),
                done_flags=sum(row['done']['flags'] for row in replay))


def main():
    if AND_THRESHOLDS.exists():
        raise SystemExit(f'{AND_THRESHOLDS} exists: the three cutoffs were chosen already')
    frozen = json.loads(THRESHOLDS.read_text())
    previous = json.loads(ACCURACY_THRESHOLDS.read_text())
    if previous['stage15_sha256'] != sha256(THRESHOLDS) or previous['criterion'] != CRITERION:
        raise ValueError(f'{ACCURACY_THRESHOLDS}: chosen for other stage 15 heads or another criterion')
    tasks = {}
    for task, entry in frozen.items():
        if sha256(STAGE13 / task / 'oof.npz') != entry['stage13_sha256']['oof.npz']:
            raise ValueError(f'{task}: out-of-fold scores differ from stage 15')
        _, oof = read_stage13(task)
        heads = {head: choice for way in entry['ways'].values() for head, choice in way['heads'].items()}
        if any(heads[head] != choice for head, choice in entry['ways']['and']['heads'].items()):
            raise ValueError(f'{task}: two ways use other configurations of a head')
        outputs = selected_outputs(oof, heads)
        index = {key: oof[key] for key in ('problem_id', 'pass_s', 'N', 'T')}
        grids = and_grids(index, oof['W'], oof['F'], oof['weight'], outputs['W'][:, 0], outputs['F'][:, 0])
        cuts, replay = choose(grids)
        old = previous['tasks'][task]['ways']['and']
        tasks[task] = dict(heads={head: heads[head] for head in ('W', 'F')},
                           score_cutoffs=[None if np.isposinf(c) else c for c in cuts], **describe(cuts),
                           c3_candidates=len(c3_candidates(grids)), replay_A=replay,
                           one_doomed_cutoff=dict(tau_W=old['tau_W'], tau_D=old['tau_D'],
                                                  score_cutoffs=old['score_cutoffs'], **a_totals(old['replay_A'])))
        new, before = a_totals(replay), tasks[task]['one_doomed_cutoff']
        print(f'{task}: tau_1 {tasks[task]["tau_1"]}, tau_2 {tasks[task]["tau_2"]}, tau_3 {tasks[task]["tau_3"]}; '
              f'{new["passes_saved"]:.4%} of passes saved on A (one doomed cutoff: {before["passes_saved"]:.4%}), '
              f'{new["net_lost"]:+d} net correct answers lost ({before["net_lost"]:+d}), doomed flags '
              f'{new["doomed_flags"]} ({before["doomed_flags"]})', flush=True)
    write_json(AND_THRESHOLDS, dict(request='2026-12-12, Pablo: the AND rule with three cutoffs, re-chosen on A for '
                                            'report.ipynb only', rule=RULE, criterion=CRITERION,
                                    stage15_sha256=sha256(THRESHOLDS), stage15_accuracy_sha256=sha256(ACCURACY_THRESHOLDS),
                                    stage13_sha256={task: entry['stage13_sha256']['oof.npz']
                                                    for task, entry in frozen.items()},
                                    tasks=tasks))
    print(f'Wrote {AND_THRESHOLDS} ({sha256(AND_THRESHOLDS)})', flush=True)


@cache
def and_policies():
    """The saved three-cutoff AND rule of every task, checked against stage 15's heads and the criterion."""
    data = json.loads(AND_THRESHOLDS.read_text())
    if data['stage15_sha256'] != sha256(THRESHOLDS) or data['criterion'] != CRITERION:
        raise ValueError(f'{AND_THRESHOLDS}: cutoffs do not match the chosen heads or replay criterion')
    return data['tasks']


if __name__ == '__main__':
    main()
