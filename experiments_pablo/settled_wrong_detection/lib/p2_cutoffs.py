"""Part 2, stage 15: the per-action cutoffs (Pablo's criterion of 2026-12-07), and the replay of runs by case.

Each grid row of a run is in one of the 3 cases: right now (W = 0), wrong now and ends wrong (W = 1, F = 1), or wrong
now and ends right (W = 1, F = 0). Each run gets one action, its first decision on the pass grid: done, doomed, or
continue to N. Done wins a pass where both rules fire; a flag at the last pass saves no pass but still counts, as in
replay_rules.replay. The two cutoffs of a way or baseline are chosen one action at a time, on A:

1. Done alone, with doomed a no-op (a run continues unless done stops it): the cutoff that saves the most passes with,
   in every setting of P runs, at most floor(P / 100) runs stopped while wrong now and ending right. A done stop while
   wrong now and ending wrong loses no answer, so it is not counted.
2. Doomed, with that done cutoff fixed: the cutoff that saves the most passes, done and doomed together, with, in every
   setting, at most floor(P / 10) runs flagged while right now or wrong now and ending right, both kinds alike.

Ties go to fewer false decisions (done's in step 1, done's and doomed's together in step 2), then to the stricter
cutoff. Loosening a cutoff never lowers the passes saved, but it can lower or raise the false decisions, so every
candidate is scored: the record highs of each run's scores, as in replay_rules.choose_thresholds, in one pass over
them per step. Part 1's joint search (replay_rules.choose_thresholds, at most 1% false decisions of each kind, with
done false whenever wrong now) chose stage 15's cutoffs on 2026-12-06; those are kept in data/p2/stage15_joint/.
"""

import numpy as np

from .replay_rules import first_hit, record_highs


CASES = ('right_now', 'wrong_ends_wrong', 'wrong_ends_right')
FALSE_CASES = dict(done=(2,), doomed=(0, 2))  # the cases in which each action is a false decision
DONE_RATE = (1, 100)     # done: at most floor(1% of a setting's runs) false stops
DOOMED_RATE = (10, 100)  # doomed: at most floor(10% of a setting's runs) false flags
RATES = (DONE_RATE, DOOMED_RATE)
CRITERION = dict(
    done='chosen alone, doomed a no-op: the most passes saved with at most floor(runs / 100) runs per setting stopped '
         'while wrong now and ending right (a stop while wrong now and ending wrong is not counted)',
    doomed='chosen with the done cutoff fixed, done winning a tie: the most passes saved by both with at most '
           'floor(runs / 10) runs per setting flagged while right now or wrong now and ending right',
    ties='fewer false decisions, then the stricter cutoff',
    false_positives='per action: done stops while wrong now and ending right; doomed flags while right now or wrong '
                    'now and ending right',
)


def limit(runs, rate):
    """floor(rate * runs), in integers: the most false decisions a rule may make in a setting of `runs` runs."""
    return runs * rate[0] // rate[1]


def cases_at(grid, k):
    """Each run's case at grid pass index k[run]: 0 right now, 1 wrong now and ends wrong, 2 wrong now and ends right."""
    wrong = grid.wrong[np.arange(grid.runs), k]
    return np.where(wrong, np.where(grid.ends_wrong, 1, 2), 0)


def replay_actions(grid, done_cut, doomed_cut, rates=RATES):
    """Each run's action at the cutoffs, counted by the run's case at its stop, with replay_rules.replay's totals.

    false_positives follows this criterion (FALSE_CASES); part 1's false done stops are wrong_ends_wrong plus
    wrong_ends_right. 'continue' counts the runs that reach N with no flag, by how they end.
    """
    done = first_hit(grid.done_scores, done_cut)
    doomed = first_hit(grid.doomed_scores, doomed_cut)
    last = len(grid.passes) - 1
    stop = np.minimum(np.minimum(done, doomed), last)
    fires = dict(done=(done <= doomed) & (done <= last), doomed=doomed < done)
    case = cases_at(grid, stop)
    saved = grid.N - grid.passes[stop]
    wrong = case > 0
    out = dict(N=grid.N, T=grid.T, runs=grid.runs, budgeted_passes=grid.runs * grid.N,
               passes_saved=int(saved.sum()), full_correct=int((~grid.ends_wrong).sum()),
               replay_correct=int((~wrong).sum()), correct_gained=int((~wrong & grid.ends_wrong).sum()),
               correct_lost=int((wrong & ~grid.ends_wrong).sum()),
               limits=dict(done=limit(grid.runs, rates[0]), doomed=limit(grid.runs, rates[1])))
    for action, hit in fires.items():
        counts = np.bincount(case[hit], minlength=3)
        out[action] = dict(flags=int(hit.sum()), early=int((hit & (saved > 0)).sum()),
                           passes_saved=int(saved[hit].sum()), **{c: int(n) for c, n in zip(CASES, counts)},
                           false_positives=int(counts[list(FALSE_CASES[action])].sum()))
    going = ~fires['done'] & ~fires['doomed']
    out['continue'] = dict(runs=int(going.sum()), ends_right=int((going & ~grid.ends_wrong).sum()),
                           ends_wrong=int((going & grid.ends_wrong).sum()))
    return out


def _events(scores):
    """Each run's record highs, the scores at which its first hit moves as the cutoff loosens past them.

    Returns (run, new first hit, old first hit, score): the old hit is the run's next record in pass order, or no hit
    (the number of grid passes) after its last record. A score of -inf is never above a cutoff, so it is left out.
    """
    if np.isnan(scores).any():
        raise ValueError('a score is NaN')
    run, new = record_highs(scores)
    never = scores.shape[1]
    old = np.r_[new[1:], never]
    old[np.r_[run[1:] != run[:-1], True]] = never
    value = scores[run, new]
    keep = value > -np.inf
    return run[keep], new[keep], old[keep], value[keep]


def _candidates(grids, attr):
    """Every grid's events, each event's rank (the first candidate at which it is in) and the candidate cutoffs, from
    strict to loose: inf (the rule never fires), then just below each distinct record high."""
    events = [_events(getattr(g, attr)) for g in grids]
    values = np.unique(np.concatenate([e[3] for e in events]))
    cuts = np.r_[np.inf, np.nextafter(values[::-1], -np.inf)]
    ranks = [len(values) - np.searchsorted(values, e[3]) for e in events]
    return events, ranks, cuts


def _prefix(rank, delta, size):
    return np.bincount(rank, weights=delta, minlength=size).cumsum()


def sweep_done(grids, rate=DONE_RATE):
    """Done alone at every candidate cutoff: (cuts, passes saved, false done stops, within the limit everywhere)."""
    events, ranks, cuts = _candidates(grids, 'done_scores')
    saved, false, feasible = np.zeros(len(cuts)), np.zeros(len(cuts)), np.ones(len(cuts), dtype=bool)
    for grid, (run, new, old, _), rank in zip(grids, events, ranks, strict=True):
        cost = np.r_[grid.passes, grid.N]  # the passes a run spends when it stops at each grid pass, or never stops
        bad = np.c_[grid.wrong & ~grid.ends_wrong[:, None], np.zeros(grid.runs, dtype=bool)]
        errors = _prefix(rank, bad[run, new].astype(np.int64) - bad[run, old], len(cuts))
        saved += _prefix(rank, cost[old] - cost[new], len(cuts))
        false += errors
        feasible &= errors <= limit(grid.runs, rate)
    return cuts, saved, false, feasible


def sweep_doomed(grids, done_cut, rate=DOOMED_RATE):
    """Doomed at every candidate cutoff, done fixed at done_cut and winning a tie: (cuts, passes saved by both, false
    done and doomed decisions together, doomed within its limit everywhere).

    As the doomed cutoff loosens, a run's doomed hit moves to an earlier record high; it takes the run when it comes
    before the run's done stop, which then no longer counts, as in replay_rules.choose_thresholds.
    """
    events, ranks, cuts = _candidates(grids, 'doomed_scores')
    saved, false, feasible = np.zeros(len(cuts)), np.zeros(len(cuts)), np.ones(len(cuts), dtype=bool)
    for grid, (run, new, old, _), rank in zip(grids, events, ranks, strict=True):
        never = len(grid.passes)
        cost = np.r_[grid.passes, grid.N]
        done = first_hit(grid.done_scores, done_cut)
        bad_done = ((done < never) & grid.wrong[np.arange(grid.runs), np.minimum(done, never - 1)]
                    & ~grid.ends_wrong)
        bad_doomed = np.c_[~(grid.wrong & grid.ends_wrong[:, None]), np.zeros(grid.runs, dtype=bool)]
        new_wins, old_wins = new < done[run], old < done[run]
        doomed_errors = _prefix(rank, (new_wins & bad_doomed[run, new]).astype(np.int64)
                                - (old_wins & bad_doomed[run, old]), len(cuts))
        done_errors = bad_done.sum() - _prefix(rank, (new_wins & ~old_wins & bad_done[run]).astype(np.int64),
                                               len(cuts))
        saved += (grid.N - cost[done]).sum() + _prefix(rank, cost[np.minimum(old, done[run])]
                                                       - cost[np.minimum(new, done[run])], len(cuts))
        false += done_errors + doomed_errors
        feasible &= doomed_errors <= limit(grid.runs, rate)
    return cuts, saved, false, feasible


def _best(cuts, saved, false, feasible):
    """(cut, passes saved, false decisions) of the most passes saved within the limits; ties to fewer false
    decisions, then to the stricter cutoff. The first candidate, a rule that never fires, is always within them."""
    most = saved[feasible].max()
    ties = np.flatnonzero(feasible & (saved == most))
    k = ties[np.argmin(false[ties])]
    return float(cuts[k]), int(saved[k]), int(false[k])


def best_done(grids, rate=DONE_RATE):
    """Step 1, done alone: (cut, passes saved, false done stops)."""
    return _best(*sweep_done(tuple(grids), rate))


def best_doomed(grids, done_cut, rate=DOOMED_RATE):
    """Step 2, doomed with done fixed: (cut, passes saved by both, false done and doomed decisions)."""
    return _best(*sweep_doomed(tuple(grids), done_cut, rate))


def choose_per_action(grids, rates=RATES):
    """Both cutoffs by the per-action criterion, with the replay of every setting at them and at done alone.

    Returns ((done cut, doomed cut), replays, replays of done alone). Each step's search is checked against the
    replay, and both limits in every setting.
    """
    grids = tuple(grids)
    done_cut, saved, false = best_done(grids, rates[0])
    alone = [replay_actions(g, done_cut, np.inf, rates) for g in grids]
    if (sum(r['passes_saved'] for r in alone), sum(r['done']['false_positives'] for r in alone)) != (saved, false):
        raise RuntimeError('the done search disagrees with its replay')
    doomed_cut, saved, false = best_doomed(grids, done_cut, rates[1])
    results = [replay_actions(g, done_cut, doomed_cut, rates) for g in grids]
    if (sum(r['passes_saved'] for r in results),
            sum(r[a]['false_positives'] for r in results for a in ('done', 'doomed'))) != (saved, false):
        raise RuntimeError('the doomed search disagrees with its replay')
    if (any(r['done']['false_positives'] > r['limits']['done'] for r in alone)
            or any(r[a]['false_positives'] > r['limits'][a] for r in results for a in ('done', 'doomed'))):
        raise RuntimeError("chosen cutoffs exceed a setting's limit")
    return (done_cut, doomed_cut), results, alone
