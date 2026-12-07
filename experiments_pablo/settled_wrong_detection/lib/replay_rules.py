"""Replay the done and doomed rules on the recorded pass grid."""

from dataclasses import dataclass

import numpy as np

from .features import pass_grid


@dataclass
class RunGrid:
    N: int
    T: float
    passes: np.ndarray
    wrong: np.ndarray
    done_scores: np.ndarray
    doomed_scores: np.ndarray

    @property
    def runs(self):
        return len(self.wrong)

    @property
    def ends_wrong(self):
        return self.wrong[:, -1]


def group_runs(index, y, logits, weight):
    """Group rows by setting and reshape them to (run, grid pass)."""
    if logits.shape != y.shape or len(y) != len(weight) or not np.isfinite(logits).all():
        raise ValueError('invalid head predictions')
    settings = sorted(set(zip(index['N'], index['T'], strict=True)))
    for N, T in settings:
        rows = (index['N'] == N) & (index['T'] == T)
        passes = pass_grid(N)
        shape = (-1, len(passes))
        ids = index['problem_id'][rows].reshape(shape)
        wrong = y[rows, 0].reshape(shape).astype(bool)
        final = y[rows, 1].reshape(shape)
        if (not np.all(index['pass_s'][rows].reshape(shape) == passes)
                or not np.all(ids == ids[:, :1]) or len(np.unique(ids[:, 0])) != len(ids)
                or not np.all(final == wrong[:, -1:])
                or not np.allclose(weight[rows], 1 / len(passes))):
            raise ValueError(f'invalid grid rows for N={N}, T={T:g}')
        z = logits[rows]
        yield RunGrid(int(N), float(T), passes, wrong, -z[:, 0].reshape(shape), z.min(axis=1).reshape(shape))


def first_hit(scores, cutoff):
    hits = scores > cutoff
    first = hits.argmax(axis=1)
    return np.where(hits.any(axis=1), first, scores.shape[1])


def replay(grid, done_cut, doomed_cut):
    done = first_hit(grid.done_scores, done_cut)
    doomed = first_hit(grid.doomed_scores, doomed_cut)
    last = len(grid.passes) - 1
    stop = np.minimum(np.minimum(done, doomed), last)
    done_fires = (done <= doomed) & (done <= last)
    doomed_fires = doomed < done
    wrong = grid.wrong[np.arange(grid.runs), stop]
    passes_saved = grid.N - grid.passes[stop]

    def branch(fires, error):
        return dict(flags=int(fires.sum()), false_positives=int((fires & error).sum()),
                    early=int((fires & (passes_saved > 0)).sum()), passes_saved=int(passes_saved[fires].sum()))

    return dict(N=grid.N, T=grid.T, runs=grid.runs, budgeted_passes=grid.runs * grid.N,
                passes_saved=int(passes_saved.sum()), full_correct=int((~grid.ends_wrong).sum()),
                replay_correct=int((~wrong).sum()), correct_gained=int((~wrong & grid.ends_wrong).sum()),
                correct_lost=int((wrong & ~grid.ends_wrong).sum()),
                done=branch(done_fires, wrong), doomed=branch(doomed_fires, ~wrong | ~grid.ends_wrong))


def record_highs(scores):
    """The only scores whose inclusion can move a run's first hit earlier."""
    records = np.ones(scores.shape, dtype=bool)
    records[:, 1:] = scores[:, 1:] > np.maximum.accumulate(scores[:, :-1], axis=1)
    return np.nonzero(records)


def sweep_done_tradeoff(grids, doomed_cut=np.inf):
    """Sweep done from strict to loose with doomed fixed, keeping the answer at the first flag.

    Return cutoffs, total passes saved and net correct answers lost, relative to running every problem to N.
    A stop on a correct answer that would end wrong contributes -1 to the net loss.
    """
    scores, saved, lost = [], [], []
    initial_saved = initial_lost = 0
    for grid in grids:
        run, stop = record_highs(grid.done_scores)
        last = len(grid.passes) - 1
        doomed = np.minimum(first_hit(grid.doomed_scores, doomed_cut), last)
        initial_saved += (grid.N - grid.passes[doomed]).sum()
        initial_lost += grid.wrong[np.arange(grid.runs), doomed].sum() - grid.ends_wrong.sum()
        # Before this score is included, done's first hit is its next record high, or N.
        previous = np.full_like(stop, last)
        previous[:-1] = np.where(run[1:] == run[:-1], stop[1:], last)
        score = grid.done_scores[run, stop]
        stop = np.minimum(stop, doomed[run])
        previous = np.minimum(previous, doomed[run])
        enabled = score > -np.inf
        scores.append(score[enabled])
        saved.append((grid.passes[previous] - grid.passes[stop])[enabled])
        lost.append((grid.wrong[run, stop].astype(int) - grid.wrong[run, previous])[enabled])

    values, inverse = np.unique(np.concatenate(scores), return_inverse=True)
    cutoffs = np.r_[np.inf, np.nextafter(values[::-1], -np.inf)]
    step = len(values) - inverse  # tied scores become eligible together, across all settings
    passes_saved = np.zeros(len(cutoffs), dtype=np.int64)
    net_lost = np.zeros_like(passes_saved)
    np.add.at(passes_saved, step, np.concatenate(saved))
    np.add.at(net_lost, step, np.concatenate(lost))
    return cutoffs, initial_saved + passes_saved.cumsum(), initial_lost + net_lost.cumsum()


def choose_thresholds(grids):
    """Sweep all distinct first hits for both rules, including a disabled rule.

    For a fixed done cutoff, start with the done rule alone. As the doomed cutoff
    relaxes, a new record high can move that run's doomed stop earlier. Use the
    change in its first stop and error counts to score every cutoff by prefix sum.
    """
    grids = tuple(grids)
    done_scores = np.unique(np.concatenate([g.done_scores[record_highs(g.done_scores)] for g in grids]))
    doomed_records = [record_highs(g.doomed_scores) for g in grids]
    doomed_scores = np.unique(np.concatenate([g.doomed_scores[where]
                                             for g, where in zip(grids, doomed_records, strict=True)]))
    done_cuts = np.r_[np.inf, np.nextafter(done_scores[::-1], -np.inf)]
    doomed_cuts = np.r_[np.inf, np.nextafter(doomed_scores[::-1], -np.inf)]

    events = []
    for grid, (run, new) in zip(grids, doomed_records, strict=True):
        never = len(grid.passes)
        # The previous hit in cutoff order is the next record in pass order, if any.
        old = np.r_[new[1:], never]
        old[np.r_[run[1:] != run[:-1], True]] = never
        wrong = grid.wrong & grid.ends_wrong[:, None]
        old_error = (old < never) & ~wrong[run, np.minimum(old, never - 1)]
        new_error = ~wrong[run, new]
        rank = len(doomed_scores) - np.searchsorted(doomed_scores, grid.doomed_scores[run, new])
        # Both a hit at N and a run with no hit spend N passes.
        events.append((run, old, new, old_error, new_error, rank, np.r_[grid.passes, grid.N]))

    best = (-1, 0)
    for done_cut in done_cuts:
        feasible = np.ones(len(doomed_cuts), dtype=bool)
        saved = np.zeros(len(doomed_cuts))
        errors = np.zeros(len(doomed_cuts))
        for grid, (run, old, new, old_error, new_error, rank, cost) in zip(grids, events, strict=True):
            done = first_hit(grid.done_scores, done_cut)
            bad_done = (done < len(grid.passes)) & grid.wrong[np.arange(grid.runs), np.minimum(done, len(grid.passes) - 1)]
            old_wins, new_wins = old < done[run], new < done[run]

            def prefix(delta):
                return np.bincount(rank, weights=delta, minlength=len(doomed_cuts)).cumsum()

            done_errors = bad_done.sum() - prefix(new_wins & ~old_wins & bad_done[run])
            doomed_errors = prefix((new_wins & new_error).astype(int) - (old_wins & old_error))
            feasible &= (done_errors <= grid.runs // 100) & (doomed_errors <= grid.runs // 100)
            if not feasible.any():
                break

            saved += (grid.N - cost[done]).sum() + prefix(cost[np.minimum(old, done[run])]
                                                         - cost[np.minimum(new, done[run])])
            errors += done_errors + doomed_errors
        else:
            most_saved = saved[feasible].max()
            ties = np.flatnonzero(feasible & (saved == most_saved))
            k = ties[np.argmin(errors[ties])]
            key = (int(saved[k]), -int(errors[k]))
            if key > best:
                best, cuts = key, (float(done_cut), float(doomed_cuts[k]))

    results = [replay(g, *cuts) for g in grids]
    branches = [r[rule] for r in results for rule in ('done', 'doomed')]
    if (sum(r['passes_saved'] for r in results), -sum(b['false_positives'] for b in branches)) != best:
        raise RuntimeError('threshold sweep disagrees with first-stop replay')
    if any(r[rule]['false_positives'] > r['runs'] // 100 for r in results for rule in ('done', 'doomed')):
        raise RuntimeError('chosen thresholds exceed a setting\'s false-positive limit')
    return cuts, results
