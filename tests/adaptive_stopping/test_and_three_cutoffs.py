"""CPU checks of the AND rule with three cutoffs (and_three_cutoffs) on generated runs: its doomed score, the front
values against every cutoff, the exact search and tighten() against every triple of cutoffs, a case that needs
tau_2 != tau_3, and the cutoffs in the probabilities' units."""

from itertools import product
import unittest

import numpy as np
from scipy.special import expit

from law_refinement.adaptive_stopping import and_three_cutoffs as a3, p2_cutoffs as cut
from law_refinement.adaptive_stopping.replay_rules import RunGrid, first_hit, replay


def cutoff_axis(values, with_minus_inf=False):
    """Every distinct decision of one cutoff on these values: inf (never), just below each distinct value, -inf."""
    values = np.unique(values[np.isfinite(values)])
    return [np.inf, *np.nextafter(values, -np.inf), *([-np.inf] if with_minus_inf else [])]


def early_actions(grid, cuts):
    """Each run's stop and action (0 done, 1 doomed) when it stops before the last grid pass, else (last, -1)."""
    done = first_hit(grid.done_scores, cuts[0])
    doomed = first_hit(a3.rule_grid(grid, cuts).doomed_scores, 0.0)
    last = len(grid.passes) - 1
    stop = np.minimum(np.minimum(done, doomed), last)
    action = np.where(stop == last, -1, np.where(done <= doomed, 0, 1))
    return np.where(action < 0, last, stop), action


class ScoreTests(unittest.TestCase):
    def test_doomed_score_is_both_comparisons(self):
        rng = np.random.default_rng(1)
        u_W, u_F = rng.integers(-3, 4, (2, 400)).astype(float)
        u_W[:4] = [np.nextafter(1.0, 2.0), 1.0, np.nextafter(1.0, 0.0), 1e-300]
        u_F[:4] = [1e-300, np.nextafter(0.0, 1.0), 0.0, -1e-300]
        cutoffs = [-np.inf, -1.0, 0.0, 1e-300, np.nextafter(1.0, 0.0), 1.0, np.inf]
        for c_2, c_3 in product(cutoffs, repeat=2):
            np.testing.assert_array_equal(a3.doomed_score(u_W, u_F, c_2, c_3) > 0, (u_W > c_2) & (u_F > c_3))

    def test_one_doomed_cutoff_is_the_old_rule(self):
        rng = np.random.default_rng(2)
        u_W, u_F = rng.normal(size=(2, 500))
        for c in (-0.5, 0.0, 1.3):
            np.testing.assert_array_equal(a3.doomed_score(u_W, u_F, c, c) > 0, np.minimum(u_W, u_F) > c)

    def test_front_values_are_every_maximum(self):
        rng = np.random.default_rng(3)
        for _ in range(300):
            w, f = rng.integers(-3, 4, (2, rng.integers(1, 9))).astype(float)
            expected = {f[w > c].max() for c in np.r_[w - 0.5, w + 0.5] if np.any(w > c)}
            self.assertEqual(sorted(a3.front_values(w, f).tolist()), sorted(expected))
            self.assertEqual(len(a3.front_values(w, f)), len(expected))

    def test_probability_units(self):
        rng = np.random.default_rng(4)
        u_W, u_F = rng.normal(0, 3, (2, 2000))
        cuts = (2.1, 0.7, -0.4)
        taus = a3.describe(cuts)
        away = ((np.abs(-u_W - cuts[0]) > 1e-9) & (np.abs(u_W - cuts[1]) > 1e-9) & (np.abs(u_F - cuts[2]) > 1e-9))
        p_W, p_F = expit(u_W), expit(u_F)
        np.testing.assert_array_equal((-u_W > cuts[0])[away], (p_W < taus['tau_1'])[away])
        np.testing.assert_array_equal((a3.doomed_score(u_W, u_F, *cuts[1:]) > 0)[away],
                                      ((p_W > taus['tau_2']) & (p_F > taus['tau_3']))[away])
        self.assertEqual(a3.describe((np.inf, np.inf, np.inf)), dict(tau_1=None, tau_2=None, tau_3=None))


class SearchTests(unittest.TestCase):
    def test_search_matches_every_triple_of_cutoffs(self):
        rng = np.random.default_rng(20261212)
        for trial in range(30):
            grids = []
            for N, T, runs in ((3, 0.5, 8), (5, 1.0, 10)):
                u = rng.integers(-3, 4, (2, runs, N)).astype(float)
                wrong = rng.random((runs, N)) < 0.6
                if trial % 3 == 0:  # no second chance to gain an answer on these trajectories
                    wrong = np.logical_and.accumulate(wrong, axis=1)
                grids.append(RunGrid(N, T, np.arange(1, N + 1), wrong, -u[0], u[1]))
            rate = (0, 1) if trial % 2 else (1, 4)
            u_W = np.concatenate([-g.done_scores.ravel() for g in grids])
            u_F = np.concatenate([g.doomed_scores.ravel() for g in grids])
            options = []
            for cuts in product(cutoff_axis(-u_W), cutoff_axis(u_W, True), cutoff_axis(u_F, True)):
                results = [replay(a3.rule_grid(g, cuts), cuts[0], 0.0) for g in grids]
                loss = [r['correct_lost'] - r['correct_gained'] for r in results]
                if all(n <= cut.limit(g.runs, rate) for n, g in zip(loss, grids, strict=True)):
                    options.append((sum(loss), -sum(r['passes_saved'] for r in results)))
            cuts, saved, lost = a3.search(grids, rate)
            self.assertEqual((lost, -saved), min(options))
            tight = a3.tighten(grids, cuts)
            for grid in grids:
                before = cut.replay_actions(a3.rule_grid(grid, cuts), cuts[0], 0.0)
                after = cut.replay_actions(a3.rule_grid(grid, tight), tight[0], 0.0)
                for key in ('passes_saved', 'replay_correct', 'correct_lost', 'correct_gained'):
                    self.assertEqual(before[key], after[key])
                for a, b in zip(early_actions(grid, cuts), early_actions(grid, tight), strict=True):
                    np.testing.assert_array_equal(a, b)
            # The strictest: moving any used cutoff up to the next score at or above it changes an early stop.
            for k, c in enumerate(tight):
                if np.isfinite(c):
                    stricter = list(tight)
                    stricter[k] = np.nextafter(c, np.inf)
                    self.assertTrue(any(not np.array_equal(early_actions(g, tight)[1], early_actions(g, stricter)[1])
                                        or not np.array_equal(early_actions(g, tight)[0],
                                                              early_actions(g, stricter)[0]) for g in grids))

    def test_choose_checks_its_replay(self):
        rng = np.random.default_rng(6)
        grids = []
        for N, runs in ((4, 100), (6, 100)):
            u = rng.normal(0, 2, (2, runs, N))
            wrong = np.logical_and.accumulate(rng.random((runs, N)) < 0.7, axis=1)
            u[0] += 3 * wrong  # wrong now: higher u_W
            u[1] += 3 * wrong[:, -1:]  # ends wrong: higher u_F
            grids.append(RunGrid(N, 1.0, np.arange(1, N + 1), wrong, -u[0], u[1]))
        cuts, replay_A = a3.choose(grids)
        self.assertEqual(cuts, a3.tighten(grids, cuts))
        self.assertTrue(all(r['full_correct'] - r['replay_correct'] <= r['limits']['done'] for r in replay_A))

    def test_doomed_cutoffs_can_differ(self):
        """Runs that end wrong have u_W = 3, u_F = 1; runs that end right are wrong at their first two passes with
        u_W = 1, u_F = 3, then right with u_W = -3. min(u_W, u_F) = 1 for both while wrong, so one doomed cutoff
        cannot stop the first without stopping the second while wrong; two cutoffs can."""
        N, runs = 4, 40
        wrong = np.zeros((runs, N), dtype=bool)
        wrong[:20] = True
        wrong[20:, :2] = True
        u_W = np.where(wrong, 1.0, -3.0)
        u_W[:20] = 3.0
        u_F = np.where(wrong, 3.0, 0.0)
        u_F[:20] = 1.0
        grid = RunGrid(N, 1.0, np.arange(1, N + 1), wrong, -u_W, u_F)
        cuts, replay_A = a3.choose([grid])
        self.assertEqual(cuts, (np.nextafter(3.0, -np.inf), np.nextafter(3.0, -np.inf), np.nextafter(1.0, -np.inf)))
        (row,) = replay_A
        self.assertEqual((row['passes_saved'], row['full_correct'] - row['replay_correct']), (20 * 3 + 20 * 1, 0))
        self.assertEqual((row['doomed']['flags'], row['done']['flags']), (20, 20))
        one = RunGrid(N, 1.0, grid.passes, wrong, -u_W, np.minimum(u_W, u_F))
        _, saved, lost = cut.best_accuracy_pair([one], cut.accuracy_candidates([one], 'done_scores'),
                                                cut.accuracy_candidates([one], 'doomed_scores'))
        self.assertEqual((saved, lost), (20 * 1, 0))


if __name__ == '__main__':
    unittest.main()
