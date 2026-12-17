"""Small checks for stage 7's joint threshold search and first-stop accounting."""

from itertools import product
import unittest

import numpy as np

from law_refinement.adaptive_stopping.replay_rules import RunGrid, choose_thresholds, replay, sweep_done_tradeoff


class ReplayTests(unittest.TestCase):
    def test_done_tradeoff_matches_replay_with_accuracy_gains_and_losses(self):
        wrong = np.array([[1, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1], [1, 1, 1, 1]], dtype=bool)
        scores = np.array([[1, 4, 5, 0], [2, 2, 5, 6], [0, 1, 2, 3], [-np.inf] * 4])
        doomed = np.array([[0, 1, 2, 3], [0, 0, 3, 1], [1, 0, 2, 3], [0, 0, 0, 3]])
        grids = [RunGrid(8, 1, np.array([1, 2, 4, 8]), wrong, scores, doomed),
                 RunGrid(5, 1, np.array([1, 3, 5]), np.array([[1, 0, 0], [0, 1, 1]], dtype=bool),
                         np.array([[3., 4., 5.], [1., 2., 4.]]), np.full((2, 3), 100.0))]
        cuts, saved, lost = sweep_done_tradeoff(grids)
        np.testing.assert_array_equal(cuts, np.r_[np.inf, np.nextafter(np.arange(6., -1., -1.), -np.inf)])
        self.assertLess(lost.min(), 0)
        self.assertGreater(lost.max(), 0)
        for doomed_cut in (np.inf, 0.5, 2.5):
            cuts, saved, lost = sweep_done_tradeoff(grids, doomed_cut)
            for cutoff, passes, net in zip(cuts, saved, lost, strict=True):
                out = [replay(grid, cutoff, doomed_cut) for grid in grids]
                self.assertEqual(passes, sum(r['passes_saved'] for r in out))
                self.assertEqual(net, sum(r['correct_lost'] - r['correct_gained'] for r in out))

    def test_joint_search_matches_brute_force_with_ties_and_competing_stops(self):
        rng = np.random.default_rng(7923)
        for _ in range(12):
            grids = []
            for N, T, P in ((3, 0.5, 6), (5, 1, 10)):
                z = rng.integers(-4, 5, (P, N, 2))
                grids.append(RunGrid(N, T, np.arange(1, N + 1), rng.random((P, N)) < 0.6,
                                     -z[:, :, 0], z.min(axis=2)))
            cuts = [[np.inf, *np.nextafter(np.unique(np.concatenate([getattr(g, name).ravel()
                                                                    for g in grids])), -np.inf)]
                    for name in ('done_scores', 'doomed_scores')]
            expected = (-1, 0)
            for done_cut, doomed_cut in product(*cuts):
                saved = errors = 0
                for grid in grids:
                    by_rule = [0, 0]
                    for i, wrong in enumerate(grid.wrong):
                        for k, s in enumerate(grid.passes):
                            if grid.done_scores[i, k] > done_cut:
                                by_rule[0] += int(wrong[k])
                                saved += grid.N - s
                                break
                            if grid.doomed_scores[i, k] > doomed_cut:
                                by_rule[1] += int(not (wrong[k] and wrong[-1]))
                                saved += grid.N - s
                                break
                    if max(by_rule) > grid.runs // 100:
                        break
                    errors += sum(by_rule)
                else:
                    expected = max(expected, (saved, -errors))
            _, results = choose_thresholds(grids)
            self.assertEqual(expected, (sum(r['passes_saved'] for r in results),
                                        -sum(r[k]['false_positives'] for r in results for k in ('done', 'doomed'))))

    def test_false_positive_budgets_are_per_setting_and_include_final_pass(self):
        grids = []
        for count, T, first_score in ((100, 1, 2), (99, 2, 0)):
            wrong = np.zeros((count, 2), dtype=bool)
            wrong[0, 0] = True
            grids.append(RunGrid(2, T, np.array([1, 2]), wrong,
                                 np.tile([first_score, 3.0], (count, 1)), np.full(wrong.shape, -4.0)))
        cuts, (allowed, limited) = choose_thresholds(grids)
        self.assertEqual(allowed['done'], dict(flags=100, false_positives=1, early=100, passes_saved=100))
        self.assertEqual(limited['done'], dict(flags=99, false_positives=0, early=0, passes_saved=0))
        self.assertEqual(replay(grids[0], cuts[0], -5)['doomed']['flags'], 0)  # Done wins a simultaneous hit.
        self.assertEqual(replay(grids[1], 3.0, -4)['done']['flags'], 0)  # Hits use strict inequalities.


if __name__ == '__main__':
    unittest.main()
