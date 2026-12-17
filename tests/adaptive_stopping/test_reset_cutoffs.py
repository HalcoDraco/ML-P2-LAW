"""CPU tests of the cutoffs for resetting doomed runs with policy 2 (reset_cutoffs.py), on generated runs.

    OMP_NUM_THREADS=1 python -m unittest -v tests.adaptive_stopping.test_reset_cutoffs   # from the repository root
"""

import unittest

import numpy as np

from law_refinement.adaptive_stopping import reset_cutoffs as rc
from law_refinement.adaptive_stopping import reset_policies as rp
from law_refinement.adaptive_stopping.features import pass_grid
from law_refinement.adaptive_stopping.replay_rules import RunGrid
from .test_reset_policies import generated, simulate


def grid(rng, N, runs, levels=None):
    """A setting with scores that make both flags frequent; with levels, scores on a few values, so that runs tie."""
    passes = pass_grid(N)
    K = len(passes)
    wrong = rng.random((runs, K)) < np.linspace(0.6, 0.3, K)
    scores = [np.cumsum(rng.normal(0.1, 1, size=(runs, K)), axis=1) for _ in range(2)]
    if levels:
        scores = [np.round(s * levels) / levels for s in scores]
    return RunGrid(N, 1.0, passes, wrong, *scores)


def candidates(scores):
    values = np.unique(np.concatenate([s.ravel() for s in scores]))
    return np.r_[np.inf, np.nextafter(values[::-1], -np.inf), -np.inf]


def brute_force(grids, rate, share):
    """The best (expected correct, expected passes) over every pair of cutoffs."""
    best = None
    for done in candidates([g.done_scores for g in grids]):
        for doomed in candidates([g.doomed_scores for g in grids]):
            replay = [rc.expected_replay(g, (done, doomed), rate, share) for g in grids]
            key = (sum(r['expected_correct'] for r in replay), sum(r['expected_passes'] for r in replay))
            if (best is None or key[0] > best[0] + rc.TIE
                    or (key[0] >= best[0] - rc.TIE and key[1] < best[1] - rc.TIE)):
                best = key
    return best


class ResetCutoffTests(unittest.TestCase):
    def test_search_against_every_pair_of_cutoffs(self):
        rng = np.random.default_rng(3)
        for case in range(40):
            levels = None if case % 2 else int(rng.choice([1, 2, 4]))
            grids = [grid(rng, int(N), int(rng.integers(3, 9)), levels) for N in rng.choice([8, 16, 32], size=2)]
            rate = rng.random(3)
            share = rng.random(3)
            cuts, answers, passes, _ = rc.search(grids, rate, share)
            expected = brute_force(grids, rate, share)
            self.assertAlmostEqual(answers, expected[0], places=9, msg=f'case {case}')
            self.assertAlmostEqual(passes, expected[1], places=6, msg=f'case {case}')
            replay = [rc.expected_replay(g, cuts, rate, share) for g in grids]
            self.assertAlmostEqual(sum(r['expected_correct'] for r in replay), answers, places=9)
            self.assertAlmostEqual(sum(r['expected_passes'] for r in replay), passes, places=6)

    def test_rates_of_one_end_every_reset_right_and_resets_win(self):
        """A reset that always ends right with no fresh passes: doomed should take every run not done right."""
        rng = np.random.default_rng(8)
        grids = [grid(rng, 16, 12)]
        cuts, answers, passes, _ = rc.search(grids, np.ones(3), np.zeros(3))
        self.assertAlmostEqual(answers, sum(g.runs for g in grids))

    def test_tighten_keeps_the_first_flags_and_is_the_strictest(self):
        rng = np.random.default_rng(12)
        for _ in range(30):
            grids = [grid(rng, 32, 10), grid(rng, 16, 7)]
            cuts = tuple(rng.normal(0.5, 1.0, size=2))
            tight = rc.tighten(grids, cuts)
            for g in grids:
                for a, b in zip(rc.first_flags(g, cuts), rc.first_flags(g, tight)):
                    np.testing.assert_array_equal(a, b)
            for k in range(2):
                if np.isfinite(tight[k]):
                    stricter = list(tight)
                    stricter[k] = np.nextafter(tight[k], np.inf)
                    self.assertTrue(any(not np.array_equal(a, b) for g in grids
                                        for a, b in zip(rc.first_flags(g, tight), rc.first_flags(g, stricter))))

    def test_policy_2_with_and_without_fresh_runs(self):
        rng = np.random.default_rng(21)
        rate, share = np.array([0.9, 0.2, 0.8]), np.array([0.3, 0.7, 0.4])
        for _ in range(20):
            setting, fresh = generated(rng, N=int(rng.choice([16, 32])), runs=30, fresh_share=0.6)
            cuts = tuple(rng.normal(1.0, 0.6, size=2))
            correct, made, resets, case, covered = rc.policy_2(setting, fresh, 'and', cuts, rate, share)
            reference = rp.outcomes(setting, None, 'and', cuts, 'stop')
            np.testing.assert_array_equal(case, reference[3])
            for i in range(len(setting.ids)):
                if case[i] < 0:
                    self.assertEqual((correct[i], made[i], resets[i]), tuple(r[i] for r in reference[:3]))
                    self.assertFalse(covered[i])
                elif setting.ids[i] in fresh.ids:
                    self.assertTrue(covered[i])
                    np.testing.assert_allclose((correct[i], made[i], resets[i]),
                                               simulate(setting, fresh, 'and', cuts, 'reset_done', i))
                else:
                    self.assertFalse(covered[i])
                    self.assertAlmostEqual(correct[i], rate[case[i]])
                    self.assertAlmostEqual(made[i], reference[1][i] + share[case[i]] * setting.N)
                    self.assertEqual(resets[i], 1)
            # with every reset covered, policy 2 (policy 1 since 2026-12-12) equals reset_policies' replay
            full = rp.Setting(fresh.N, fresh.T, fresh.passes, setting.ids[np.argsort(setting.ids)],
                              rng.random((len(setting.ids), fresh.wrong.shape[1], len(setting.passes))) < 0.5,
                              {'and': tuple(rng.normal(size=(len(setting.ids), fresh.wrong.shape[1],
                                                             len(setting.passes))) for _ in range(2))})
            ours = rc.policy_2(setting, full, 'and', cuts, rate, share)
            theirs = rp.outcomes(setting, full, 'and', cuts, 'reset_done')
            for a, b in zip(ours[:4], theirs):
                np.testing.assert_allclose(a, b)
            self.assertTrue(ours[4][ours[3] >= 0].all())


if __name__ == '__main__':
    unittest.main()
