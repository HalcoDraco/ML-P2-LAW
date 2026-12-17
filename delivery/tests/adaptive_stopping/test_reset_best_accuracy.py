"""CPU checks of reset_best_accuracy.py: A's tables of done alone, stopping at either flag and policy 1 (full run)
replay like reset_policies.outcomes, pair by pair; the choice is the most accurate pair, ties to the fewest passes and
then to the strictest pair; the Settings built from the frontier's aligned runs replay like the originals."""

import unittest

import numpy as np

from law_refinement.adaptive_stopping import reset_best_accuracy as rb, reset_frontier as rf, reset_policies as rp
from .test_reset_frontier import generated_setting


class ReferenceTableTests(unittest.TestCase):
    def test_every_pair_replays_like_reset_policies(self):
        for seed in range(4):
            setting, fresh = generated_setting(seed)
            done, doomed = setting.scores['and']
            done_cuts = np.r_[-np.inf, np.unique(done)[::3], np.inf]
            doomed_cuts = np.r_[-np.inf, np.unique(doomed)[::3], np.inf]
            tables = rb.reference_tables(setting.passes, setting.wrong, rf.hits(done, done_cuts),
                                         rf.hits(doomed, doomed_cuts), fresh.wrong)
            self.assertEqual(tables['stop'][0].shape, (len(done_cuts), len(doomed_cuts)))
            self.assertEqual(tables['done_only'][0].shape, (len(done_cuts), 1))
            rng = np.random.default_rng(seed)
            pairs = [(a, b) for a in range(len(done_cuts)) for b in range(len(doomed_cuts))]
            chosen = [pairs[i] for i in rng.choice(len(pairs), size=60, replace=False)]
            for a, b in chosen + [(0, 0), (-1, -1), (0, -1), (-1, 0)]:
                cuts = (done_cuts[a], doomed_cuts[b])
                for policy in rb.CHOSEN_HERE:
                    c, m, _, _ = rp.outcomes(setting, fresh, 'and', cuts, policy)
                    correct, made = tables[policy]
                    j = 0 if policy == 'done_only' else b
                    self.assertAlmostEqual(correct[a, j], c.sum(), places=9, msg=(seed, a, b, policy))
                    self.assertAlmostEqual(made[a, j], m.sum(), places=9, msg=(seed, a, b, policy))

    def test_most_accurate_pair(self):
        rng = np.random.default_rng(2)
        for _ in range(50):
            correct = rng.integers(0, 6, size=(6, 7)).astype(float)
            made = rng.integers(0, 4, size=(6, 7)).astype(float)
            a, b = rb.most_accurate(correct, made)
            top = correct.max()
            cheapest = made[correct == top].min()
            self.assertEqual((correct[a, b], made[a, b]), (top, cheapest))
            ties = [(i, j) for i in range(6) for j in range(7) if correct[i, j] == top and made[i, j] == cheapest]
            self.assertEqual((a, b), max(ties))  # the strictest: the highest done cutoff, then the highest doomed one

    def test_settings_of_aligned_runs(self):
        """as_settings() of runs listed in another order than their problems replays every policy like the original
        Settings, run by run."""
        setting, fresh = generated_setting(21)
        order = np.random.default_rng(0).permutation(len(setting.ids))
        runs = rf.Runs(setting.N, setting.T, setting.passes, setting.ids[order], setting.wrong[order],
                       {w: tuple(s[order] for s in v) for w, v in setting.scores.items()}, fresh.wrong[order],
                       {w: tuple(s[order] for s in v) for w, v in fresh.scores.items()})
        pairs = rb.as_settings([runs])
        done, doomed = setting.scores['and']
        for cuts in [(np.inf, np.inf), (-np.inf, -np.inf), (np.median(done), np.median(doomed)),
                     (np.quantile(done, 0.8), np.quantile(doomed, 0.3))]:
            for policy in rp.POLICIES:
                mine = rb.replay(pairs, 'and', cuts, policy)
                original = rp.outcomes(setting, fresh, 'and', cuts, policy)
                for x, y in zip(mine, original):
                    np.testing.assert_allclose(x, y[order], rtol=0, atol=1e-12, err_msg=str((cuts, policy)))


if __name__ == '__main__':
    unittest.main()
