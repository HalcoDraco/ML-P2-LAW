"""CPU checks of the frontier's tables (reset_frontier.py): every pair of cutoffs replays like reset_policies.outcomes,
pair by pair, for policies 1 to 5, and so does the run-by-run replay at one pair; first hits; the corners of the
staircase against a brute force; the scores file read back and aligned with the recorded runs."""

import unittest

import numpy as np

from law_refinement.adaptive_stopping import reset_frontier as rf, reset_policies as rp
from law_refinement.adaptive_stopping.features import pass_grid
from law_refinement.adaptive_stopping.replay_rules import first_hit


def generated_setting(seed, R=40, N=16):
    """A setting of R runs and their 5 fresh runs, with coarse scores (many ties) and runs that flip."""
    rng = np.random.default_rng(seed)
    passes = pass_grid(N)
    K = len(passes)

    def runs(shape):
        settle = rng.integers(0, K + 1, size=shape)
        ends_wrong = rng.random(shape) < 0.4
        k = np.arange(K)
        wrong = np.where(k < settle[..., None], rng.random((*shape, K)) < 0.7, ends_wrong[..., None])
        done = np.round(rng.normal(size=(*shape, K)) - 1.5 * wrong, 1)
        doomed = np.round(rng.normal(size=(*shape, K)) + 1.5 * wrong, 1)
        return wrong, done, doomed

    ids = np.sort(rng.choice(1000, size=R, replace=False))
    wrong, done, doomed = runs((R,))
    f_wrong, f_done, f_doomed = runs((R, rf.M))
    setting = rp.Setting(N, 1.0, passes, ids, wrong, {'and': (done, doomed)})
    fresh = rp.Setting(N, 1.0, passes, ids, f_wrong, {'and': (f_done, f_doomed)})
    return setting, fresh


class TableTests(unittest.TestCase):
    def test_every_pair_replays_like_reset_policies(self):
        for seed in range(4):
            setting, fresh = generated_setting(seed)
            done, doomed = setting.scores['and']
            f_done, f_doomed = fresh.scores['and']
            values = np.r_[done.ravel(), f_done.ravel()]
            done_cuts = np.r_[-np.inf, np.unique(values)[::3], np.inf]
            values = np.r_[doomed.ravel(), f_doomed.ravel()]
            doomed_cuts = np.r_[-np.inf, np.unique(values)[::3], np.inf]
            correct, made = rf.setting_table(
                setting.passes, setting.wrong, rf.hits(done, done_cuts), rf.hits(doomed, doomed_cuts),
                fresh.wrong, rf.hits(f_done, done_cuts), rf.hits(f_doomed, doomed_cuts))
            self.assertEqual(correct.shape, (len(rf.KS), len(done_cuts), len(doomed_cuts)))
            rng = np.random.default_rng(seed)
            pairs = [(a, b) for a in range(len(done_cuts)) for b in range(len(doomed_cuts))]
            for a, b in [pairs[i] for i in rng.choice(len(pairs), size=60, replace=False)] + [(0, 0), (-1, -1)]:
                cuts = (done_cuts[a], doomed_cuts[b])
                for k, policy in enumerate(rf.POLICIES):
                    c, m, _, _ = rp.outcomes(setting, fresh, 'and', cuts, policy)
                    self.assertAlmostEqual(correct[k, a, b], c.sum(), places=9, msg=(seed, a, b, policy))
                    self.assertAlmostEqual(made[k, a, b], m.sum(), places=9, msg=(seed, a, b, policy))

    def test_per_run_is_outcomes(self):
        """The run-by-run replay at one pair (the tables' two points) equals reset_policies.outcomes run by run."""
        for seed in range(3):
            setting, fresh = generated_setting(seed + 10)
            runs = rf.Runs(setting.N, setting.T, setting.passes, setting.ids, setting.wrong, setting.scores,
                           fresh.wrong, fresh.scores)
            rng = np.random.default_rng(seed)
            done, doomed = setting.scores['and']
            for cuts in [(np.inf, np.inf), (-np.inf, -np.inf)] + [tuple(rng.choice(np.r_[done.ravel(), doomed.ravel()],
                                                                                   size=2)) for _ in range(20)]:
                for k, policy in zip(rf.KS, rf.POLICIES):
                    correct, made, ids, budget, full = rf.per_run([runs], 'and', cuts, k)
                    c, m, _, _ = rp.outcomes(setting, fresh, 'and', cuts, policy)
                    np.testing.assert_allclose(correct, c, rtol=0, atol=1e-12, err_msg=str((seed, cuts, policy)))
                    np.testing.assert_allclose(made, m, rtol=0, atol=1e-9, err_msg=str((seed, cuts, policy)))
                    np.testing.assert_array_equal(ids, setting.ids)
                    np.testing.assert_array_equal(budget, np.full(len(ids), setting.N))
                    np.testing.assert_array_equal(full, ~setting.wrong[:, -1])

    def test_hits_are_first_hits(self):
        rng = np.random.default_rng(3)
        scores = np.round(rng.normal(size=(50, 4, 9)), 1)
        cuts = np.r_[-np.inf, np.linspace(-2, 2, 17), np.inf]
        table = rf.hits(scores, cuts)
        for g, c in enumerate(cuts):
            np.testing.assert_array_equal(table[..., g], first_hit(scores.reshape(-1, 9), c).reshape(50, 4))

    def test_corners_are_the_staircase(self):
        rng = np.random.default_rng(5)
        for _ in range(20):
            correct = rng.integers(0, 12, size=(7, 9)).astype(float)
            made = rng.integers(0, 30, size=(7, 9)).astype(float)
            points = rf.corners(correct, made)
            values = [(correct[a, b], made[a, b]) for a, b in points]
            self.assertEqual(values, sorted(values, key=lambda v: -v[0]))
            self.assertTrue(all(later < earlier for (_, later), (_, earlier) in zip(values[1:], values)))
            for level in np.unique(correct):
                reach = made[correct >= level].min()
                self.assertTrue(any(c >= level and m == reach for c, m in values), msg=level)
            for (c, m) in values:
                self.assertFalse(np.any((correct >= c) & (made < m)))
            top = correct.max()
            self.assertEqual(values[0], (top, made[correct == top].min()))

    def test_scores_file_aligns_fresh_runs(self):
        """write_scores -> read_split -> fresh_by_setting -> align: every recorded run gets its own problem's fresh
        runs, replica by replica and pass by pass, from whichever set holds it (one set with unsorted problems)."""
        import tempfile
        from pathlib import Path

        from law_refinement.adaptive_stopping.p2_decisions import WAYS
        from law_refinement.adaptive_stopping.p2_evaluate import read_split
        from law_refinement.adaptive_stopping.p2_rows import HEADS

        rng = np.random.default_rng(7)
        settings = {(16, 1.0): rng.choice(500, size=12, replace=False), (32, 0.3): rng.choice(500, size=9, replace=False)}
        code = lambda problem, replica, k: problem * 1000.0 + replica * 100.0 + k   # u_W identifies a fresh row
        parts = []
        for replica in range(1, rf.M + 1):
            index = {key: [] for key in ('recording', 'problem_id', 'pass_s', 'N', 'T')}
            u_W = []
            for i, ((N, T), ids) in enumerate(settings.items()):
                passes = pass_grid(N)
                for problem in rng.permutation(ids[:8]):                 # the new set: the first 8 runs, shuffled
                    index['recording'] += [i] * len(passes)
                    index['problem_id'] += [problem] * len(passes)
                    index['pass_s'] += list(passes)
                    index['N'] += [N] * len(passes)
                    index['T'] += [T] * len(passes)
                    u_W += [code(problem, replica, k) for k in range(len(passes))]
            index = {key: np.array(value, dtype=np.float64 if key == 'T' else np.int64) for key, value in index.items()}
            n = len(u_W)
            outputs = {h: np.zeros((n, 3 if h == 'cases' else 1)) for h in HEADS}
            outputs['W'][:, 0] = u_W
            parts.append(dict(index=index, W=(np.array(u_W) % 2 == 1).astype(np.int8), F=np.zeros(n, dtype=np.int8),
                              outputs=outputs, recordings=[f'rec{i}_{replica}' for i in range(len(settings))],
                              replica=np.full(n, replica)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scores.npz'
            rf.write_scores(path, parts, inputs={})
            data = read_split(path)
        self.assertEqual(data['recordings'].tolist(), [f'rec{i}_{r}' for r in range(1, 6) for i in range(2)])
        new = rf.fresh_by_setting(data)
        recorded, old = {}, {}
        for (N, T), ids in settings.items():
            K = len(pass_grid(N))
            order = rng.permutation(len(ids))                             # recorded runs in another order
            wrong = rng.random((len(ids), K)) < 0.5
            recorded[N, T] = rp.Setting(N, T, pass_grid(N), ids[order], wrong,
                                        {way: (np.zeros((len(ids), K)), np.zeros((len(ids), K))) for way in WAYS})
            rest = ids[8:][::-1]                                           # the old set: the other runs, unsorted
            f_done = np.array([[[-code(p, r, k) for k in range(K)] for r in range(1, 6)] for p in rest])
            old[N, T] = (rest, f_done % 2 == 1, {way: (f_done, np.zeros_like(f_done)) for way in WAYS})
        aligned = rf.align(recorded, [old, new])
        for runs in aligned:
            K = len(runs.passes)
            expected = np.array([[[code(p, r, k) for k in range(K)] for r in range(1, 6)] for p in runs.ids])
            for way in ('and', 'product', 'chain'):
                np.testing.assert_array_equal(runs.fresh_scores[way][0], -expected)
            np.testing.assert_array_equal(runs.fresh_wrong, expected % 2 == 1)
        with self.assertRaises(ValueError):
            rf.align(recorded, [new])                                     # runs without fresh runs
        with self.assertRaises(ValueError):
            rf.align(recorded, [old, new, new])                           # runs with two sets

    def test_grid_has_never_and_always(self):
        values = np.r_[np.random.default_rng(1).normal(size=500), -np.inf]
        cuts = rf.grid_of(values, size=32)
        self.assertTrue(np.all(np.diff(cuts) > 0))
        self.assertEqual(cuts[-1], np.inf)
        self.assertLess(cuts[0], values[np.isfinite(values)].min())


if __name__ == '__main__':
    unittest.main()
