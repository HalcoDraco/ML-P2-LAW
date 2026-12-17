"""CPU tests of the reset policies (reset_policies.py) on generated runs, against a pass-by-pass simulation.

    OMP_NUM_THREADS=1 python -m unittest -v tests.adaptive_stopping.test_reset_policies   # from the repository root
"""

import unittest

import numpy as np

from law_refinement.adaptive_stopping.features import pass_grid
from law_refinement.adaptive_stopping.p2_cutoffs import replay_actions
from law_refinement.adaptive_stopping.replay_rules import RunGrid
from law_refinement.adaptive_stopping import reset_policies as rp


def walk(done, doomed, wrong, passes, cuts, use_done, use_doomed):
    """One run, pass by pass: ('done' | 'doomed' | 'end', grid index)."""
    for k in range(len(passes)):
        if use_done and done[k] > cuts[0]:
            return 'done', k
        if use_doomed and doomed[k] > cuts[1]:
            return 'doomed', k
    return 'end', len(passes) - 1


def simulate(setting, fresh, way, cuts, policy, i):
    """Brute force of one recorded run under a policy: (correct, passes, resets), averaged over the rotations."""
    done, doomed = (s[i] for s in setting.scores[way])
    passes = setting.passes
    if policy == 'full':
        k = len(passes) - 1
        return float(not setting.wrong[i, k]), float(passes[k]), 0.0
    what, k = walk(done, doomed, setting.wrong[i], passes, cuts, True, policy != 'done_only')
    if what != 'doomed' or policy == 'stop':
        return float(not setting.wrong[i, k]), float(passes[k]), 0.0
    use_done, max_resets = rp.CHAIN[policy]
    j = int(np.flatnonzero(fresh.ids == setting.ids[i])[0])
    f_done, f_doomed = fresh.scores[way]
    M = f_done.shape[1]
    totals = []
    for start in range(M):
        made, resets = float(passes[k]), 1
        for step in range(max_resets):
            m = (start + step) % M
            what, q = walk(f_done[j, m], f_doomed[j, m], fresh.wrong[j, m], passes, cuts, use_done,
                           step < max_resets - 1)
            made += passes[q]
            if what == 'doomed':
                resets += 1
                continue
            totals.append((float(not fresh.wrong[j, m, q]), made, float(resets)))
            break
    return tuple(np.mean(totals, axis=0))


def generated(rng, N=32, runs=40, M=5, fresh_share=0.7, way='and'):
    """A recorded setting and its fresh runs for a share of its problems, with scores that make flags frequent."""
    passes = pass_grid(N)
    K = len(passes)
    ids = rng.permutation(1000)[:runs]
    wrong = rng.random((runs, K)) < 0.4
    scores = {way: (rng.normal(size=(runs, K)), rng.normal(size=(runs, K)))}
    setting = rp.Setting(N, 1.0, passes, ids, wrong, scores)
    chosen = np.sort(rng.choice(ids, size=int(fresh_share * runs), replace=False))
    fresh = rp.Setting(N, 1.0, passes, chosen, rng.random((len(chosen), M, K)) < 0.5,
                       {way: (rng.normal(size=(len(chosen), M, K)), rng.normal(size=(len(chosen), M, K)))})
    return setting, fresh


class ResetPolicyTests(unittest.TestCase):
    def test_every_policy_against_a_pass_by_pass_simulation(self):
        rng = np.random.default_rng(7)
        for case in range(30):
            setting, fresh = generated(rng, N=int(rng.choice([8, 32, 64])), runs=30, fresh_share=1.0)
            cuts = tuple(rng.normal(1.2, 0.6, size=2))
            for policy in rp.POLICIES:
                correct, made, resets, flag_case = rp.outcomes(setting, fresh, 'and', cuts, policy)
                for i in range(len(setting.ids)):
                    expected = simulate(setting, fresh, 'and', cuts, policy, i)
                    np.testing.assert_allclose((correct[i], made[i], resets[i]), expected, err_msg=f'{case} {policy}')

    def test_references_match_replay_actions(self):
        rng = np.random.default_rng(11)
        for _ in range(20):
            setting, _ = generated(rng, N=64, runs=50)
            cuts = tuple(rng.normal(1.0, 0.7, size=2))
            done, doomed = setting.scores['and']
            grid = RunGrid(setting.N, setting.T, setting.passes, setting.wrong, done, doomed)
            replay = replay_actions(grid, *cuts)
            correct, made, _, case = rp.outcomes(setting, None, 'and', cuts, 'stop')
            self.assertEqual(replay['passes_saved'], round(len(setting.ids) * setting.N - made.sum()))
            self.assertEqual(replay['replay_correct'], round(correct.sum()))
            self.assertEqual(replay['doomed']['flags'], int((case >= 0).sum()))
            for k, name in enumerate(rp.CASES):
                self.assertEqual(replay['doomed'][name], int((case == k).sum()))
            full, _, _, _ = rp.outcomes(setting, None, 'and', cuts, 'full')
            self.assertEqual(replay['full_correct'], round(full.sum()))

    def test_policies_are_numbered_by_their_most_resets(self):
        # The policies' numbering: policy k makes at most k resets; policy 1 (full run) runs its fresh run to N
        self.assertEqual(rp.CHAIN, {'reset_to_end': (False, 1), 'reset_done': (True, 1), 'resets_up_to_2': (True, 2),
                                    'resets_up_to_3': (True, 3), 'resets_up_to_4': (True, 4),
                                    'resets_up_to_5': (True, 5)})
        self.assertEqual([rp.SHORT[p] for p in rp.RESET_POLICIES],
                         ['Policy 1 (full run)', 'Policy 1', 'Policy 2', 'Policy 3', 'Policy 4', 'Policy 5'])
        self.assertEqual(list(rp.POLICIES), ['full', 'done_only', 'stop', *rp.RESET_POLICIES])
        self.assertEqual(rp.SHOWN, ('done_only', *rp.RESET_POLICIES))

    def test_policy_1_full_run_ignores_the_fresh_flags_and_policy_1_ignores_doomed(self):
        rng = np.random.default_rng(5)
        setting, fresh = generated(rng, N=32, runs=40, fresh_share=1.0)
        cuts = (1.0, 0.5)
        K = len(setting.passes)
        done, doomed = setting.scores['and']
        reset = rp.first_flags(setting, 'and', cuts)
        reset = reset[1] < reset[0]
        self.assertTrue(reset.any())
        position = np.searchsorted(fresh.ids, setting.ids[reset])
        c1, m1, r1, _ = rp.outcomes(setting, fresh, 'and', cuts, 'reset_to_end')
        np.testing.assert_allclose(c1[reset], (~fresh.wrong[position, :, -1]).mean(axis=1))
        np.testing.assert_allclose(m1[reset] - setting.passes[rp.first_flags(setting, 'and', cuts)[1][reset]],
                                   setting.N)
        np.testing.assert_array_equal(r1[reset], 1)
        # policies 1 to 5 are equal when the fresh runs never flag doomed
        quiet = rp.Setting(fresh.N, fresh.T, fresh.passes, fresh.ids, fresh.wrong,
                           {'and': (fresh.scores['and'][0], np.full(fresh.wrong.shape, -np.inf))})
        c2, m2, r2, _ = rp.outcomes(setting, quiet, 'and', cuts, 'reset_done')
        for policy in ('resets_up_to_2', 'resets_up_to_3', 'resets_up_to_4', 'resets_up_to_5'):
            c3, m3, r3, _ = rp.outcomes(setting, quiet, 'and', cuts, policy)
            np.testing.assert_allclose((c2, m2, r2), (c3, m3, r3), err_msg=policy)
        self.assertEqual(K, len(fresh.passes))

    def test_policy_k_makes_k_resets_at_most_and_its_last_fresh_run_runs_on(self):
        passes = pass_grid(16)
        K = len(passes)
        setting = rp.Setting(16, 1.0, passes, np.array([3]), np.ones((1, K), dtype=bool),
                             {'and': (np.full((1, K), -5.0), np.full((1, K), 5.0))})  # doomed at the first pass
        wrong = np.ones((1, 5, K), dtype=bool)
        wrong[0, :, -1] = False  # every fresh run ends right if it runs on
        fresh = rp.Setting(16, 1.0, passes, np.array([3]), wrong,
                           {'and': (np.full((1, 5, K), -5.0), np.full((1, 5, K), 5.0))})  # always doomed at pass 1
        for policy, k in (('reset_to_end', 1), ('reset_done', 1), ('resets_up_to_2', 2), ('resets_up_to_3', 3),
                          ('resets_up_to_4', 4), ('resets_up_to_5', 5)):
            correct, made, resets, case = rp.outcomes(setting, fresh, 'and', (0.0, 0.0), policy)
            self.assertEqual(resets[0], k, policy)                 # 1 + (k - 1) more, then no (k + 1)-th
            self.assertEqual(made[0], 1 + (k - 1) * 1 + 16, policy)  # flag at pass 1, k - 1 flagged runs, the last to N
            self.assertEqual(correct[0], 1.0, policy)
            self.assertEqual(case[0], 1, policy)                   # wrong now and ends wrong
        correct, made, resets, _ = rp.outcomes(setting, fresh, 'and', (0.0, 0.0), 'stop')
        self.assertEqual((correct[0], made[0], resets[0]), (0.0, 1.0, 0.0))

    def test_the_rotations_use_k_consecutive_fresh_runs(self):
        # policy k from fresh run j uses fresh runs j, j + 1, ..., j + k - 1 (mod 5); each outcome is their mean
        passes = pass_grid(8)
        K = len(passes)
        setting = rp.Setting(8, 1.0, passes, np.array([5]), np.ones((1, K), dtype=bool),
                             {'and': (np.full((1, K), -5.0), np.full((1, K), 5.0))})  # doomed at the first pass
        doomed = np.full((1, 5, K), -5.0)
        doomed[0, [0, 1], 0] = 5.0                    # fresh runs 1 and 2 are flagged doomed at their first pass
        wrong = np.ones((1, 5, K), dtype=bool)
        wrong[0, 2, -1] = False                       # only fresh run 3 ends right
        fresh = rp.Setting(8, 1.0, passes, np.array([5]), wrong, {'and': (np.full((1, 5, K), -5.0), doomed)})
        expected = {  # (right, resets) from each start j = 0..4
            'reset_done': [(0, 1), (0, 1), (1, 1), (0, 1), (0, 1)],
            'resets_up_to_2': [(0, 2), (1, 2), (1, 1), (0, 1), (0, 1)],
            'resets_up_to_3': [(1, 3), (1, 2), (1, 1), (0, 1), (0, 1)],
            'resets_up_to_5': [(1, 3), (1, 2), (1, 1), (0, 1), (0, 1)],
        }
        for policy, runs in expected.items():
            correct, _, resets, _ = rp.outcomes(setting, fresh, 'and', (0.0, 0.0), policy)
            self.assertAlmostEqual(correct[0], np.mean([r for r, _ in runs]), msg=policy)
            self.assertAlmostEqual(resets[0], np.mean([n for _, n in runs]), msg=policy)

    def test_settings_of_stacks_replicas_and_checks_their_problems(self):
        rng = np.random.default_rng(2)
        index, W, d, f, replica = {k: [] for k in ('problem_id', 'pass_s', 'N', 'T')}, [], [], [], []
        layout = {(8, 1.0): [4, 9], (16, 0.5): [1, 2, 7]}
        for (N, T), ids in layout.items():
            passes = pass_grid(N)
            for r in range(1, rp.REPLICAS + 1):
                for p in ids:
                    index['problem_id'] += [p] * len(passes)
                    index['pass_s'] += list(passes)
                    index['N'] += [N] * len(passes)
                    index['T'] += [T] * len(passes)
                    replica += [r] * len(passes)
        index = {k: np.array(v) for k, v in index.items()}
        n = len(index['N'])
        W, d, f = rng.random(n) < 0.5, rng.normal(size=n), rng.normal(size=n)
        out = rp.settings_of(index, W, {'and': (d, f)}, replica=np.array(replica))
        self.assertEqual(sorted(out), sorted(layout))
        s = out[16, 0.5]
        K = len(pass_grid(16))
        self.assertEqual(s.wrong.shape, (3, rp.REPLICAS, K))
        np.testing.assert_array_equal(s.ids, [1, 2, 7])
        first = (index['N'] == 16) & (np.array(replica) == 2)
        np.testing.assert_array_equal(s.scores['and'][0][:, 1].ravel(), d[first])
        bad = dict(index, problem_id=index['problem_id'].copy())
        bad['problem_id'][(index['N'] == 8) & (np.array(replica) == 3)] = np.repeat([9, 4], len(pass_grid(8)))
        with self.assertRaises(ValueError):
            rp.settings_of(bad, W, {'and': (d, f)}, replica=np.array(replica))

    def test_summary_totals_and_paired_differences(self):
        rng = np.random.default_rng(4)
        ids = np.repeat(np.arange(30), 3)
        budget = np.tile([32, 64, 128], 30)
        results = {p: (rng.random(90), rng.random(90) * budget, np.zeros(90)) for p in rp.POLICIES}
        case = rng.integers(-1, 3, size=90)
        out = rp.summarize(results, ids, budget, case)
        for p, (c, m, _) in results.items():
            self.assertAlmostEqual(out[p]['accuracy'], c.mean())
            self.assertAlmostEqual(out[p]['passes'], m.sum() / budget.sum())
            low, high = out[p]['accuracy_95']
            self.assertLess(low, high)
        self.assertNotIn('accuracy_minus_full', out['full'])
        self.assertAlmostEqual(out['stop']['accuracy_minus_full'], results['stop'][0].mean() - results['full'][0].mean())
        self.assertEqual(out['full']['runs_reset'], int((case >= 0).sum()))
        self.assertEqual(sum(v['runs'] for v in out['full']['reset_runs'].values()), int((case >= 0).sum()))


if __name__ == '__main__':
    unittest.main()
