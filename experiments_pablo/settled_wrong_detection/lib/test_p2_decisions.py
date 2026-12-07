"""CPU checks of stage 15 (part 2): the four ways' scores and cutoffs, argmax beside the 3 cases, the per-action
cutoff search (p2_cutoffs) against brute force, and the one-signal baselines' per-action choice, on generated runs."""

from itertools import product
import unittest

import numpy as np
from scipy.special import expit, log_softmax

from . import baseline_rules as br, p2_baselines, p2_cutoffs as cut, p2_decisions as dec
from .p2_heads import OPTIONS, ROUTES
from .p2_rows import HEADS
from .replay_rules import RunGrid, choose_thresholds, replay
from .test_p2_heads import synthetic_rows


def synthetic_oof(seed=0):
    rows = synthetic_rows(n_problems=60, seed=seed)
    rng = np.random.default_rng(seed + 1)
    n = len(rows)
    cases = rows.labels('cases')
    binary = np.empty((n, len(ROUTES), len(OPTIONS), 3))
    binary[..., 0] = (4 * (rows.W - 0.5) + rng.normal(0, 1, n))[:, None, None]
    binary[..., 1] = (3 * (rows.F - 0.5) + rng.normal(0, 1, n))[:, None, None]
    binary[..., 2] = (3 * (rows.F - 0.5) + rng.normal(0, 1, n))[:, None, None]
    scores = rng.normal(0, 1, (n, 3))
    scores[np.arange(n), cases] += 3
    logp = log_softmax(scores, axis=1)
    oof = dict(problem_id=rows.index['problem_id'], pass_s=rows.index['pass_s'], N=rows.index['N'],
               T=rows.index['T'], W=rows.W, F=rows.F, weight=rows.weight, binary=binary,
               cases=np.broadcast_to(logp[:, None, None], (n, len(ROUTES), len(OPTIONS), 3)).copy(),
               routes=np.array(ROUTES), options=np.array(OPTIONS))
    selected = {head: dict(route='route_a_full', option='on') for head in HEADS}
    return rows, oof, selected


class WayTests(unittest.TestCase):
    def test_scores(self):
        rng = np.random.default_rng(0)
        outputs = {h: rng.normal(size=(50, 1)) for h in ('W', 'F', 'F_given_W')}
        outputs['cases'] = log_softmax(rng.normal(size=(50, 3)), axis=1)
        u_W, u_F, u_FW = (outputs[h][:, 0] for h in ('W', 'F', 'F_given_W'))
        expected = {'and': np.minimum(u_W, u_F), 'product': np.log(expit(u_W) * expit(u_F)),
                    'chain': np.log(expit(u_W) * expit(u_FW))}
        for way, doomed in expected.items():
            done, got = dec.way_scores(outputs, way)
            np.testing.assert_allclose(done, -u_W)
            np.testing.assert_allclose(got, doomed, rtol=1e-12)
        done, doomed = dec.way_scores(outputs, 'cases')
        np.testing.assert_array_equal(done, outputs['cases'][:, 0])
        np.testing.assert_array_equal(doomed, outputs['cases'][:, 1])
        d, g = dec.argmax_scores(outputs)
        best = outputs['cases'].argmax(axis=1)
        np.testing.assert_array_equal(d, best == 0)
        np.testing.assert_array_equal(g, best == 1)

    def test_cutoffs_in_probability_units(self):
        u = np.linspace(-6, 6, 1001)
        for way, cuts in (('and', (1.3, 2.1)), ('product', (0.4, -0.2)), ('cases', (-0.05, -0.3))):
            described = dec.describe(way, cuts)
            if way == 'cases':
                p = expit(u)
                np.testing.assert_array_equal(np.log(p) > cuts[0], p > 1 - described['tau_W'])
                np.testing.assert_array_equal(np.log(p) > cuts[1], p > described['theta'])
                continue
            np.testing.assert_array_equal(-u > cuts[0], expit(u) < described['tau_W'])
            if way == 'and':
                np.testing.assert_array_equal(u > cuts[1], expit(u) > 1 - described['tau_D'])
            else:
                np.testing.assert_allclose(np.exp(cuts[1]), described['theta'])
        self.assertIsNone(dec.describe('and', (np.inf, np.inf))['tau_W'])

    def test_choose_ways_and_argmax(self):
        rows, oof, selected = synthetic_oof()
        ways = dec.choose_ways(oof, selected)
        self.assertEqual(set(ways), {*dec.WAYS, 'argmax'})
        for way in dec.WAYS:
            for setting in ways[way]['settings']:
                self.assertEqual(setting['limits'], dict(done=setting['runs'] // 100, doomed=setting['runs'] // 10))
                for rule in ('done', 'doomed'):
                    self.assertLessEqual(setting[rule]['false_positives'], setting['limits'][rule])
            for alone in ways[way]['done_alone']:
                self.assertEqual(alone['doomed']['flags'], 0)
                self.assertLessEqual(alone['done']['false_positives'], alone['limits']['done'])
        # Argmax, replayed by hand: the first pass whose argmax is right now (done) or wrong and ends wrong.
        best = oof['cases'][:, 0, 0].argmax(axis=1)
        totals = dict(done=0, doomed=0, saved=0)
        for start, stop in rows.runs:
            hits = np.flatnonzero(np.isin(best[start:stop], (0, 1)))
            if len(hits) and hits[0] < stop - start - 1:
                k = start + hits[0]
                totals['done' if best[k] == 0 else 'doomed'] += 1
                totals['saved'] += rows.index['N'][k] - rows.index['pass_s'][k]
            elif len(hits):
                totals['done' if best[start + hits[0]] == 0 else 'doomed'] += 1
        replayed = ways['argmax']['settings']
        self.assertEqual(sum(s['done']['flags'] for s in replayed), totals['done'])
        self.assertEqual(sum(s['doomed']['flags'] for s in replayed), totals['doomed'])
        self.assertEqual(sum(s['passes_saved'] for s in replayed), totals['saved'])


def brute_force(grids, rates):
    """Done alone, then doomed with done fixed, trying every cutoff with a loop over runs and passes."""
    def run(grid, done_cut, doomed_cut):
        saved, false = 0, [0, 0]
        for i in range(grid.runs):
            for k, s in enumerate(grid.passes):
                if grid.done_scores[i, k] > done_cut:
                    false[0] += bool(grid.wrong[i, k] and not grid.wrong[i, -1])
                    saved += grid.N - s
                    break
                if grid.doomed_scores[i, k] > doomed_cut:
                    false[1] += not (grid.wrong[i, k] and grid.wrong[i, -1])
                    saved += grid.N - s
                    break
        return saved, false

    def search(name, replay_at, rule):
        values = np.unique(np.concatenate([getattr(g, name).ravel() for g in grids]))
        best = None
        for c in [np.inf, *np.nextafter(values[::-1], -np.inf)]:   # strict to loose: the first best is the strictest
            outs = [replay_at(g, c) for g in grids]
            if any(o[1][rule] > cut.limit(g.runs, rates[rule]) for o, g in zip(outs, grids)):
                continue
            key = (sum(o[0] for o in outs), -sum(sum(o[1][:rule + 1]) for o in outs))
            if best is None or key > best[0]:
                best = (key, c)
        return best

    key_done, done_cut = search('done_scores', lambda g, c: run(g, c, np.inf), 0)
    key, doomed_cut = search('doomed_scores', lambda g, c: run(g, done_cut, c), 1)
    return (done_cut, doomed_cut), key_done, key


def totals(results, rules):
    return (sum(r['passes_saved'] for r in results), -sum(r[a]['false_positives'] for r in results for a in rules))


class PerActionTests(unittest.TestCase):
    def test_search_matches_brute_force(self):
        rng = np.random.default_rng(20261207)
        for trial in range(40):
            grids = []
            for N, T, P in ((3, 0.5, 8), (5, 1.0, 12)):
                z = rng.integers(-4, 5, (P, N, 2)).astype(float)
                grids.append(RunGrid(N, T, np.arange(1, N + 1), rng.random((P, N)) < 0.6, -z[:, :, 0],
                                     z.min(axis=2)))
            rates = ((1, 4), (1, 3)) if trial % 2 else cut.RATES   # budgets of 2-3 runs, or 0-1
            cuts, results, alone = cut.choose_per_action(grids, rates)
            expected, key_done, key = brute_force(grids, rates)
            self.assertEqual(cuts, expected)
            self.assertEqual(totals(alone, ('done',)), key_done)
            self.assertEqual(totals(results, ('done', 'doomed')), key)

    def test_replay_by_case_adds_up_to_part1_replay(self):
        rng = np.random.default_rng(5)
        for _ in range(20):
            N, P = 6, 30
            z = rng.normal(size=(P, N, 2))
            grid = RunGrid(N, 1.0, np.arange(1, N + 1), rng.random((P, N)) < 0.5, z[..., 0], z[..., 1])
            done_cut, doomed_cut = rng.normal(size=2)
            old, new = replay(grid, done_cut, doomed_cut), cut.replay_actions(grid, done_cut, doomed_cut)
            for key in ('runs', 'budgeted_passes', 'passes_saved', 'full_correct', 'replay_correct', 'correct_gained',
                        'correct_lost'):
                self.assertEqual(new[key], old[key])
            for rule in ('done', 'doomed'):
                for key in ('flags', 'early', 'passes_saved'):
                    self.assertEqual(new[rule][key], old[rule][key])
                self.assertEqual(sum(new[rule][c] for c in cut.CASES), new[rule]['flags'])
            self.assertEqual(new['done']['wrong_ends_wrong'] + new['done']['wrong_ends_right'],
                             old['done']['false_positives'])
            self.assertEqual(new['done']['false_positives'], new['done']['wrong_ends_right'])
            self.assertEqual(new['doomed']['false_positives'], old['doomed']['false_positives'])
            self.assertEqual(new['continue']['runs'], P - new['done']['flags'] - new['doomed']['flags'])
            self.assertEqual(new['limits'], dict(done=0, doomed=3))

    def test_limits(self):
        for runs, done, doomed in ((128, 1, 12), (500, 5, 50), (1000, 10, 100), (99, 0, 9)):
            self.assertEqual((cut.limit(runs, cut.DONE_RATE), cut.limit(runs, cut.DOOMED_RATE)), (done, doomed))

    def test_done_ignores_runs_that_end_wrong(self):
        # 100 runs of 2 passes: ten wrong at both (they end wrong), ninety right; done would stop all at pass 1.
        wrong = np.zeros((100, 2), dtype=bool)
        wrong[:10] = True
        grid = RunGrid(2, 1.0, np.array([1, 2]), wrong, np.ones((100, 2)), np.full((100, 2), -np.inf))
        _, (result,), _ = cut.choose_per_action([grid])
        self.assertEqual((result['done']['flags'], result['done']['false_positives']), (100, 0))
        self.assertEqual(result['done']['wrong_ends_wrong'], 10)
        self.assertEqual((result['correct_lost'], result['passes_saved']), (0, 100))
        _, (part1,) = choose_thresholds([grid])   # part 1 counts the ten as false and stops nobody
        self.assertEqual(part1['done']['flags'], 0)

    def test_doomed_spends_up_to_10_percent_and_done_wins_a_tie(self):
        for k, expected in ((10, 10), (11, 0)):
            # 100 runs right at every pass; doomed fires at pass 1 on the first k, falsely.
            doomed = np.full((100, 3), -1.0)
            doomed[:k, 0] = 1.0
            grid = RunGrid(3, 1.0, np.arange(1, 4), np.zeros((100, 3), dtype=bool), np.full((100, 3), -np.inf),
                           doomed)
            _, (result,), _ = cut.choose_per_action([grid])
            self.assertEqual((result['doomed']['flags'], result['doomed']['right_now']), (expected, expected))
        # Done and doomed at the same pass: done takes the run.
        grid = RunGrid(3, 1.0, np.arange(1, 4), np.zeros((100, 3), dtype=bool), doomed, doomed)
        result = cut.replay_actions(grid, 0.0, 0.0)
        self.assertEqual((result['done']['flags'], result['doomed']['flags'], result['continue']['runs']), (11, 0, 89))
        # All 100 runs are right now, so done alone may stop every one, and then doomed gets none.
        _, (result,), _ = cut.choose_per_action([grid])
        self.assertEqual((result['done']['flags'], result['doomed']['flags']), (100, 0))


class AccuracyCutoffTests(unittest.TestCase):
    def test_answers_gained_offset_answers_lost(self):
        wrong = np.zeros((100, 3), dtype=bool)
        wrong[:2, 1] = True
        wrong[2, -1] = True
        done = np.full_like(wrong, -np.inf, dtype=float)
        done[:, 1] = 1.0
        grid = RunGrid(3, 1.0, np.arange(1, 4), wrong, done, np.full_like(done, 2.0))
        cutoff, saved, lost = cut.best_done_by_accuracy([grid])
        result = cut.replay_actions(grid, cutoff, np.inf)
        self.assertEqual((saved, lost), (100, 1))
        self.assertEqual((result['correct_gained'], result['correct_lost']), (1, 2))
        self.assertEqual(result['passes_saved'], saved)
        self.assertEqual(result['doomed']['flags'], 0)

    def test_a_gain_in_one_setting_cannot_offset_a_loss_in_another(self):
        wrong = np.zeros((100, 2), dtype=bool)
        wrong[:2, 0] = True
        done = np.full_like(wrong, 2.0, dtype=float)
        done[:2, 0] = 1.0
        grids = [RunGrid(2, T, np.array([1, 2]), labels, done, np.full_like(done, -np.inf))
                 for T, labels in ((0.5, wrong), (1.0, wrong[:, ::-1]))]
        best = cut.best_done_by_accuracy(grids)
        self.assertEqual(best, (np.nextafter(2.0, -np.inf), 196, 0))
        too_loose = [cut.replay_actions(grid, np.nextafter(1.0, -np.inf), np.inf) for grid in grids]
        self.assertEqual([r['full_correct'] - r['replay_correct'] for r in too_loose], [2, -2])

    def test_joint_accuracy_search_matches_exhaustive_replay(self):
        rng = np.random.default_rng(20261207)
        for trial in range(36):
            grids = []
            for N, T, runs in ((3, 0.5, 8), (5, 1.0, 10)):
                z = rng.integers(-3, 4, (runs, N, 2)).astype(float)
                z[rng.random(z.shape) < 0.1] = -np.inf
                wrong = rng.random((runs, N)) < 0.6
                if trial % 3 == 0:  # no second chance to gain an answer on these trajectories
                    wrong = np.logical_and.accumulate(wrong, axis=1)
                grids.append(RunGrid(N, T, np.arange(1, N + 1), wrong, z[..., 0], z[..., 1]))
            rate = (0, 1) if trial % 2 else (1, 4)
            axes = []
            for field in ('done_scores', 'doomed_scores'):
                values = np.unique(np.concatenate([getattr(g, field).ravel() for g in grids]))
                axes.append([np.inf, *np.nextafter(values[values > -np.inf], -np.inf)])
            options = []
            for cuts in product(*axes):
                results = [replay(g, *cuts) for g in grids]
                loss = [r['correct_lost'] - r['correct_gained'] for r in results]
                if all(n <= cut.limit(g.runs, rate) for n, g in zip(loss, grids, strict=True)):
                    options.append((sum(loss), -sum(r['passes_saved'] for r in results)))
            done = cut.accuracy_candidates(grids, 'done_scores')
            doomed = cut.accuracy_candidates(grids, 'doomed_scores')
            cuts, saved, lost = cut.best_accuracy_pair(grids, done, doomed, rate)
            self.assertEqual((lost, -saved), min(options))
            tight = cut.tighten_accuracy_pair(grids, cuts)
            for grid in grids:
                before, after = replay(grid, *cuts), replay(grid, *tight)
                for key in ('passes_saved', 'replay_correct', 'correct_lost', 'correct_gained'):
                    self.assertEqual(before[key], after[key])


class DoomedAccuracyTests(unittest.TestCase):
    def test_only_doomed_stops_use_the_assumed_accuracy(self):
        wrong = np.array([
            [False, True, True],  # done wins a tie at pass 1 and returns a correct answer
            [False, True, True],  # doomed at pass 1 on a correct answer
            [True, True, False],  # doomed at pass 2 on a wrong answer that would recover
            [True, True, False],  # no flag, reaches N and returns a correct answer
            [True, False, True],  # doomed at N, so the answer changes under the assumption and no passes are saved
        ])
        done = np.zeros(wrong.shape)
        doomed = np.zeros(wrong.shape)
        done[0, 0] = 1.0
        doomed[[0, 1, 2, 4], [0, 0, 1, 2]] = 1.0
        grid = RunGrid(3, 0.1, np.arange(1, 4), wrong, done, doomed)
        keep = cut.replay_actions(grid, 0.5, 0.5)
        self.assertEqual((keep['replay_correct'], keep['passes_saved'], keep['doomed']['flags']), (3, 5, 3))
        np.testing.assert_allclose(cut.expected_accuracy_after_doomed([keep], [0, 1 / 3, 0.5, 1]),
                                   [0.4, 0.6, 0.7, 1.0])

        done_only = cut.replay_actions(grid, 0.5, np.inf)
        np.testing.assert_allclose(cut.expected_accuracy_after_doomed([done_only], [0, 1]), [0.6, 0.6])
        np.testing.assert_allclose(cut.expected_accuracy_after_doomed([keep, done_only], [0, 1]), [0.5, 0.8])


class BaselineTests(unittest.TestCase):
    def groups(self, with_two):
        """Generated settings where signal 4 settles exactly when right now, signal 2 (if with_two) unless wrong now
        and ending right, signal 9 is unsettled exactly when wrong now and ending wrong; the rest are constant."""
        rows = synthetic_rows(n_problems=200, seed=3)
        groups = {}
        for N, T in sorted(set(zip(rows.index['N'].tolist(), rows.index['T'].tolist()))):
            here = (rows.index['N'] == N) & (rows.index['T'] == T)
            W = rows.W[here].reshape(200, -1).astype(bool)
            F = np.repeat(W[:, -1:], W.shape[1], axis=1)
            q = np.zeros((len(br.SPECS), *W.shape))
            q[4] = np.where(W, 5.0, -5.0)
            if with_two:
                q[2] = np.where(W & ~F, 5.0, -5.0)
            q[9] = np.where(W & F, 5.0, -5.0)
            groups[N, T] = (q, W, rows.index['problem_id'][here].reshape(200, -1)[:, 0])
        return groups

    def test_done_signal_may_stop_runs_that_end_wrong(self):
        grids = p2_baselines.grids_for(self.groups(with_two=True))
        self.assertEqual(p2_baselines.per_action_signals(grids)[0], 2)

    def test_all_settings_and_per_setting_signals_and_cutoffs(self):
        groups = self.groups(with_two=False)
        grids = p2_baselines.grids_for(groups)
        self.assertEqual(p2_baselines.per_action_signals(grids), (4, 9))
        settled = np.array(['low'] * len(br.SPECS))
        entry, results, alone = p2_baselines.choice_entry(grids, settled)
        self.assertEqual((entry['done_signal'], entry['doomed_signal']), (br.SPECS[4], br.SPECS[9]))
        for result in results:
            self.assertEqual((result['done']['false_positives'], result['doomed']['false_positives']), (0, 0))
        self.assertGreater(sum(r['passes_saved'] for r in results), 0.5 * sum(r['budgeted_passes'] for r in results))
        self.assertLessEqual(sum(r['passes_saved'] for r in alone), sum(r['passes_saved'] for r in results))
        for setting in p2_baselines.setting_choices(groups, settled):
            self.assertEqual((setting['done_signal'], setting['doomed_signal']), (br.SPECS[4], br.SPECS[9]))
            self.assertEqual(setting['replay_A']['doomed']['false_positives'], 0)


if __name__ == '__main__':
    unittest.main()
