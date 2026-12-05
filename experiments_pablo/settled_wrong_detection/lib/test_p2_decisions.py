"""CPU checks of stage 15 (part 2): the four ways' scores and cutoffs, argmax beside the 3 cases, and the
all-settings one-signal baseline, on generated runs."""

import unittest

import numpy as np
from scipy.special import expit, log_softmax

from . import baseline_rules as br, p2_baselines, p2_decisions as dec
from .p2_heads import OPTIONS, ROUTES
from .p2_rows import HEADS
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
                for rule in ('done', 'doomed'):
                    self.assertLessEqual(setting[rule]['false_positives'], setting['runs'] // 100)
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


class BaselineTests(unittest.TestCase):
    def test_all_settings_signal_and_cutoffs(self):
        rows = synthetic_rows(n_problems=200, seed=3)
        groups = {}
        rng = np.random.default_rng(4)
        for N, T in sorted(set(zip(rows.index['N'].tolist(), rows.index['T'].tolist()))):
            here = (rows.index['N'] == N) & (rows.index['T'] == T)
            W = rows.W[here].reshape(200, -1)
            q = rng.normal(size=(len(br.SPECS), *W.shape))
            q[4] = np.where(W, 5.0, -5.0) + rng.normal(0, 0.1, W.shape)   # settles exactly when right now
            q[9] = np.where(W & np.repeat(W[:, -1:], W.shape[1], axis=1), 5.0, -5.0)  # wrong now and ends wrong
            groups[N, T] = (q, W, rows.index['problem_id'][here].reshape(200, -1)[:, 0])
        self.assertEqual(p2_baselines.best_signal_all(groups, 'done'), 4)
        self.assertEqual(p2_baselines.best_signal_all(groups, 'doomed'), 9)
        grids = [br.grid(N, T, W, q[4], q[9]) for (N, T), (q, W, _) in groups.items()]
        cuts, results = dec.choose_thresholds(grids)
        for result in results:  # the search may spend the 1% budget when that saves passes
            self.assertLessEqual(result['done']['false_positives'], result['runs'] // 100)
            self.assertLessEqual(result['doomed']['false_positives'], result['runs'] // 100)
        self.assertGreater(sum(r['passes_saved'] for r in results), 0.5 * sum(r['budgeted_passes'] for r in results))


if __name__ == '__main__':
    unittest.main()
