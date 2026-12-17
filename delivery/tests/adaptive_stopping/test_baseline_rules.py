"""Small checks for the single-threshold baseline, with generated data (no recordings needed)."""

import unittest

import numpy as np

from law_refinement.adaptive_stopping import baseline_rules as BR
from law_refinement.adaptive_stopping.features import pass_grid
from law_refinement.adaptive_stopping.replay_rules import choose_thresholds


def brute_force(scores, error, passes, N):
    """Most passes saved by one rule within 1% false positives, then fewest false positives."""
    best = (-1, 0)
    for cut in [np.inf, *np.nextafter(np.unique(scores), -np.inf)]:
        hits = scores > cut
        first = np.where(hits.any(axis=1), hits.argmax(axis=1), len(passes) - 1)
        fired = hits.any(axis=1)
        false = int((fired & error[np.arange(len(first)), first]).sum())
        if false <= len(scores) // 100:
            best = max(best, (int((N - passes[first])[fired].sum()), -false))
    return best


class BaselineTests(unittest.TestCase):
    def test_scores_put_unsettled_high_and_stay_finite(self):
        signals = dict(X=np.array([[[1e-3, 0.0, np.nan]], [[0.5, 0.0, 2.0]]], dtype=np.float32),
                       settled=np.array(['low', 'high']))
        q = BR.scores(signals)
        self.assertTrue(np.isfinite(q).all())
        np.testing.assert_allclose(q[0, 0, 0], -3, rtol=1e-6)  # low-settled: +log10 x
        np.testing.assert_allclose(q[1, 0, 0], np.log10(2), rtol=1e-6)  # high-settled: -log10 x
        self.assertEqual(q[0, 0, 1], -1e300)  # an exact zero of a low-settled signal is the most settled
        self.assertEqual(q[1, 0, 1], 1e300)  # an exact zero of a high-settled signal is the least settled
        self.assertEqual(q[0, 0, 2], 1e300)  # NaN counts as unsettled.

    def test_each_rule_alone_matches_brute_force_and_the_other_never_fires(self):
        rng = np.random.default_rng(20261204)
        N, T, P = 12, 1.0, 120
        passes = pass_grid(N)
        for _ in range(6):
            q = rng.integers(-6, 7, (len(BR.SPECS), P, len(passes))).astype(np.float64)
            W = rng.random((P, len(passes))) < 0.3
            W[rng.random(P) < 0.5, -1] = False
            doomed_error = ~(W & W[:, -1:])
            for rule, error in (('done', W), ('doomed', doomed_error)):
                expected = []
                for k in range(len(BR.SPECS)):
                    g = BR.grid(N, T, W, q[k], None) if rule == 'done' else BR.grid(N, T, W, None, q[k])
                    _, (result,) = choose_thresholds([g])
                    other = 'doomed' if rule == 'done' else 'done'
                    self.assertEqual(result[other]['flags'], 0)
                    score = -q[k] if rule == 'done' else q[k]
                    self.assertEqual(brute_force(score, error, passes, N),
                                     (result['passes_saved'], -result[rule]['false_positives']))
                    expected.append((-result['passes_saved'], result[rule]['false_positives'], k))
                self.assertEqual(BR.best_signal(q, N, T, W, rule), min(expected)[2])

    def test_thresholds_read_in_the_signals_units(self):
        # Done fires when -q > cut; doomed when q > cut. q = log10 x (low settled) or -log10 x (high).
        self.assertEqual(BR.threshold_text('entropy:mean', 'low', 2.0, 'done'), '≤ 0.01')
        self.assertEqual(BR.threshold_text('margin:worst', 'high', 0.5, 'done'), '≥ 3.162')
        self.assertEqual(BR.threshold_text('entropy:mean', 'low', -1.0, 'doomed'), '≥ 0.1')
        self.assertEqual(BR.threshold_text('margin:worst', 'high', 1.0, 'doomed'), '≤ 0.1')
        self.assertEqual(BR.threshold_text('margin:worst', 'high', -5e-324, 'done'), '≥ 1')  # margin exactly 1
        self.assertEqual(BR.threshold_text('change', 'low', np.inf, 'done'), 'never')
        self.assertEqual(BR.threshold_text('change', 'low', np.nextafter(1e300, -np.inf), 'done'), '= 0')
        self.assertEqual(BR.threshold_text('entropy:mean', 'low', float(np.nextafter(1e300, -np.inf)), 'doomed'),
                         'NaN only')


if __name__ == '__main__':
    unittest.main()
