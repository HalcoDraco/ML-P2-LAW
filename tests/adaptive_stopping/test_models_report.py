"""CPU checks of models_report.py on generated scores: the cutoffs as probabilities decide like the scores' cutoffs for
every rule, and each row's decision, read up to each run's first flag, counts the runs like p2_cutoffs.replay_actions
(ties between done and doomed included)."""

import unittest

import numpy as np
from scipy.special import expit, logsumexp

from law_refinement.adaptive_stopping import models_report as mr, report as rp
from law_refinement.adaptive_stopping.p2_cutoffs import replay_actions
from law_refinement.adaptive_stopping.p2_decisions import WAYS, way_scores
from law_refinement.adaptive_stopping.replay_rules import RunGrid


def generated_outputs(seed, n=4000):
    rng = np.random.default_rng(seed)
    u_W, u_F, u_FW = (rng.normal(0, 4, n) for _ in range(3))
    logits = rng.normal(0, 3, (n, 3))
    return dict(W=u_W[:, None], F=u_F[:, None], F_given_W=u_FW[:, None],
                cases=logits - logsumexp(logits, axis=1, keepdims=True))


def midpoints(scores, levels=(0.02, 0.3, 0.5, 0.8, 0.98)):
    """Cutoffs halfway between two neighbouring scores, so that no score sits on a cutoff."""
    values = np.unique(scores)
    at = (np.array(levels) * (len(values) - 1)).astype(int)
    return (values[at] + values[at + 1]) / 2


class CutoffTests(unittest.TestCase):
    def test_probabilities_decide_like_the_scores(self):
        for seed in range(3):
            outputs = generated_outputs(seed)
            p_W, p_F, p_FW = (expit(outputs[h][:, 0]) for h in ('W', 'F', 'F_given_W'))
            p = np.exp(outputs['cases'])
            for way in WAYS:
                done, doomed = way_scores(outputs, way)
                for c1, c2 in zip(midpoints(done), midpoints(doomed)[::-1], strict=True):
                    tau, theta = mr.cutoff_probabilities(way, float(c1), float(c2))
                    expected_done = p[:, 0] > 1 - tau if way == 'cases' else p_W < tau
                    expected_doomed = {'and': (p_W > theta) & (p_F > theta), 'product': p_W * p_F > theta,
                                       'chain': p_W * p_FW > theta, 'cases': p[:, 1] > theta}[way]
                    np.testing.assert_array_equal(done > c1, expected_done, err_msg=f'{seed} {way} done')
                    np.testing.assert_array_equal(doomed > c2, expected_doomed, err_msg=f'{seed} {way} doomed')
                self.assertEqual(mr.cutoff_probabilities(way, None, None), (None, None))

    def test_formatting(self):
        self.assertEqual(mr.probability(None), 'never')
        self.assertEqual(mr.probability(0.000682834), '0.0006828')
        self.assertEqual(mr.probability(0.98965), '0.9897')


class FirstFlagTests(unittest.TestCase):
    def test_rows_give_the_replays_first_flags(self):
        for seed in range(30):
            rng = np.random.default_rng(seed)
            R, K = 80, 9
            wrong = rng.random((R, K)) < rng.uniform(0.1, 0.9)
            done = rng.integers(0, 4, (R, K)).astype(float)    # few values: done and doomed often hit together
            doomed = rng.integers(0, 4, (R, K)).astype(float)
            grid = RunGrid(K, 1.0, np.arange(1, K + 1), wrong, done, doomed)
            case = np.where(wrong, np.where(wrong[:, -1:], 1, 2), 0)
            for cuts in [(0.5, 0.5), (1.5, 2.5), (2.5, 1.5), (2.5, 2.5), (np.inf, 1.5), (1.5, np.inf), (np.inf, np.inf)]:
                decision = mr.decide(np.column_stack((done.ravel(), doomed.ravel())), np.array(cuts)).reshape(R, K)
                np.testing.assert_array_equal(mr.first_flag_matrix(case, decision),
                                              rp.first_stop_matrix([replay_actions(grid, *cuts)]),
                                              err_msg=f'seed {seed}, cutoffs {cuts}')


if __name__ == '__main__':
    unittest.main()
