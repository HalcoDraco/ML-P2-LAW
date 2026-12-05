"""Small checks for the product rule, with generated data (no recordings needed)."""

import unittest

import numpy as np
from scipy.special import expit

from . import product_rule as PR
from .features import pass_grid
from .replay_rules import group_runs, replay


def generated_rows(rng, settings, problems):
    """Rows ordered by setting, problem and grid pass, as in the saved scores, with labels that end with F."""
    parts = []
    for N, T in settings:
        passes = pass_grid(N)
        for problem in range(problems):
            W = rng.random(len(passes)) < 0.5
            parts.append(dict(N=np.full(len(passes), N), T=np.full(len(passes), T),
                              problem_id=np.full(len(passes), problem), pass_s=passes,
                              W=W, F=np.full(len(passes), W[-1]), weight=np.full(len(passes), 1 / len(passes))))
    rows = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    index = {key: rows[key] for key in ('problem_id', 'pass_s', 'N', 'T')}
    return index, np.column_stack([rows['W'], rows['F']]), rows['weight']


class ProductRuleTests(unittest.TestCase):
    def test_log_product_is_the_log_of_both_probabilities_and_stays_finite(self):
        z = np.array([[0.3, -1.2], [4.0, 2.5], [-800.0, 3.0], [800.0, 800.0]])
        expected = np.log(expit(z[:2, 0]) * expit(z[:2, 1]))
        np.testing.assert_allclose(PR.log_product(z)[:2], expected, rtol=1e-12)
        self.assertTrue(np.isfinite(PR.log_product(z)).all())
        np.testing.assert_allclose(PR.log_product(z)[2], -800 - np.log1p(np.exp(-3.0)), rtol=1e-12)
        self.assertEqual(PR.log_product(z)[3], 0.0)

    def test_grids_keep_the_runs_and_take_the_product_rows_by_setting(self):
        rng = np.random.default_rng(20261205)
        index, y, weight = generated_rows(rng, ((12, 1.0), (20, 0.5)), problems=7)
        order = np.r_[np.flatnonzero(index['N'] == 20), np.flatnonzero(index['N'] == 12)]  # settings interleaved
        index, y, weight = {key: value[order] for key, value in index.items()}, y[order], weight[order]
        z = rng.normal(0, 3, y.shape)
        for grid, product in zip(group_runs(index, y, z, weight), PR.product_grids(index, y, z, weight), strict=True):
            rows = (index['N'] == grid.N) & (index['T'] == grid.T)
            np.testing.assert_array_equal(product.wrong, grid.wrong)
            np.testing.assert_array_equal(product.done_scores, grid.done_scores)
            np.testing.assert_array_equal(product.doomed_scores, PR.log_product(z[rows]).reshape(grid.wrong.shape))

    def test_the_product_and_the_minimum_can_disagree_and_done_still_wins_a_tie(self):
        # p(W) = 0.99, p(F) = 0.88: the minimum (0.88) clears 0.87, the product (0.8712) does not clear 0.875.
        index, y, weight = generated_rows(np.random.default_rng(0), ((2, 1.0),), problems=1)
        y[:] = True
        z = np.log(np.array([[0.99 / 0.01, 0.88 / 0.12], [0.99 / 0.01, 0.88 / 0.12]]))
        (minimum,), (product,) = list(group_runs(index, y, z, weight)), list(PR.product_grids(index, y, z, weight))
        self.assertEqual(replay(minimum, np.inf, np.log(0.87 / 0.13))['doomed']['flags'], 1)
        self.assertEqual(replay(product, np.inf, np.log(0.875))['doomed']['flags'], 0)
        self.assertEqual(replay(product, np.inf, np.log(0.87))['doomed']['flags'], 1)
        self.assertEqual(replay(product, -np.inf, np.log(0.87))['done']['flags'], 1)


if __name__ == '__main__':
    unittest.main()
