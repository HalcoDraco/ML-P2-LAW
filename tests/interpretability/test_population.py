"""Balanced sampling and clustered PCA statistics against dense calculations."""
import unittest

import numpy as np
import torch

from law_refinement.interpretability.geometry.population_analysis import dimensions, fixed_axis_ranges, pca
from law_refinement.interpretability.geometry.population_collect import positions_for_problem


class PopulationTests(unittest.TestCase):
    def test_positions_are_distinct_and_independent_of_batch_order(self):
        eligible = np.arange(17, 98)
        first = positions_for_problem(eligible, 13)
        positions_for_problem(eligible, 37)
        np.testing.assert_array_equal(first, positions_for_problem(eligible, 13))
        self.assertEqual(len(set(first)), 8)
        self.assertTrue(np.isin(first, eligible).all())
        with self.assertRaises(ValueError):
            positions_for_problem([1, 2], 13)

    def test_pca_matches_covariance_and_ignores_shared_translation(self):
        rng = np.random.default_rng(7)
        values = rng.normal(size=(128, 2)) @ rng.normal(size=(2, 9))
        x = torch.as_tensor(values, dtype=torch.float64)
        eigenvalues, _, _ = pca(x)
        expected = np.maximum(np.linalg.eigvalsh(np.cov(values, rowvar=False, bias=True))[::-1], 0)
        np.testing.assert_allclose(eigenvalues.numpy(), expected, atol=1.e-12)
        translated, _, _ = pca(x+torch.arange(9))
        np.testing.assert_allclose(eigenvalues.numpy(), translated.numpy(), atol=1.e-12)
        self.assertLessEqual(dimensions(eigenvalues)[0], 2)

    def test_problem_bootstrap_matches_literal_cluster_resampling(self):
        rng = np.random.default_rng(19)
        x = torch.as_tensor(rng.normal(size=(16, 8, 9)), dtype=torch.float64)
        x += torch.as_tensor(rng.normal(size=(16, 1, 9))*4, dtype=torch.float64)
        _, axes, centered = pca(x.reshape(-1, 9))
        scores = (centered @ axes).reshape(16, 8, 9)
        weights = rng.multinomial(16, np.full(16, 1/16), size=64)
        observed, error = fixed_axis_ranges(scores, torch.as_tensor(weights, dtype=torch.float64))
        ranks = []
        for weight in weights:
            repeated = scores[np.repeat(np.arange(16), weight)].numpy().reshape(-1, 9)
            variance = ((repeated-repeated.mean(0))**2).mean(0)
            ranks.append(1+int((variance.cumsum() < .9*variance.sum()).sum()))
        np.testing.assert_allclose(observed, np.quantile(ranks, [.025, .975]))
        self.assertLess(error, 1.e-12)

    def test_constant_population_has_zero_dimension(self):
        self.assertEqual(dimensions(torch.zeros(9, dtype=torch.float64)), (0, 0.))
        ranges, error = fixed_axis_ranges(torch.zeros(16, 8, 9, dtype=torch.float64),
                                          torch.ones(8, 16, dtype=torch.float64))
        np.testing.assert_array_equal(ranges, [0, 0])
        self.assertEqual(error, 0.)


if __name__ == "__main__":
    unittest.main()
