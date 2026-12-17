"""Check equal-clock interpolation and equal-pass matching on unequal grids."""
import unittest

import numpy as np

from law_refinement.interpretability.clock import alignment_costs, clock_window, distances


class ClockTests(unittest.TestCase):
    def test_alignment_uses_shared_window_and_interpolates_on_target_grid(self):
        short = np.array([.95, .75, .50, .25, .05])
        long = np.array([.95, .85, .65, .45, .25, .05])
        matrix = np.abs(short[:, None] - long[None, :])
        indices = clock_window(short, long, [.25, .85])
        np.testing.assert_array_equal(indices, [1, 2, 3])
        targets = np.stack([short[indices], long[indices]])
        same_clock, same_pass = alignment_costs(matrix, indices, long, targets)
        self.assertAlmostEqual(same_clock, (.1 + .075) / 3)
        self.assertAlmostEqual(same_pass, .15)

    def test_relative_distance_uses_norms_of_both_full_width_vectors(self):
        short = np.array([[[3, 0], [0, 4]]])
        long = np.array([[[3, 0], [0, 4]], [[3, 0], [0, 0]]])
        actual = distances(short, long)["relative_l2"]
        np.testing.assert_allclose(actual, [[0., 1.]])
