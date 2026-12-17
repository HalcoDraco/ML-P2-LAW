"""Independent dense-reference checks for exact online full-width statistics."""
import unittest
import numpy as np
import torch
from law_refinement.interpretability.geometry.full_width import MotionGram, cosine
from law_refinement.interpretability.geometry.structural_analysis import graphs


class FullWidthTests(unittest.TestCase):
    def test_online_matches_dense_after_subset_selection(self):
        rng = np.random.default_rng(83)
        x = rng.normal(size=(19, 11, 512)).astype(np.float32)
        x += rng.normal(size=(19, 1, 512)).astype(np.float32)*4
        stats = MotionGram()
        for frame in x:
            stats.add(torch.from_numpy(frame))
        selected = np.array([0, 2, 3, 8, 10])
        for metric, expected in graphs(x[:, selected]).items():
            np.testing.assert_allclose(cosine(stats.arrays(), selected, metric), expected, atol=1e-11)

    def test_constant_states_are_missing_not_spurious_cosines(self):
        x = np.ones((7, 6, 256), dtype=np.float32)
        stats = MotionGram()
        for frame in x:
            stats.add(torch.from_numpy(frame))
        self.assertTrue(np.isnan(cosine(stats.arrays(), np.arange(6), "vector_fluctuation")).all())


if __name__ == "__main__":
    unittest.main()
