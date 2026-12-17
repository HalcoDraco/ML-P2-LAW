"""Test of the older trajectory-geometry spectrum (moved from tests/interpretability/test_metrics.py)."""
import unittest

import numpy as np

from older_geometry.deep_geometry import spectrum


class SpectrumTest(unittest.TestCase):
    def test_rank_one_and_inactive_spectra(self):
        axis = np.arange(5.) - 2
        x = axis[:, None] * np.array([[1., 2., 3.]])
        pr, d90, _ = spectrum(x)
        self.assertAlmostEqual(float(pr), 1.)
        self.assertEqual(int(d90), 1)
        pr, d90, _ = spectrum(np.ones((5, 3)))
        self.assertEqual((float(pr), int(d90)), (0., 0))


if __name__ == "__main__":
    unittest.main()
