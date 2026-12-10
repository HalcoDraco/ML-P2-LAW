"""Regression checks on statistical units, geometry nuisances and position masks."""
import unittest

import numpy as np

from BAIGES.interpretability.analysis import summary
from BAIGES.interpretability.geometry.deep_geometry import spectrum
from BAIGES.interpretability.geometry.extract_core import masks
from BAIGES.interpretability.geometry.structural_analysis import graphs
from BAIGES.interpretability.revision.data import pairing


class MetricsTests(unittest.TestCase):
    def test_motion_graph_removes_global_motion_and_constant_velocity(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(32, 7, 12))
        common = rng.normal(size=(32, 1, 12)) * 4
        velocity = np.arange(32)[:, None, None] * rng.normal(size=(1, 7, 12))
        expected = graphs(x)["vector_fluctuation"]
        observed = graphs(x + common + velocity)["vector_fluctuation"]
        np.testing.assert_allclose(expected, observed, atol=1e-12)

    def test_rank_one_and_inactive_spectra(self):
        axis = np.arange(5.) - 2
        x = axis[:, None] * np.array([[1., 2., 3.]])
        pr, d90, _ = spectrum(x)
        self.assertAlmostEqual(float(pr), 1.)
        self.assertEqual(int(d90), 1)
        pr, d90, _ = spectrum(np.ones((5, 3)))
        self.assertEqual((float(pr), int(d90)), (0., 0))

    def test_pairing_is_bijective_and_blocks_keep_reverse_pairs(self):
        rows = [dict(id=str(i), length=i) for i in range(9)]
        links = pairing(rows, lambda row: row["length"])
        self.assertEqual({value[0] for value in links.values()}, set(range(9)))
        self.assertTrue(all(source != target for source, (target, _) in links.items()))
        for source, (target, block) in links.items():
            self.assertEqual(links[target][1], block)

    def test_paired_block_statistics_do_not_count_reverse_pairs_independently(self):
        # Two reverse directions in each of two blocks: only two independent units.
        result = summary([(0, 0, 1), (1, 0, 1), (2, 1, 1), (3, 1, 1)])
        self.assertEqual((result["n"], result["blocks"]), (4, 2))
        self.assertAlmostEqual(result["p"], .5)

    def test_final_eos_mask_excludes_prompt_and_padding(self):
        tokens = np.array([[7, 8, 9, 0, 4, 5], [7, 8, 2, 3, 0, 6]])
        generated, relevant = masks("math", {}, tokens, 2, 0)
        np.testing.assert_array_equal(generated, [False, False, True, True, True, True])
        np.testing.assert_array_equal(relevant, [False, False, True, True, True, False])


if __name__ == "__main__":
    unittest.main()
