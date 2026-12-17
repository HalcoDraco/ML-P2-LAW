"""Offline checks of the pipeline: the plan of recordings (stage 12 and the reset runs) for the checkpoints and
output folder of configs/adaptive_stopping.toml, and the split fits of the heads, with generated data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from law_refinement.adaptive_stopping.config import DATA, MODELS, TASKS
from law_refinement.adaptive_stopping.p2_recordings import P2
from law_refinement.adaptive_stopping.pipeline.sample import runs_for
from law_refinement.adaptive_stopping.pipeline import heads
from law_refinement.adaptive_stopping.pipeline.recordings import originals, fresh, five
from law_refinement.adaptive_stopping import p2_heads as h, p2_models as m, p2_evaluate
from .test_p2_heads import synthetic_rows
import numpy as np


class Replication(unittest.TestCase):
    def test_plan(self):
        from law_refinement.adaptive_stopping.pipeline import recordings as replication
        from law_refinement.adaptive_stopping import reset_runs
        with TemporaryDirectory() as tmp:  # outside the repository: it only holds the plan's selection.json
            path = Path(tmp) / 'selection.json'
            with patch.object(reset_runs, 'SELECTION', path), patch.object(replication, 'SELECTION', path):
                replication.plan_resets()
                runs = runs_for('first') + originals() + fresh()
        self.assertEqual(len({r.out for r in runs}), 1208)
        for r in runs:
            self.assertTrue(r.out.is_relative_to(DATA))
            self.assertEqual(r.spec['model'], MODELS[r.task])
            self.assertNotIn('--p2-part1-route-b', r.command(4))
            self.assertNotEqual(r.chunk, 'B4')
        self.assertEqual(p2_evaluate.SPLITS, {t: ('B',) for t in TASKS})
        self.assertEqual(P2, h.STAGE13.parent)
        self.assertEqual(P2, five.FRONTIER.parent)

    def test_split_grid(self):
        rows = synthetic_rows()
        with patch.dict(h._STATE, rows=rows):
            for head in h.HEADS:
                ref = h.base_cv_unit(heads.FULL, head, 2)[head]
                with patch.object(m, 'Design', heads.PackedDesign):
                    out = heads.combine([heads.candidate(head, 2, k) for k in range(len(h.GRIDS['full_C']))])
                for key in ('losses', 'pred'):
                    np.testing.assert_array_equal(out[key], ref[key])
                self.assertEqual(out['fits'], ref['fits'])

    def test_pack(self):
        rng = np.random.default_rng(0)
        X, t = rng.normal(size=(80, 2304)).astype('f'), rng.normal(size=(80, 4)).astype('f')
        rows, w, y = np.arange(0, 80, 2), np.ones(40), np.arange(40) % 3
        def fit(cls):
            design = cls([X, t])
            model = m.fit_logistic(design, rows, y, w, 0.01, 'off', 3)
            return model.raw(design, rows)
        np.testing.assert_array_equal(fit(m.Design), fit(heads.PackedDesign))


if __name__ == '__main__':
    unittest.main()
