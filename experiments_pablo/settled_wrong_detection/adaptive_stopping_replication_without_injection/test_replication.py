"""Offline checks for the replication. Run this module separately from the parent study tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from .setup_study import DATA, MODELS, P2, TASKS, first, rec
from .sample import runs_for
from . import heads
from .replication import originals, fresh, five
from experiments_pablo.settled_wrong_detection.lib import p2_heads as h, p2_models as m, p2_evaluate
from experiments_pablo.settled_wrong_detection.lib.test_p2_heads import synthetic_rows
import numpy as np


class Replication(unittest.TestCase):
    def test_plan(self):
        from . import replication
        from experiments_pablo.settled_wrong_detection.lib import reset_runs
        with TemporaryDirectory(dir=DATA.parent) as tmp:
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

    def test_merge(self):
        # The first replication's own bundles stand in for a new Sudoku fit: merging must give back its folder.
        import json, shutil
        from . import slots
        from .setup_study import REUSE, REUSED
        source = REUSE / 'p2' / 'route_b_models'
        saved = json.loads((source / 'training.json').read_text())
        with TemporaryDirectory(dir=DATA.parent) as tmp:
            tmp = Path(tmp)
            new, staging, out = tmp / 'new', tmp / 'staging', tmp / 'out'
            for folder, tasks in ((new, slots.TRAINED), (staging, REUSED)):
                folder.mkdir()
                for t in tasks:
                    shutil.copy2(source / saved['tasks'][t]['plus_logloss']['bundle'], folder)
                (folder / 'training.json').write_text(json.dumps(dict(
                    settings=saved['settings'], tasks={t: saved['tasks'][t] for t in tasks})))
            with patch.object(slots, 'NEW', new), patch.object(slots, 'STAGING', staging), \
                    patch.object(slots.route, 'OUT', out), patch.object(slots, 'P2', tmp):
                slots.merge()
            merged = json.loads((out / 'training.json').read_text())
            self.assertEqual(merged, saved)
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             sorted(p.name for p in source.iterdir() if p.name != 'loss.json'))
            for p in out.glob('*.npz'):
                self.assertEqual((p.read_bytes()), (source / p.name).read_bytes())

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
