"""CPU checks of the out-of-fold refits for A's fresh runs (reset_frontier_heads.py) on a small generated task: after
stage 13, every fold's refits of base and stacked configurations reproduce stage 13's out-of-fold outputs, and new
rows of a fold are scored with that fold's models and its per-slot Route B model."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from law_refinement.adaptive_stopping import p2_heads as heads, p2_models as m, reset_frontier_heads as rf
from law_refinement.adaptive_stopping.p2_rows import HEADS
from .test_p2_heads import TINY, synthetic_rows
from .test_stage1 import CACHE


class RefitTests(unittest.TestCase):
    def test_refits_reproduce_stage_13_and_score_new_rows(self):
        rows = synthetic_rows()
        signature = dict(test=True)
        # One thread, as in the study's workers: stage 13 below fits in this process (workers=1) and refit_folds
        # pins one thread (p2_heads._init_worker). On more threads the float32 GRU fits differ by ~3e-7 > 1e-9.
        heads._init_worker()
        with (tempfile.TemporaryDirectory(dir=CACHE) as directory, patch.dict(heads.GRIDS, TINY),
              patch.object(m, 'GRU_MAX_EPOCHS', 4), patch.object(m, 'GRU_PATIENCE', 2)):
            out = Path(directory) / 'stage13'
            heads.stage13('toy', rows, out, 1, signature, log=lambda *_: None)
            cv, oof = heads.read_stage13('toy', out)
            rules = sorted({(r, o, h) for r in (*heads.COMBINED, *heads.RECURRENT) for o in heads.OPTIONS
                            for h in HEADS} | {('signals', 'off', 'cases'), ('route_a_full', 'on', 'W')})
            base = rf.base_of(rules)
            self.assertEqual({c[0] for c in base}, set(heads.BASE_ROUTES))
            results = rf.refit_folds('toy', rows, cv, oof, rules, base, workers=1, stage13_dir=out)
            self.assertEqual(sorted(results), list(range(5)))
            for f, result in results.items():
                self.assertEqual(set(result['models']), set(rules) | set(base))
                differences = rf.check_fold(rows, oof, result['models'], f)
                self.assertLessEqual(max(differences.values()), 1e-9, msg=(f, differences))
            # A changed model is caught: fold 1's models on fold 0's rows differ from stage 13.
            wrong = rf.check_fold(rows, oof, results[1]['models'], 0)
            self.assertGreater(max(wrong.values()), 1e-3)
            # New runs of the same problems (other noise), scored fold by fold.
            fresh = synthetic_rows(seed=5)
            np.testing.assert_array_equal(fresh.fold, rows.fold)
            requested = []
            real = rf.route_b_features

            def features(rows_, version, model):
                requested.append(model)
                return real(rows_, version, model)

            for f in range(5):
                part = rf.subset(fresh, rf.fold_runs(fresh, f))
                self.assertTrue(np.all(part.fold == f))
                requested.clear()
                with patch.object(rf, 'route_b_features', features):
                    outputs = rf.score_rows(part, results[f]['models'], rules, f)
                self.assertEqual(set(requested), {f'fold{f}'})
                for (route, option, head), values in outputs.items():
                    self.assertEqual(values.shape, (len(part), 3 if head == 'cases' else 1))
                    self.assertTrue(np.isfinite(values).all(), msg=(route, option, head))
            # subset keeps whole runs in order.
            part = rf.subset(rows, np.array([3, 1]))
            self.assertEqual(part.runs, [(0, rows.runs[3][1] - rows.runs[3][0]),
                                         (rows.runs[3][1] - rows.runs[3][0],
                                          rows.runs[3][1] - rows.runs[3][0] + rows.runs[1][1] - rows.runs[1][0])])
            np.testing.assert_array_equal(part.W, np.concatenate((rows.W[slice(*rows.runs[3])],
                                                                  rows.W[slice(*rows.runs[1])])))


if __name__ == '__main__':
    unittest.main()
