"""CPU checks of stage 11's per-slot models (part 2), with generated data and no GPU."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from law_refinement.adaptive_stopping import features, hidden_states, p2_route_b as p2
from .test_p2_recorder import random_metrics
from .test_stage1 import CACHE


class Stage11Tests(unittest.TestCase):
    def test_losses(self):
        z = torch.tensor([[-30., -2., 0., 3.], [25., 1., -1., -4.]], dtype=torch.float64)
        y = torch.tensor([[1, 0, 1, 0], [0, 1, 1, 1]], dtype=torch.bool)
        torch.testing.assert_close(p2.slot_loss(z, y, 'logloss'),
                                   F.binary_cross_entropy_with_logits(z, y.double(), reduction='none'))
        p = torch.sigmoid(z)
        expected = torch.where(y, -0.25 * (1 - p) ** 2 * F.logsigmoid(z), -0.75 * p ** 2 * F.logsigmoid(-z))
        torch.testing.assert_close(p2.slot_loss(z, y, 'focal'), expected)

    def test_early_stopping_is_scale_free(self):
        # Part 1's absolute 1e-4 would stop a focal fit, whose loss is about ten times smaller, before a log-loss fit.
        for scale in (1e-3, 1.0, 1e3):
            self.assertTrue(p2.improves(scale * 0.0299, scale * 0.03))
            self.assertFalse(p2.improves(scale * 0.02995, scale * 0.03))
        self.assertTrue(p2.improves(0.5, math.inf))

    def test_weight_decay_choice_prefers_the_largest_decay_within_the_tolerance(self):
        grid = [dict(weight_decay=1e-4, best_validation_loss=0.0300), dict(weight_decay=1e-2, best_validation_loss=0.0299),
                dict(weight_decay=1e-1, best_validation_loss=0.02998), dict(weight_decay=1.0, best_validation_loss=0.0310)]
        self.assertEqual(p2.choose_weight_decay(grid)['weight_decay'], 1e-1)  # within 0.3% of 0.0299; 1.0 is not
        self.assertEqual(p2.choose_weight_decay(grid[:1])['weight_decay'], 1e-4)

    def test_decay_applies_to_the_linear_weights_only(self):
        data = SimpleNamespace(blocks=torch.zeros(2, 4, 3), side=torch.randn(4, len(p2.SIDE_INPUTS_V2)),
                               weight=torch.ones(4, 4))
        model = p2.SlotModelV2(data, torch.arange(4), p2.version_columns('plus'))
        groups = p2.optimizer_for(model, 0.5).param_groups
        decayed = {id(p) for g in groups if g['weight_decay'] == 0.5 for p in g['params']}
        self.assertEqual(decayed, {id(model.linear.weight)})
        self.assertEqual({id(p) for g in groups for p in g['params']}, {id(p) for p in model.parameters()})

    def test_side_inputs_are_the_clock_and_transformed_signals(self):
        metrics, step0 = random_metrics(n_problems=2, N=20, slots=3)
        metrics['gen_len'] = metrics['gen_mask'].sum(axis=1)
        lengths = metrics['gen_len']
        passes = np.array([[1, 2, 4, 20], [2, 4, 16, 19]])
        offsets = np.concatenate(([0], np.repeat(lengths, 4).cumsum()))
        blocks = np.arange(2 * offsets[-1] * 3, dtype=np.float16).reshape(2, offsets[-1], 3)
        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            path = Path(directory)
            np.savez(path / 'metrics.npz', **metrics)
            np.savez(path / 'step0.npz', **step0)
            recording = SimpleNamespace(first=path, name='A0', ids=[37, 21], N=20, T=0.5)
            data = p2.load_slots_v2([p2.read_sample.__globals__['Sample'](recording, blocks, passes, offsets)],
                                    np.array([21, 37]), torch.device('cpu'))
        side = data.side.numpy()
        for row, problem in enumerate((1, 0)):  # problem index of ids 37 and 21
            for j, s in enumerate(passes[row]):
                lo, hi = offsets[4 * row + j:4 * row + j + 2]
                np.testing.assert_allclose(side[lo:hi, :4], np.broadcast_to(
                    [math.log(s), metrics['t'][s - 1], math.log(20), math.log(0.5)], (hi - lo, 4)), rtol=1e-6)
                np.testing.assert_array_equal(side[lo:hi, 4:], features.transform_slot_signals(
                    features.slot_signals(metrics, step0, row, s)[:lengths[row]]))
                self.assertTrue((data.problem[lo:hi] == problem).all())
        self.assertEqual(p2.version_columns('minus'), [0, 1, 2, 3])
        self.assertEqual(len(p2.version_columns('plus')), 12)

    def test_fits_export_bundles_the_recorder_applies(self):
        ids = np.arange(100, 120)
        folds = np.repeat(np.arange(5), 4)
        final_wrong = ids % 2 == 0
        rng = torch.Generator().manual_seed(7)
        n = 60
        blocks = torch.randn(2, n, 3, generator=rng).half()
        side = torch.randn(n, len(p2.SIDE_INPUTS_V2), generator=rng)
        side[:, 2:4] = torch.tensor([math.log(20), math.log(0.5)])
        data = p2.SlotData(blocks, side, side[:, 4:8] > 0.3, torch.full((n, 4), 1 / 12),
                           np.repeat(np.arange(20), 3), np.ones(n, dtype=bool))
        spec = {'model': 'example', 'N': 20, 'T': 0.5}
        samples = [SimpleNamespace(recording=SimpleNamespace(spec=spec))]
        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            out = Path(directory)
            with (patch.object(p2, 'load_slots_v2', return_value=data), patch.object(p2, 'MAX_EPOCHS', 3),
                  patch.object(p2, 'BATCH_SIZE', 16)):
                results = p2.fit_task('example', samples, ids, final_wrong, folds, out, device=torch.device('cpu'))
            self.assertEqual(set(results), {'plus_focal', 'plus_logloss', 'minus_focal', 'minus_logloss'})
            for key, result in results.items():
                version, loss = key.split('_')
                path = out / p2.bundle_name('example', version, loss)
                bundle = hidden_states.RouteBV2(path, 2, 3, 20, 0.5, torch.device('cpu'))
                self.assertEqual(bundle.sha256, result['sha256'])
                self.assertIsNotNone(result['held_out']['mean_auprc'])
                for i, (name, stats) in enumerate(result['fits'].items()):
                    held_out = set(ids[folds == i])
                    self.assertTrue(held_out.isdisjoint(stats['early_stopping_problem_ids']))
                    self.assertEqual(len(stats['refit']), stats['epochs'])
                # A fresh refit of fold0 gives the logits the recorder computes.
                fit = result['fits']['fold0']
                with patch.object(p2, 'BATCH_SIZE', 16):
                    model, _, _ = p2.fit(data, data.indices(np.flatnonzero(folds)), fit['epochs'], p2.SEED + 1,
                                         p2.version_columns(version), loss)
                h = F.layer_norm(blocks.float(), (3,), eps=hidden_states.LAYER_NORM_EPS)
                applied = sum(F.linear(layer, weights[:4]) for layer, weights in zip(h, bundle.hidden_weight))
                bias = torch.stack([bundle.bias_at(math.exp(float(a)), float(b))[:4] for a, b in side[:, :2]])
                applied = applied + bias
                if bundle.signal_weight is not None:
                    applied = applied + F.linear(side[:, 4:], bundle.signal_weight[:4])
                torch.testing.assert_close(applied, model(blocks, side), rtol=1e-4, atol=1e-4)

    def test_weight_decay_grid_is_chosen_inside_each_fit(self):
        ids = np.arange(100, 120)
        folds = np.repeat(np.arange(5), 4)
        final_wrong = ids % 2 == 0
        rng = torch.Generator().manual_seed(11)
        n = 60
        blocks = torch.randn(2, n, 3, generator=rng).half()
        side = torch.randn(n, len(p2.SIDE_INPUTS_V2), generator=rng)
        side[:, 2:4] = torch.tensor([math.log(20), math.log(0.5)])
        data = p2.SlotData(blocks, side, side[:, 4:8] > 0.3, torch.full((n, 4), 1 / 12),
                           np.repeat(np.arange(20), 3), np.ones(n, dtype=bool))
        spec = {'model': 'example', 'N': 20, 'T': 0.5}
        samples = [SimpleNamespace(recording=SimpleNamespace(spec=spec))]
        decays = (1e-4, 1.0)
        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            out = Path(directory)
            with patch.object(p2, 'load_slots_v2', return_value=data), patch.object(p2, 'BATCH_SIZE', 16):
                results = p2.fit_task('example', samples, ids, final_wrong, folds, out, device=torch.device('cpu'),
                                      versions=('plus',), losses=('logloss',), weight_decays=decays, max_epochs=3)
            self.assertEqual(set(results), {'plus_logloss'})
            result = results['plus_logloss']
            bundle = hidden_states.RouteBV2(out / result['bundle'], 2, 3, 20, 0.5, torch.device('cpu'))
            for name, stats in result['fits'].items():
                self.assertEqual([g['weight_decay'] for g in stats['grid']], list(decays))
                chosen = p2.choose_weight_decay(stats['grid'])
                self.assertEqual(stats['weight_decay'], chosen['weight_decay'])
                self.assertEqual(stats['epochs'], chosen['epochs'])
            # A fresh refit of fold0 with its chosen decay gives the logits the recorder computes.
            fit = result['fits']['fold0']
            with patch.object(p2, 'BATCH_SIZE', 16):
                model, _, _ = p2.fit(data, data.indices(np.flatnonzero(folds)), fit['epochs'], p2.SEED + 1,
                                     p2.version_columns('plus'), 'logloss', weight_decay=fit['weight_decay'])
            h = F.layer_norm(blocks.float(), (3,), eps=hidden_states.LAYER_NORM_EPS)
            applied = sum(F.linear(layer, weights[:4]) for layer, weights in zip(h, bundle.hidden_weight))
            applied = applied + torch.stack([bundle.bias_at(math.exp(float(a)), float(b))[:4] for a, b in side[:, :2]])
            applied = applied + F.linear(side[:, 4:], bundle.signal_weight[:4])
            torch.testing.assert_close(applied, model(blocks, side), rtol=1e-4, atol=1e-4)


if __name__ == '__main__':
    unittest.main()
