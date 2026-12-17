"""CPU checks for sampled slot labels, problem splits and the replay model bundles."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from law_refinement.adaptive_stopping import hidden_states, train_route_b as train
from .test_stage1 import CACHE, metrics_for


class Stage4Tests(unittest.TestCase):
    def test_targets_count_transitions_and_mask_horizons_past_the_end(self):
        top = np.zeros((20, 2), dtype=int)
        top[1, 0] = 1  # Changes and returns to zero inside a four-pass horizon.
        top[-1, 1] = 1
        y, valid = train.slot_labels(top, np.array([1, 4, 16, 19, 20]))
        np.testing.assert_array_equal(valid, [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 1],
                                              [1, 0, 0, 1], [0, 0, 0, 0]])
        np.testing.assert_array_equal(y[:, 0], [[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0],
                                                [0, 0, 0, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(y[:, 1], [[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1],
                                                [1, 0, 0, 1], [0, 0, 0, 0]])
        for length in (2, 7):
            weights = train.slot_weights(valid, length)
            self.assertAlmostEqual(weights.sum() * length, 1.0)
            np.testing.assert_allclose(weights.sum(axis=0) * length, 0.25)
            self.assertTrue((weights[~valid] == 0).all())

    def test_packed_slots_align_with_signals_and_problem_ids(self):
        top = np.tile([[[0, 1]], [[1, -1]]], (1, 20, 1))
        top[0, 1, 0] = 2
        metrics, step0 = metrics_for(top)
        metrics['gen_len'] = np.array([2, 1])
        passes = np.array([[1, 2, 4, 20], [2, 4, 16, 19]])
        offsets = np.array([0, 2, 4, 6, 8, 9, 10, 11, 12])
        blocks = np.arange(2 * 12 * 3, dtype=np.float16).reshape(2, 12, 3)
        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            path = Path(directory)
            np.savez(path / 'metrics.npz', **metrics)
            np.savez(path / 'step0.npz', **step0)
            recording = SimpleNamespace(first=path, name='A0', ids=[37, 21], N=20, T=0.5)
            data = train.load_slots([train.Sample(recording, blocks, passes, offsets)],
                                    np.array([21, 37]), torch.device('cpu'))
        np.testing.assert_array_equal(data.blocks.numpy(), blocks)
        np.testing.assert_array_equal(data.indices([1]).numpy(), np.arange(6))
        np.testing.assert_array_equal(data.indices([0]).numpy(), np.arange(8, 12))
        self.assertAlmostEqual(float(data.weight[:8].sum()), 1.0)
        self.assertAlmostEqual(float(data.weight[8:].sum()), 1.0)
        np.testing.assert_allclose(data.side[:2, :2], np.broadcast_to(np.log([20, 0.5]), (2, 2)))
        np.testing.assert_allclose(data.side[:2, 2:], train.slot_signals(metrics, step0, 0, 1))
        np.testing.assert_array_equal(data.target[0], True)
        np.testing.assert_array_equal(data.target[1], False)

    def test_nested_problem_splits_and_export_to_recorder(self):
        ids = np.arange(100, 120)
        folds = np.repeat(np.arange(5), 4)
        final_wrong = ids % 2 == 0
        rng = torch.Generator().manual_seed(77)
        dtype = torch.float32
        blocks = torch.randn(2, 60, 3, generator=rng, dtype=dtype).half()
        side = torch.randn(60, len(train.SIDE_INPUTS), generator=rng, dtype=dtype)
        side[:, :2] = torch.tensor(np.log([20, 0.5]), dtype=dtype)
        data = train.SlotData(blocks, side, side[:, :4] > 0.3, torch.full((60, 4), 1 / 12),
                              np.repeat(np.arange(20), 3), np.ones(60, dtype=bool))
        spec = {'model': 'example', 'N': 20, 'T': 0.5}
        samples = [SimpleNamespace(recording=SimpleNamespace(spec=spec))]
        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            out = Path(directory)
            with (patch.object(train, 'load_slots', return_value=data),
                  patch.object(train, 'MAX_EPOCHS', 2), patch.object(train, 'BATCH_SIZE', 16)):
                result = train.fit_task('example', samples, ids, final_wrong, folds, out)
            path = out / 'example.npz'
            replay = hidden_states.RouteB(path, 2, 3, 20, 0.5, torch.device('cpu'))
            self.assertEqual(replay.sha256, result['sha256'])
            for i, (name, stats) in enumerate(result['fits'].items()):
                held_out = set(ids[folds == i])
                self.assertTrue(held_out.isdisjoint(stats['early_stopping_problem_ids']))
                self.assertEqual(stats['train_problems'], len(ids) - len(held_out))
                self.assertEqual(len(stats['refit']), stats['epochs'])
                self.assertEqual('held_out' in stats, bool(held_out), msg=name)

            # A fresh refit of fold0 must give the logits that the recorder will pool.
            fit = result['fits']['fold0']
            with patch.object(train, 'BATCH_SIZE', 16):
                model, _, _ = train.fit(data, data.indices(np.flatnonzero(folds)), fit['epochs'], train.SEED + 1)
            h = F.layer_norm(blocks.float(), (3,), eps=hidden_states.LAYER_NORM_EPS)
            applied = sum(F.linear(layer, weights[:4]) for layer, weights in zip(h, replay.hidden_weight))
            applied += F.linear(side[:, 2:], replay.signal_weight[:4], replay.bias[:4])
            torch.testing.assert_close(applied, model(blocks, side), rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(sum(h['weight'] for h in result['out_of_fold']['horizons'].values()), 20, places=5)
