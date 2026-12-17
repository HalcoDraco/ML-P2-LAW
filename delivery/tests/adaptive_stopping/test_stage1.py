"""Small CPU checks for stage 1, code, with generated data and no checkpoints."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from law_refinement.adaptive_stopping import features, hidden_states, run_recordings


CACHE = Path(tempfile.gettempdir())  # parent of the tests' temporary folders: outside the repository


def metrics_for(top):
    """Two problems of different generated lengths. The second has a padded slot."""
    top = np.array(top, dtype=np.int32)
    gen = top[:, 0] >= 0
    metric = np.broadcast_to(np.where(gen, 0.25, np.nan)[:, None, :], top.shape).astype(np.float32)
    initial = dict(top1_id=np.array([[0, 1], [1, -1]]), js_step1=metric[:, 0] / 2, tv_step1=metric[:, 0] / 2)
    return dict(top1_id=top, top1_logp=-metric, top2_logp=-3 * metric, entropy=metric,
                margin=metric, js_prev=metric, tv_prev=metric, entropy_untempered=metric * 2,
                gen_mask=gen, t=np.linspace(1, 0, top.shape[1], endpoint=False)), initial


class Stage1Tests(unittest.TestCase):
    def test_grid_and_labels(self):
        for n in range(1, 9):
            np.testing.assert_array_equal(features.pass_grid(n), np.arange(1, n + 1))
        np.testing.assert_array_equal(features.pass_grid(16), [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13, 16])
        self.assertEqual(len(features.pass_grid(512)), 32)
        self.assertEqual(features.pass_grid(129)[-1], 129)
        W, F = features.labels([[0, 1, 0, 1], [1, 1, 0, 0]], np.array([1, 3, 4]))
        np.testing.assert_array_equal(W, [[1, 1, 0], [0, 1, 1]])
        np.testing.assert_array_equal(F, [0, 1])

    def test_signals_only_use_predictions_through_the_current_pass(self):
        top = [[[0, 1], [0, 2], [0, 1], [0, 3]], [[0, -1], [0, -1], [1, -1], [1, -1]]]
        metrics, step0 = metrics_for(top)
        # Padding and scorer columns must not affect the features.
        metrics['entropy'][1, :, 1] = 30
        metrics['violations_argmax'] = np.ones((2, 4))
        names, x = features.pooled_signals(metrics, step0, 0.5, np.arange(1, 5))
        names = names.tolist()
        np.testing.assert_array_equal(x[:, :, names.index('entropy_mean')], 0.25)
        np.testing.assert_array_equal(x[0, :, names.index('answer_changed')], [0, 1, 1, 1])
        np.testing.assert_array_equal(x[1, :, names.index('token_changed_mean')], [1, 0, 1, 0])
        np.testing.assert_allclose(x[0, 2, names.index('answer_entropy_last_8')],
                                   -(2 / 3 * np.log(2 / 3) + 1 / 3 * np.log(1 / 3)))
        np.testing.assert_array_equal(x[:, 0, names.index('js_mean')], 0.125)
        np.testing.assert_allclose(x[..., names.index('ln_T')], np.log(0.5))
        self.assertTrue(np.isfinite(x).all())
        metrics['top1_id'][:, -1, 0] = 9
        metrics['entropy_untempered'][:, -1] = 20
        _, changed = features.pooled_signals(metrics, step0, 0.5, np.arange(1, 5))
        np.testing.assert_array_equal(x[:, :3], changed[:, :3])

    def test_full_vocabulary_entropy_and_argmax_ties(self):
        logits = torch.tensor([[2., 2., 2., -0.5], [3., 0.4, 0.5, -2.]])
        logp = logits.double().log_softmax(dim=-1)
        expected = -(logp.exp() * logp).sum(dim=-1)
        torch.testing.assert_close(hidden_states.entropy_untempered(logits, chunk=1).double(), expected)
        expected_ids = torch.tensor([[0, 2], [0, 2]])
        for ids in ([[1, 2], [0, 2]], [[2, 0], [0, 2]]):
            got = hidden_states.argmax_first(logits, torch.tensor(ids))
            torch.testing.assert_close(got, expected_ids)

    def test_hidden_states_and_route_b(self):
        device = torch.device('cpu')
        prompts, gen_len = np.array([1, 2]), np.array([2, 1])
        N, T, d, k = 10, 0.5, 3, 2
        rng = np.random.default_rng(21)
        h = torch.tensor(rng.normal(size=(N, k, 2, 3, d)), dtype=torch.float32)
        m, z = metrics_for(np.tile([[[0, 1]], [[1, -1]]], (1, N, 1)))
        # Identity blocks let us feed known outputs and check that the hooks return them unmodified.
        backbone = nn.Module()
        backbone.blocks = nn.ModuleList([nn.Identity() for _ in range(k)])
        backbone.vocab_embed = nn.Module()
        backbone.vocab_embed.matrix = torch.zeros(8, d)

        def collect(out, bundle=None):
            states = hidden_states.HiddenStates(out, backbone, prompts, gen_len, N, T, 4, bundle is None,
                                               bundle, device)
            states.begin_batch(0, 2, device)
            for s in range(1, N + 1):
                states.begin_pass(s)
                for layer, block in enumerate(backbone.blocks):
                    output = h[s - 1, layer]
                    self.assertIs(block(output), output)
                states.end_pass(m, z)
            states.finish()
            self.assertTrue(all(not block._forward_hooks for block in backbone.blocks))

        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            out = Path(directory)
            collect(out)
            with np.load(out / 'route_a.npz') as f:
                passes, vectors_a = f['passes'], f['vectors']
            with np.load(out / 'hidden_index.npz') as f:
                sample_passes, offsets = f['passes'], f['offsets']
            sampled = np.load(out / 'hidden.npy')
            self.assertNotIn(9, passes)
            self.assertEqual(offsets[-1], 12)
            layer_logits = rng.normal(size=(6, k)).astype(np.float32)
            weight = rng.normal(size=(6, 4, d + 2 + len(features.SLOT_NAMES))).astype(np.float32)
            bias = rng.normal(size=(6, 4)).astype(np.float32)
            bundle = out / 'models.npz'
            np.savez(bundle, models=hidden_states.ROUTE_B_MODELS, slot_names=features.SLOT_NAMES,
                     layer_logits=layer_logits, weight=weight, bias=bias)
            collect(out, bundle)
            with np.load(out / 'route_b.npz') as f:
                self.assertEqual(tuple(f['models']), hidden_states.ROUTE_B_MODELS)
                np.testing.assert_array_equal(f['passes'], passes)
                vectors_b = f['vectors']
            for row, start in enumerate(prompts):
                kept = sample_passes[row]
                self.assertEqual(len(set(kept)), 4)
                self.assertTrue(np.isin(kept, passes).all())
                for col, s in enumerate(kept):
                    lo, hi = offsets[4 * row + col:4 * row + col + 2]
                    np.testing.assert_array_equal(sampled[:, lo:hi], h[s - 1, :, row, start:].half())
                for index, s in enumerate(passes):
                    x = F.layer_norm(h[s - 1, :, row, start:], (d,))
                    mean, maximum = x.mean(1), x.amax(1)
                    expected_a = torch.stack((mean.mean(0), mean.amax(0), maximum.mean(0), maximum.amax(0)))
                    torch.testing.assert_close(torch.from_numpy(vectors_a[row, index]), expected_a)
                    settings = torch.tensor([np.log(N), np.log(T)], dtype=torch.float32).expand(gen_len[row], -1)
                    signals = torch.from_numpy(features.slot_signals(m, z, row, s)[:gen_len[row]])
                    for model in range(6):
                        alpha = torch.from_numpy(layer_logits[model]).softmax(dim=0)
                        mixed = (alpha[:, None, None] * x).sum(dim=0)
                        logits = F.linear(torch.cat((mixed, settings, signals), dim=-1),
                                          torch.from_numpy(weight[model]), torch.from_numpy(bias[model]))
                        expected_b = torch.cat((logits.mean(0), logits.amax(0)))
                        torch.testing.assert_close(torch.from_numpy(vectors_b[row, index, model]), expected_b)

    def test_replay_rejects_any_changed_trajectory_array(self):
        arrays = {'top1_id': [[1, 2], [3, 4]], 'entropy_untempered': [[0.125, 0.25]]}
        hashes = hidden_states.trajectory_hashes(arrays)
        reference = {'settled_wrong_detection': {'version': hidden_states.VERSION, 'mode': 'first',
                                                'trajectory_hashes': hashes, 'settings': {'seed': 100}}}
        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            (Path(directory) / 'meta.json').write_text(json.dumps(reference))
            first = hidden_states.replay_reference(directory, {'seed': 100})
            hidden_states.check_replay(first, hidden_states.trajectory_hashes(arrays))
            with self.assertRaisesRegex(ValueError, 'different settings'):
                hidden_states.replay_reference(directory, {'seed': 101})
            arrays['entropy_untempered'][0][1] += 1e-10
            with self.assertRaisesRegex(ValueError, 'entropy_untempered'):
                hidden_states.check_replay(first, hidden_states.trajectory_hashes(arrays))

    def test_queue(self):
        main = run_recordings.recordings()
        pilot = run_recordings.recordings(pilot=True)
        second = run_recordings.recordings(models_dir=CACHE)
        for runs in (main, pilot, second):
            self.assertEqual(len(runs), 64)
            self.assertEqual(len({r.out for r in runs}), 64)
            self.assertEqual([sum(r.task == task for r in runs) for task in ('sudoku', 'maze', 'gsm8k')],
                             [22, 22, 20])
        self.assertEqual(sum('--sample-hidden' in r.command(1) for r in main), 32)
        for full, small, repeat in zip(main, pilot, second):
            self.assertEqual((small.N, len(small.ids)), (8, 8))
            self.assertEqual((small.ids, small.seed, small.T), (full.ids[:8], full.seed, full.T))
            self.assertEqual(repeat.first, full.out)
            self.assertIn(str(full.out), repeat.command(1))
            self.assertNotIn('--sample-hidden', repeat.command(1))
        # GSM8K: chunks A0, A1, B0 and B1 of the split, unchanged, at five settings. The original study's second
        # GSM8K test set (chunk B4, test set C) is not part of the delivered study (run_recordings.CHUNKS).
        splits = run_recordings.queue.load_splits()
        gsm8k = [r for r in main if r.task == 'gsm8k']
        self.assertEqual(sorted({r.chunk for r in gsm8k}), ['A0', 'A1', 'B0', 'B1'])
        for chunk in ('A0', 'A1', 'B0', 'B1'):
            c = [r for r in gsm8k if r.chunk == chunk]
            self.assertEqual({(r.N, r.T) for r in c}, {(64, 0.1), (128, 0.1), (256, 0.1), (64, 0.3), (64, 1)})
            ids = run_recordings.queue.chunk_ids(splits, 'gsm8k', chunk)
            seed = {'A': 100, 'B': 200}[chunk[0]] + int(chunk[1])
            self.assertTrue(all(r.seed == seed and r.ids == ids and len(set(r.ids)) == 64 for r in c))
        grid = {(N, 1) for N in (32, 64, 128, 256, 512)} | {(N, T) for N in (32, 128) for T in (0.1, 0.5, 2)}
        for task in ('sudoku', 'maze'):
            for chunk in ('A0', 'B0'):
                self.assertEqual({(r.N, r.T) for r in main if r.task == task and r.chunk == chunk}, grid)

    def test_queue_checks_problem_ids_before_reusing_a_recording(self):
        run = run_recordings.recordings(pilot=True)[0]
        with tempfile.TemporaryDirectory(dir=CACHE) as directory, patch.object(run_recordings, 'DATA', Path(directory)):
            self.assertEqual(run.status(), 'pending')
            run.out.mkdir(parents=True)
            self.assertEqual(run.status(), 'incomplete')
            for name in ('metrics.npz', 'step0.npz', 'topk.npz', 'route_a.npz', 'hidden.npy', 'hidden_index.npz'):
                (run.out / name).touch()
            meta = dict(problem_ids=run.ids, steps=run.N, temperature=run.T, batch_size=run.batch_size,
                        seed=run.seed, metrics=run.spec['metrics'], settled_wrong_detection={'mode': 'first'})
            (run.out / 'meta.json').write_text(json.dumps(meta))
            self.assertEqual(run.status(), 'done')
            self.assertEqual(replace(run, ids=run.ids[::-1]).status(), 'incomplete')

    def test_queue_exits_when_no_more_recordings_fit_before_deadline(self):
        run = run_recordings.recordings(pilot=True)[0]
        queue = run_recordings.queue
        with (
            tempfile.TemporaryDirectory(dir=CACHE) as directory,
            patch.object(run_recordings, 'DATA', Path(directory)),
            patch.object(queue, 'gpu_busy', return_value=None),
            patch.object(queue, 'slurm_end', return_value=1.0),
            patch.object(queue.time, 'sleep', side_effect=[None]),
            patch.object(queue.subprocess, 'Popen') as start,
        ):
            data = Path(directory)
            status = queue.run_queue([run], ['0'], 1, 1, 1, 1.5, 0, data=data)
            self.assertEqual(status, 0)
            start.assert_not_called()
            self.assertIn('stopped by the Slurm time limit', (data / 'queue.log').read_text())


if __name__ == '__main__':
    unittest.main()
