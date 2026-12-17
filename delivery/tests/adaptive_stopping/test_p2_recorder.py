"""CPU checks of part 2's signals and recorder hooks (stage 10), with generated data and no checkpoints."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from law_refinement.adaptive_stopping import features, hidden_states
from .test_stage1 import CACHE


def random_metrics(n_problems=3, N=12, slots=4, seed=5):
    """Problems of different generated lengths with varied per-slot values; the last has two padded slots."""
    rng = np.random.default_rng(seed)
    gen_len = np.array([slots - k % 3 for k in range(n_problems)])  # the last of every three has padding
    gen = np.arange(slots)[None, :] < gen_len[:, None]
    shape = (n_problems, N, slots)

    def values(low, high):
        x = rng.uniform(low, high, size=shape).astype(np.float32)
        return np.where(gen[:, None, :], x, np.nan).astype(np.float32)

    top = rng.integers(0, 3, size=shape).astype(np.int32)
    top = np.where(gen[:, None, :], top, -1)
    top1 = -values(0.0, 2.0)
    metrics = dict(top1_id=top, top1_logp=top1, top2_logp=top1 - values(0.1, 5.0), entropy=values(1e-9, 1.5),
                   margin=values(0.0, 1.0), js_prev=values(0.0, 0.6), tv_prev=values(0.0, 1.0),
                   entropy_untempered=values(1e-8, 2.0), gen_mask=gen, gen_len=gen_len,
                   t=np.linspace(1, 0, N, endpoint=False))
    step0 = dict(top1_id=np.where(gen, rng.integers(0, 3, size=(n_problems, slots)), -1),
                 js_step1=np.where(gen, rng.uniform(0, 0.6, (n_problems, slots)), np.nan).astype(np.float32),
                 tv_step1=np.where(gen, rng.uniform(0, 1, (n_problems, slots)), np.nan).astype(np.float32))
    return metrics, step0


def v2_bundle(path, rng, version, K, d):
    slots = hidden_states.ROUTE_B_VERSIONS[version]
    side = len(hidden_states.CLOCK_INPUTS) + len(slots)
    np.savez(path, models=hidden_states.ROUTE_B_MODELS,
             side_names=np.array(hidden_states.CLOCK_INPUTS + slots, dtype=str),
             slot_names=np.array(slots, dtype=str),
             transform=np.array([features.SLOT_TRANSFORMS[s] for s in slots], dtype=str),
             layer_logits=rng.normal(size=(6, K)).astype(np.float32),
             weight=rng.normal(size=(6, 4, d + side)).astype(np.float32),
             bias=rng.normal(size=(6, 4)).astype(np.float32))
    return path


class SignalTests(unittest.TestCase):
    def test_part1_columns_unchanged_and_best_slot_pools(self):
        metrics, step0 = random_metrics()
        passes = features.pass_grid(12)
        names1, x1 = features.pooled_signals(metrics, step0, 0.5, passes)
        names2, x2 = features.pooled_signals_v2(metrics, step0, 0.5, passes)
        self.assertEqual(len(names2), 42)
        self.assertEqual(len(names1), 33)
        k = len(features.CLOCK_NAMES)
        self.assertEqual(list(names2[:29]) + list(names2[-k:]), list(names1))
        self.assertEqual(tuple(names2[29:-k]), features.NEW_SIGNAL_NAMES_V2)
        np.testing.assert_array_equal(np.concatenate((x2[..., :29], x2[..., -k:]), axis=-1), x1)
        gen = metrics['gen_mask']
        for j, s in enumerate(passes):
            x = features.slot_signals(metrics, step0, slice(None), s)
            for c, (name, how) in enumerate(features.NEW_POOLS_V2):
                v = x[..., features.SLOT_NAMES.index(name)]
                for p in range(3):
                    expected = (v[p][gen[p]].min() if how == 'min' else v[p][gen[p]].max())
                    self.assertEqual(x2[p, j, 29 + c], expected, msg=(name, how, p, s))
        # The best slot's token change equals the history's answer change (kept on purpose).
        np.testing.assert_array_equal(x2[..., list(names2).index('token_changed_max')],
                                      x2[..., list(names2).index('answer_changed')])

    def test_transform(self):
        x = np.array([[0.5, 2.0, 1e-3, 0.75, 0.0, -1e-9, 1.0, 1e-13],
                      [np.nan, 0.0, 0.0, 1.0, 1e-13, 1.0, 0.0, 0.5]], dtype=np.float32)
        t = features.transform_slot_signals(x)
        floor = np.float32(1e-12)
        expected = np.array([[np.log(np.float32(0.5) + floor), np.log(np.float32(2) + floor),
                              np.log(np.float32(1e-3) + floor), np.log(np.float32(0.25) + floor), np.log(floor),
                              np.log(floor), 1.0, np.log(np.float32(1e-13) + floor)],
                             [np.nan, np.log(floor), np.log(floor), np.log(floor),
                              np.log(np.float32(1e-13) + floor), np.log(np.float32(1) + floor), 0.0,
                              np.log(np.float32(0.5) + floor)]], dtype=np.float32)
        np.testing.assert_array_equal(t, expected)
        self.assertEqual(t.dtype, np.float32)


class RecorderTests(unittest.TestCase):
    def test_route_a_route_b_and_part1_in_one_pass(self):
        device = torch.device('cpu')
        prompts, gen_len = np.array([1, 2, 3]), np.array([4, 3, 2])
        N, T, d, K = 12, 0.5, 5, 3
        rng = np.random.default_rng(3)
        metrics, step0 = random_metrics(N=N)
        h = torch.tensor(rng.normal(size=(N, K, 3, 5, d)), dtype=torch.float32)
        backbone = nn.Module()
        backbone.blocks = nn.ModuleList([nn.Identity() for _ in range(K)])
        backbone.vocab_embed = nn.Module()
        backbone.vocab_embed.matrix = torch.zeros(8, d)

        def run(states):
            states.begin_batch(0, 3, device)
            if hasattr(states, 'set_times'):
                states.set_times(metrics['t'])
            for s in range(1, N + 1):
                states.begin_pass(s)
                for layer, block in enumerate(backbone.blocks):
                    block(h[s - 1, layer])
                states.end_pass(metrics, step0)
            states.finish()
            self.assertTrue(all(not block._forward_hooks for block in backbone.blocks))

        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            out = Path(directory)
            part1 = out / 'part1.npz'
            np.savez(part1, models=hidden_states.ROUTE_B_MODELS, slot_names=features.SLOT_NAMES,
                     layer_logits=rng.normal(size=(6, K)).astype(np.float32),
                     weight=rng.normal(size=(6, 4, d + 2 + 8)).astype(np.float32),
                     bias=rng.normal(size=(6, 4)).astype(np.float32))
            bundles = {'plus_focal': v2_bundle(out / 'plus.npz', rng, 'plus', K, d),
                       'minus_focal': v2_bundle(out / 'minus.npz', rng, 'minus', K, d)}
            (out / 'v1a').mkdir()
            (out / 'v1b').mkdir()
            (out / 'v2').mkdir()
            run(hidden_states.HiddenStates(out / 'v1a', backbone, prompts, gen_len, N, T, 4, False, None, device))
            run(hidden_states.HiddenStates(out / 'v1b', backbone, prompts, gen_len, N, T, 4, False, part1, device))
            states = hidden_states.HiddenStatesV2(out / 'v2', backbone, prompts, gen_len, N, T, bundles, part1, device)
            run(states)
            meta = states.bundles_meta()
            self.assertEqual(meta['route_b_versions'], ['plus_focal', 'minus_focal'])
            self.assertEqual(set(meta['route_b_bundles']), set(bundles))
            with np.load(out / 'v1a' / 'route_a.npz') as a1, np.load(out / 'v2' / 'route_a.npz') as a2:
                self.assertEqual(tuple(a2['names']), hidden_states.ROUTE_A_NAMES_V2)
                same = a2['vectors'][:, :, [hidden_states.ROUTE_A_NAMES_V2.index(n) for n in hidden_states.ROUTE_A_NAMES]]
                np.testing.assert_array_equal(same, a1['vectors'])  # bit for bit
                vectors_a = a2['vectors']
                passes = a2['passes']
            with np.load(out / 'v1b' / 'route_b.npz') as b1, np.load(out / 'v2' / 'route_b_part1.npz') as b2:
                np.testing.assert_array_equal(b2['vectors'], b1['vectors'])
                self.assertEqual(tuple(b2['names']), hidden_states.ROUTE_B_NAMES)
            with np.load(out / 'v2' / 'route_b.npz') as b:
                self.assertEqual(tuple(b['versions']), ('plus_focal', 'minus_focal'))
                self.assertEqual(tuple(b['names']), hidden_states.ROUTE_B_NAMES_V2)
                vectors_b = b['vectors']
            for row, start in enumerate(prompts):
                g = gen_len[row]
                for j, s in enumerate(passes):
                    x = F.layer_norm(h[s - 1, :, row, start:start + g], (d,), eps=hidden_states.LAYER_NORM_EPS)
                    mean, maximum, minimum = x.mean(1), x.amax(1), x.amin(1)
                    expected = torch.stack([pool for slots in (mean, maximum, minimum)
                                            for pool in (slots.mean(0), slots.amax(0), slots.amin(0))])
                    torch.testing.assert_close(torch.from_numpy(vectors_a[row, j]), expected)
                    clock = torch.tensor([math.log(s), metrics['t'][s - 1], math.log(N), math.log(T)],
                                         dtype=torch.float32).expand(g, -1)
                    signals = torch.from_numpy(features.transform_slot_signals(
                        features.slot_signals(metrics, step0, row, s)[:g]))
                    for v, (name, path) in enumerate(bundles.items()):
                        with np.load(path) as bundle:
                            for model in range(6):
                                alpha = torch.from_numpy(bundle['layer_logits'][model]).softmax(dim=0)
                                mixed = (alpha[:, None, None] * x).sum(dim=0)
                                side = torch.cat((clock, signals), dim=1) if name.startswith('plus') else clock
                                logits = F.linear(torch.cat((mixed, side), dim=1),
                                                  torch.from_numpy(bundle['weight'][model]),
                                                  torch.from_numpy(bundle['bias'][model]))
                                want = torch.cat((logits.mean(0), logits.amax(0), logits.amin(0)))
                                torch.testing.assert_close(torch.from_numpy(vectors_b[row, j, v, model]), want,
                                                           rtol=1e-5, atol=1e-5)

    def test_bundle_checks_and_version_one_reference(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            out = Path(directory)
            path = v2_bundle(out / 'plus.npz', rng, 'plus', 2, 3)
            bundle = hidden_states.RouteBV2(path, 2, 3, 16, 1.0, torch.device('cpu'))
            self.assertEqual(bundle.signal_weight.shape, (24, 8))
            with self.assertRaisesRegex(ValueError, 'shapes'):
                hidden_states.RouteBV2(path, 3, 3, 16, 1.0, torch.device('cpu'))
            with np.load(path) as data:
                broken = {key: data[key] for key in data.files}
            broken['transform'] = np.array(['identity'] * 8)
            np.savez(out / 'broken.npz', **broken)
            with self.assertRaisesRegex(ValueError, 'transform'):
                hidden_states.RouteBV2(out / 'broken.npz', 2, 3, 16, 1.0, torch.device('cpu'))
            reference = {'settled_wrong_detection': {'version': 1, 'mode': 'first', 'settings': {'seed': 7}}}
            (out / 'meta.json').write_text(json.dumps(reference))
            self.assertEqual(hidden_states.replay_reference(out, {'seed': 7}), reference)
            source = dict(repo='team/models', revision='abcd', path='model.ckpt')
            reference['settled_wrong_detection']['settings']['checkpoint_source'] = dict(
                source, submodule='hf/models')
            (out / 'meta.json').write_text(json.dumps(reference))
            settings = dict(seed=7, checkpoint_source=source)
            self.assertEqual(hidden_states.replay_reference(out, settings), reference)
            with self.assertRaisesRegex(ValueError, 'different settings or format'):
                hidden_states.replay_reference(out, dict(settings, checkpoint_source=dict(source, revision='1234')))
            reference['settled_wrong_detection']['version'] = hidden_states.VERSION_2
            (out / 'meta.json').write_text(json.dumps(reference))
            with self.assertRaisesRegex(ValueError, 'different settings or format'):
                hidden_states.replay_reference(out, settings)


if __name__ == '__main__':
    unittest.main()
