"""CPU checks of stages 13 and 14 (part 2) on a small generated task: the whole pipeline, the stacking protocol,
the F | W rows, the one-SE choice, the selection and the scoring of new rows."""

import json
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

from law_refinement.adaptive_stopping import p2_heads as heads, p2_models as m
from law_refinement.adaptive_stopping.features import CLOCK_NAMES, NEW_SIGNAL_NAMES_V2, pass_grid
from law_refinement.adaptive_stopping.hidden_states import ROUTE_A_NAMES_V2, ROUTE_B_MODELS, ROUTE_B_NAMES_V2
from law_refinement.adaptive_stopping.p2_rows import BINARY_HEADS, HEADS, Rows2
from .test_stage1 import CACHE

TINY = dict(tree_shapes=[(2, 20, 1.0), (4, 20, 10.0)], tree_counts=[5, 10], pca=[(3, 0.1), (5, 1.0)],
            full_C=[0.01, 1.0], route_b_C=[0.1, 1.0], gru=[(4, 1e-2), (8, 1e-3)])


def synthetic_rows(n_problems=40, seed=0, held_out=False, settings=((8, 1.0), (16, 0.5)), d=6):
    """Runs whose W is 1 until a settle pass and F after it, with noisy copies of W and F in every input."""
    rng = np.random.default_rng(seed)
    ids = np.arange(1000, 1000 + n_problems) + (10_000 if held_out else 0)
    fold_of = {p: (-1 if held_out else k % 5) for k, p in enumerate(ids)}
    parts = dict(W=[], F=[], weight=[], fold=[], recording=[], problem_id=[], pass_s=[], N=[], T=[], t=[])
    base_F, runs, start = {}, [], 0
    for r, (N, T) in enumerate(settings):
        passes = pass_grid(N)
        for p in ids:
            F = rng.random() < 0.4
            settle = rng.integers(0, len(passes))
            W = np.where(np.arange(len(passes)) < settle, True, F)
            if r == 0:
                base_F[p] = bool(F)
            parts['W'].append(W)
            parts['F'].append(np.full(len(passes), F))
            parts['weight'].append(np.full(len(passes), 1 / len(passes)))
            parts['fold'].append(np.full(len(passes), fold_of[p]))
            parts['recording'].append(np.full(len(passes), r))
            parts['problem_id'].append(np.full(len(passes), p))
            parts['pass_s'].append(passes)
            parts['N'].append(np.full(len(passes), N))
            parts['T'].append(np.full(len(passes), T))
            parts['t'].append(1 - (passes - 1) / N)
            runs.append((start, start + len(passes)))
            start += len(passes)
    a = {key: np.concatenate(value) for key, value in parts.items()}
    n = len(a['W'])
    W, F = a['W'].astype(bool), a['F'].astype(bool)
    signal = np.column_stack((W + rng.normal(0, 0.7, n), F + rng.normal(0, 0.9, n)))
    noise = rng.normal(size=(n, 42 - 2 - len(CLOCK_NAMES)))
    clock = np.column_stack((np.log(a['pass_s']), a['t'], np.log(a['N']), np.log(a['T'])))
    signals = np.column_stack((signal, noise, clock)).astype(np.float32)
    names = tuple(f'x{k}' for k in range(42 - len(NEW_SIGNAL_NAMES_V2) - len(CLOCK_NAMES))) + NEW_SIGNAL_NAMES_V2 \
        + CLOCK_NAMES
    route_a = rng.normal(size=(n, len(ROUTE_A_NAMES_V2), d)).astype(np.float32)
    route_a[:, :, 0] += W[:, None]
    route_a[:, :, 1] += F[:, None]
    route_b = {}
    for version in ('plus',):  # B-s dropped at stage 11
        b = rng.normal(size=(n, len(ROUTE_B_MODELS), len(ROUTE_B_NAMES_V2))).astype(np.float32)
        b[..., 0] += W[:, None]
        b[..., 5] += F[:, None]
        route_b[version] = b
    index = {key: a[key] for key in ('recording', 'problem_id', 'pass_s', 'N', 'T')}
    return Rows2(signals, names, W, F, a['weight'], a['fold'], index, [f'rec{r}' for r in range(len(settings))],
                 base_F, route_a, route_b, np.repeat(np.arange(len(runs)), [b - s for s, b in runs]), runs)


class Fake:
    """A fitted model whose outputs are the number of rows it was fitted on."""

    def __init__(self, count, width=1):
        self.count, self.width = count, width
        self.init = 0.0

    def raw(self, X, n_trees=None):
        n = len(X)
        return np.full((n, self.width) if self.width > 1 else n, float(self.count))


def square(x):
    return x * x


class StackingTests(unittest.TestCase):
    def setUp(self):
        self.rows = synthetic_rows()
        heads._STATE.clear()
        heads._STATE.update(rows=self.rows, sequences=heads.run_sequences(self.rows))

    def test_pair_fits_train_outside_both_folds(self):
        rows = self.rows
        params = dict(leaves=2, min_leaf=20, l2=1.0, trees=5)
        heads._STATE['chosen'] = {('signals', o, h): params for o in heads.OPTIONS for h in HEADS}
        fitted = []

        def fake_tree(X, y, w, *args, **kwargs):
            fitted.append(len(y))
            return Fake(len(y))

        with patch.object(heads.m, 'fit_tree', fake_tree):
            pairs = {(r, o, i, j): heads.pair_unit(r, o, i, j) for r in ('signals',) for o in heads.OPTIONS
                     for i, j in combinations(range(5), 2)}
        parts = rows.partitions()
        for (route, option, i, j), result in pairs.items():
            outside = (rows.fold != i) & (rows.fold != j)
            for head in BINARY_HEADS:
                expected = int((outside & rows.mask(head)).sum())
                value = m.calibrated(np.array([float(expected)]), option, 2)[0]
                on_i, on_j = result[head]
                self.assertEqual(len(on_i), len(parts[i][1]))
                np.testing.assert_allclose(on_i, value)
                np.testing.assert_allclose(on_j, value)
        # Placement in the stacked designs: fold f's rows out of fold, fold g's rows from the pair (f, g).
        oof = {(r, o, h): np.full((len(rows), 1), -7.0) for r in heads.BASE_ROUTES for o in heads.OPTIONS
               for h in BINARY_HEADS}
        all_pairs = {(r, o, i, j): {h: (np.full(len(parts[i][1]), 100.0 * i + j), np.full(len(parts[j][1]), 10.0 * i + j))
                                    for h in BINARY_HEADS}
                     for r in heads.BASE_ROUTES for o in heads.OPTIONS for i, j in combinations(range(5), 2)}
        designs = heads.stacked_designs(rows, oof, all_pairs)
        for f in range(5):
            d = designs['signals']['off'][f]
            np.testing.assert_array_equal(d[parts[f][1]], -7.0)
            for g in range(5):
                if g != f:
                    i, j = min(f, g), max(f, g)
                    expected = 10.0 * i + j if g == j else 100.0 * i + j
                    np.testing.assert_array_equal(d[parts[g][1]], expected)

    def test_route_b_pairs_use_the_outer_folds_model(self):
        rows = self.rows
        heads._STATE['chosen'] = {('route_b_plus', o, h): dict(C=1.0) for o in heads.OPTIONS for h in HEADS}
        calls = []
        real = heads.route_b_features

        def features(rows_, version, model):
            values = real(rows_, version, model)
            values = values.copy()
            values[:] = float(model.removeprefix('fold'))
            return values

        def fake_option(design, rows_, head, fit, score_rows, C, option):
            calls.append((int(design.blocks[0][0, 0]), set(rows_.fold[score_rows]), set(rows_.fold[fit])))
            return np.zeros(len(score_rows))

        with patch.object(heads, 'route_b_features', features), patch.object(heads, '_fit_option', fake_option):
            heads.pair_unit('route_b_plus', 'on', 1, 3)
        self.assertEqual(len(calls), 2 * len(BINARY_HEADS))
        for model, scored, fitted in calls:
            self.assertTrue(fitted.isdisjoint({1, 3}))
            self.assertEqual(scored, {3} if model == 1 else {1})

    def test_f_given_w_fits_on_wrong_rows_only(self):
        rows = self.rows
        seen = []

        def fake_tree(X, y, w, *args, **kwargs):
            seen.append(len(y))
            return Fake(len(y), 3 if args[-1] == 3 else 1)

        with patch.dict(heads.GRIDS, TINY), patch.object(heads.m, 'fit_tree', fake_tree):
            result = heads.base_cv_unit('signals', 'F_given_W', 2)
        train = np.flatnonzero(rows.fold != 2)
        self.assertEqual(set(seen), {int(rows.W[train].sum())})
        self.assertEqual(result['F_given_W']['pred'].shape[0], int((rows.fold == 2).sum()))

    def test_pool(self):
        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            parts = Path(directory)
            results = heads.run_units([(k,) for k in range(6)], square, parts, 2, {'x': 1}, log=lambda *_: None)
            self.assertEqual({u[0]: v for u, v in results.items()}, {k: k * k for k in range(6)})
            again = heads.run_units([(k,) for k in range(6)], square, parts, 2, {'x': 1}, log=lambda *_: None)
            self.assertEqual(again, results)
            with self.assertRaisesRegex(ValueError, 'other inputs'):
                heads.run_units([(1,)], square, parts, 1, {'x': 2}, log=lambda *_: None)


class PipelineTests(unittest.TestCase):
    def test_stages_13_and_14_and_scoring(self):
        rows = synthetic_rows()
        signature = dict(test=True)
        with (tempfile.TemporaryDirectory(dir=CACHE) as directory, patch.dict(heads.GRIDS, TINY),
              patch.object(m, 'GRU_MAX_EPOCHS', 4), patch.object(m, 'GRU_PATIENCE', 2)):
            out = Path(directory)
            chosen = heads.stage13('toy', rows, out / 'stage13', 1, signature, log=lambda *_: None)
            self.assertEqual(len(chosen), len(heads.ROUTES) * len(heads.OPTIONS) * len(HEADS))
            cv, oof = heads.read_stage13('toy', out / 'stage13')
            self.assertFalse(np.isnan(oof['binary']).any() or np.isnan(oof['cases']).any())
            np.testing.assert_allclose(np.exp(oof['cases']).sum(axis=-1), 1, rtol=1e-9)
            for route in heads.ROUTES:
                for option in heads.OPTIONS:
                    for head in HEADS:
                        entry = cv['configs'][route][option][head]
                        cands = entry['candidates']
                        best = min(cands, key=lambda c: c['mean'])
                        eligible = [c for c in cands if c['mean'] <= best['mean'] + best['se']]
                        simplest = min(eligible, key=lambda c: heads.simplicity(route)(c['params']))
                        self.assertEqual(entry['selected'], simplest)
                        self.assertEqual(len(cands), len(heads.candidates(route)))
            # The chosen candidate's out-of-fold log-loss, recomputed from oof.npz, equals its CV mean.
            entry = cv['configs']['signals']['on']['W']['selected']
            z = heads.config_outputs(oof, 'signals', 'on', 'W')[:, 0]
            parts = rows.partitions()
            losses = [m.binary_log_loss(z[h], rows.W[h], rows.weight[h]) for _, h in parts]
            np.testing.assert_allclose(losses, entry['held_out'], rtol=1e-12)
            selected, models = heads.stage14('toy', rows, 1, signature, stage13_dir=out / 'stage13',
                                             out=out / 'stage14', log=lambda *_: None)
            for head in HEADS:
                means = {(r, o): cv['configs'][r][o][head]['selected']['mean'] for r in heads.ROUTES
                         for o in heads.OPTIONS}
                self.assertEqual((selected[head]['route'], selected[head]['option']), min(means, key=means.get))
            self.assertEqual(len(models), len(heads.ROUTES) * len(heads.OPTIONS) * len(HEADS))
            saved = json.loads((out / 'stage14' / 'toy' / 'selected.json').read_text())
            self.assertEqual(saved['heads'], selected)
            test = synthetic_rows(n_problems=15, seed=9, held_out=True)
            requested = []
            real = heads.route_b_features

            def features(rows_, version, model):
                requested.append(model)
                return real(rows_, version, model)

            with patch.object(heads, 'route_b_features', features):
                outputs = heads.score_configs(test, models)
            self.assertEqual(set(requested), {'all'})
            self.assertEqual(len(outputs), len(models))
            for (route, option, head), values in outputs.items():
                self.assertEqual(values.shape, (len(test), 3 if head == 'cases' else 1))
                self.assertTrue(np.isfinite(values).all(), msg=(route, option, head))


if __name__ == '__main__':
    unittest.main()
