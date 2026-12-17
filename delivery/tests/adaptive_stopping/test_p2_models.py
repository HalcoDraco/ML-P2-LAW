"""CPU checks of part 2's model families: focal loss, its map back, LightGBM, logistic regression, PCA and the GRU."""

import unittest

import numpy as np
import scipy.optimize
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from law_refinement.adaptive_stopping import p2_models as m
from law_refinement.adaptive_stopping.train_heads import fit_pca as part1_fit_pca


def toy(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    logit = X[:, 0] - 0.5 * X[:, 1] + 0.3 * X[:, 2] * X[:, 3] - 1.5
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    y3 = np.where(rng.random(n) < 0.6, 0, np.where(X[:, 1] > 0, 1, 2))
    w = rng.choice([1 / 16, 1 / 32], size=n)
    return X, y, y3, w


class FocalTests(unittest.TestCase):
    def test_derivatives_match_finite_differences(self):
        rng = np.random.default_rng(0)
        eps = 1e-5
        for gamma in (2.0, 0.0):
            z = rng.normal(scale=4, size=400)
            y = rng.random(400) < 0.4
            _, grad, hess = m.focal_binary_terms(z, y, gamma)
            plus, minus = m.focal_binary_terms(z + eps, y, gamma), m.focal_binary_terms(z - eps, y, gamma)
            np.testing.assert_allclose((plus[0] - minus[0]) / (2 * eps), grad, atol=1e-7)
            np.testing.assert_allclose((plus[1] - minus[1]) / (2 * eps), hess, atol=1e-7)
            Z = rng.normal(scale=3, size=(300, 3))
            y3 = rng.integers(0, 3, 300)
            _, G, H = m.focal_multiclass_terms(Z, y3, gamma)
            for k in range(3):
                E = np.zeros_like(Z)
                E[:, k] = eps
                up, down = m.focal_multiclass_terms(Z + E, y3, gamma), m.focal_multiclass_terms(Z - E, y3, gamma)
                np.testing.assert_allclose((up[0] - down[0]) / (2 * eps), G[:, k], atol=1e-7)
                np.testing.assert_allclose((up[1][:, k] - down[1][:, k]) / (2 * eps), H[:, k], atol=1e-7)
        # Not convex for confidently wrong rows: the sign changes near p_y = 0.058.
        _, _, h = m.focal_binary_terms(np.array([-2.9, -2.7]), np.array([True, True]))
        self.assertLess(h[0], 0)
        self.assertGreater(h[1], 0)

    def test_map_recovers_the_population_minimizer(self):
        def h(p):
            return -(1 - p) ** 2 * np.log(p)

        for q in (0.001, 0.01, 0.2, 0.5, 0.9, 0.999):
            result = scipy.optimize.minimize_scalar(
                lambda z: q * h(1 / (1 + np.exp(-z))) + (1 - q) * h(1 / (1 + np.exp(z))),
                bounds=(-30, 30), method='bounded', options=dict(xatol=1e-12))
            self.assertAlmostEqual(1 / (1 + np.exp(-m.focal_map_binary(result.x))), q, delta=1e-7)
            if q == 0.01:
                self.assertAlmostEqual(1 / (1 + np.exp(-result.x)), 0.154, delta=1e-3)
        rng = np.random.default_rng(2)
        for _ in range(20):
            q = rng.dirichlet([0.5] * 3)

            def objective(Z):
                logp = Z - np.logaddexp.reduce(Z)
                return float((q * -(1 - np.exp(logp)) ** 2 * logp).sum())

            Z = scipy.optimize.minimize(objective, np.zeros(3), method='BFGS', options=dict(gtol=1e-12)).x
            np.testing.assert_allclose(np.exp(m.focal_map_multiclass(Z[None]))[0], q, atol=1e-6)
        z = np.linspace(-60, 60, 13)
        np.testing.assert_array_equal(m.focal_map_binary(z, 0.0), z)
        self.assertTrue(np.isfinite(m.focal_map_binary(np.array([-800.0, 800.0]))).all())
        np.testing.assert_allclose(m.focal_map_binary(-z), -m.focal_map_binary(z))
        self.assertTrue(np.all(np.diff(m.focal_map_binary(z)) > 0))
        # The binary map is the 3-class map with two classes.
        Z = np.column_stack((np.zeros_like(z), z))
        np.testing.assert_allclose(np.diff(m.focal_map_multiclass(Z), axis=1)[:, 0], m.focal_map_binary(z),
                                   rtol=1e-10, atol=1e-10)


class TreeTests(unittest.TestCase):
    def test_custom_objective_at_gamma_zero_is_lightgbms_own(self):
        X, y, y3, w = toy()
        for k, labels in ((2, y), (3, y3)):
            own = m.fit_tree(X, labels, w, 4, 50, 1.0, 40, 'off', k)
            custom = m.fit_tree(X, labels, w, 4, 50, 1.0, 40, 'on', k, gamma=0.0)
            a, b = own.raw(X, 40), custom.raw(X, 40)
            if k == 3:
                a, b = m.log_softmax(a), m.log_softmax(b)
            np.testing.assert_allclose(a, b, atol=1e-9)
            focal = m.fit_tree(X, labels, w, 4, 50, 1.0, 40, 'on', k)
            out = m.calibrated(focal.raw(X, 40), 'on', k)
            self.assertTrue(np.isfinite(out).all())
            self.assertLess(m.log_loss_of(out, labels, w, k), 0.7 if k == 2 else 1.0)


class LogisticTests(unittest.TestCase):
    def test_matches_sklearn_and_focal_fits_converge(self):
        X, y, y3, w = toy()
        rows = np.arange(len(y))
        design = m.Design([X[:, :4], X[:, 4:]])
        mean, scale = design.standardizer(rows, w)
        scaler = StandardScaler().fit(X, sample_weight=w)
        np.testing.assert_allclose(mean, scaler.mean_, rtol=1e-6)
        np.testing.assert_allclose(scale, scaler.scale_, rtol=1e-6)
        Xs = scaler.transform(X)
        for C in (0.01, 1.0):
            off = m.fit_logistic(design, rows, y, w, C, 'off', 2)
            sk = LogisticRegression(C=C, max_iter=1000, tol=1e-5).fit(Xs, y, sample_weight=w)
            np.testing.assert_allclose(off.coef[0], sk.coef_[0], atol=1e-6)
            np.testing.assert_allclose(off.intercept, sk.intercept_, atol=1e-6)
            off3 = m.fit_logistic(design, rows, y3, w, C, 'off', 3)
            sk3 = LogisticRegression(C=C, max_iter=1000, tol=1e-5).fit(Xs, y3, sample_weight=w)
            np.testing.assert_allclose(np.exp(m.log_softmax(off3.raw(design, rows))), sk3.predict_proba(Xs),
                                       atol=1e-6)
            on = m.fit_logistic(design, rows, y, w, C, 'on', 2, start=off)
            on3 = m.fit_logistic(design, rows, y3, w, C, 'on', 3, start=off3)
            self.assertTrue(on.info['converged'] and on3.info['converged'])
        # A subset of rows, chunked: the same fit as on a copy of those rows.
        sub = np.flatnonzero(y3 != 1)
        with unittest.mock.patch.object(m, 'CHUNK_ROWS', 97):
            chunked = m.fit_logistic(design, sub, y[sub], w[sub], 0.1, 'on', 2,
                                     start=m.fit_logistic(design, sub, y[sub], w[sub], 0.1, 'off', 2))
        whole = m.fit_logistic(m.Design([X[sub]]), np.arange(len(sub)), y[sub], w[sub], 0.1, 'on', 2,
                               start=m.fit_logistic(m.Design([X[sub]]), np.arange(len(sub)), y[sub], w[sub], 0.1,
                                                    'off', 2))
        np.testing.assert_allclose(chunked.coef, whole.coef, atol=1e-6)

    def test_focal_objective_gradient(self):
        X, y, y3, w = toy(n=300)
        rows = np.arange(len(y))
        design = m.Design([X])
        std = design.standardizer(rows, w)
        captured = {}

        def capture(fun, x0, **kwargs):
            captured['fun'] = fun
            return scipy.optimize.OptimizeResult(x=x0, nit=0, success=True, message='', fun=0.0)

        with unittest.mock.patch.object(m.scipy.optimize, 'minimize', capture):
            for labels, k in ((y, 2), (y3, 3)):
                m.fit_logistic(design, rows, labels, w, 0.5, 'on', k, standardizer=std)
                fun = captured['fun']
                theta = np.random.default_rng(3).normal(size=(1 if k == 2 else 3) * 7)
                numeric = scipy.optimize.approx_fprime(theta, lambda t: fun(t)[0], 1e-7)
                np.testing.assert_allclose(fun(theta)[1], numeric, rtol=1e-4, atol=1e-6)


class PCATests(unittest.TestCase):
    def test_same_as_part1(self):
        rng = np.random.default_rng(4)
        x = (rng.normal(size=(500, 12)) @ rng.normal(size=(12, 12))).astype(np.float32)
        w = rng.uniform(0.1, 1, 500)
        scaler, basis = part1_fit_pca(x, w)
        mean, scale, mine = m.fit_pca(x, w, 5)
        np.testing.assert_allclose(mean, scaler.mean_, rtol=1e-6)
        np.testing.assert_allclose(np.abs(mine.T @ basis), np.eye(5), atol=1e-6)  # same axes up to sign
        np.testing.assert_allclose(np.abs(m.pca_scores(x, (mean, scale, mine))),
                                   np.abs(scaler.transform(x.astype(np.float64)) @ basis), atol=1e-6)


class GRUTests(unittest.TestCase):
    def test_causal_losses_and_masks(self):
        rng = np.random.default_rng(5)
        runs, L = 40, 10
        X = rng.normal(size=(runs, L, 7))
        y = (X[..., 0] > 0).astype(np.int64)
        w = np.full((runs, L), 1 / L)
        w[:5, 7:] = 0  # padding of shorter runs
        model, epochs = m.fit_gru(X, y, w, np.arange(30), 4, 1e-2, 'off', 2, seed=1,
                                  validation_runs=np.arange(30, 40))
        self.assertGreaterEqual(epochs, 1)
        changed = X.copy()
        changed[:, 6:] += 10
        a, b = model.raw(X), model.raw(changed)
        np.testing.assert_allclose(a[:, :6], b[:, :6], atol=1e-6)  # outputs before a pass ignore it
        self.assertFalse(np.allclose(a[:, 6:], b[:, 6:]))
        out = torch.tensor(rng.normal(size=(3, L, 1)))
        yy = torch.tensor(rng.integers(0, 2, (3, L)))
        ww = torch.tensor(rng.uniform(0, 1, (3, L)))
        for option in ('off', 'on'):
            got = float(m.gru_loss(out, yy, ww, option, 2))
            terms = m.focal_binary_terms(out[..., 0].numpy().ravel(), yy.numpy().ravel().astype(bool),
                                         2.0 if option == 'on' else 0.0)[0]
            np.testing.assert_allclose(got, float(terms @ ww.numpy().ravel()), rtol=1e-7)
        out3 = torch.tensor(rng.normal(size=(3, L, 3)))
        y3 = torch.tensor(rng.integers(0, 3, (3, L)))
        for option in ('off', 'on'):
            got = float(m.gru_loss(out3, y3, ww, option, 3))
            terms = m.focal_multiclass_terms(out3.numpy().reshape(-1, 3), y3.numpy().ravel(),
                                             2.0 if option == 'on' else 0.0)[0]
            np.testing.assert_allclose(got, float(terms @ ww.numpy().ravel()), rtol=1e-7)


if __name__ == '__main__':
    unittest.main()
