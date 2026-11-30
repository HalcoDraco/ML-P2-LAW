#!/usr/bin/env python
"""Learned detection: the models of PLAN.md §4 and everything chosen on half A (Phase 1).

Half B's labels are never read here: B is only predicted, by models whose every choice (features,
hyperparameters, number of trees, calibration, thresholds) comes from A. evaluate.py tests on B.

Models (PLAN.md §4), all conditioned on the pass s through u = ln s:
  M0  the threshold rules of the two earlier studies, refitted on argmax labels: settle.py's constant
      threshold for settling (and a 2-parameter schedule tau(s) = tau_1 10^(+-b ln s / ln N)), and
      detect.py's constant, per-pass and 2-parameter thresholds for "ends wrong", over the argmax
      decoder's (region, signal) configurations. The old analyses are also rerun as they were (both
      decoders, eta_raw labels for detect.py), to compare with their reports (PLAN.md §5.0).
  M1  logistic regression on M0's signal, logit P = alpha(u) + beta(u) x, alpha and beta cubic
      B-splines in u with knots at s = 1, 2, 4, 8, 16, 64, N
  M2  the same on every feature: logit P = alpha(u) + sum_j beta_j(u) x_j (ridge)
  M3  a decision tree of depth 2 or 3 on the features and u
  M4  boosted trees, each split path on one feature and the clock (interaction_cst): sum_j f_j(x_j, u)
  M5  boosted trees with free interactions, and M5m with monotone constraints (binary targets)
Targets: S (settled), F (ends wrong), Y (wrong and not corrected), state (4 classes) and F|S (F on the
settled rows, for the chain rule). Combinations for Y (PLAN.md §5.1-5.2): (a) AND of P(S) and P(F),
(b) their product, (c) the chain rule P(S) P(F | S), (d) the binary Y model, (e) the 4-class model's
P(doomed).

Fitting (PLAN.md §6-§7): rows (problem, pass) on the pass grid of features.pass_grid; 5 folds of A's
problems stratified on F (StratifiedKFold over problems = StratifiedGroupKFold over rows); the
hyperparameters by the folds' log-loss; the out-of-fold (OOF) scores on every pass of A; calibrators
(isotonic, or Platt where the rarer class has fewer than 100 problems) on the OOF scores of the grid
rows; final models refitted on all of A, and the 5 fold models' mean, both predicting every pass of B.
Thresholds chosen on A's OOF scores:
  stopping   stop after the first pass with q = -logit P(S) <= theta, theta for 100% and 95% of A
             stopped settled at the fewest mean NFE (settle.py's exact sweep)
  detector   flag "ends wrong" when logit P(F) > theta: constant, and per pass, for accuracy and
             balanced accuracy (detect.py's exact splits)
  give-up    give up at the first pass with P(Y) >= lambda, lambda the smallest with at most 1% (and,
             separately, none) of A's problems that end correct given up; for the AND, (lambda_S,
             lambda_F) together, with the most NFE saved under the same budget

Results: data/fits/phase1/<task>/<name>.pkl (joblib). Usage (from the repo root, in a CPU job):
  .venv/bin/python experiments_pablo/learned_detection/models.py --task sudoku [--quick]
"""
import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'models.toml').is_file())
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'old' / 'settle_detection'))
sys.path.insert(0, str(HERE / 'old' / 'wrong_detection'))
sys.pycache_prefix = str(ROOT / '.cache' / 'pycache')

import features as FT  # noqa: E402
import settle as SD    # noqa: E402  (the settle-detection study's code: signals, exact sweeps)
import detect as WD    # noqa: E402  (the wrong-detection study's code: exact splits, rates)

FITS = FT.DATA / 'fits'
GROUPS = ('C', 'D', 'H', 'V', 'Z')
KNOT_PASSES = (1, 2, 4, 8, 16, 64)
C_GRID = [dict(C=c) for c in (1e-3, 1e-2, 1e-1, 1.0, 10.0)]
HGB_GRID = [dict(max_leaf_nodes=l, min_samples_leaf=m, l2_regularization=r)
            for l in (4, 8) for m in (100, 400) for r in (0.0, 1.0)]
HGB_MAX_ITER = 1000
LEARNING_RATE = 0.05
TREE_GRID = [dict(max_depth=d, min_samples_leaf=m) for d in (2, 3) for m in (100, 400)]
N_FOLDS = 5
TARGETS = ('S', 'F', 'Y', 'state', 'F|S')
EPS = 1e-6

# The settle-detection study's code reads this study's recordings (PLAN.md §5.0): its signal cache
# goes to data/settle_cache/, and only the base setting's recordings count as the halves.
SD.DATA = FT.RECORDINGS
SD.CACHE = FT.DATA / 'settle_cache'
SD.recordings = lambda task, half: [i['run'] for i in FT.recordings(task, kind='base', half=half)]


# ------------------------------------------------------------------------- features and rows
def columns(names, groups=GROUPS, region=''):
  """Indices of the features of `groups` (letters) for a region: '' the task's default, '@all' all
  generated slots. A feature with an '@all' twin depends on the region; the others are shared."""
  names = [str(n) for n in names]
  out = []
  for j, n in enumerate(names):
    base, sep, suf = n.partition('@')
    if n[0] not in groups:
      continue
    if (base + '@all') in names:
      if ('@' + suf if sep else '') != region:
        continue
    elif sep:
      continue
    out.append(j)
  return out


def rows(tab, passes, cols, problems=None):
  """(R, F) features, (R,) pass s and problem index of the rows (problem, s) for s in `passes`."""
  idx = np.arange(tab['P']) if problems is None else np.asarray(problems)
  X = tab['X'][idx][:, passes - 1][:, :, cols].reshape(-1, len(cols)).astype(np.float64)
  return X, np.tile(passes, len(idx)), np.repeat(idx, len(passes))


def target_of(tab, target, prob, s):
  """Row labels: S, Y (bool), F (bool), state (0..3); F|S is F (fit on the rows with S = 1)."""
  if target in ('S', 'Y', 'state'):
    return tab[target][prob, s - 1].astype(np.int64)
  return tab['F'][prob].astype(np.int64)


def problem_folds(F, k=N_FOLDS, seed=0):
  """Fold (0..k-1) of every problem: stratified on F, shuffled with a fixed seed."""
  from sklearn.model_selection import StratifiedKFold
  fold = np.empty(len(F), np.int64)
  skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
  for f, (_, te) in enumerate(skf.split(np.zeros(len(F)), np.asarray(F, int))):
    fold[te] = f
  return fold


def knots(N):
  k = sorted({s for s in KNOT_PASSES if s < N} | {N})
  return np.log(np.array(k, np.float64))


# ------------------------------------------------------------------------- models
class Prep:
  """Median imputation (with indicators for the columns that had NaN in training) and standardization."""

  def fit(self, X):
    self.med = np.nanmedian(X, 0)
    self.med = np.where(np.isnan(self.med), 0.0, self.med)
    self.nan_cols = np.flatnonzero(np.isnan(X).any(0))
    Z = self._impute(X)
    self.mu, self.sd = Z.mean(0), Z.std(0)
    self.sd = np.where(self.sd > 0, self.sd, 1.0)
    return self

  def _impute(self, X):
    Z = np.where(np.isnan(X), self.med[None, :], X)
    if len(self.nan_cols):
      Z = np.concatenate([Z, np.isnan(X[:, self.nan_cols]).astype(np.float64)], 1)
    return Z

  def transform(self, X):
    return (self._impute(X) - self.mu) / self.sd


class SplineLR:
  """M1 / M2: logit P = alpha(u) + sum_j beta_j(u) x_j, alpha and beta cubic B-splines in u = ln s
  (knots at s = 1, 2, 4, 8, 16, 64, N), inputs imputed and standardized, L2 penalty (C)."""
  name = 'lr'

  def __init__(self, N, C=1.0, **_):
    self.N, self.C = N, C

  def _basis(self, s):
    return self.spline.transform(np.log(np.asarray(s, np.float64))[:, None])

  def _design(self, X, s):
    B = self._basis(s)
    Z = self.prep.transform(X)
    return np.concatenate([B, (B[:, :, None] * Z[:, None, :]).reshape(len(B), -1)], 1)

  def fit(self, X, s, y, w=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import SplineTransformer
    self.spline = SplineTransformer(knots=knots(self.N)[:, None], degree=3, extrapolation='constant')
    self.spline.fit(np.log(np.array([[1.0], [self.N]])))
    self.prep = Prep().fit(X)
    with warnings.catch_warnings():
      warnings.simplefilter('ignore')
      self.lr = LogisticRegression(C=self.C, max_iter=2000).fit(self._design(X, s), y, sample_weight=w)
    self.classes_ = self.lr.classes_
    return self

  def score(self, X, s):
    """Raw score: logit P(1) for a binary target, log-probabilities (R, K) for several classes."""
    out = []
    for a in range(0, len(X), 50000):
      D = self._design(X[a:a + 50000], s[a:a + 50000])
      out.append(self.lr.decision_function(D) if self.n_classes == 2 else
                 _expand(self.lr.predict_log_proba(D), self.classes_, self.n_classes))
    return np.concatenate(out)

  def coef_curves(self, s):
    """alpha(u) and beta_j(u) (per standardized input) at passes s: (len(s),), (len(s), F')."""
    B = self._basis(s)
    K = B.shape[1]
    w = self.lr.coef_[0]
    alpha = B @ w[:K] + self.lr.intercept_[0]
    W = w[K:].reshape(K, (len(w) - K) // K)   # design column k * F' + j  <->  B_k(u) * z_j
    return alpha, B @ W


class Tree:
  """M3: a decision tree on the features and u."""
  name = 'tree'

  def __init__(self, N, max_depth=2, min_samples_leaf=100, **_):
    self.kw = dict(max_depth=max_depth, min_samples_leaf=min_samples_leaf)

  def fit(self, X, s, y, w=None):
    from sklearn.tree import DecisionTreeClassifier
    self.prep = Prep().fit(X)
    self.tree = DecisionTreeClassifier(random_state=0, **self.kw).fit(self._x(X, s), y, sample_weight=w)
    self.classes_ = self.tree.classes_
    return self

  def _x(self, X, s):
    return np.concatenate([np.where(np.isnan(X), self.prep.med[None, :], X), np.log(s)[:, None]], 1)

  def score(self, X, s):
    p = np.clip(self.tree.predict_proba(self._x(X, s)), EPS, 1 - EPS)
    if self.n_classes == 2:
      return np.log(p[:, 1]) - np.log(p[:, 0])
    return _expand(np.log(p / p.sum(1, keepdims=True)), self.classes_, self.n_classes)


class Boost:
  """M4 / M5: HistGradientBoostingClassifier on the features and u (the clock, last column).
  additive: every split path uses one feature and the clock (M4); monotone: a constraint per column
  (binary targets only). No early stopping: the number of trees is chosen on the folds."""
  name = 'hgb'

  def __init__(self, N, max_leaf_nodes=8, min_samples_leaf=100, l2_regularization=0.0, max_iter=None,
               additive=False, monotone=None, **_):
    self.kw = dict(max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
                   l2_regularization=l2_regularization, max_iter=max_iter or HGB_MAX_ITER)
    self.additive, self.monotone = additive, monotone

  def fit(self, X, s, y, w=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    F = X.shape[1]
    kw = dict(learning_rate=LEARNING_RATE, early_stopping=False, random_state=0, **self.kw)
    if self.additive:
      kw['interaction_cst'] = [[j, F] for j in range(F)]
    if self.monotone is not None:
      kw['monotonic_cst'] = list(self.monotone) + [self.monotone_clock]
    self.hgb = HistGradientBoostingClassifier(**kw).fit(self._x(X, s), y, sample_weight=w)
    self.classes_ = self.hgb.classes_
    return self

  monotone_clock = 0

  @staticmethod
  def _x(X, s):
    return np.concatenate([X, np.log(np.asarray(s, np.float64))[:, None]], 1)

  def score(self, X, s):
    return self._out(self.hgb.decision_function(self._x(X, s)))

  def staged_scores(self, X, s):
    for d in self.hgb.staged_decision_function(self._x(X, s)):
      yield self._out(d)

  def _out(self, d):
    if self.n_classes == 2:
      return d
    if d.ndim == 1:                     # two classes present in training: d is their logit
      d = np.stack([np.zeros_like(d), d], 1)
    return _expand(d - _logsumexp(d)[:, None], self.classes_, self.n_classes)


def _expand(lp, classes, K):
  """Log-probabilities (R, len(classes)) of the classes seen in training, as (R, K) over all K classes
  (a class absent from the training rows gets probability EPS), renormalized."""
  out = np.full((len(lp), K), np.log(EPS))
  out[:, np.asarray(classes, int)] = lp
  return out - _logsumexp(out)[:, None]


def _logsumexp(d):
  m = d.max(1)
  return m + np.log(np.exp(d - m[:, None]).sum(1))


MODELS = {'M1': SplineLR, 'M2': SplineLR, 'M3': Tree, 'M4': Boost, 'M5': Boost, 'M5m': Boost}


def monotone_signs(names, target):
  """PLAN.md §4: for S, + passes since the answer changed, log-gaps and the clock; - entropy,
  surprisal, TV, JS and the token changes of this pass. For F, + entropy, surprisal and violations;
  - log-gaps. Every other feature is free (0). Returns (signs per feature, sign of the clock)."""
  out = []
  for n in names:
    b = str(n).split('@')[0]
    if target == 'S':
      v = (1 if b in ('H_since', 'H_since_t') or b.startswith('C_lg_') else
           -1 if (b.startswith(('C_ent_', 'C_s1_')) or b in ('D_tv_mean', 'D_tv_max', 'D_js_mean', 'D_js_max', 'D_tok_change'))
           else 0)
    elif target in ('F', 'F|S'):
      v = (1 if b.startswith(('C_ent_', 'C_s1_')) or b in ('V_viol', 'V_struct', 'V_pathcnt', 'V_breaks') else
           -1 if b.startswith('C_lg_') else 0)
    else:
      v = 0
    out.append(v)
  return out, (1 if target == 'S' else 0)


# ------------------------------------------------------------------------- losses
def logloss_rows(score, y, K):
  """Per-row log-loss of raw scores: logit (binary) or log-probabilities (R, K)."""
  if K == 2:
    z = np.asarray(score, np.float64)
    return np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)
  lp = np.asarray(score, np.float64)
  return -lp[np.arange(len(y)), y]


def proba(score, K):
  if K == 2:
    return 1.0 / (1.0 + np.exp(-np.asarray(score, np.float64)))
  return np.exp(score)


# ------------------------------------------------------------------------- cross-validation
def make_model(kind, N, params, names_sel, target):
  kw = dict(params)
  if kind == 'M4':
    kw['additive'] = True
  m = MODELS[kind](N, **kw)
  m.n_classes = 4 if target == 'state' else 2
  if kind == 'M5m':
    signs, clock = monotone_signs(names_sel, target)
    m.monotone, m.monotone_clock = signs, clock
  return m


def fit_rows(tab, target, cols, passes, problems, weighting='grid'):
  """Training rows of `problems`: X, s, y, w (F|S keeps the settled rows only)."""
  X, s, prob = rows(tab, passes, cols, problems)
  y = target_of(tab, target, prob, s)
  w = 1.0 / s if weighting == 'inv_s' else None
  if target == 'F|S':
    keep = tab['S'][prob, s - 1]
    X, s, y, prob = X[keep], s[keep], y[keep], prob[keep]
    w = None if w is None else w[keep]
  return X, s, y, w, prob


def cv(kind, tab, target, cols, fold, grid, weighting='grid', verbose=''):
  """Grouped CV on A: every hyperparameter setting of `grid` fitted on 4 folds and scored (log-loss)
  on the grid rows of the 5th. For boosted trees, every number of trees up to HGB_MAX_ITER is scored
  from one fit per fold (staged predictions). Returns the table of mean log-losses and the best
  setting (with n_iter for boosting)."""
  N = tab['N']
  passes = FT.pass_grid(N) if weighting == 'grid' else np.arange(1, N + 1)
  names_sel = tab['names'][cols]
  K = 4 if target == 'state' else 2
  table = []
  for params in grid:
    loss = None
    per_fold = []
    for f in range(N_FOLDS):
      tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
      Xtr, s_tr, ytr, wtr, _ = fit_rows(tab, target, cols, passes, tr, weighting)
      Xte, s_te, yte, wte, _ = fit_rows(tab, target, cols, FT.pass_grid(N), te, 'grid')
      m = make_model(kind, N, params, names_sel, target).fit(Xtr, s_tr, ytr, wtr)
      if isinstance(m, Boost):
        L = np.array([logloss_rows(z, yte, K).sum() for z in m.staged_scores(Xte, s_te)])
      else:
        L = np.array([logloss_rows(m.score(Xte, s_te), yte, K).sum()])
      per_fold.append(L / len(yte))
      loss = L if loss is None else loss + L
    n_rows = sum(len(fit_rows(tab, target, cols, FT.pass_grid(N), np.flatnonzero(fold == f), 'grid')[2])
                 for f in range(N_FOLDS))
    mean = loss / n_rows
    j = int(np.argmin(mean))
    row = dict(params=dict(params), logloss=float(mean[j]),
               logloss_folds=[float(pf[j]) for pf in per_fold])
    if len(mean) > 1:
      row['n_iter'] = j + 1
    table.append(row)
    if verbose:
      print(f'  {verbose} {params} -> {row["logloss"]:.5f}' + (f' at {j + 1} trees' if len(mean) > 1 else ''), flush=True)
  best = min(table, key=lambda r: r['logloss'])
  params = dict(best['params'])
  if 'n_iter' in best:
    params['max_iter'] = best['n_iter']
  return table, params


def predict_all(m, tab, cols, problems=None, chunk=64):
  """Raw scores at every pass of `problems`: (P', N) or (P', N, K)."""
  N = tab['N']
  idx = np.arange(tab['P']) if problems is None else np.asarray(problems)
  out = []
  for a in range(0, len(idx), chunk):
    X, s, _ = rows(tab, np.arange(1, N + 1), cols, idx[a:a + chunk])
    z = m.score(X, s)
    out.append(z.reshape(len(idx[a:a + chunk]), N, *z.shape[1:]))
  return np.concatenate(out).astype(np.float32)


def fit_target(kind, A, B, target, cols, fold, grid, weighting='grid', verbose='', predict_B=True):
  """CV on A, then OOF scores on every pass of A, the final model (all of A) and the fold models'
  mean on every pass of B (not for an ablation: predict_B=False). Returns a dict."""
  t0 = time.time()
  N = A['N']
  passes = FT.pass_grid(N) if weighting == 'grid' else np.arange(1, N + 1)
  table, params = cv(kind, A, target, cols, fold, grid, weighting, verbose)
  K = 4 if target == 'state' else 2
  oof = np.zeros((A['P'], N) + ((K,) if K > 2 else ()), np.float32)
  fold_B = []
  names_sel = A['names'][cols]
  for f in range(N_FOLDS):
    tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
    Xtr, s_tr, ytr, wtr, _ = fit_rows(A, target, cols, passes, tr, weighting)
    m = make_model(kind, N, params, names_sel, target).fit(Xtr, s_tr, ytr, wtr)
    oof[te] = predict_all(m, A, cols, te)
    if predict_B:
      fold_B.append(proba(predict_all(m, B, cols), K))
  if not predict_B:
    return dict(kind=kind, target=target, cols=list(map(int, cols)), names=[str(n) for n in names_sel],
                params=params, cv=table, weighting=weighting, oof=oof, seconds=time.time() - t0)
  Xtr, s_tr, ytr, wtr, _ = fit_rows(A, target, cols, passes, None, weighting)
  final = make_model(kind, N, params, names_sel, target).fit(Xtr, s_tr, ytr, wtr)
  B_final = predict_all(final, B, cols)
  pm = np.mean(fold_B, 0)
  B_foldmean = (np.log(np.clip(pm, EPS, 1 - EPS)) - np.log(np.clip(1 - pm, EPS, 1 - EPS)) if K == 2
                else np.log(np.clip(pm, EPS, 1)))
  res = dict(kind=kind, target=target, cols=list(map(int, cols)), names=[str(n) for n in names_sel],
             params=params, cv=table, weighting=weighting, oof=oof, B=B_final,
             B_foldmean=B_foldmean.astype(np.float32), seconds=time.time() - t0)
  if isinstance(final, SplineLR) and K == 2:
    s_all = np.arange(1, N + 1)
    alpha, beta = final.coef_curves(s_all)
    res['curves'] = dict(alpha=alpha, beta=beta, mu=final.prep.mu, sd=final.prep.sd, med=final.prep.med,
                         nan_cols=final.prep.nan_cols)
  if isinstance(final, Boost):
    res['model'] = final            # for the shapes of M4 (figure 5); small
  if isinstance(final, Tree):
    from sklearn.tree import export_text
    res['tree_text'] = export_text(final.tree, feature_names=[str(n) for n in names_sel] + ['ln s'],
                                   show_weights=True)
  return res


# ------------------------------------------------------------------------- calibration
def calibrate(res, A, fold):
  """Calibrator of a binary model's raw score, fitted on A's OOF scores of the grid rows (equal weight
  per problem): isotonic, or Platt where the rarer class has fewer than 100 problems. Adds 'calib'
  (method and parameters) and the calibrated OOF and B probabilities."""
  from sklearn.isotonic import IsotonicRegression
  from sklearn.linear_model import LogisticRegression
  N = A['N']
  g = FT.pass_grid(N)
  z = res['oof'][:, g - 1].reshape(-1).astype(np.float64)
  prob = np.repeat(np.arange(A['P']), len(g))
  s = np.tile(g, A['P'])
  y = target_of(A, res['target'], prob, s)
  if res['target'] == 'F|S':
    keep = A['S'][prob, s - 1]
    z, y, prob = z[keep], y[keep], prob[keep]
  # problems with each label: the rarer class decides the method
  pos = len(np.unique(prob[y == 1]))
  neg = len(np.unique(prob[y == 0]))
  method = 'platt' if min(pos, neg) < 100 else 'isotonic'
  if method == 'isotonic':
    iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds='clip').fit(z, y)
    f = iso.predict
    params = dict(x=iso.X_thresholds_, y=iso.y_thresholds_)
  else:
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    f = lambda v: 1.0 / (1.0 + np.exp(-(a * np.asarray(v, np.float64) + b)))
    params = dict(a=a, b=b)
  res['calib'] = dict(method=method, pos_problems=pos, neg_problems=neg, **params)
  for key in [k for k in ('oof', 'B', 'B_foldmean') if k in res]:
    res[f'{key}_p'] = np.clip(f(res[key].reshape(-1)).reshape(res[key].shape), EPS, 1 - EPS).astype(np.float32)
  return res


def logit(p):
  p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
  return np.log(p) - np.log1p(-p)


# ------------------------------------------------------------------------- thresholds chosen on A
def stop_rule(score_S, A, targets=(1.0, 0.95)):
  """The stopping rule of a score of P(S) (higher = settled): q = -score, stop at the first pass with
  q <= theta; theta chosen on A with settle.py's exact sweep, for each target share of A's problems
  stopped settled at the fewest mean NFE. Returns {target: dict(theta, nfe_A, settled_A)}."""
  q = -np.asarray(score_S, np.float64)
  good = SD.settled_matrix(A['sstar'], A['N'])
  ev = SD.events(q, good)
  th, ng, npass = SD.sweep(ev)
  out = {}
  for t in targets:
    j = SD.best_index(ng, npass, t * A['P'])
    out[t] = dict(theta=float(th[j]), nfe_A=float(npass[j] / A['P']), settled_A=float(ng[j] / A['P']))
  out['curve_A'] = dict(theta=th, settled=ng / A['P'], nfe=npass / A['P'])
  return out


def giveup_events(m):
  """Record highs of the running maximum of m (P, N) (higher = give up): the problem is given up at
  the first pass with m >= lam. Returns per record: value, problem, pass index (0-based), sorted by
  value in descending order, and the problem's previous pass for that record (N if none)."""
  P, N = m.shape
  M = np.maximum.accumulate(m, axis=1)
  prev = np.full_like(M, -np.inf)
  prev[:, 1:] = M[:, :-1]
  ii, ss = np.nonzero(M > prev)
  vals = M[ii, ss]
  # as lam decreases past a record's value, the give-up pass moves to that record's pass from the
  # problem's next record's pass; passes run go from (next pass index + 1), or N if it was never given
  # up (its last record), to (pass index + 1)
  nxt = np.r_[ss[1:] + 1, 0]
  last = np.r_[ii[1:] != ii[:-1], True]
  nxt = np.where(last, N, nxt)
  order = np.argsort(-vals, kind='stable')
  return dict(val=vals[order], prob=ii[order], s=ss[order], prev=nxt[order], first=last[order], P=P, N=N)


def giveup_sweep(ev, ends_correct, mask=None):
  """For every candidate lam (descending record values; the first candidate +inf = never give up):
  problems that end correct given up (lost), problems that end wrong given up (caught), and the
  total passes run. A candidate is the largest lam of its interval (the most conservative)."""
  P, N = ev['P'], ev['N']
  sel = np.ones(P, bool) if mask is None else mask
  keep = sel[ev['prob']]
  val, prob, s, prev, first = ev['val'][keep], ev['prob'][keep], ev['s'][keep], ev['prev'][keep], ev['first'][keep]
  corr = np.asarray(ends_correct, bool)[prob]
  # entering a record: if it is the problem's last record (its largest value) the problem becomes given up
  d_lost = (first & corr).astype(np.int64)
  d_caught = (first & ~corr).astype(np.int64)
  d_pass = (s + 1) - prev                         # passes run change from prev to s + 1
  starts = np.flatnonzero(np.r_[True, val[1:] != val[:-1]]) if len(val) else np.zeros(0, int)
  ends = np.r_[starts[1:], len(val)]
  cl, cc, cp = np.cumsum(d_lost), np.cumsum(d_caught), np.cumsum(d_pass)
  lam = np.r_[np.inf, val[starts]]
  lost = np.r_[0, cl[ends - 1]] if len(val) else np.array([0])
  caught = np.r_[0, cc[ends - 1]] if len(val) else np.array([0])
  passes = int(sel.sum()) * N + (np.r_[0, cp[ends - 1]] if len(val) else np.array([0]))
  return lam, lost, caught, passes


def giveup_pick(lam, lost, caught, passes, n_correct, budget):
  """The smallest lam (the most give-ups) with lost <= budget * n_correct (rounded down)."""
  allowed = math.floor(budget * n_correct + 1e-9)
  ok = np.flatnonzero(lost <= allowed)
  j = int(ok[-1])                      # lost is non-decreasing as lam decreases
  return j


def giveup_rule(score_Y, A, budgets=(0.01, 0.0)):
  """Give up at the first pass with score >= lam, lam chosen on A for each budget of problems that
  end correct given up. The score is a probability or a logit (any increasing transform)."""
  ev = giveup_events(np.asarray(score_Y, np.float64))
  lam, lost, caught, passes = giveup_sweep(ev, ~A['F'])
  out = {}
  for b in budgets:
    j = giveup_pick(lam, lost, caught, passes, int((~A['F']).sum()), b)
    out[b] = dict(lam=float(lam[j]), lost_A=int(lost[j]), caught_A=int(caught[j]), nfe_A=float(passes[j] / A['P']))
  out['curve_A'] = dict(lam=lam, lost=lost, caught=caught, nfe=passes / A['P'])
  return out


def giveup_and(pS, pF, A, budgets=(0.01, 0.0), n_lam=120):
  """(a) AND: give up at the first pass with P(S) >= lam_S and P(F) >= lam_F, the pair chosen on A
  with the most passes saved, under each budget. lam_S on a grid of quantiles of A's P(S)."""
  qs = np.unique(np.quantile(pS, np.linspace(0, 1, n_lam)))
  n_correct = int((~A['F']).sum())
  best = {b: None for b in budgets}
  for lS in qs:
    m = np.where(pS >= lS, pF, -np.inf)
    ev = giveup_events(m)
    lam, lost, caught, passes = giveup_sweep(ev, ~A['F'])
    for b in budgets:
      j = giveup_pick(lam, lost, caught, passes, n_correct, b)
      key = (-passes[j], -caught[j], -lS, -lam[j])
      if best[b] is None or key < best[b][0]:
        best[b] = (key, dict(lam_S=float(lS), lam_F=float(lam[j]), lost_A=int(lost[j]), caught_A=int(caught[j]),
                             nfe_A=float(passes[j] / A['P'])))
  return {b: v[1] for b, v in best.items()}


def detector(score_F, A):
  """Thresholds on logit P(F) (higher = wrong) chosen on A's OOF scores, as in detect.py: constant
  and per pass, for accuracy and balanced accuracy."""
  q = np.asarray(score_F, np.float64)
  out = {}
  for crit in ('accuracy', 'balanced'):
    out[crit] = dict(constant=WD.fit_constant(q, A['F'], crit), per_pass=WD.fit_per_pass(q, A['F'], crit))
  return out


# ------------------------------------------------------------------------- M0
def settle_halves(task, verbose=True):
  """The settle-detection study's signals of the halves, from this study's recordings (cached in
  data/settle_cache/), and a view restricted to the argmax decoder's configurations."""
  A, B = SD.half_data(task, 'A', verbose), SD.half_data(task, 'B', verbose)
  return A, B


def argmax_view(d, wrong=None):
  idx = [c for c, cfg in enumerate(d['configs']) if cfg[0] == 'argmax']
  v = dict(d)
  v['configs'] = [d['configs'][c] for c in idx]
  v['X'] = d['X'][idx]
  if wrong is not None:
    v['wrong'] = wrong
  return v


def schedule_select(A, target, b_grid=(-2, -1, -0.5, 0.5, 1, 1.5, 2, 3, 4, 6, 8)):
  """M0's 2-parameter stopping schedule: q - b ln s / ln N <= theta (scripts/stopping_rules.py's
  'log' family), every configuration and b on a grid, theta exact, chosen on A: fewest passes with the
  target share settled. Returns dict(config index, b, theta, nfe_A)."""
  N, P = A['N'], A['P']
  phi = np.log(np.arange(1, N + 1)) / np.log(N)
  good = SD.settled_matrix(A['sstar_argmax'], N)
  best = None
  for c in range(len(A['configs'])):
    q0 = SD.q_config(A, c)
    for b in (0.0,) + tuple(b_grid):
      ev = SD.events(q0 - b * phi[None, :], good)
      th, ng, npass = SD.sweep(ev)
      j = SD.best_index(ng, npass, target * P)
      key = (int(npass[j]), -int(ng[j]), abs(b), c)
      if best is None or key < best[0]:
        best = (key, dict(index=c, config=A['configs'][c], b=float(b), theta=float(th[j]), nfe_A=float(npass[j] / P),
                          settled_A=float(ng[j] / P)))
  return best[1]


def run_m0(task, fold_unused=None, verbose=True):
  """M0 on the A100 halves: the old analyses as they were, then refitted on argmax labels."""
  A_old, B_old = settle_halves(task, verbose)
  out = dict(ids_A=A_old['ids'], ids_B=B_old['ids'])
  t0 = time.time()
  # as in the old reports: settle.py over both decoders; detect.py on eta_raw labels
  out['settle_old'] = SD.analyze(A_old, B_old)
  Ae, Be = dict(A_old), dict(B_old)
  Ae['wrong'], Be['wrong'] = ~A_old['full'], ~B_old['full']
  out['detect_old'] = WD.analyze(Ae, Be, 'accuracy')
  # on argmax labels, the argmax decoder's configurations only
  Aa, Ba = argmax_view(A_old, ~A_old['correct_argmax'][:, -1]), argmax_view(B_old, ~B_old['correct_argmax'][:, -1])
  out['settle'] = SD.analyze(Aa, Ba)
  out['schedule'] = {t: schedule_select(Aa, t) for t in (1.0, 0.95)}
  out['detect'] = {c: WD.analyze(Aa, Ba, c) for c in ('accuracy', 'balanced')}
  out['configs_argmax'] = Aa['configs']
  out['seconds'] = time.time() - t0
  return out, Aa, Ba


def strip_rows(an):
  """settle.analyze / detect.analyze outputs without their per-config row lists of arrays (smaller)."""
  return an


# ------------------------------------------------------------------------- the whole of Phase 1, on A
def signal_q(d, c):
  """M1's input: M0's signal as a score q (high = unsettled), log10 floored like the features."""
  cfg = d['configs'][c]
  sign = -1.0 if SD.settled_of(cfg[2]) == 'high' else 1.0
  return (sign * FT._log10(d['X'][c].astype(np.float64))).astype(np.float32)


def with_signal(tab, q):
  """A copy of a feature table whose only feature is q (P, N): for M1."""
  t = dict(tab)
  t['X'] = q[..., None]
  t['names'] = np.array(['q'])
  return t


def save(obj, path):
  import joblib
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix('.tmp')
  joblib.dump(obj, tmp, compress=3)
  os.replace(tmp, path)


def load_fit(task, name, phase='phase1'):
  """A saved fit. The fits were pickled by `models.py` run as a script, so their model objects name
  `__main__.Boost` etc.: the classes are put on whatever `__main__` is here (a script, a notebook)."""
  import joblib
  main = sys.modules.get('__main__')
  if main is not None:
    for cls in (Prep, SplineLR, Tree, Boost):
      if not hasattr(main, cls.__name__):
        setattr(main, cls.__name__, cls)
  return joblib.load(FITS / phase / task / f'{name}.pkl')


def run_phase1(task, quick=False, only=None, skip_ablations=False):
  """Everything of Phase 1 on half A for one task; B only predicted. Saves one file per fit."""
  out_dir = FITS / 'phase1' / task
  log = lambda msg: print(f'[{task} {time.strftime("%H:%M:%S")}] {msg}', flush=True)
  A, B = FT.half(task, 'A'), FT.half(task, 'B')
  fold = problem_folds(A['F'])
  names = A['names']
  base_cols = columns(names)
  log(f'A {A["P"]} problems, B {B["P"]}; N = {A["N"]}; {len(base_cols)} features: {[str(names[j]) for j in base_cols]}')
  save(dict(fold=fold, ids_A=A['ids'], ids_B=B['ids'], cols=base_cols, names=[str(n) for n in names]),
       out_dir / 'setup.pkl')
  hgb_grid = HGB_GRID[:2] if quick else HGB_GRID
  c_grid = C_GRID[1:4] if quick else C_GRID
  want = (lambda n: True) if not only else (lambda n: any(n.startswith(o) for o in only))

  # M0 and the labels check against settle.py
  if want('M0'):
    m0, Aa, Ba = run_m0(task)
    assert (m0['ids_A'] == A['ids']).all() and (m0['ids_B'] == B['ids']).all(), 'problem order differs from settle.py'
    assert (Aa['sstar_argmax'] == A['sstar']).all() and (Ba['sstar_argmax'] == B['sstar']).all(), 'settling passes differ'
    assert (~Aa['correct_argmax'][:, -1] == A['F']).all() and (~Ba['correct_argmax'][:, -1] == B['F']).all()
    # M1 inputs: the signals M0 chose on A (settling: the 100% rule's; wrong: the per-pass detector's)
    c_S = m0['settle'][1.0]['picks']['best']['index']
    c_F = m0['detect']['accuracy']['picks']['per_pass']['index']
    m0['M1_signal'] = dict(S=(c_S, Aa['configs'][c_S]), F=(c_F, Aa['configs'][c_F]))
    m0['q_S'] = dict(A=signal_q(Aa, c_S), B=signal_q(Ba, c_S))
    m0['q_F'] = dict(A=signal_q(Aa, c_F), B=signal_q(Ba, c_F))
    save(m0, out_dir / 'M0.pkl')
    log(f'M0 done ({m0["seconds"]:.0f} s); M1 signals: S {Aa["configs"][c_S]}, F {Aa["configs"][c_F]}')
  else:
    m0 = load_fit(task, 'M0')

  def go(name, kind, target, cols=base_cols, grid=None, tab_A=A, tab_B=B, weighting='grid', extra=None,
         predict_B=True):
    if not want(name):
      return None
    path = out_dir / f'{name}.pkl'
    grid = grid or (c_grid if kind in ('M1', 'M2') else TREE_GRID if kind == 'M3' else hgb_grid)
    log(f'{name}: {kind} for {target}, {len(cols)} features, {len(grid)} settings, {weighting}')
    res = fit_target(kind, tab_A, tab_B, target, cols, fold, grid, weighting, predict_B=predict_B)
    if target != 'state':
      calibrate(res, A, fold)
      if target == 'S':
        res['stop'] = stop_rule(res['oof'], A)
      if target in ('F', 'F|S'):
        res['detector'] = detector(res['oof'], A)
      if target == 'Y':
        res['giveup'] = giveup_rule(res['oof'], A)
    else:
      p = np.exp(res['oof'].astype(np.float64))
      res['stop'] = stop_rule(logit(p[..., 0] + p[..., 1]), A)       # done + doomed
      res['giveup'] = giveup_rule(logit(p[..., 1]), A)               # doomed
    if extra:
      res.update(extra)
    save(res, path)
    log(f'{name}: done in {res["seconds"]:.0f} s; params {res["params"]}; CV log-loss '
        f'{min(r["logloss"] for r in res["cv"]):.5f}')
    return res

  # M1: one signal, M0's
  qA = {k: with_signal(A, m0[f'q_{k}']['A']) for k in 'SF'}
  qB = {k: with_signal(B, m0[f'q_{k}']['B']) for k in 'SF'}
  for k in 'SF':
    go(f'M1_{k}', 'M1', k, cols=[0], tab_A=qA[k], tab_B=qB[k])
  # M2-M5 for every target
  # (the secondary targets, 4 states and F | S, get a smaller boosting grid; monotone constraints only
  # where PLAN.md §4 gives their directions, S and F)
  small = [g for g in hgb_grid if g['l2_regularization'] == 1.0]
  for target in ('S', 'F', 'Y', 'state', 'F|S'):
    t = target.replace('|', '_given_')
    go(f'M2_{t}', 'M2', target)
    if target in ('S', 'F', 'Y'):
      go(f'M3_{t}', 'M3', target)
      go(f'M4_{t}', 'M4', target)
    go(f'M5_{t}', 'M5', target, grid=None if target in ('S', 'F', 'Y') else small)
    if target in ('S', 'F'):
      go(f'M5m_{t}', 'M5m', target)

  # combinations (a)-(c) for Y from the S and F models (M2 and M5)
  if want('combo'):
    combos = {}
    for kind in ('M2', 'M5'):
      try:
        rS, rF, rFS = (load_fit(task, f'{kind}_{t}') for t in ('S', 'F', 'F_given_S'))
      except FileNotFoundError:
        continue
      pS, pF, pFS = rS['oof_p'].astype(np.float64), rF['oof_p'].astype(np.float64), rFS['oof_p'].astype(np.float64)
      combos[kind] = dict(AND=giveup_and(pS, pF, A), product=giveup_rule(pS * pF, A),
                          chain=giveup_rule(pS * pFS, A))
      log(f'combinations {kind} chosen on A')
    save(combos, out_dir / 'combos.pkl')

  # ablations on A (PLAN.md §5.3, §7): M2 and M5 for S and F, the chosen hyperparameters fixed
  if not skip_ablations and want('abl'):
    for kind in ('M2', 'M5'):
      for target in ('S', 'F'):
        base = load_fit(task, f'{kind}_{target}')
        params = dict(base['params'])
        grid = [params if kind == 'M2' else {k: v for k, v in params.items() if k != 'max_iter'}]
        variants = {}
        for g in GROUPS:
          if any(str(names[j])[0] == g for j in base_cols):
            variants[f'drop{g}'] = (columns(names, tuple(x for x in GROUPS if x != g)), 'grid')
        acc = []
        for g in GROUPS:
          if not any(str(names[j])[0] == g for j in base_cols):
            continue
          acc.append(g)
          if len(acc) < len([x for x in GROUPS if any(str(names[j])[0] == x for j in base_cols)]):
            variants['add' + ''.join(acc)] = (columns(names, tuple(acc)), 'grid')
        variants['regionAll'] = (columns(names, GROUPS, '@all'), 'grid')
        variants['allPasses'] = (base_cols, 'inv_s')
        for v, (cols, weighting) in variants.items():
          go(f'abl_{kind}_{target}_{v}', kind, target, cols=cols, grid=grid, weighting=weighting, predict_B=False)
  log('Phase 1 on A done')


def _settle_job(arg):
  run, task = arg
  try:
    t0 = time.time()
    SD.chunk_signals(Path(run), task, verbose=False)
    return f'ok {Path(run).name} ({time.time() - t0:.0f} s)'
  except Exception as e:  # report, keep going
    return f'FAILED {run}: {type(e).__name__}: {e}'


def cache_settle(jobs):
  """settle.py's signal cache of every base recording (the halves), in parallel processes."""
  import multiprocessing as mp
  todo = [(str(i['run']), i['task']) for i in FT.recordings(kind='base')]
  print(f'settle.py signals of {len(todo)} recordings, {jobs} processes', flush=True)
  with mp.get_context('spawn').Pool(jobs) as pool:
    msgs = list(pool.imap_unordered(_settle_job, todo))
  for m in msgs:
    print('  ' + m, flush=True)
  if any(m.startswith('FAILED') for m in msgs):
    sys.exit(1)


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--task', choices=FT.TASKS)
  ap.add_argument('--quick', action='store_true', help='small grids (a test of the code)')
  ap.add_argument('--only', default='', help='comma-separated prefixes of the fits to run (e.g. M0,M2_S,combo)')
  ap.add_argument('--no-ablations', action='store_true')
  ap.add_argument('--cache-settle', action='store_true', help="compute settle.py's signal cache of the halves")
  ap.add_argument('--jobs', type=int, default=8)
  args = ap.parse_args()
  if args.cache_settle:
    return cache_settle(args.jobs)
  if not args.task:
    ap.error('--task is required')
  run_phase1(args.task, args.quick, [o for o in args.only.split(',') if o] or None, args.no_ablations)


if __name__ == '__main__':
  main()
