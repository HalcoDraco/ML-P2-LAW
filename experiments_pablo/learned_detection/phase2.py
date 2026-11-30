#!/usr/bin/env python
"""Learned detection, Phase 2 (PLAN.md §2.2, §5.3-5.6; Pablo's points 3-5): one model across N, across
T, and across both, each tested on a setting left out.

Data. Every setting (N, T) of a task holds the same problems: chunk A0 (GSM8K: A0 and A1) to fit and
B0 (B0, B1) to test, recorded with the chunk's seed, so each starts from the same z at every setting
(job 34958870). The base setting of Phase 1 enters with the same chunks only.

Families (leave one setting out within each, every setting in turn, the extremes included):
  N      the settings at the base T (Sudoku, Maze N = 32-512 at T = 1; GSM8K N = 64-256 at T = 0.1)
  T<n>   the settings at N = n (Sudoku, Maze T = 0.1, 0.5, 1, 2 at N = 32 and 128; GSM8K T = 0.1, 0.3,
         1 at N = 64)
  NT     every setting of the task
  self   each setting alone: fitted on its own A, the ceiling (PLAN.md §5.4)
A model of family f for the held-out setting k is fitted on the A-problems of f's other settings and
tested on the B-problems of k; every threshold of its rules is chosen on the training settings'
out-of-fold (OOF) predictions and applied to k unchanged. The floor is the Phase 1 model of the base
setting (fitted on its four A chunks) applied as it is, with Phase 1's calibrator and thresholds.

Models (PLAN.md §4, §5, Phase 2): M2, the spline logistic regression, logit P = alpha(c) + sum_j
beta_j(c) x_j + sum_m gamma_m z_m, with c the clock of the coefficients (u = ln s; knots at s = 1, 2,
4, 8, 16, 64 and the task's largest N) and z the main effects t_s, ln N and T (constant
coefficients, so they move the intercept only); 'slopes' adds x_j T and x_j ln N with constant
coefficients (beta_j(u) + gamma_j T + delta_j ln N, ridge on all). M5, boosted trees on x, z and c.
Configurations (PLAN.md §5.4-5.6):
  main        x (groups C, D, H, V, Z of the default region), z = (t_s, ln N, T), c = ln s
  noLnN noT noNT   without ln N, T, or both
  clockS      z without t_s: the clock is s only
  clockT      c = ln(1 + N_max (1 - t_s)) (= ln s at N_max) and no t_s: the clock is t only
  perUnitT    TV and the max TV of the last 4 passes per unit t (TV / dt), JS as sqrt(JS) / dt
  untempered  the confidence group C replaced by the confidence without T: the entropy of
              softmax(g) (mean, max) and the logit gap T * log-gap (mean, min, p10)
  slopes      M2 with coefficients linear in T and ln N
  clip        (added after the planned fits, so post hoc) M2 with every input clipped to its range on
              the training rows
  robust      (post hoc) the confidence without T (as 'untempered'), no ln N or T, and for M2 the
              inputs clipped
Targets S, F (and F|S, F on the settled rows, for the chain rule, in 'main' only). Rows: every pass
of each run's pass grid (features.pass_grid), each run weighing 1 (its rows 1 / their number).
Folds: 5 over problems (the same at every setting), stratified on whether the problem ends wrong at
most of the training settings. Hyperparameters by the folds' weighted log-loss (M2: C; M5: leaves,
leaf size, L2 and the number of trees up to MAX_ITER, from staged predictions); the best setting's
fold models give the OOF predictions at every pass; calibration (isotonic, or Platt where the rarer
class has fewer than 100 runs) on the OOF grid rows; the final model on all training rows predicts
every pass of the held-out setting's B-problems.

Stages (each in a CPU job; results in data/fits/phase2/<task>/):
  --labels     H19 recounted at every setting, how often a run wrong at pass s is correct at N, and
               the clocks of PLAN.md §2.2 (H20): labels.pkl
  --fit        every fit unit, in parallel processes, resumable (one file per unit in fits/)
  --evaluate   per family and held-out setting: the rules chosen on the training OOF and tested on
               the held-out B, calibration per pass bin, the policy, the conditioning test, the
               ceiling and the floor: eval/<family>_<setting>.pkl
Usage (from the repo root, in a CPU job, after features.py --phase 2):
  .venv/bin/python experiments_pablo/learned_detection/phase2.py --labels
  .venv/bin/python experiments_pablo/learned_detection/phase2.py --fit --jobs 32 [--only main] [--task sudoku]
  .venv/bin/python experiments_pablo/learned_detection/phase2.py --evaluate --jobs 16
  .venv/bin/python experiments_pablo/learned_detection/phase2.py --list      # the units and their status
"""
import argparse
import functools
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as FT  # noqa: E402
import models as MD    # noqa: E402
import rules as R      # noqa: E402

OUT = FT.DATA / 'fits' / 'phase2'
CHUNKS = {'gsm8k': {'A': ('A0', 'A1'), 'B': ('B0', 'B1')},
          'sudoku': {'A': ('A0',), 'B': ('B0',)}, 'maze': {'A': ('A0',), 'B': ('B0',)}}
N_MAX = {'gsm8k': 256, 'sudoku': 512, 'maze': 512}
MAX_ITER = 500
MAIN = ('t_t', 't_lnN', 't_T')
CONFIGS = {
  'main': dict(main=MAIN, clock='u'),
  'noLnN': dict(main=('t_t', 't_T'), clock='u'),
  'noT': dict(main=('t_t', 't_lnN'), clock='u'),
  'noNT': dict(main=('t_t',), clock='u'),
  'clockS': dict(main=('t_lnN', 't_T'), clock='u'),
  'clockT': dict(main=('t_lnN', 't_T'), clock='w'),
  'perUnitT': dict(main=MAIN, clock='u', per_unit_t=True),
  'untempered': dict(main=MAIN, clock='u', untempered=True),
  'slopes': dict(main=MAIN, clock='u', slopes=True),
  # added 2026-11-30 after the planned fits, from their failure analysis on the held-out settings (so
  # their B numbers are optimistic): M2 extrapolates linearly in inputs far outside their training
  # range (at T = 0.1 the tempered entropy reaches the float floor and most TV are exactly 0)
  'clip': dict(main=MAIN, clock='u', clip=True),
  'robust': dict(main=('t_t',), clock='u', untempered=True, clip=True),
}
BOTH, M2 = ('M2', 'M5'), ('M2',)
SF, SFFS = ('S', 'F'), ('S', 'F', 'F|S')
PLAN = {   # family kind -> [(configuration, model kinds, targets)], in order of priority
  'N': [('main', BOTH, SFFS), ('noLnN', BOTH, SF), ('clockS', BOTH, SF), ('clockT', BOTH, SF), ('perUnitT', BOTH, SF),
        ('slopes', M2, SF), ('robust', BOTH, SFFS), ('clip', M2, SF)],
  'T': [('main', BOTH, SFFS), ('noT', BOTH, SF), ('untempered', BOTH, SF), ('slopes', M2, SF),
        ('robust', BOTH, SFFS), ('clip', M2, SF)],
  'NT': [('main', BOTH, SFFS), ('noNT', BOTH, SF), ('perUnitT', M2, SF), ('untempered', M2, SF), ('slopes', M2, SF),
         ('robust', BOTH, SFFS), ('clip', M2, SF)],
  'self': [('main', BOTH, SFFS)],
}
POST_HOC = ('clip', 'robust')
PER_UNIT_TV = ('D_tv_mean', 'D_tv_max', 'H_tvmax4')
PER_UNIT_JS = ('D_js_mean', 'D_js_max')


def skey(setting):
  N, T = setting
  return f'N{N}_T{T:g}'


def family_kind(fam):
  return 'T' if fam.startswith('T') else fam


# ------------------------------------------------------------------------- data
@functools.lru_cache(maxsize=None)
def settings(task):
  infos = [i for i in FT.recordings(task) if i['kind'] in ('base', 'grid')]
  return tuple(sorted({(i['N'], i['T']) for i in infos}))


@functools.lru_cache(maxsize=None)
def families(task):
  S = settings(task)
  T0 = FT.BASE[task][1]
  fam = {'N': [s for s in S if abs(s[1] - T0) < 1e-9]}
  for n in sorted({s[0] for s in S}):
    ts = [s for s in S if s[0] == n]
    if len(ts) > 1:
      fam[f'T{n}'] = ts
  fam['NT'] = S
  return fam


def table(task, setting, half):
  N, T = setting
  infos = [i for i in FT.recordings(task, N=N, T=T, half=half)
           if i['kind'] in ('base', 'grid') and i['chunk'] in CHUNKS[task][half]]
  assert len(infos) == len(CHUNKS[task][half]), f'{task} {setting} {half}: {len(infos)} recordings'
  return FT.table(infos)


_DATA = {}


def data(task):
  """Every setting's A and B tables of a task (cached per process); asserts that every setting holds
  the same problems in the same order."""
  if task not in _DATA:
    d = {'A': {}, 'B': {}}
    for s in settings(task):
      for h in 'AB':
        d[h][s] = table(task, s, h)
    for h in 'AB':
      ids = [t['ids'] for t in d[h].values()]
      assert all((i == ids[0]).all() for i in ids), f'{task} {h}: settings with different problems'
    _DATA[task] = d
  return _DATA[task]


# ------------------------------------------------------------------------- features of a configuration
def design(tab, cfg, task):
  """The inputs of a configuration for a table (P, N, .): Xv (P, N, F) with coefficients varying in
  the clock, Z (P, N, m) the main effects, c (N,) the clock, meta (N, 2) = (T, ln N), names."""
  names = [str(n) for n in tab['names']]
  idx = {n: j for j, n in enumerate(names)}
  var = MD.columns(tab['names'])
  vnames = [names[j] for j in var]
  Xv = tab['X'][:, :, var].astype(np.float32)
  N, T = tab['N'], tab['T']
  if cfg.get('per_unit_t'):
    for j, n in enumerate(vnames):
      if n in PER_UNIT_TV:
        Xv[:, :, j] += np.float32(np.log10(N))
        vnames[j] = n + '/dt'
      elif n in PER_UNIT_JS:
        Xv[:, :, j] = 0.5 * Xv[:, :, j] + np.float32(np.log10(N))
        vnames[j] = 'sqrt ' + n + '/dt'
  if cfg.get('untempered'):
    keep = [j for j, n in enumerate(vnames) if not n.startswith('C_')]
    add = [tab['X'][:, :, idx['U_ent_mean']], tab['X'][:, :, idx['U_ent_max']]]
    add += [tab['X'][:, :, idx[c]] + np.float32(np.log10(T)) for c in ('C_lg_mean', 'C_lg_min', 'C_lg_p10')]
    Xv = np.concatenate([Xv[:, :, keep], np.stack(add, -1).astype(np.float32)], -1)
    vnames = [vnames[j] for j in keep] + ['U_ent_mean', 'U_ent_max', 'G_gap_mean', 'G_gap_min', 'G_gap_p10']
  Z = np.stack([tab['X'][:, :, idx[m]] for m in cfg['main']], -1).astype(np.float32) if cfg['main'] else \
      np.zeros(tab['X'].shape[:2] + (0,), np.float32)
  s = np.arange(1, N + 1, dtype=np.float64)
  if cfg['clock'] == 'u':
    c = np.log(s)
  else:
    t = tab['X'][0, :, idx['t_t']].astype(np.float64)
    c = np.log1p(N_MAX[task] * np.maximum(1.0 - t, 0.0))
  meta = np.stack([np.full(N, T), np.full(N, np.log(N))], 1)
  return dict(Xv=Xv, Z=Z, c=c, meta=meta, names=vnames + list(cfg['main']))


# ------------------------------------------------------------------------- models
class SplineLR2:
  """M2 across settings: logit P = alpha(c) + sum_j beta_j(c) x_j + sum_m gamma_m z_m (+ sum_j
  x_j (gamma_j T + delta_j ln N) with 'slopes'), inputs imputed and standardized, ridge (C)."""

  def __init__(self, N_max, C=1.0, slopes=False, clip=False, **_):
    self.N_max, self.C, self.slopes, self.clip = N_max, C, slopes, clip

  def _design(self, Xv, Z, c, meta):
    B = self.spline.transform(np.asarray(c, np.float64)[:, None])
    Zx = self.prep.transform(Xv)
    zz = (Z - self.zmu) / self.zsd if Z.shape[1] else Z
    if self.clip:                       # every input within its range on the training rows
      Zx = np.clip(Zx, self.lo, self.hi)
      zz = np.clip(zz, self.zlo, self.zhi) if Z.shape[1] else zz
    parts = [B, (B[:, :, None] * Zx[:, None, :]).reshape(len(B), -1)]
    if Z.shape[1]:
      parts.append(zz)
    if self.slopes:
      m = (meta - self.mmu) / self.msd
      parts += [Zx * m[:, :1], Zx * m[:, 1:2]]
    return np.concatenate(parts, 1)

  def fit(self, Xv, Z, c, meta, y, w=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import SplineTransformer
    self.spline = SplineTransformer(knots=MD.knots(self.N_max)[:, None], degree=3, extrapolation='constant')
    self.spline.fit(np.log(np.array([[1.0], [self.N_max]])))
    self.prep = MD.Prep().fit(Xv)
    Z = np.asarray(Z, np.float64)
    self.zmu = Z.mean(0) if Z.shape[1] else np.zeros(0)
    sd = Z.std(0) if Z.shape[1] else np.zeros(0)
    self.zsd = np.where(sd > 0, sd, 1.0)
    self.mmu, msd = meta.mean(0), meta.std(0)
    self.msd = np.where(msd > 0, msd, 1.0)
    if self.clip:
      Zx = self.prep.transform(Xv)
      self.lo, self.hi = Zx.min(0), Zx.max(0)
      zz = (Z - self.zmu) / self.zsd
      self.zlo, self.zhi = (zz.min(0), zz.max(0)) if Z.shape[1] else (np.zeros(0), np.zeros(0))
    with warnings.catch_warnings():
      warnings.simplefilter('ignore')
      self.lr = LogisticRegression(C=self.C, max_iter=3000).fit(self._design(Xv, Z, c, meta), y, sample_weight=w)
    return self

  def score(self, Xv, Z, c, meta):
    out = []
    for a in range(0, len(Xv), 40000):
      sl = slice(a, a + 40000)
      out.append(self.lr.decision_function(self._design(Xv[sl], np.asarray(Z[sl], np.float64), c[sl], meta[sl])))
    return np.concatenate(out) if out else np.zeros(0)


class Boost2:
  """M5 across settings: boosted trees on (x, z, c), no early stopping, the number of trees chosen on
  the folds from staged predictions."""

  def __init__(self, N_max, max_leaf_nodes=8, min_samples_leaf=100, l2_regularization=0.0, max_iter=MAX_ITER, **_):
    self.kw = dict(max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
                   l2_regularization=l2_regularization, max_iter=max_iter)

  @staticmethod
  def _x(Xv, Z, c):
    return np.concatenate([Xv, Z, np.asarray(c, np.float64)[:, None]], 1)

  def fit(self, Xv, Z, c, meta, y, w=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    self.hgb = HistGradientBoostingClassifier(learning_rate=MD.LEARNING_RATE, early_stopping=False, random_state=0,
                                              **self.kw).fit(self._x(Xv, Z, c), y, sample_weight=w)
    return self

  def score(self, Xv, Z, c, meta):
    return self.hgb.decision_function(self._x(Xv, Z, c))

  def staged(self, Xv, Z, c, meta):
    return self.hgb.staged_decision_function(self._x(Xv, Z, c))


def make_model(kind, task, params, cfg):
  if kind == 'M2':
    return SplineLR2(N_MAX[task], slopes=bool(cfg.get('slopes')), clip=bool(cfg.get('clip')), **params)
  return Boost2(N_MAX[task], **params)


def grid_of(kind):
  if kind == 'M2':
    return [dict(p) for p in MD.C_GRID]
  return [dict(p) for p in MD.HGB_GRID]


# ------------------------------------------------------------------------- rows
def rows(des, tab, target, problems, passes='grid'):
  """Rows (problem in `problems`, pass) of one setting: Xv, Z, c, meta (R, .), y, w (each run weighing
  1 over the rows of its pass grid), the problem index and the pass. F|S keeps the settled rows."""
  N = tab['N']
  g = FT.pass_grid(N) if passes == 'grid' else np.arange(1, N + 1)
  idx = np.asarray(problems)
  P, G = len(idx), len(g)
  Xv = des['Xv'][idx][:, g - 1].reshape(P * G, -1).astype(np.float64)
  Z = des['Z'][idx][:, g - 1].reshape(P * G, -1).astype(np.float64)
  c = np.tile(des['c'][g - 1], P)
  meta = np.tile(des['meta'][g - 1], (P, 1))
  prob = np.repeat(idx, G)
  s = np.tile(g, P)
  if target == 'S':
    y = tab['S'][prob, s - 1].astype(np.int64)
  else:
    y = tab['F'][prob].astype(np.int64)
  w = np.full(P * G, 1.0 / len(FT.pass_grid(N)))
  if target == 'F|S':
    keep = tab['S'][prob, s - 1]
    Xv, Z, c, meta, y, w, prob, s = (a[keep] for a in (Xv, Z, c, meta, y, w, prob, s))
  return dict(Xv=Xv, Z=Z, c=c, meta=meta, y=y, w=w, prob=prob, s=s)


def stack(parts):
  return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def predict_all(model, des, problems=None, chunk=64):
  """Raw scores at every pass of a setting's problems: (P', N)."""
  P, N = des['Xv'].shape[:2]
  idx = np.arange(P) if problems is None else np.asarray(problems)
  out = np.zeros((len(idx), N), np.float32)
  for a in range(0, len(idx), chunk):
    sel = idx[a:a + chunk]
    Xv = des['Xv'][sel].reshape(len(sel) * N, -1).astype(np.float64)
    Z = des['Z'][sel].reshape(len(sel) * N, -1).astype(np.float64)
    c = np.tile(des['c'], len(sel))
    meta = np.tile(des['meta'], (len(sel), 1))
    out[a:a + len(sel)] = model.score(Xv, Z, c, meta).reshape(len(sel), N)
  return out


def staged_at(model, des, problems, n_iter, chunk=64):
  """A boosted model's raw scores after n_iter trees at every pass of a setting's problems."""
  P, N = des['Xv'].shape[:2]
  idx = np.asarray(problems)
  out = np.zeros((len(idx), N), np.float32)
  for a in range(0, len(idx), chunk):
    sel = idx[a:a + chunk]
    Xv = des['Xv'][sel].reshape(len(sel) * N, -1).astype(np.float64)
    Z = des['Z'][sel].reshape(len(sel) * N, -1).astype(np.float64)
    c = np.tile(des['c'], len(sel))
    for k, z in enumerate(model.staged(Xv, Z, c, None)):
      if k + 1 == n_iter:
        out[a:a + len(sel)] = z.reshape(len(sel), N)
        break
  return out


def problem_folds(tabsA, k=MD.N_FOLDS, seed=0):
  """Fold of every problem (the same problems at every setting): stratified on whether it ends wrong
  at most of the training settings."""
  F = np.mean([t['F'] for t in tabsA], 0) >= 0.5
  return MD.problem_folds(F, k, seed)


# ------------------------------------------------------------------------- calibration
def calibrator(z, y, w, runs_pos, runs_neg):
  """Isotonic, or Platt where the rarer class has fewer than 100 runs; weighted. Returns (method,
  params, function)."""
  from sklearn.isotonic import IsotonicRegression
  from sklearn.linear_model import LogisticRegression
  method = 'platt' if min(runs_pos, runs_neg) < 100 else 'isotonic'
  if method == 'isotonic':
    iso = IsotonicRegression(y_min=MD.EPS, y_max=1 - MD.EPS, out_of_bounds='clip').fit(z, y, sample_weight=w)
    return method, dict(x=iso.X_thresholds_, y=iso.y_thresholds_), iso.predict
  lr = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], y, sample_weight=w)
  a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
  return method, dict(a=a, b=b), (lambda v: 1.0 / (1.0 + np.exp(-(a * np.asarray(v, np.float64) + b))))


def apply_calib(calib, z):
  z = np.asarray(z, np.float64)
  if calib['method'] == 'isotonic':
    p = np.interp(z, calib['x'], calib['y'])
  else:
    p = 1.0 / (1.0 + np.exp(-(calib['a'] * z + calib['b'])))
  return np.clip(p, MD.EPS, 1 - MD.EPS).astype(np.float32)


# ------------------------------------------------------------------------- units of work
def units(tasks=FT.TASKS, only=None):
  """Every fit unit: (task, family, held-out setting, kind, configuration, target), main
  configurations first, each group dearest first."""
  out = []
  for task in tasks:
    fams = families(task)
    for fam, sets in list(fams.items()) + [('self', None)]:
      for cfg, kinds, targets in PLAN[family_kind(fam)]:
        if only and cfg not in only:
          continue
        for held in (settings(task) if fam == 'self' else sets):
          for kind in kinds:
            for target in targets:
              out.append((task, fam, held, kind, cfg, target))
  return sorted(out, key=lambda u: (u[4] != 'main', -cost(u)))


def train_settings(task, fam, held):
  if fam == 'self':
    return [held]
  return [s for s in families(task)[fam] if s != held]


def cost(u):
  """Rough relative cost of a unit: training rows x (boosting 4)."""
  task, fam, held, kind, cfg, target = u
  P = {'gsm8k': 128, 'sudoku': 250, 'maze': 125}[task]
  rows_ = sum(len(FT.pass_grid(s[0])) for s in train_settings(task, fam, held)) * P
  return rows_ * (4 if kind == 'M5' else 1)


def unit_path(u):
  task, fam, held, kind, cfg, target = u
  return OUT / task / 'fits' / f'{fam}_{skey(held)}_{kind}_{cfg}_{target.replace("|", "_given_")}.pkl'


def fit_unit(u):
  """One fit: CV on the training settings' A-problems, OOF predictions, calibration, the final model's
  predictions on the held-out setting's B-problems, and the thresholds of the single-model rules
  (stop on S, detector on F) chosen on the OOF predictions. Saves one file."""
  t0 = time.time()
  task, fam, held, kind, cfg_name, target = u
  cfg = CONFIGS[cfg_name]
  D = data(task)
  trains = train_settings(task, fam, held)
  tabsA = [D['A'][s] for s in trains]
  desA = [design(t, cfg, task) for t in tabsA]
  P = tabsA[0]['P']
  fold = problem_folds(tabsA)
  grid = grid_of(kind)
  # CV: every setting of the grid on 4 folds, scored on the 5th (weighted log-loss of its grid rows)
  te_rows = {f: [rows(d, t, target, np.flatnonzero(fold == f)) for d, t in zip(desA, tabsA)] for f in range(MD.N_FOLDS)}
  table_cv, fold_models = [], {}
  for gi, params in enumerate(grid):
    loss, wsum = None, 0.0
    per_fold = []
    for f in range(MD.N_FOLDS):
      tr = stack([rows(d, t, target, np.flatnonzero(fold != f)) for d, t in zip(desA, tabsA)])
      te = stack(te_rows[f])
      m = make_model(kind, task, params, cfg).fit(tr['Xv'], tr['Z'], tr['c'], tr['meta'], tr['y'], tr['w'])
      fold_models[(gi, f)] = m
      if kind == 'M5':
        L = np.array([(MD.logloss_rows(z, te['y'], 2) * te['w']).sum() for z in m.staged(te['Xv'], te['Z'], te['c'], te['meta'])])
      else:
        L = np.array([(MD.logloss_rows(m.score(te['Xv'], te['Z'], te['c'], te['meta']), te['y'], 2) * te['w']).sum()])
      per_fold.append(L / te['w'].sum())
      loss = L if loss is None else loss + L
      wsum += te['w'].sum()
    mean = loss / wsum
    j = int(np.argmin(mean))
    row = dict(params=dict(params), logloss=float(mean[j]), logloss_folds=[float(pf[j]) for pf in per_fold])
    if kind == 'M5':
      row['n_iter'] = j + 1
    table_cv.append(row)
  gbest = int(np.argmin([r['logloss'] for r in table_cv]))
  params = dict(table_cv[gbest]['params'])
  n_iter = table_cv[gbest].get('n_iter')
  # OOF predictions at every pass of the training settings, from the best setting's fold models
  oof = [np.zeros((P, t['N']), np.float32) for t in tabsA]
  for f in range(MD.N_FOLDS):
    te = np.flatnonzero(fold == f)
    m = fold_models[(gbest, f)]
    for k, d in enumerate(desA):
      oof[k][te] = staged_at(m, d, te, n_iter) if kind == 'M5' else predict_all(m, d, te)
  fold_models_best = [fold_models[(gbest, f)] for f in range(MD.N_FOLDS)]
  del fold_models
  # calibration on the OOF grid rows (each run weighing 1)
  zs, ys, ws, runs_pos, runs_neg = [], [], [], 0, 0
  for k, t in enumerate(tabsA):
    r = rows(desA[k], t, target, np.arange(P))
    zs.append(oof[k][r['prob'], r['s'] - 1])
    ys.append(r['y'])
    ws.append(r['w'])
    pos = np.zeros(P, bool)
    neg = np.zeros(P, bool)
    np.logical_or.at(pos, r['prob'], r['y'] == 1)
    np.logical_or.at(neg, r['prob'], r['y'] == 0)
    runs_pos += int(pos.sum())
    runs_neg += int(neg.sum())
  method, cparams, cf = calibrator(np.concatenate(zs).astype(np.float64), np.concatenate(ys), np.concatenate(ws), runs_pos, runs_neg)
  calib = dict(method=method, runs_pos=runs_pos, runs_neg=runs_neg, **cparams)
  oof_p = [apply_calib(calib, z) for z in oof]
  # the final model on all training rows; the held-out setting's B at every pass
  allr = stack([rows(d, t, target, np.arange(P)) for d, t in zip(desA, tabsA)])
  if kind == 'M5':
    params['max_iter'] = n_iter
  final = make_model(kind, task, params, cfg).fit(allr['Xv'], allr['Z'], allr['c'], allr['meta'], allr['y'], allr['w'])
  tabB = D['B'][held]
  desB = design(tabB, cfg, task)
  B_raw = predict_all(final, desB)
  res = dict(unit=u, trains=trains, params=params, cv=table_cv, calib=calib, names=desA[0]['names'],
             n_rows=int(len(allr['y'])), n_iter=n_iter, B=B_raw, B_p=apply_calib(calib, B_raw), oof_p=oof_p,
             fold=fold, at_cap=bool(kind == 'M5' and n_iter is not None and n_iter >= MAX_ITER - 10))
  if cfg_name == 'main':        # the fold models' mean on B, a check of the refit (PLAN.md §6)
    pm = np.mean([apply_calib(calib, staged_at(m, desB, np.arange(tabB['P']), n_iter) if kind == 'M5' else predict_all(m, desB))
                  for m in fold_models_best], 0)
    res['B_foldmean_p'] = pm.astype(np.float32)
  # single-model rules chosen on the OOF predictions of the training settings
  if target == 'S':
    res['stop'] = R.stop_rule(oof_p, [t['S'] for t in tabsA])
  elif target == 'F':
    q = np.concatenate([p.reshape(-1) for p in oof_p]).astype(np.float64)
    y = np.concatenate([np.repeat(t['F'], t['N']) for t in tabsA])
    w = np.concatenate([np.full(t['P'] * t['N'], 1.0 / t['N']) for t in tabsA])
    res['detector'] = {crit: float(R.best_splits(q, y, crit, w)['theta'][0]) for crit in ('accuracy', 'f1')}
  res['seconds'] = time.time() - t0
  path = unit_path(u)
  path.parent.mkdir(parents=True, exist_ok=True)
  MD.save(res, path)
  return res


def _fit_job(u):
  try:
    if unit_path(u).is_file():
      return f'skip {unit_path(u).name}'
    t0 = time.time()
    r = fit_unit(u)
    msg = f'ok {unit_path(u).name} ({time.time() - t0:.0f} s, {r["n_rows"]} rows, {r["params"]}'
    if r.get('at_cap'):
      msg += ', AT THE TREE CAP'
    return msg + ')'
  except Exception as e:  # report, keep going
    import traceback
    return f'FAILED {unit_path(u).name}: {type(e).__name__}: {e}\n{traceback.format_exc()}'


def run_fits(tasks, jobs, only=None):
  todo = [u for u in units(tasks, only) if not unit_path(u).is_file()]
  print(f'{len(todo)} fit units to run ({len(units(tasks, only))} in all), {jobs} processes', flush=True)
  t0 = time.time()
  failed = 0
  if jobs > 1:
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(jobs) as pool:
      for k, msg in enumerate(pool.imap_unordered(_fit_job, todo)):
        failed += msg.startswith('FAILED')
        print(f'[{time.strftime("%H:%M:%S")} {k + 1}/{len(todo)}] {msg}', flush=True)
  else:
    for k, u in enumerate(todo):
      msg = _fit_job(u)
      failed += msg.startswith('FAILED')
      print(f'[{time.strftime("%H:%M:%S")} {k + 1}/{len(todo)}] {msg}', flush=True)
  print(f'fits done in {time.time() - t0:.0f} s; {failed} failed', flush=True)
  return failed


# ------------------------------------------------------------------------- labels across settings
def labels(tasks=FT.TASKS):
  """H19 at every setting (A and B), how often a run wrong at pass s is correct at pass N, and the
  clocks of PLAN.md §2.2 (H20): the median and largest settling pass, and the median over problems
  of the mean TV over all generated slots at passes 2 and 8."""
  out = {}
  for task in tasks:
    D = data(task)
    rowsT = []
    for s in settings(task):
      for h in 'AB':
        t = D[h][s]
        F, st, c = t['F'], t['sstar'], t['correct_argmax'].astype(bool)
        N = t['N']
        wrong_at = ~c
        fixed = {}
        for frac_name, k in (('2', 2), ('8', 8), ('N/4', max(1, N // 4)), ('N/2', max(1, N // 2))):
          w = wrong_at[:, k - 1]
          fixed[frac_name] = (int((w & c[:, -1]).sum()), int(w.sum()))
        names = [str(n) for n in t['names']]
        tvm = t['X'][:, :, names.index('D_tv_mean@all')].astype(np.float64)
        rowsT.append(dict(setting=s, half=h, P=t['P'], end_wrong=int(F.sum()), wrong_every=int((F & (st == 1)).sum()),
                          correct_every=int((~F & (st == 1)).sum()), Y_ne_WF=int((t['Y'] != t['WF']).any(1).sum()),
                          sstar_median=float(np.median(st)), sstar_max=int(st.max()), sstar_mean=float(st.mean()),
                          late=int((st > N / 4).sum()), fixed_after=fixed,
                          acc_argmax=float(c[:, -1].mean()), acc_sample=float(t['correct_sample'][:, -1].mean()),
                          tv2=float(np.median(10 ** tvm[:, 1])) if N >= 2 else float('nan'),
                          tv8=float(np.median(10 ** tvm[:, 7])) if N >= 8 else float('nan'),
                          fix_curve=(c[:, -1][:, None] & wrong_at).sum(0) / np.maximum(wrong_at.sum(0), 1),
                          wrong_curve=wrong_at.mean(0), gpu=t['gpu']))
    # z: every chunk starts from the same tokens at every setting (step0.npz)
    zcheck = []
    for h in 'AB':
      for chunk in CHUNKS[task][h]:
        infos = [i for i in FT.recordings(task, half=h) if i['chunk'] == chunk and i['kind'] in ('base', 'grid')]
        ref = None
        for i in infos:
          with np.load(i['run'] / 'step0.npz') as z:
            tok = z['top1_id'] if 'z' not in z.files else z['z']
          if ref is None:
            ref = tok
          zcheck.append((chunk, (i['N'], i['T']), bool(np.array_equal(tok, ref))))
    out[task] = dict(rows=rowsT, zcheck=zcheck)
    print(f'{task}: {len(rowsT)} (setting, half) rows; z identical across settings in '
          f'{sum(z[2] for z in zcheck)}/{len(zcheck)} recordings', flush=True)
  OUT.mkdir(parents=True, exist_ok=True)
  MD.save(out, OUT / 'labels.pkl')
  return out


# ------------------------------------------------------------------------- main
def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--task', default='', help='comma-separated tasks (default: all)')
  ap.add_argument('--labels', action='store_true')
  ap.add_argument('--fit', action='store_true')
  ap.add_argument('--evaluate', action='store_true')
  ap.add_argument('--only', default='', help='comma-separated configurations to fit (e.g. main)')
  ap.add_argument('--list', action='store_true')
  ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK') or 1))
  args = ap.parse_args()
  tasks = tuple(t for t in args.task.split(',') if t) or FT.TASKS
  only = tuple(o for o in args.only.split(',') if o) or None
  if args.list:
    us = units(tasks, only)
    done = sum(unit_path(u).is_file() for u in us)
    print(f'{len(us)} fit units, {done} done')
    from collections import Counter
    print(Counter((u[0], u[4], u[3]) for u in us))
    return
  status = 0
  if args.labels:
    labels(tasks)
  if args.fit:
    status |= run_fits(tasks, args.jobs, only) > 0
  if args.evaluate:
    import evaluate2
    status |= evaluate2.run(tasks, args.jobs) > 0
  sys.exit(int(status))


if __name__ == '__main__':
  main()
