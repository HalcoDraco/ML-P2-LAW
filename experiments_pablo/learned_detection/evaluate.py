#!/usr/bin/env python
"""Learned detection: the test on half B (PLAN.md §6), with every model and threshold chosen on A
(models.py). B's labels are read here only.

  stopping   each S-model's rule (theta for 100% and 95% of A settled): B's share stopped settled
             (Wilson interval), mean NFE (bootstrap), passes after settling; against M0 (settle.py's
             rule on the argmax configurations, constant and 2-parameter) and the oracle (mean s*);
             the whole curve, settled share against mean NFE, of every model on B
  detector   each F-model's thresholds (constant, per pass; accuracy and balanced): B's accuracy,
             balanced accuracy and AUROC at every pass; against M0 (detect.py's per-pass threshold),
             never flagging and, for Sudoku and Maze, the grid check (0 violations)
  give-up    each Y-rule (models (d), (e), and the combinations (a)-(c)): on B, the problems that end
             wrong given up, the problems that end correct given up (lost), when, the NFE, and the
             selective accuracy; the curve of selective accuracy against coverage
  rows       per pass bin and pooled (each problem counted once): log-loss, Brier score, ROC-AUC,
             PR-AUC, the number of positives, and reliability curves, of the calibrated probabilities
  paired     differences with M0 on the same problems: bootstrap over problems (10,000) and exact
             McNemar tests

Usage (from the repo root): .venv/bin/python experiments_pablo/learned_detection/evaluate.py --task sudoku
Writes data/fits/phase1/<task>/eval.pkl.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as FT  # noqa: E402
import models as MD    # noqa: E402  (also sets up settle.py and detect.py on this study's data)

SD, WD = MD.SD, MD.WD
BOOT = 10000
S_MODELS = ('M1', 'M2', 'M3', 'M4', 'M5', 'M5m')
F_MODELS = ('M1', 'M2', 'M3', 'M4', 'M5', 'M5m')
Y_MODELS = ('M2', 'M3', 'M4', 'M5', 'M5m')
MODEL_LABEL = {'M0': 'M0 threshold', 'M1': 'M1 spline LR, one signal', 'M2': 'M2 spline LR, all features',
               'M3': 'M3 tree', 'M4': 'M4 boosting, additive', 'M5': 'M5 boosting', 'M5m': 'M5 boosting, monotone'}


def try_fit(task, name):
  try:
    return MD.load_fit(task, name)
  except FileNotFoundError:
    return None


# ------------------------------------------------------------------------- stopping
def stop_eval(score, d, theta):
  """A stopping rule (stop at the first pass with -score <= theta) on the problems of d."""
  k = SD.stops(-np.asarray(score, np.float64), theta)
  corr = d['correct_argmax'].astype(bool)
  res = SD.summary(k + 1, d['sstar'], corr[np.arange(d['P']), k], corr[:, -1],
                   d['correct_sample'][:, -1].astype(bool), d['N'])
  res['ci'] = SD.bootstrap(res, reps=BOOT)
  res['settled_ci'] = SD.wilson(res['n_settled'], res['P'])
  return res


def stop_curve(score, d):
  """Settled share against mean NFE over every threshold of a score of P(S), on the problems of d."""
  ev = SD.events(-np.asarray(score, np.float64), SD.settled_matrix(d['sstar'], d['N']))
  th, ng, npass = SD.sweep(ev)
  return dict(theta=th, settled=ng / d['P'], nfe=npass / d['P'])


# ------------------------------------------------------------------------- give-up
def giveup_eval(m, d, lam):
  """Give up at the first pass with m >= lam: per problem, and summed up."""
  hit = np.asarray(m, np.float64) >= lam
  given = hit.any(1)
  gp = np.where(given, hit.argmax(1) + 1, d['N'])
  F = np.asarray(d['F'], bool)
  covered = ~given
  return dict(P=d['P'], n_wrong=int(F.sum()), n_correct=int((~F).sum()), n_given=int(given.sum()),
              caught=int((given & F).sum()), lost=int((given & ~F).sum()),
              share_caught=float((given & F).sum() / max(F.sum(), 1)),
              pass_caught_median=float(np.median(gp[given & F])) if (given & F).any() else float('nan'),
              pass_caught_mean=float(np.mean(gp[given & F])) if (given & F).any() else float('nan'),
              nfe=float(gp.mean()), nfe_wrong=float(gp[F].mean()) if F.any() else float('nan'),
              saved=float((d['N'] - gp).sum() / (d['N'] * d['P'])),
              coverage=float(covered.mean()), acc_all=float((~F).mean()),
              sel_acc=float((~F)[covered].mean()) if covered.any() else float('nan'),
              given=given, give_pass=gp)


def selective_curve(m, d):
  """Selective accuracy against coverage over every lam (the give-up sweep on d)."""
  ev = MD.giveup_events(np.asarray(m, np.float64))
  lam, lost, caught, passes = MD.giveup_sweep(ev, ~d['F'])
  n_correct, P = int((~d['F']).sum()), d['P']
  covered = P - lost - caught
  with np.errstate(invalid='ignore', divide='ignore'):
    sel = (n_correct - lost) / covered
  return dict(lam=lam, coverage=covered / P, sel_acc=sel, lost=lost, caught=caught, nfe=passes / P)


def giveup_rules(task, combos):
  """Every give-up rule of a task: name -> (score on B (P, N), its thresholds by budget, A's numbers)."""
  rules = {}
  for kind in Y_MODELS:
    f = try_fit(task, f'{kind}_Y')
    if f is not None:
      rules[f'(d) {kind} Y'] = (f['B'].astype(np.float64), {b: f['giveup'][b]['lam'] for b in (0.01, 0.0)}, f['giveup'])
  for kind in ('M2', 'M5'):
    f = try_fit(task, f'{kind}_state')
    if f is not None:
      rules[f'(e) {kind} 4-class'] = (MD.logit(np.exp(f['B'][..., 1].astype(np.float64))),
                                      {b: f['giveup'][b]['lam'] for b in (0.01, 0.0)}, f['giveup'])
    c = combos.get(kind) if combos else None
    if c is None:
      continue
    pS, pF, pFS = (try_fit(task, f'{kind}_{t}')['B_p'].astype(np.float64) for t in ('S', 'F', 'F_given_S'))
    rules[f'(b) {kind} product'] = (pS * pF, {b: c['product'][b]['lam'] for b in (0.01, 0.0)}, c['product'])
    rules[f'(c) {kind} chain'] = (pS * pFS, {b: c['chain'][b]['lam'] for b in (0.01, 0.0)}, c['chain'])
    rules[f'(a) {kind} AND'] = ({b: np.where(pS >= c['AND'][b]['lam_S'], pF, -np.inf) for b in (0.01, 0.0)},
                                {b: c['AND'][b]['lam_F'] for b in (0.01, 0.0)}, c['AND'])
  return rules


# ------------------------------------------------------------------------- row-level metrics
def reliability(p, y, w, bins=10):
  """Mean predicted against observed share, in bins of equal width of the predicted probability
  (0-0.1, ..., 0.9-1); per non-empty bin: (mean predicted, observed, weight)."""
  k = np.minimum((p * bins).astype(int), bins - 1)
  out = []
  for b in range(bins):
    m = k == b
    if m.any():
      ww = w[m]
      out.append((float((p[m] * ww).sum() / ww.sum()), float((y[m] * ww).sum() / ww.sum()), float(ww.sum())))
  return out


def row_metrics(p, y, N):
  """Per pass bin and pooled (each problem weighted 1 in each, over its passes there): log-loss,
  Brier, ROC-AUC, PR-AUC, positives (rows weighted, and problems), reliability."""
  from sklearn.metrics import average_precision_score, roc_auc_score
  p = np.clip(np.asarray(p, np.float64), MD.EPS, 1 - MD.EPS)
  y = np.broadcast_to(np.asarray(y, np.float64).reshape(p.shape[0], -1), p.shape)
  out = {}
  early = np.arange(1, N + 1) <= 16
  for label, mask in FT.pass_bin_masks(N) + [('1–16', early), ('all', np.ones(N, bool))]:
    pp, yy = p[:, mask].reshape(-1), y[:, mask].reshape(-1)
    w = np.full(pp.shape, 1.0 / mask.sum())
    ll = -(yy * np.log(pp) + (1 - yy) * np.log(1 - pp))
    r = dict(logloss=float((ll * w).sum() / w.sum()), brier=float((((pp - yy) ** 2) * w).sum() / w.sum()),
             pos_rows=float((yy * w).sum()), pos_problems=int((y[:, mask] > 0).any(1).sum()),
             neg_problems=int((y[:, mask] < 1).any(1).sum()), reliability=reliability(pp, yy, w))
    if 0 < yy.sum() < len(yy):
      r['roc_auc'] = float(roc_auc_score(yy, pp, sample_weight=w))
      r['pr_auc'] = float(average_precision_score(yy, pp, sample_weight=w))
    out[label] = r
  return out


# ------------------------------------------------------------------------- paired comparisons
def paired_bootstrap(a, b, reps=BOOT, seed=0):
  """Mean of a - b over problems, with a 95% bootstrap interval (a, b: one value per problem)."""
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  d = a - b
  rng = np.random.default_rng(seed)
  idx = rng.integers(0, len(d), size=(reps, len(d)))
  m = d[idx].mean(1)
  return dict(diff=float(d.mean()), ci=tuple(np.percentile(m, [2.5, 97.5])), p_le0=float((m <= 0).mean()))


def problem_logloss(p, y):
  p = np.clip(np.asarray(p, np.float64), MD.EPS, 1 - MD.EPS)
  y = np.broadcast_to(np.asarray(y, np.float64).reshape(p.shape[0], -1), p.shape)
  return (-(y * np.log(p) + (1 - y) * np.log(1 - p))).mean(1)


# ------------------------------------------------------------------------- the test
def evaluate(task, verbose=True):
  t0 = time.time()
  log = (lambda msg: print(f'[{task}] {msg}', flush=True)) if verbose else (lambda msg: None)
  B = FT.half(task, 'B')
  A = FT.half(task, 'A')
  N, P = B['N'], B['P']
  m0 = MD.load_fit(task, 'M0')
  combos = try_fit(task, 'combos') or {}
  out = dict(task=task, N=N, P_B=P, P_A=A['P'], F_B=B['F'], sstar_B=B['sstar'])

  # labels on both halves (PLAN.md §1.4, H19), computed on the A100 recordings
  def label_counts(d):
    F, sstar = d['F'], d['sstar']
    late = np.array([(sstar > 1).sum(), ((sstar >= 5) & (sstar <= 8)).sum(),
                     ((sstar >= 17) & (sstar <= 64)).sum(), (sstar > 64).sum()])
    return dict(P=d['P'], end_wrong=int(F.sum()), wrong_every_pass=int((F & (sstar == 1)).sum()),
                correct_every_pass=int((~F & (sstar == 1)).sum()), sstar_median=float(np.median(sstar)),
                sstar_max=int(sstar.max()), after100=int((sstar > 100).sum()),
                unsettled_at=dict(zip(('1', '5-8', '17-64', '>64'), late.tolist())),
                Y_ne_WF=int((d['Y'] != d['WF']).any(1).sum()),
                acc_argmax=float(d['correct_argmax'][:, -1].mean()), acc_sample=float(d['correct_sample'][:, -1].mean()),
                oracle_nfe=float(sstar.mean()), gpu=d['gpu'])
  out['labels'] = {'A': label_counts(A), 'B': label_counts(B)}

  # stopping
  stop = {}
  for t in (1.0, 0.95):
    pk = m0['settle'][t]['picks']['best']
    stop[('M0', t)] = dict(rule=pk['config'], theta=pk['theta'], A=pk['A'], B=pk['B'], ci=pk['ci'], settled_ci=pk['settled_ci'])
    sch = m0['schedule'][t]
    q = SD.q_config(_settle_B(task), sch['index'])
    phi = np.log(np.arange(1, N + 1)) / np.log(N)
    k = SD.stops(q - sch['b'] * phi[None, :], sch['theta'])
    corr = B['correct_argmax'].astype(bool)
    res = SD.summary(k + 1, B['sstar'], corr[np.arange(P), k], corr[:, -1], B['correct_sample'][:, -1].astype(bool), N)
    res['ci'], res['settled_ci'] = SD.bootstrap(res, reps=BOOT), SD.wilson(res['n_settled'], P)
    stop[('M0s', t)] = dict(rule=(sch['config'], sch['b']), theta=sch['theta'], A=dict(nfe=sch['nfe_A'], settled=sch['settled_A']), B=res)
  curves = {}
  for kind in S_MODELS:
    f = try_fit(task, f'{kind}_S')
    if f is None:
      continue
    for t in (1.0, 0.95):
      res = stop_eval(f['B'], B, f['stop'][t]['theta'])
      res_fm = stop_eval(f['B_foldmean'], B, f['stop'][t]['theta'])
      stop[(kind, t)] = dict(theta=f['stop'][t]['theta'], A=dict(nfe=f['stop'][t]['nfe_A'], settled=f['stop'][t]['settled_A']),
                             B=res, B_foldmean={k: res_fm[k] for k in ('settled', 'n_settled', 'nfe')})
    curves[kind] = stop_curve(f['B'], B)
  f = try_fit(task, 'M2_state')
  for kind in ('M2', 'M5'):
    f = try_fit(task, f'{kind}_state')
    if f is not None:
      p = np.exp(f['B'].astype(np.float64))
      sc = MD.logit(p[..., 0] + p[..., 1])
      for t in (1.0, 0.95):
        stop[(f'{kind}-4c', t)] = dict(theta=f['stop'][t]['theta'], A=dict(nfe=f['stop'][t]['nfe_A'], settled=f['stop'][t]['settled_A']),
                                       B=stop_eval(sc, B, f['stop'][t]['theta']))
  # M0's own curve on B (its configuration of the 100% rule)
  Bs = _settle_B(task)
  c0 = m0['settle'][1.0]['picks']['best']['index']
  ev = SD.events(SD.q_config(Bs, c0), SD.settled_matrix(B['sstar'], N))
  th, ng, npass = SD.sweep(ev)
  curves['M0'] = dict(theta=th, settled=ng / P, nfe=npass / P)
  out['stop'] = stop
  out['stop_curves'] = curves
  out['oracle'] = dict(nfe=float(B['sstar'].mean()), nfe95=float(SD.oracle_nfe(dict(sstar_argmax=B['sstar']), 0.95, 'argmax')))
  log('stopping done')

  # paired comparisons of the stopping rules with M0 (same target)
  comp = {}
  for t in (1.0, 0.95):
    base = stop[('M0', t)]['B']
    for kind in S_MODELS:
      if (kind, t) in stop:
        r = stop[(kind, t)]['B']
        comp[(kind, t)] = dict(nfe=paired_bootstrap(r['stops'], base['stops']),
                               settled_mcnemar=WD.mcnemar(r['settled_mask'], base['settled_mask']))
  out['stop_paired'] = comp

  # detector of F
  det = {}
  F_B = B['F']
  pk = m0['detect']['accuracy']['picks']
  for kd in ('constant', 'per_pass', 'schedule'):
    det[('M0', kd, 'accuracy')] = dict(config=pk[kd]['config'], B=pk[kd]['B'], auroc_B=pk[kd]['auroc_B'])
  for kind in F_MODELS:
    f = try_fit(task, f'{kind}_F')
    if f is None:
      continue
    au = WD.auroc(f['B'].astype(np.float64), F_B)
    for crit in ('accuracy', 'balanced'):
      for kd in ('constant', 'per_pass'):
        fit = f['detector'][crit][kd]
        th = WD.thresholds(fit, N)
        det[(kind, kd, crit)] = dict(B=WD.rates(WD.flags(f['B'].astype(np.float64), th), F_B), auroc_B=au,
                                     B_foldmean=WD.rates(WD.flags(f['B_foldmean'].astype(np.float64), th), F_B)['acc'])
  det[('never', '', '')] = dict(B=WD.rates(np.zeros((P, N), bool), F_B))
  if task != 'gsm8k':
    det[('grid', '', '')] = dict(B=WD.rates(B['violations_argmax'] > 0, F_B))
  else:
    det[('answer key', '', '')] = dict(B=WD.rates(~B['correct_argmax'].astype(bool), F_B))
  out['detector'] = det
  # paired: per problem, the share of passes classified right; model against M0's per-pass threshold
  ok0 = WD.flags(SD.q_config(argmax_B(task), m0['detect']['accuracy']['picks']['per_pass']['index']),
                 WD.thresholds(m0['detect']['accuracy']['picks']['per_pass']['fit'], N)) == F_B[:, None]
  dcomp = {}
  for kind in F_MODELS:
    for kd in ('constant', 'per_pass'):
      f = try_fit(task, f'{kind}_F')
      if f is None:
        continue
      ok = WD.flags(f['B'].astype(np.float64), WD.thresholds(f['detector']['accuracy'][kd], N)) == F_B[:, None]
      dcomp[(kind, kd)] = dict(acc=paired_bootstrap(ok.mean(1), ok0.mean(1)),
                               mcnemar_at={s: WD.mcnemar(ok[:, s - 1], ok0[:, s - 1]) for s in sorted({1, 2, 3, 5, 10, 20, 50, N}) if s <= N})
  out['detector_paired'] = dcomp
  log('detector done')

  # give-up rules
  gu, sel = {}, {}
  for name, (score, lams, Ainfo) in giveup_rules(task, combos).items():
    for b in (0.01, 0.0):
      m = score[b] if isinstance(score, dict) else score
      gu[(name, b)] = dict(B=giveup_eval(m, B, lams[b]), A={k: v for k, v in Ainfo[b].items()})
    m = score[0.01] if isinstance(score, dict) else score
    if not isinstance(score, dict):
      sel[name] = selective_curve(m, B)
  out['giveup'] = gu
  out['selective'] = sel
  log('give-up done')

  # row-level metrics of the calibrated probabilities
  rowm = {}
  for target, y in (('S', B['S']), ('F', F_B), ('Y', B['Y'])):
    for kind in S_MODELS:
      f = try_fit(task, f'{kind}_{target}')
      if f is not None and 'B_p' in f:
        rowm[(kind, target)] = row_metrics(f['B_p'], y, N)
  for kind in ('M2', 'M5'):
    f = try_fit(task, f'{kind}_state')
    if f is not None:
      p = np.exp(f['B'].astype(np.float64))
      rowm[(kind + '-4c', 'S')] = row_metrics(p[..., 0] + p[..., 1], B['S'], N)
      rowm[(kind + '-4c', 'Y')] = row_metrics(p[..., 1], B['Y'], N)
      # by-products (PLAN.md §5.2): on the rows wrong now, the chance it is fixed later (on its way
      # rather than doomed); on the rows correct now, the chance it is overwritten (at risk)
      wrong, right = B['W'], ~B['W']
      fix = p[..., 2] / np.maximum(p[..., 2] + p[..., 1], 1e-12)
      risk = p[..., 3] / np.maximum(p[..., 3] + p[..., 0], 1e-12)
      out.setdefault('state_byproducts', {})[kind] = dict(
          fixed_later=dict(pred_mean=float(fix[wrong].mean()), obs=float((B['state'][wrong] == 2).mean()),
                           n_rows=int(wrong.sum())),
          overwritten=dict(pred_mean=float(risk[right].mean()), obs=float((B['state'][right] == 3).mean()),
                           n_rows=int(right.sum())))
  out['rows'] = rowm
  # paired log-loss: M2 and M5 against M1 (one signal), per problem over all passes
  llc = {}
  for target, y in (('S', B['S']), ('F', F_B)):
    f1 = try_fit(task, f'M1_{target}')
    if f1 is None:
      continue
    l1 = problem_logloss(f1['B_p'], y)
    for kind in ('M2', 'M3', 'M4', 'M5', 'M5m'):
      f = try_fit(task, f'{kind}_{target}')
      if f is not None:
        llc[(kind, target)] = paired_bootstrap(problem_logloss(f['B_p'], y), l1)
  out['logloss_paired'] = llc
  out['seconds'] = time.time() - t0
  MD.save(out, MD.FITS / 'phase1' / task / 'eval.pkl')
  log(f'evaluation saved ({out["seconds"]:.0f} s)')
  return out


# ------------------------------------------------------------------------- A only (before B)
def stop_crossfit(oof, A, fold, targets=(1.0, 0.95)):
  """The stopping rule cross-fitted on A: for each fold, theta chosen on the other folds' OOF scores
  (settle.py's sweep), applied to the fold. Returns {target: [dict(nfe, settled) per fold]}."""
  q = -np.asarray(oof, np.float64)
  ev = SD.events(q, SD.settled_matrix(A['sstar'], A['N']))
  out = {t: [] for t in targets}
  for f in range(MD.N_FOLDS):
    tr, te = fold != f, fold == f
    th, ng, npass = SD.sweep(ev, tr)
    for t in targets:
      j = SD.best_index(ng, npass, t * tr.sum())
      k = SD.stops(q[te], th[j])
      out[t].append(dict(nfe=float((k + 1).mean()), settled=float((k + 1 >= A['sstar'][te]).mean())))
  return out


def auroc_mean(oof, F):
  """AUROC of a score for F at every pass, averaged over the passes of each pass bin and over all."""
  au = WD.auroc(np.asarray(oof, np.float64), F)
  N = len(au)
  return dict({lab: float(au[m].mean()) for lab, m in FT.pass_bin_masks(N)}, all=float(au.mean()))


def ablations(task, A=None, fold=None):
  """PLAN.md §5.3 on A: every ablation of M2 and M5 for S and F against its full model: CV log-loss
  (mean and per fold), the cross-fitted stopping rule's NFE (S), the OOF AUROC (F)."""
  A = A if A is not None else FT.half(task, 'A')
  fold = fold if fold is not None else MD.load_fit(task, 'setup')['fold']
  rows = []
  for kind in ('M2', 'M5'):
    for target in ('S', 'F'):
      names = [(f'{kind}_{target}', 'full')] + sorted(
          (p.stem, p.stem.split('_', 3)[3]) for p in (MD.FITS / 'phase1' / task).glob(f'abl_{kind}_{target}_*.pkl'))
      for name, variant in names:
        f = try_fit(task, name)
        if f is None:
          continue
        best = min(f['cv'], key=lambda r: r['logloss'])
        r = dict(model=kind, target=target, variant=variant, features=len(f['cols']), logloss=best['logloss'],
                 logloss_folds=best['logloss_folds'], params=f['params'])
        if target == 'S':
          cf = stop_crossfit(f['oof'], A, fold)
          for t in (1.0, 0.95):
            r[f'nfe{int(t * 100)}'] = float(np.mean([x['nfe'] for x in cf[t]]))
            r[f'nfe{int(t * 100)}_folds'] = [x['nfe'] for x in cf[t]]
            r[f'settled{int(t * 100)}'] = float(np.mean([x['settled'] for x in cf[t]]))
        else:
          r['auroc'] = auroc_mean(f['oof'], A['F'])
        rows.append(r)
  return rows


def summary_A(task):
  """What A says about every fit, before B is touched: CV log-loss, the stopping rules on A's OOF
  scores (chosen and cross-fitted), the detectors' OOF AUROC, the give-up rules on A."""
  A = FT.half(task, 'A')
  setup = MD.load_fit(task, 'setup')
  fold = setup['fold']
  m0 = MD.load_fit(task, 'M0')
  print(f'== {task}: A {A["P"]} problems, N = {A["N"]}; F = {int(A["F"].sum())}; oracle NFE {A["sstar"].mean():.2f}')
  for t in (1.0, 0.95):
    pk = m0['settle'][t]['picks']['best']
    sch = m0['schedule'][t]
    print(f'  M0 stop {t:.0%}: {pk["config"]} theta {pk["theta"]:.3f}: A settled {pk["A"]["settled"]:.4f} at '
          f'{pk["A"]["nfe"]:.2f} NFE; schedule b = {sch["b"]}: {sch["nfe_A"]:.2f} NFE')
  for kd in ('constant', 'per_pass', 'schedule'):
    pk = m0['detect']['accuracy']['picks'][kd]
    print(f'  M0 detect {kd}: {pk["config"]}: A accuracy averaged over passes {pk["fit"]["score_A"]:.4f}')
  for target in ('S', 'F', 'Y', 'state', 'F_given_S'):
    for kind in ('M1', 'M2', 'M3', 'M4', 'M5', 'M5m'):
      f = try_fit(task, f'{kind}_{target}')
      if f is None:
        continue
      best = min(f['cv'], key=lambda r: r['logloss'])
      msg = f'  {kind}_{target}: CV log-loss {best["logloss"]:.5f} (folds {np.round(best["logloss_folds"], 4).tolist()}), {f["params"]}, {f["seconds"]:.0f} s'
      if 'stop' in f:
        cf = stop_crossfit(f['oof'] if target == 'S' else MD.logit(np.exp(f['oof'][..., 0].astype(np.float64)) +
                                                                     np.exp(f['oof'][..., 1].astype(np.float64))), A, fold)
        msg += ('; stop on OOF: ' + ', '.join(f'{t:.0%} {f["stop"][t]["nfe_A"]:.2f} NFE (cross-fitted '
                                             f'{np.mean([x["nfe"] for x in cf[t]]):.2f}, settled {np.mean([x["settled"] for x in cf[t]]):.4f})'
                                             for t in (1.0, 0.95)))
      if 'detector' in f and target == 'F':
        msg += f'; OOF AUROC {auroc_mean(f["oof"], A["F"])["all"]:.4f}, OOF acc per pass {f["detector"]["accuracy"]["per_pass"]["score_A"]:.4f}'
      if 'giveup' in f:
        g = f['giveup'][0.01]
        msg += f'; give-up 1% on A: caught {g["caught_A"]}/{int(A["F"].sum())}, lost {g["lost_A"]}, NFE {g["nfe_A"]:.1f}'
      print(msg)
  combos = try_fit(task, 'combos') or {}
  for kind, c in combos.items():
    for name in ('AND', 'product', 'chain'):
      g = c[name][0.01]
      print(f'  combo {kind} {name}: give-up 1% on A: caught {g["caught_A"]}, lost {g["lost_A"]}, NFE {g["nfe_A"]:.1f}')
  for r in ablations(task, A, fold):
    extra = (f'NFE100 {r["nfe100"]:.2f} NFE95 {r["nfe95"]:.2f}' if r['target'] == 'S' else f'AUROC {r["auroc"]["all"]:.4f}')
    print(f'  ablation {r["model"]} {r["target"]} {r["variant"]:12s} ({r["features"]:2d} features): log-loss {r["logloss"]:.5f}; {extra}')


_SB = {}


def _settle_B(task):
  """settle.py's signals of half B, argmax configurations (cached per process)."""
  if task not in _SB:
    _, Bo = MD.settle_halves(task, verbose=False)
    _SB[task] = MD.argmax_view(Bo, ~Bo['correct_argmax'][:, -1])
  return _SB[task]


def argmax_B(task):
  return _settle_B(task)


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--task', required=True, choices=FT.TASKS)
  ap.add_argument('--A-only', action='store_true', help="print what A says (B's labels untouched)")
  args = ap.parse_args()
  if args.A_only:
    return summary_A(args.task)
  evaluate(args.task)


if __name__ == '__main__':
  main()
