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

Step 3b (PLAN.md §12, added 2026-11-30; --step 3b, from the saved predictions, nothing refitted, every
threshold chosen on A's out-of-fold predictions; rules.py):
  F1         beside every accuracy, the F1 of the rarer class with its precision and recall, and the
             PR-AUC beside every AUROC: the detectors (also with thresholds chosen on A for F1, M0's
             configuration included), the give-up rules, and per row the unsettled rows at the
             stopping rules' thresholds
  done       the done branch of Pablo's policy (PLAN.md §1.5, §5.2): stop and answer at the first
             pass with P(done) >= lam_D, lam_D the smallest with at most 1% (and none) of A's
             problems stopped on a wrong answer; P(done) from the product, the chain rule, the
             4-class model and the AND; against the stop on P(S) alone and the oracle
  policy     both branches at once (done and give-up, each with its own threshold), the first to fire
             deciding: per problem stopped as done, given up as doomed, or run to N
  AND        the give-up AND chosen again: Phase 1's models.giveup_and kept the pair with the most
             passes run (its key had the sign of the passes reversed); now the fewest, as documented
  condition  does conditioning on S help the wrong detector (PLAN.md §5.1 (c))? P(F | S = 1)
             against P(F) on B's settled rows and on the rows the settle detector flags, per pass
             bin, with a paired bootstrap over problems
Writes data/fits/phase1/<task>/eval3b.pkl.

Usage (from the repo root): .venv/bin/python experiments_pablo/learned_detection/evaluate.py --task sudoku
[--step 3b]. Writes data/fits/phase1/<task>/eval.pkl (or eval3b.pkl).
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
import rules as R      # noqa: E402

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


# ------------------------------------------------------------------------- weighted metrics, bootstrap
def weighted_auc_ap(score, y, W):
  """AUROC and average precision (sklearn's definition) of a score for y (R,) bool, for each row of
  weights W (D, R) at once (D bootstrap draws, or one row of weights). Ties: half for the AUROC, one
  threshold per distinct score for the AP."""
  o = np.argsort(score, kind='stable')
  s, yy = np.asarray(score)[o], np.asarray(y, bool)[o]
  starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
  Wo = np.asarray(W, np.float64)[:, o]
  Pg = np.add.reduceat(Wo * yy, starts, axis=1)
  Ng = np.add.reduceat(Wo * ~yy, starts, axis=1)
  Pt, Nt = Pg.sum(1), Ng.sum(1)
  below = np.cumsum(Ng, 1) - Ng
  with np.errstate(invalid='ignore', divide='ignore'):
    auc = (Pg * (below + 0.5 * Ng)).sum(1) / (Pt * Nt)
    TP, FP = np.cumsum(Pg[:, ::-1], 1), np.cumsum(Ng[:, ::-1], 1)
    ap = (Pg[:, ::-1] * (TP / np.maximum(TP + FP, 1e-300))).sum(1) / Pt
  return auc, ap


def bin_rows(mask, N, passes=None):
  """[(label, rows)] for the pass bins of PLAN.md §6 plus '1–16' and 'all': rows = (problem index,
  pass index 0-based, weight) of the rows of a (P, N) mask in the bin, restricted to `passes`
  (1-based; default all), each problem weighing 1 in each bin, its rows there sharing the weight
  (1 / the passes of the bin taken)."""
  s_all = np.arange(1, N + 1)
  keep = np.ones(N, bool) if passes is None else np.isin(s_all, passes)
  out = []
  for label, m in FT.pass_bin_masks(N) + [('1–16', s_all <= 16), ('all', np.ones(N, bool))]:
    cols = m & keep
    ii, ss = np.nonzero(mask[:, cols])
    ss = np.flatnonzero(cols)[ss]
    out.append((label, ii, ss, np.full(len(ii), 1.0 / cols.sum())))
  return out


def compare_rows(pa, pb, y, rows, thr, P, reps=BOOT, reps_rank=2000, seed=0):
  """Two probabilities of the same label on the same rows of B (pa: the reference, pb: the
  challenger), with thresholds chosen on A (thr: {model: {criterion: theta}}): per model log-loss,
  Brier, AUROC, PR-AUC, accuracy, precision, recall and F1 of the positive class; the differences
  b - a with paired bootstrap intervals over problems (reps draws; reps_rank for AUROC and PR-AUC)."""
  ii, ss, w = rows
  y = np.asarray(y, bool)
  out = dict(n_problems=int(len(np.unique(ii))), n_pos_problems=int(len(np.unique(ii[y]))) if len(ii) else 0,
             pos_share=float((w * y).sum() / w.sum()) if len(ii) else float('nan'), rows=int(len(ii)))
  if not len(ii):
    return out
  per = {}
  for name, p in (('a', pa), ('b', pb)):
    p = np.clip(np.asarray(p, np.float64), MD.EPS, 1 - MD.EPS)
    ll = -(y * np.log(p) + (~y) * np.log(1 - p))
    d = dict(ll=np.bincount(ii, w * ll, P), brier=np.bincount(ii, w * (p - y) ** 2, P))
    for crit, th in thr[name].items():
      f = p > th
      d[f'tp_{crit}'] = np.bincount(ii, w * (f & y), P)
      d[f'fp_{crit}'] = np.bincount(ii, w * (f & ~y), P)
      d[f'fn_{crit}'] = np.bincount(ii, w * (~f & y), P)
      d[f'ok_{crit}'] = np.bincount(ii, w * (f == y), P)
    per[name] = (p, d)
  W_i = np.bincount(ii, w, P)
  rng = np.random.default_rng(seed)
  counts = rng.multinomial(P, np.full(P, 1.0 / P), size=reps).astype(np.float64)

  def stats(d, c):
    Wt = c @ W_i
    r = dict(logloss=(c @ d['ll']) / Wt, brier=(c @ d['brier']) / Wt)
    for crit in thr['a']:
      tp, fp, fn = c @ d[f'tp_{crit}'], c @ d[f'fp_{crit}'], c @ d[f'fn_{crit}']
      with np.errstate(invalid='ignore', divide='ignore'):
        r[f'acc_{crit}'] = (c @ d[f'ok_{crit}']) / Wt
        r[f'precision_{crit}'] = tp / (tp + fp)
        r[f'recall_{crit}'] = tp / (tp + fn)
        r[f'f1_{crit}'] = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-300), 0.0)
    return r

  one = np.ones((1, P))
  for name in ('a', 'b'):
    out[name] = {k: float(v[0]) for k, v in stats(per[name][1], one).items()}
    auc, ap = weighted_auc_ap(per[name][0], y, w[None, :])
    out[name].update(auroc=float(auc[0]), pr_auc=float(ap[0]))
  sa, sb = stats(per['a'][1], counts), stats(per['b'][1], counts)
  diff = {}
  for k in sa:
    dd = sb[k] - sa[k]
    dd = dd[np.isfinite(dd)]
    diff[k] = dict(diff=out['b'][k] - out['a'][k], ci=tuple(np.percentile(dd, [2.5, 97.5])) if len(dd) else (np.nan, np.nan),
                   p_le0=float((dd <= 0).mean()) if len(dd) else np.nan)
  # AUROC and PR-AUC: the same draws (the first reps_rank), weights per row = w * count of its problem
  da, db = {'auroc': [], 'pr_auc': []}, {'auroc': [], 'pr_auc': []}
  step = max(1, int(2e7 // max(len(ii), 1)))
  for a0 in range(0, reps_rank, step):
    Wd = counts[a0:min(reps_rank, a0 + step)][:, ii] * w[None, :]
    for store, name in ((da, 'a'), (db, 'b')):
      auc, ap = weighted_auc_ap(per[name][0], y, Wd)
      store['auroc'].append(auc)
      store['pr_auc'].append(ap)
  for k in ('auroc', 'pr_auc'):
    dd = np.concatenate(db[k]) - np.concatenate(da[k])
    dd = dd[np.isfinite(dd)]
    diff[k] = dict(diff=out['b'][k] - out['a'][k], ci=tuple(np.percentile(dd, [2.5, 97.5])) if len(dd) else (np.nan, np.nan),
                   p_le0=float((dd <= 0).mean()) if len(dd) else np.nan)
  out['diff'] = diff
  return out


def row_threshold(p, y, mask, criterion):
  """A constant threshold "flag when p > theta" chosen on the rows of a (P, N) mask (every row
  weighing the same), for the criterion (rules.best_splits)."""
  ii, ss = np.nonzero(mask)
  r = R.best_splits(np.asarray(p, np.float64)[ii, ss], np.asarray(y, bool)[ii], criterion)
  return float(r['theta'][0])


def unsettled_rows(score_S, theta, S, N):
  """The rows of B classified by a stopping rule's threshold (not stopping there: -score > theta):
  per pass bin, each problem weighing 1, the accuracy and the precision, recall and F1 of the rarer
  class, unsettled (S = 0)."""
  pred_uns = -np.asarray(score_S, np.float64) > theta
  uns = ~np.asarray(S, bool)
  out = {}
  for label, m in FT.pass_bin_masks(N) + [('1–16', np.arange(1, N + 1) <= 16), ('all', np.ones(N, bool))]:
    w = 1.0 / m.sum()
    pu, u = pred_uns[:, m], uns[:, m]
    tp, fp, fn = w * (pu & u).sum(), w * (pu & ~u).sum(), w * (~pu & u).sum()
    tot = w * pu.size
    out[label] = dict(acc=float(1 - (fp + fn) / tot), precision=float(tp / (tp + fp)) if tp + fp > 0 else float('nan'),
                      recall=float(tp / (tp + fn)) if tp + fn > 0 else float('nan'),
                      f1=float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0,
                      uns_share=float(w * u.sum() / tot))
  return out


def per_pass_pr_auc(score, y):
  """PR-AUC (average precision) of a score for y (P,) bool, at every pass of (P, N) scores."""
  from sklearn.metrics import average_precision_score
  y = np.asarray(y, bool)
  if y.all() or not y.any():
    return np.full(score.shape[1], np.nan)
  score = np.nan_to_num(np.asarray(score, np.float64), nan=-1e300, posinf=1e300, neginf=-1e300)  # ranks kept
  return np.array([average_precision_score(y, score[:, k]) for k in range(score.shape[1])])


def m0_f1(task, A, B):
  """M0 for F1: detect.py's configurations (argmax decoder, argmax labels), each with a constant and
  a per-pass threshold chosen on A for F1; the configuration with the best A score per detector kind
  (ties: the first), applied to B."""
  Ao, Bo = MD.settle_halves(task, verbose=False)
  Aa, Ba = MD.argmax_view(Ao, A['F']), MD.argmax_view(Bo, B['F'])
  best = {}
  for c, cfg in enumerate(Aa['configs']):
    q = WD.q_of(Aa, c)
    for kind in ('constant', 'per_pass'):
      f = R.fit_detector(q, A['F'], 'f1', kind)
      if kind not in best or f['score_A'] > best[kind][1]['score_A']:
        best[kind] = (c, f)
  out = {}
  for kind, (c, f) in best.items():
    th = WD.thresholds(f, B['N'])
    qB = WD.q_of(Ba, c)
    out[kind] = dict(config=Aa['configs'][c], fit=f, B=R.detector_rates(WD.flags(qB, th), B['F']),
                     auroc_B=WD.auroc(qB, B['F']), pr_auc_B=per_pass_pr_auc(qB, B['F']))
  return out


def combo_scores(task, kind, which):
  """(P(done), P(doomed)) on A (OOF) and B of a combination of a model kind: 'product' P(S)(1 - P(F))
  and P(S) P(F); 'chain' the same with P(F | S); '4-class' the state model's P(done), P(doomed)."""
  out = {}
  if which == '4-class':
    f = try_fit(task, f'{kind}_state')
    for h, key in (('A', 'oof'), ('B', 'B')):
      p = np.exp(f[key].astype(np.float64))
      out[h] = (p[..., 0], p[..., 1])
    return out
  fS = try_fit(task, f'{kind}_S')
  fF = try_fit(task, f'{kind}_F' if which == 'product' else f'{kind}_F_given_S')
  for h, key in (('A', 'oof_p'), ('B', 'B_p')):
    pS, pF = fS[key].astype(np.float64), fF[key].astype(np.float64)
    out[h] = (pS * (1 - pF), pS * pF)
  return out


def step3b(task, verbose=True):
  """Step 3b of PLAN.md §12 for one task, from the saved fits; writes eval3b.pkl."""
  t0 = time.time()
  log = (lambda msg: print(f'[{task} 3b {time.strftime("%H:%M:%S")}] {msg}', flush=True)) if verbose else (lambda msg: None)
  A, B = FT.half(task, 'A'), FT.half(task, 'B')
  N = A['N']
  corrA, corrB = A['correct_argmax'].astype(bool), B['correct_argmax'].astype(bool)
  out = dict(task=task, N=N, P_A=A['P'], P_B=B['P'], F_B=B['F'], budgets=(0.01, 0.0))

  # detectors of F: F1 beside accuracy, thresholds for accuracy (saved) and for F1 (chosen on A now)
  det = {}
  for kind in F_MODELS:
    f = try_fit(task, f'{kind}_F')
    if f is None:
      continue
    zB = f['B'].astype(np.float64)
    au, pr = WD.auroc(zB, B['F']), per_pass_pr_auc(zB, B['F'])
    for kd in ('constant', 'per_pass'):
      fits = {'accuracy': f['detector']['accuracy'][kd], 'f1': R.fit_detector(f['oof'], A['F'], 'f1', kd)}
      for crit, fit in fits.items():
        det[(kind, kd, crit)] = dict(fit=fit, B=R.detector_rates(WD.flags(zB, WD.thresholds(fit, N)), B['F']),
                                     auroc_B=au, pr_auc_B=pr)
  m0 = MD.load_fit(task, 'M0')
  pk = m0['detect']['accuracy']['picks']
  Bs = _settle_B(task)
  for kd in ('constant', 'per_pass'):
    qB = SD.q_config(Bs, pk[kd]['index'])
    det[('M0', kd, 'accuracy')] = dict(config=pk[kd]['config'], B=R.detector_rates(WD.flags(qB, WD.thresholds(pk[kd]['fit'], N)), B['F']),
                                      auroc_B=WD.auroc(qB, B['F']), pr_auc_B=per_pass_pr_auc(qB, B['F']))
  for kd, r in m0_f1(task, A, B).items():
    det[('M0', kd, 'f1')] = r
  det[('never', '', '')] = dict(B=R.detector_rates(np.zeros((B['P'], N), bool), B['F']))
  if task != 'gsm8k':
    det[('grid', '', '')] = dict(B=R.detector_rates(B['violations_argmax'] > 0, B['F']))
  else:
    det[('answer key', '', '')] = dict(B=R.detector_rates(~corrB, B['F']))
  out['detector'] = det
  log('detectors done')

  # the rarer class of settling, per row: PR-AUC of "unsettled", and the stopping rules' thresholds
  # as classifiers of unsettled rows
  rows = {}
  for kind in ('M1', 'M2', 'M5'):
    f = try_fit(task, f'{kind}_S')
    if f is None:
      continue
    p = f['B_p'].astype(np.float64)
    pr = {}
    for label, ii, ss, w in bin_rows(np.ones((B['P'], N), bool), N):
      y = ~B['S'][ii, ss]
      if 0 < y.sum() < len(y):
        _, ap = weighted_auc_ap(1 - p[ii, ss], y, w[None, :])
        pr[label] = float(ap[0])
    rows[kind] = dict(pr_auc_unsettled=pr, at_rule={t: unsettled_rows(f['B'], f['stop'][t]['theta'], B['S'], N) for t in (1.0, 0.95)})
  out['rows_S'] = rows
  log('settling rows done')

  # give-up (with the AND chosen again), done, and both together, for M2 and M5
  gu, dn, pol, cond = {}, {}, {}, {}
  combos = try_fit(task, 'combos') or {}
  NB = np.full(B['P'], N)
  for kind in ('M2', 'M5'):
    fS, fF = try_fit(task, f'{kind}_S'), try_fit(task, f'{kind}_F')
    if fS is None or fF is None:
      continue
    pSA, pFA = fS['oof_p'].astype(np.float64), fF['oof_p'].astype(np.float64)
    pSB, pFB = fS['B_p'].astype(np.float64), fF['B_p'].astype(np.float64)
    rules_A = {}
    for which in ('product', 'chain', '4-class'):
      sc = combo_scores(task, kind, which)
      g = R.giveup_rule(sc['A'][1], ~A['F'])
      d = R.done_rule(sc['A'][0], corrA)
      rules_A[which] = (sc, g, d)
      for b in out['budgets']:
        gu[(kind, which, b)] = dict(A=g[b], B=R.eval_giveup(sc['B'][1], g[b]['lam'], ~B['F'], NB))
        dn[(kind, which, b)] = dict(A=d[b], B=R.eval_done(sc['B'][0], d[b]['lam'], corrB, B['sstar']))
    # the AND, chosen again for give-up (fewest passes run) and for done; Phase 1's choice kept
    gA = R.and_rule(pSA, pFA, 'giveup', ~A['F'])
    dA = R.and_rule(pSA, pFA, 'done', corrA)
    for b in out['budgets']:
      gu[(kind, 'AND', b)] = dict(A=gA[b], B=R.eval_giveup(R.and_scores(pSB, pFB, 'giveup', gA[b]['lam_S']), gA[b]['lam'], ~B['F'], NB))
      dn[(kind, 'AND', b)] = dict(A=dA[b], B=R.eval_done(R.and_scores(pSB, pFB, 'done', dA[b]['lam_S']), dA[b]['lam'], corrB, B['sstar']))
      old = combos.get(kind, {}).get('AND', {}).get(b)
      if old is not None:
        gu[(kind, 'AND (Phase 1 choice)', b)] = dict(A=old, B=R.eval_giveup(R.and_scores(pSB, pFB, 'giveup', old['lam_S']), old['lam_F'], ~B['F'], NB))
    # the stop on P(S) alone, scored as a done rule
    for t in (1.0, 0.95):
      dn[(kind, f'P(S) alone, {100 * t:.0f}% rule', None)] = dict(B=R.eval_done(fS['B'].astype(np.float64), -fS['stop'][t]['theta'], corrB, B['sstar']))
    # both branches together: the done and give-up rules of one combination, each with its own lam
    prodB = combo_scores(task, kind, 'product')['B']
    prodA = combo_scores(task, kind, 'product')['A']
    for which in ('product', 'chain', '4-class', 'AND'):
      for b in out['budgets']:
        if which == 'AND':
          mdA, myA = R.and_scores(pSA, pFA, 'done', dA[b]['lam_S']), R.and_scores(pSA, pFA, 'giveup', gA[b]['lam_S'])
          mdB, myB = R.and_scores(pSB, pFB, 'done', dA[b]['lam_S']), R.and_scores(pSB, pFB, 'giveup', gA[b]['lam_S'])
          lD, lY = dA[b]['lam'], gA[b]['lam']
          tieA, tieB = prodA, prodB
        else:
          sc, g, d = rules_A[which]
          mdA, myA, mdB, myB = sc['A'][0], sc['A'][1], sc['B'][0], sc['B'][1]
          lD, lY = d[b]['lam'], g[b]['lam']
          tieA, tieB = sc['A'], sc['B']
        pol[(kind, which, b)] = dict(lam_D=lD, lam_Y=lY,
                                     A=R.eval_policy(mdA, lD, myA, lY, corrA, tieA[0], tieA[1]),
                                     B=R.eval_policy(mdB, lD, myB, lY, corrB, tieB[0], tieB[1]))
    # does conditioning on S help the wrong detector? P(F | S = 1) against P(F)
    fFS = try_fit(task, f'{kind}_F_given_S')
    pFSA, pFSB = fFS['oof_p'].astype(np.float64), fFS['B_p'].astype(np.float64)
    sets = {'settled': (A['S'], B['S'])}
    for t in (1.0, 0.95):
      th = -fS['stop'][t]['theta']
      sets[f'flagged ({100 * t:.0f}% rule)'] = (fS['oof'].astype(np.float64) >= th, fS['B'].astype(np.float64) >= th)
    for sname, (mA, mB) in sets.items():
      thr = {name: {crit: row_threshold(p, A['F'], mA, crit) for crit in ('accuracy', 'f1')}
             for name, p in (('a', pFA), ('b', pFSA))}
      res = {}
      for label, ii, ss, w in bin_rows(mB, N, FT.pass_grid(N)):
        res[label] = compare_rows(pFB[ii, ss], pFSB[ii, ss], B['F'][ii], (ii, ss, w), thr, B['P'])
      cond[(kind, sname)] = dict(thresholds=thr, bins=res)
    log(f'{kind}: give-up, done, policy and conditioning done')
  out.update(giveup=gu, done=dn, policy=pol, condition=cond)
  out['seconds'] = time.time() - t0
  MD.save(out, MD.FITS / 'phase1' / task / 'eval3b.pkl')
  log(f'step 3b saved ({out["seconds"]:.0f} s)')
  return out


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--task', required=True, choices=FT.TASKS)
  ap.add_argument('--A-only', action='store_true', help="print what A says (B's labels untouched)")
  ap.add_argument('--step', default='', help="'3b': PLAN.md §12 step 3b from the saved predictions (eval3b.pkl)")
  args = ap.parse_args()
  if args.A_only:
    return summary_A(args.task)
  if args.step == '3b':
    return step3b(args.task)
  evaluate(args.task)


if __name__ == '__main__':
  main()
