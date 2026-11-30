#!/usr/bin/env python
"""Learned detection, Phase 2: the test on the setting left out (PLAN.md §5.3-5.6, §6). B's labels are
read here only; every threshold comes from the training settings' out-of-fold (OOF) predictions
(phase2.py), or for the floor from Phase 1's half A.

Per task, family f and held-out setting k (an evaluation unit; 'self' is the ceiling, k fitted on its
own A; 'floor' is the Phase 1 model of the base setting applied to k as it is):
  stop       P(S)'s rules for 100% and 95% of the training runs stopped settled: on k's B the share
             stopped settled, the mean NFE (and as a share of N), against the oracle
  detector   P(F) > theta, theta chosen for accuracy and for F1 on the pooled training rows (each run
             weighing 1): per pass accuracy, F1, precision, recall, AUROC and PR-AUC on k's B
  rows       log-loss, Brier, AUROC, PR-AUC and reliability per pass bin of P(S), P(F) and of the
             joint probabilities P(doomed), P(done) (product and chain rule), and the mean P(F)
             against the share of k's problems that end wrong
  rules      give-up on P(doomed), done on P(done) (product P(S) P(F) and chain rule P(S) P(F | S);
             budgets 1% and none), and both branches at once, for each configuration fitted with F | S
             (main and the post-hoc robust), keyed by (kind, configuration)
  condition  P(F | S = 1) against P(F) on k's settled rows and on the rows the 95% stop rule flags
Writes data/fits/phase2/<task>/eval/<family>_<setting>.pkl; run() evaluates every unit in parallel.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as FT  # noqa: E402
import models as MD    # noqa: E402
import rules as R      # noqa: E402
import phase2 as P2    # noqa: E402
import evaluate as EV  # noqa: E402

WD = MD.WD
KINDS = ('M2', 'M5')
BUDGETS = (0.01, 0.0)
COND_REPS, COND_REPS_RANK = 2000, 500


def load(u):
  """A fit unit's saved result (phase2.fit_unit), or None if it was not fitted."""
  import joblib
  p = P2.unit_path(u)
  return joblib.load(p) if p.is_file() else None


def configs_of(fam):
  return [(cfg, kinds, targets) for cfg, kinds, targets in P2.PLAN[P2.family_kind(fam)]]


# ------------------------------------------------------------------------- single-model rules on B
def eval_S(pS, lam, tab):
  r = R.eval_stop(pS, lam, tab['sstar'], tab['correct_argmax'].astype(bool))
  return {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}


def eval_F(pF, thr, tab):
  """The detector at its thresholds, per pass, averaged over the passes; AUROC and PR-AUC per pass."""
  out = {}
  F = tab['F']
  for crit, th in thr.items():
    rt = R.detector_rates(np.asarray(pF, np.float64) > th, F)
    out[crit] = dict(theta=th, acc=float(rt['acc'].mean()), bacc=float(rt['bacc'].mean()), f1=float(np.mean(rt['f1'])),
                     precision=float(np.nanmean(rt['precision'])) if np.isfinite(rt['precision']).any() else float('nan'),
                     recall=float(np.nanmean(rt['recall'])) if np.isfinite(rt['recall']).any() else float('nan'),
                     acc_pass=rt['acc'], f1_pass=rt['f1'])
  if 0 < F.sum() < len(F):
    au = WD.auroc(np.asarray(pF, np.float64), F)
    pr = EV.per_pass_pr_auc(np.asarray(pF, np.float64), F)
    out['auroc'], out['pr_auc'] = float(au.mean()), float(np.nanmean(pr))
    out['auroc_pass'], out['pr_auc_pass'] = au, pr
  out['mean_pF'] = dict(first=float(np.mean(pF[:, 0])), last=float(np.mean(pF[:, -1])), all=float(np.mean(pF)))
  out['share_wrong'] = float(F.mean())
  return out


def rows_S(pS, tab):
  m = EV.row_metrics(pS, tab['S'], tab['N'])
  N = tab['N']
  for label, ii, ss, w in EV.bin_rows(np.ones(pS.shape, bool), N):
    y = ~tab['S'][ii, ss]
    if label in m and 0 < y.sum() < len(y):
      _, ap = EV.weighted_auc_ap(1 - np.asarray(pS, np.float64)[ii, ss], y, w[None, :])
      m[label]['pr_auc_unsettled'] = float(ap[0])
  return m


# ------------------------------------------------------------------------- the floor: Phase 1's models
def phase1_scores(task, kind, target, tab):
  """Raw scores of Phase 1's final model (fitted on the base setting's four A chunks) at every pass of
  a table of another setting, and its calibrated probabilities."""
  f = MD.load_fit(task, f'{kind}_{target.replace("|", "_given_")}')
  cols = f['cols']
  assert [str(n) for n in tab['names'][cols]] == list(f['names']), 'the feature columns differ from Phase 1'
  P, N = tab['P'], tab['N']
  X = tab['X'][:, :, cols].astype(np.float64)
  if kind == 'M2':
    c = f['curves']
    Xf = X.reshape(P * N, -1)
    Zx = np.where(np.isnan(Xf), c['med'][None, :], Xf)
    if len(c['nan_cols']):
      Zx = np.concatenate([Zx, np.isnan(Xf[:, c['nan_cols']]).astype(np.float64)], 1)
    Zx = (Zx - c['mu']) / c['sd']
    s = np.tile(np.arange(N), P)
    z = c['alpha'][s] + (c['beta'][s] * Zx).sum(1)
  else:
    m = f['model']
    s = np.tile(np.arange(1, N + 1), P)
    z = np.concatenate([m.score(X.reshape(P * N, -1)[a:a + 50000], s[a:a + 50000]) for a in range(0, P * N, 50000)])
  z = z.reshape(P, N)
  cal = f['calib']
  p = P2.apply_calib(cal, z)
  return z.astype(np.float64), p.astype(np.float64), f


def floor_unit(task, held):
  """Phase 1's M2 and M5 applied to k's B as they are, with Phase 1's calibrators and thresholds
  (stop on the raw score; detector on the raw logit, chosen for accuracy, and for F1 in step 3b;
  give-up and done of the product and chain rule from step 3b)."""
  tab = P2.data(task)['B'][held]
  e3 = MD.load_fit(task, 'eval3b')
  out = dict(task=task, family='floor', held=held, P=tab['P'], N=tab['N'], kinds={})
  for kind in KINDS:
    zS, pS, fS = phase1_scores(task, kind, 'S', tab)
    zF, pF, fF = phase1_scores(task, kind, 'F', tab)
    _, pFS, _ = phase1_scores(task, kind, 'F|S', tab)
    r = dict(S={t: eval_S(zS, -fS['stop'][t]['theta'], tab) for t in (1.0, 0.95)}, rows_S=rows_S(pS, tab))
    thr = {'accuracy': fF['detector']['accuracy']['constant']['theta'],
           'f1': e3['detector'][(kind, 'constant', 'f1')]['fit']['theta']}
    r['F'] = eval_F(zF, thr, tab)
    r['F']['mean_pF'] = dict(first=float(pF[:, 0].mean()), last=float(pF[:, -1].mean()), all=float(pF.mean()))
    r['rows_F'] = EV.row_metrics(pF, tab['F'], tab['N'])
    r['combos'] = {}
    for which, pf in (('product', pF), ('chain', pFS)):
      done, doom = pS * (1 - pf), pS * pf
      c = {}
      for b in BUDGETS:
        lY = e3['giveup'][(kind, which, b)]['A']['lam']
        lD = e3['done'][(kind, which, b)]['A']['lam']
        c[b] = joint_eval(done, doom, lD, lY, tab)
      c['rows_doomed'] = EV.row_metrics(doom, tab['Y'], tab['N'])
      c['rows_done'] = EV.row_metrics(done, tab['state'] == 0, tab['N'])
      r['combos'][which] = c
    out['kinds'][kind] = r
  return out


def joint_eval(done, doom, lD, lY, tab):
  corr = tab['correct_argmax'].astype(bool)
  N = np.full(tab['P'], tab['N'])
  g = R.eval_giveup(doom, lY, ~tab['F'], N)
  d = R.eval_done(done, lD, corr, tab['sstar'])
  p = R.eval_policy(done, lD, doom, lY, corr)
  strip = lambda r: {k: v for k, v in r.items() if not isinstance(v, np.ndarray) or k == 'table'}
  return dict(lam_Y=lY, lam_D=lD, giveup=strip(g), done=strip(d), policy=strip(p))


# ------------------------------------------------------------------------- one evaluation unit
def unit_eval(task, fam, held):
  t0 = time.time()
  D = P2.data(task)
  tab = D['B'][held]
  trains = P2.train_settings(task, fam, held)
  tabsA = [D['A'][s] for s in trains]
  out = dict(task=task, family=fam, held=held, trains=trains, P=tab['P'], N=tab['N'], share_wrong=float(tab['F'].mean()),
             configs={}, combos={}, condition={})
  for cfg, kinds, targets in configs_of(fam):
    for kind in kinds:
      fits = {t: load((task, fam, held, kind, cfg, t)) for t in targets}
      if any(v is None for v in fits.values()):
        continue
      r = dict(params={t: f['params'] for t, f in fits.items()}, n_rows={t: f['n_rows'] for t, f in fits.items()},
               cv_logloss={t: min(x['logloss'] for x in f['cv']) for t, f in fits.items()},
               at_cap={t: f.get('at_cap', False) for t, f in fits.items()})
      fS, fF = fits['S'], fits['F']
      pS, pF = fS['B_p'].astype(np.float64), fF['B_p'].astype(np.float64)
      r['S'] = {t: eval_S(pS, fS['stop'][t]['lam'], tab) for t in (1.0, 0.95)}
      r['S_A'] = fS['stop']
      r['rows_S'] = rows_S(pS, tab)
      r['F'] = eval_F(pF, fF['detector'], tab)
      r['rows_F'] = EV.row_metrics(pF, tab['F'], tab['N'])
      if 'B_foldmean_p' in fS:
        r['S_foldmean'] = {t: eval_S(fS['B_foldmean_p'].astype(np.float64), fS['stop'][t]['lam'], tab) for t in (1.0, 0.95)}
        r['F_foldmean'] = {crit: v['acc'] for crit, v in eval_F(fF['B_foldmean_p'].astype(np.float64), fF['detector'], tab).items()
                           if isinstance(v, dict) and 'acc' in v}
      if 'F|S' in targets:
        r['stop_curve'] = EV.stop_curve(pS, dict(sstar=tab['sstar'], N=tab['N'], P=tab['P']))
      out['configs'][(kind, cfg)] = r
      # the joint rules and the conditioning test, for the configurations fitted with F | S (main, robust)
      if 'F|S' in fits:
        fFS = fits['F|S']
        pFS = fFS['B_p'].astype(np.float64)
        oS, oF, oFS = fS['oof_p'], fF['oof_p'], fFS['oof_p']
        corrA = [t['correct_argmax'].astype(bool) for t in tabsA]
        ecA = np.concatenate([~t['F'] for t in tabsA])
        cm = {}
        for which, oPF, pf in (('product', oF, pF), ('chain', oFS, pFS)):
          doneA = [s.astype(np.float64) * (1 - f.astype(np.float64)) for s, f in zip(oS, oPF)]
          doomA = [s.astype(np.float64) * f.astype(np.float64) for s, f in zip(oS, oPF)]
          gA, dA = R.giveup_rule(doomA, ecA), R.done_rule(doneA, corrA)
          done, doom = pS * (1 - pf), pS * pf
          c = {b: joint_eval(done, doom, dA[b]['lam'], gA[b]['lam'], tab) for b in BUDGETS}
          for b in BUDGETS:
            c[b]['A'] = dict(giveup={k: v for k, v in gA[b].items()}, done={k: v for k, v in dA[b].items()},
                             policy={k: v for k, v in R.eval_policy(doneA, dA[b]['lam'], doomA, gA[b]['lam'], corrA).items()
                                     if not isinstance(v, np.ndarray) or k == 'table'})
          c['rows_doomed'] = EV.row_metrics(doom, tab['Y'], tab['N'])
          c['rows_done'] = EV.row_metrics(done, tab['state'] == 0, tab['N'])
          cm[which] = c
        out['combos'][(kind, cfg)] = cm
        # does conditioning on S help? P(F | S = 1) against P(F) on k's settled rows, and on the rows
        # the 95% stop rule flags; thresholds chosen on the training rows of the same set
        lam95 = fS['stop'][0.95]['lam']
        sets = {'settled': ([t['S'] for t in tabsA], tab['S']),
                'flagged (95% rule)': ([o >= lam95 for o in oS], pS >= lam95)}
        res = {}
        for sname, (mA, mB) in sets.items():
          thr = {}
          for name, oo in (('a', oF), ('b', oFS)):
            q = np.concatenate([o.astype(np.float64)[m] for o, m in zip(oo, mA)])
            y = np.concatenate([np.broadcast_to(t['F'][:, None], m.shape)[m] for t, m in zip(tabsA, mA)])
            w = np.concatenate([np.full(int(m.sum()), 1.0 / t['N']) for t, m in zip(tabsA, mA)])
            thr[name] = {crit: float(R.best_splits(q, y, crit, w)['theta'][0]) if len(q) else 0.5 for crit in ('accuracy', 'f1')}
          bins = {}
          for label, ii, ss, w in EV.bin_rows(mB, tab['N'], FT.pass_grid(tab['N'])):
            bins[label] = EV.compare_rows(pF[ii, ss], pFS[ii, ss], tab['F'][ii], (ii, ss, w), thr, tab['P'],
                                          reps=COND_REPS, reps_rank=COND_REPS_RANK)
          res[sname] = dict(thresholds=thr, bins=bins)
        out['condition'][(kind, cfg)] = res
  out['seconds'] = time.time() - t0
  return out


def eval_path(task, fam, held):
  return P2.OUT / task / 'eval' / f'{fam}_{P2.skey(held)}.pkl'


def _job(arg):
  task, fam, held = arg
  try:
    t0 = time.time()
    r = floor_unit(task, held) if fam == 'floor' else unit_eval(task, fam, held)
    path = eval_path(task, fam, held)
    path.parent.mkdir(parents=True, exist_ok=True)
    MD.save(r, path)
    return f'ok {task} {fam} {P2.skey(held)} ({time.time() - t0:.0f} s)'
  except Exception as e:  # report, keep going
    import traceback
    return f'FAILED {task} {fam} {P2.skey(held)}: {type(e).__name__}: {e}\n{traceback.format_exc()}'


def eval_units(tasks):
  out = []
  for task in tasks:
    for fam, sets in P2.families(task).items():
      out += [(task, fam, k) for k in sets]
    out += [(task, 'self', k) for k in P2.settings(task)]
    out += [(task, 'floor', k) for k in P2.settings(task)]
  return out


def run(tasks, jobs):
  todo = eval_units(tasks)
  print(f'{len(todo)} evaluation units, {jobs} processes', flush=True)
  t0 = time.time()
  failed = 0
  if jobs > 1:
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(jobs) as pool:
      for k, msg in enumerate(pool.imap_unordered(_job, todo)):
        failed += msg.startswith('FAILED')
        print(f'[{time.strftime("%H:%M:%S")} {k + 1}/{len(todo)}] {msg}', flush=True)
  else:
    for k, u in enumerate(todo):
      msg = _job(u)
      failed += msg.startswith('FAILED')
      print(f'[{time.strftime("%H:%M:%S")} {k + 1}/{len(todo)}] {msg}', flush=True)
  print(f'evaluation done in {time.time() - t0:.0f} s; {failed} failed', flush=True)
  return failed


def load_eval(task, fam, held):
  import joblib
  return joblib.load(eval_path(task, fam, held))
