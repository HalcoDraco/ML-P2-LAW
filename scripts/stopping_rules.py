#!/usr/bin/env python
"""Threshold stopping rules for LAW, simulated offline on the recorded trajectories (raw_data/).

A rule watches one per-problem signal x_i(s): a metric of NOTATION.md §5 reduced over the slots
of a region at pass s = 1..N (the worst slot, i.e. the max of a metric whose low values mean a
settled slot and the min of a high one, or the mean), or the share of the region's slots whose
decoded token changed since s - 1. It stops problem i after the first pass whose signal crosses
the threshold in its settled direction (x <= tau(s) for entropy, JS, TV, top-1 surprisal, token
changes; x >= tau(s) for margin, log-gap, top-2 surprisal); a problem whose signal never crosses
runs all N passes. The answer is the decode of p_s at that pass, scored as recorded
(correct_<decoder>), and the cost is s NFE. Nothing is re-run: stopping does not change the
trajectory before the stop, so the simulation is exact.

Thresholds (the families compared):
  const  tau(s) = tau_1
  lin    tau(s) = tau_1 * 10^(+-b (s-1)/(N-1))   relaxes by b decades from pass 1 to pass N
  log    tau(s) = tau_1 * 10^(+-b ln s / ln N)    the same, linear in log s
         (+ for a low metric, - for a high one: b > 0 always makes the rule easier to satisfy)
  cap    tau(s) = tau_1, and every problem stops after pass c at the latest (a step cap)
For each one, every threshold tau_1 is swept exactly, b over B_GRID and c over CAPS. Reported:
the fewest mean NFE that keeps the full run's accuracy (in-sample: chosen on the same problems),
split over the problems that end correct and those that end wrong; and cross-validated, by
choosing (tau_1, b or c) on the other problems (leave-one-out up to 32 problems, else 16 folds)
and scoring the held-out ones. References: the oracle (the fewest NFE any choice of per-problem
stops needs to keep the accuracy), a fixed budget (every problem stops after the same pass) and,
for Sudoku and Maze, the verifier (stop at the first decode with 0 violations).

The signals and regions are the dashboard's (build_dashboard.py: METRICS, task_regions), computed
the same way in float32, so the in-sample numbers equal the page's "Stopping rules" group. A region
that depends on the decode (GSM8K's program and tail, Maze's path cells) is taken from the decode
at each pass, as a rule running during sampling would. Definitions: AGENT_DOCUMENTATION.md §5.3
("Stopping rules"); the page's version of the math is dashboard/stopping.js.

Usage (from the repo root; about 1 min for all 15 recordings of 2026-11-18)
  .venv/bin/python scripts/stopping_rules.py
  ... --only sudoku-hard/steps256_T1_n128_bs64_seed1_2026 --decoder argmax --region all
  ... --signals entropy:worst,tv_prev:mean,change --no-cv --json /path/out.json
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the repo root
sys.pycache_prefix = str(ROOT / '.cache' / 'pycache')
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402

import build_dashboard as bd  # noqa: E402  (METRICS, GRID_TASKS, TASK_REGIONS, task_regions)

RAW = ROOT / 'raw_data'
B_GRID = (-2, -1, -0.5, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16)  # decades of relaxation, pass 1 -> N
DEFAULT_SIGNALS = ('entropy:worst', 'entropy:mean', 'log_gap:worst', 'margin:worst', 'top1_logp:worst',
                   'js_prev:worst', 'js_prev:mean', 'tv_prev:worst', 'tv_prev:mean', 'change')


# ---------------------------------------------------------------- recordings -> signals
def load(run, decoder):
  """Per-problem signals of one recording, as the dashboard computes them, for one decoder."""
  meta = json.load(open(run / 'meta.json'))
  m = np.load(run / 'metrics.npz')
  z = np.load(run / 'step0.npz') if (run / 'step0.npz').is_file() else None
  task = bd.task_of(meta)
  N = int(m['t'].shape[0])
  gen_mask = m['gen_mask'].astype(bool)
  P, J = gen_mask.shape
  correct = m[f'correct_{decoder}'].astype(bool)                              # (P, N): passes 1..N
  tokens = m[bd.DECODERS[decoder]['tokens']]                                  # (P, N, J)
  tokens0 = z[bd.DECODERS[decoder]['tokens']] if z is not None else None      # (P, J): step 0
  # Display values of the metrics (build_dashboard.py, build_experiment): float32, -log p for the
  # surprisals, log-gap derived, infinities dropped, JS and TV of pass 1 against step 0.
  disp = {}
  for k in ('margin', 'entropy', 'js_prev', 'tv_prev', 'top1_logp', 'top2_logp'):
    a = m[k].astype(np.float32)
    if k in ('js_prev', 'tv_prev') and z is not None:
      a = a.copy()
      a[:, 0] = z[k.replace('_prev', '_step1')]
    disp[k] = a
  disp['log_gap'] = m['top1_logp'].astype(np.float32) - m['top2_logp']
  for k, a in disp.items():
    if bd.METRICS[k].get('transform') == 'neg':
      a = -a
    a[~np.broadcast_to(gen_mask[:, None, :], a.shape)] = np.nan
    a[np.isinf(a)] = np.nan
    disp[k] = a
  prev = np.concatenate([tokens0[:, None], tokens[:, :-1]], 1) if tokens0 is not None else None
  changed = tokens != prev if prev is not None else None
  if changed is None:  # no step 0: pass 1 has no previous step
    changed = np.zeros(tokens.shape, bool)
    changed[:, 1:] = tokens[:, 1:] != tokens[:, :-1]
  # Regions, from the decode at each pass (the same code as the dashboard's).
  grid_task = bd.GRID_TASKS.get(task)
  grids = None
  eos, pad = (None, None) if grid_task else (meta.get('eos_id'), meta.get('pad_id'))
  problems = [json.loads(line) for line in open(run / 'problems.jsonl')]
  if grid_task:
    puz = np.array([p['puzzle_tokens'] for p in problems], np.int64)
    grids = {'kind': grid_task['kind'](puz)}
  names = bd.TASK_REGIONS.get(task, bd.TASK_REGIONS['gsm8k'])
  per_pass = [bd.task_regions(tokens[:, k], gen_mask, eos, pad, grid_task, grids, names)[1] for k in range(N)]
  regions = {r: np.stack([x[r] for x in per_pass], 1) for r in names}       # (P, N, J)
  return dict(run=run, meta=meta, task=task, N=N, P=P, correct=correct, disp=disp, changed=changed,
              regions=regions, region_names=names,
              violations=m[f'violations_{decoder}'] if f'violations_{decoder}' in m.files else None)


def signal(d, region, spec):
  """(P, N) float32 signal and its settled direction, for 'metric:worst', 'metric:mean' or 'change'."""
  mask = d['regions'][region]
  if spec == 'change':
    with np.errstate(invalid='ignore', divide='ignore'):
      x = (d['changed'] & mask).sum(2) / mask.sum(2)
    return x.astype(np.float32), 'low'
  metric, agg = spec.split(':')
  settled = bd.METRICS[metric]['settled']
  how = agg if agg == 'mean' else ('max' if settled == 'low' else 'min')
  x = np.where(mask, d['disp'][metric], np.nan)
  with warnings.catch_warnings():
    warnings.simplefilter('ignore', RuntimeWarning)
    x = {'mean': np.nanmean, 'max': np.nanmax, 'min': np.nanmin}[how](x, 2)
  return x, settled


# ---------------------------------------------------------------- rules (as dashboard/stopping.js)
def phi(kind, N):
  s = np.arange(1, N + 1, dtype=np.float64)
  if kind in ('const', 'cap') or N < 2:
    return np.zeros(N)
  return (s - 1) / (N - 1) if kind == 'lin' else np.log(s) / np.log(N)


def score(x, settled, kind='const', b=0.0):
  """q (P, N) with: stop at the first pass whose q <= theta (theta = +-log10 tau_1)."""
  d = -1.0 if settled == 'high' else 1.0
  with np.errstate(divide='ignore', invalid='ignore'):
    q = d * np.log10(x.astype(np.float64))
  q = np.where(np.isnan(q), np.inf, q)
  return q - b * phi(kind, x.shape[1])[None, :]


def kmatrix(q, cap=None):
  """Candidate thresholds (ascending; -inf first = never stop) and the pass index (P, C) at which
  each problem stops for each of them."""
  P, N = q.shape
  run_min = np.minimum.accumulate(q, axis=1)
  fin = run_min[np.isfinite(run_min) | (run_min == -np.inf)]
  cand = np.unique(fin[fin > -np.inf])
  if (fin == -np.inf).any():          # exact zeros of a low metric: the threshold tau_1 = 0
    cand = np.concatenate([[-1e300], cand])
  rm = np.where(run_min == -np.inf, -1e300, run_min)
  cand = np.concatenate([[-np.inf], cand])
  asc = rm[:, ::-1]
  K = np.stack([N - np.searchsorted(asc[i], cand, side='right') for i in range(P)])
  K = np.minimum(K, N - 1)
  if cap is not None:
    K = np.minimum(K, cap - 1)
  return cand, K.astype(np.int32)


def no_loss(K, correct, rows=None):
  """Fewest mean NFE over the problems `rows` with accuracy >= their full run's; ties: the
  smallest threshold. Returns (index, nfe) or None."""
  rows = np.arange(K.shape[0]) if rows is None else rows
  c = correct[rows[:, None], K[rows]].mean(0)
  n = (K[rows] + 1).mean(0)
  ok = c >= correct[rows, -1].mean() - 1e-12
  if not ok.any():
    return None
  j = np.flatnonzero(ok)[np.argmin(n[ok])]
  return j, n[j]


def family(x, settled, kind):
  """[(parameter, cand, K)] of one family."""
  N = x.shape[1]
  if kind == 'const':
    return [(0.0,) + kmatrix(score(x, settled))]
  if kind == 'cap':
    q = score(x, settled)
    return [(c,) + kmatrix(q, cap=c) for c in sorted({int(round(v)) for v in np.geomspace(2, N, 24)})]
  return [(0.0,) + kmatrix(score(x, settled))] + [(b,) + kmatrix(score(x, settled, kind, b)) for b in B_GRID]


def in_sample(fam, correct):
  """Best member: (nfe, parameter, stops (P,))."""
  best = None
  for p, cand, K in fam:
    r = no_loss(K, correct)
    if r is not None and (best is None or r[1] < best[0] - 1e-9):
      best = (r[1], p, K[:, r[0]])
  return best


def folds(P, seed=0):
  if P <= 32:
    return [np.array([i]) for i in range(P)]
  return np.array_split(np.random.default_rng(seed).permutation(P), 16)


def cross_validated(fam, correct, seed=0):
  """Choose (threshold, parameter) on the other problems, score the held-out ones: their accuracy
  and mean NFE, over all problems."""
  P = correct.shape[0]
  fs = folds(P, seed)
  best = [None] * len(fs)   # per fold: (train nfe, |p|, held-out correct, held-out nfe)
  for p, cand, K in fam:
    CK = correct[np.arange(P)[:, None], K].astype(np.float64)   # correct at the stop
    NK = (K + 1).astype(np.float64)
    tot_c, tot_n = CK.sum(0), NK.sum(0)
    for f, te in enumerate(fs):
      n_tr = P - len(te)
      tr_c = (tot_c - CK[te].sum(0)) / n_tr
      tr_n = (tot_n - NK[te].sum(0)) / n_tr
      full = (correct[:, -1].sum() - correct[te, -1].sum()) / n_tr
      ok = tr_c >= full - 1e-12
      if not ok.any():
        continue
      j = np.flatnonzero(ok)[np.argmin(tr_n[ok])]
      key = (tr_n[j], abs(p))
      if best[f] is None or key < best[f][:2]:
        best[f] = key + (CK[te, j], NK[te, j])
  c = np.concatenate([b[2] for b in best])
  n = np.concatenate([b[3] for b in best])
  return c.mean(), n.mean()


def references(d):
  C, N, P = d['correct'], d['N'], d['P']
  fin = C[:, -1]
  first = np.where(C.any(1), C.argmax(1) + 1, N + 1)
  need = int(fin.sum())
  oracle = (np.sort(first)[:need].sum() + (P - need)) / P
  acc = C.mean(0)
  fixed = int(np.flatnonzero(acc >= fin.mean() - 1e-12)[0] + 1)
  out = {'acc_full': float(fin.mean()), 'n_correct': need, 'oracle_nfe': float(oracle), 'fixed_budget': fixed}
  if d['violations'] is not None:
    hit = d['violations'] == 0
    k = np.where(hit.any(1), hit.argmax(1), N - 1)
    out['verifier'] = {'acc': float(C[np.arange(P), k].mean()), 'nfe': float((k + 1).mean())}
  return out


# ---------------------------------------------------------------- main
def parse_args():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--only', default='', help='only recordings whose path under raw_data/ contains this')
  ap.add_argument('--decoder', default='sample', choices=sorted(bd.DECODERS))
  ap.add_argument('--region', default=None, help="slot region (default: the task's first: content, blank, open)")
  ap.add_argument('--signals', default=','.join(DEFAULT_SIGNALS),
                  help="comma-separated 'metric:worst', 'metric:mean' or 'change'")
  ap.add_argument('--families', default='const,cap,lin,log')
  ap.add_argument('--no-cv', action='store_true', help='skip the cross-validation (faster)')
  ap.add_argument('--include-variants', action='store_true',
                  help="also the sampler variants (flow update, --time other than lab); default: only the lab's update and time grid")
  ap.add_argument('--json', default=None, help='write every number to this file')
  ap.add_argument('--raw-dir', default=str(RAW))
  return ap.parse_args()


def main():
  args = parse_args()
  runs = sorted(p.parent for p in Path(args.raw_dir).glob('*/*/meta.json') if args.only in str(p))
  fams = args.families.split(',')
  out = []
  for run in runs:
    meta = json.load(open(run / 'meta.json'))
    if (meta.get('state_update', 'law') != 'law' or meta.get('time', 'lab') != 'lab') and not args.include_variants:
      continue
    d = load(run, args.decoder)
    region = args.region or d['region_names'][0]
    ref = references(d)
    rel = run.relative_to(args.raw_dir)
    head = (f"\n== {rel}  ({d['task']}, N={d['N']}, {d['P']} problems, {args.decoder}, {region})\n"
            f"   full run {ref['n_correct']}/{d['P']} = {ref['acc_full']:.3f} at {d['N']} NFE; "
            f"oracle {ref['oracle_nfe']:.1f} NFE; fixed budget {ref['fixed_budget']} NFE")
    if 'verifier' in ref:
      head += f"; 0 violations: {ref['verifier']['acc']:.3f} at {ref['verifier']['nfe']:.1f} NFE"
    print(head)
    print('   NFE that keeps the accuracy, in-sample (on problems ending correct / wrong), best b or cap; '
          + ('then cross-validated accuracy @ NFE' if not args.no_cv else ''))
    rec = {'path': str(rel), 'task': d['task'], 'N': d['N'], 'P': d['P'], 'decoder': args.decoder,
           'region': region, 'references': ref, 'signals': {}}
    fin = d['correct'][:, -1]
    for spec in args.signals.split(','):
      x, settled = signal(d, region, spec)
      row, srec = f'   {spec:16s}', {}
      cvs = []
      for kind in fams:
        fam = family(x, settled, kind)
        best = in_sample(fam, d['correct'])
        nfe, p, k = best
        nc = (k[fin] + 1).mean() if fin.any() else float('nan')
        nw = (k[~fin] + 1).mean() if (~fin).any() else float('nan')
        par = '' if kind == 'const' else f'{p:g}'
        row += f' | {kind} {nfe:6.1f} ({nc:5.1f}/{nw:5.1f}){"" if kind == "const" else " " + par:>4s}'
        srec[kind] = {'nfe': float(nfe), 'nfe_correct': float(nc), 'nfe_wrong': float(nw), 'param': float(p)}
        if not args.no_cv:
          a, n = cross_validated(fam, d['correct'])
          srec[kind].update(cv_acc=float(a), cv_nfe=float(n))
          cvs.append(f'{kind} {a:.3f}@{n:.1f}')
      print(row + ('   CV ' + ' '.join(cvs) if cvs else ''))
      rec['signals'][spec] = srec
    out.append(rec)
  if args.json:
    Path(args.json).write_text(json.dumps(out, indent=1))
    print(f'\nwrote {args.json}')


if __name__ == '__main__':
  main()
