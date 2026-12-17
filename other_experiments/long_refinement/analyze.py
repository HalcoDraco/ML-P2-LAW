#!/usr/bin/env python
"""Long refinement: does further refinement change the correctness? Tables from the recordings.

For each task, test and decoder (eta_raw = the sampled decode the lab uses; argmax), from the
recordings that run_recordings.py lists (raw_data/, 16 problems x 2048 passes):
  - accuracy at passes 1, M/4, M/2, M, 2M (where it exists), 1024 and 2048, with M = the context
    length (180 Sudoku, 800 Maze, 512 GSM8K): the default N of the lab's scripts, and the pass
    where test 2 leaves the lab's grid for t = 0;
  - after pass M: the problems whose correctness at pass 2048 differs from pass M (gained, lost),
    the problems that change at least once, the flips per problem, and the accuracy range;
  - the settling pass: from which pass a problem's correctness stays as at pass 2048 (median and
    max over the problems, and how many settle after M);
  - how much the prediction still moves: mean TV between consecutive passes and the share of
    generated slots whose top-1 token changes, averaged over passes M+1..2048 (and 2..M).
Usage (from the repo root): .venv/bin/python other_experiments/long_refinement/analyze.py [--json out.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_recordings as rr  # noqa: E402

DECODERS = {'sample': 'eta_raw', 'argmax': 'argmax'}


def settle_pass(c):
  """Per problem, the first pass s (1-based) from which correctness equals its value at the
  last pass for every later pass."""
  S = c.shape[1]
  differs = c != c[:, -1:]
  last_diff = np.where(differs.any(1), S - 1 - np.argmax(differs[:, ::-1], axis=1), -1)
  return last_diff + 2   # the pass after the last differing one (1-based); 1 if never differs


def flips_after(c, m):
  """Correctness changes between consecutive passes m..S (1-based passes m and m+1 onwards)."""
  return (np.diff(c[:, m - 1:].astype(int), axis=1) != 0).sum(1)


def motion(d, lo, hi):
  """Mean TV to the previous pass, and the share of generated slots whose top-1 token changes,
  over passes lo..hi (1-based, lo >= 2)."""
  with np.load(d / 'metrics.npz') as z:
    mask = z['gen_mask']
    tv = z['tv_prev'][:, lo - 1:hi]
    top = z['top1_id']
    ch = top[:, lo - 1:hi] != top[:, lo - 2:hi - 1]
  m = np.broadcast_to(mask[:, None, :], tv.shape)
  return float(np.nanmean(np.where(m, tv, np.nan))), float(ch[m].mean())


def analyze(task, test, spec, d):
  meta = json.loads((d / 'meta.json').read_text())
  with np.load(d / 'metrics.npz') as z:
    corr = {k: z[f'correct_{k}'].astype(bool) for k in DECODERS}
    t = z['t']
  P, S = corr['sample'].shape
  M = rr.PLAN[task]['context']
  passes = sorted({1, M // 4, M // 2, M, 2 * M, 1024, S} & set(range(1, S + 1)))
  rec = {'task': task, 'test': test, 'time': spec, 'path': str(d.relative_to(rr.ROOT)), 'P': P, 'S': S, 'M': M,
         't_at': {s: float(t[s - 1]) for s in (1, M, M + 1, S) if s <= S},
         'state_check': meta['state_check']['max_rel_dev'], 'duration_min': round(meta['duration_s'] / 60, 1),
         'decoders': {}}
  for k, c in corr.items():
    acc = c.mean(0)
    fl = flips_after(c, M)
    st = settle_pass(c)
    rec['decoders'][k] = {
      'correct_at': {s: int(c[:, s - 1].sum()) for s in passes},
      'ever_correct': int(c.any(1).sum()), 'ever_correct_after_M': int(c[:, M:].any(1).sum()),
      'gained_M_to_end': int((~c[:, M - 1] & c[:, -1]).sum()), 'lost_M_to_end': int((c[:, M - 1] & ~c[:, -1]).sum()),
      'changed_after_M': int((fl > 0).sum()), 'flips_after_M_total': int(fl.sum()), 'flips_after_M_max': int(fl.max()),
      'acc_range_after_M': [int(round(acc[M:].min() * P)), int(round(acc[M:].max() * P))],
      'settle_median': float(np.median(st)), 'settle_max': int(st.max()), 'settle_after_M': int((st > M).sum()),
    }
  rec['motion'] = {'passes_2_to_M': motion(d, 2, M), 'passes_after_M': motion(d, M + 1, S)}
  return rec


def show(r):
  print(f"\n== test {r['test']} {r['task']} --time {r['time']}  ({r['P']} problems, {r['S']} passes, M = {r['M']}; "
        f"t at pass 1, M, M+1, {r['S']}: {', '.join(f'{v:.4g}' for v in r['t_at'].values())}; "
        f"state check {r['state_check']:.1e}; {r['duration_min']} min)  {r['path']}")
  for k, v in r['decoders'].items():
    ca = ' '.join(f's={s}: {n}' for s, n in v['correct_at'].items())
    print(f"   {DECODERS[k]:7s} correct at {ca}  (of {r['P']}; ever correct {v['ever_correct']})")
    print(f"           after M: pass M -> {r['S']}: +{v['gained_M_to_end']} -{v['lost_M_to_end']}; "
          f"{v['changed_after_M']} problems change ({v['flips_after_M_total']} flips, at most {v['flips_after_M_max']} in one); "
          f"accuracy between {v['acc_range_after_M'][0]} and {v['acc_range_after_M'][1]}; settled from pass "
          f"median {v['settle_median']:.0f}, max {v['settle_max']}, {v['settle_after_M']} after M")
  (tv1, ch1), (tv2, ch2) = r['motion']['passes_2_to_M'], r['motion']['passes_after_M']
  print(f"   motion: mean TV to the previous pass {tv1:.2e} (passes 2..M), {tv2:.2e} (after M); "
        f"top-1 changes {100 * ch1:.3f}% / {100 * ch2:.3f}% of slots per pass")


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('--json', help='also write every number to this file')
  args = ap.parse_args()
  out = []
  for task, test, spec, parent, prefix in rr.queue():
    st, d = rr.status(parent, prefix)
    if st != 'done':
      print(f'\n== test {test} {task} --time {spec}: {st}')
      continue
    r = analyze(task, test, spec, d)
    show(r)
    out.append(r)
  if args.json:
    Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
  main()
