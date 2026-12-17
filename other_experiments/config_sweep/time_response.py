#!/usr/bin/env python
"""Config sweep, E2: the response to t (PLAN.md §4). No GPU.

  derive [REC ...]  the measures of each E2 recording (default: every one in data/time_response/)
                    -> data/derived_e2/<model>/<tag>.npz
  aggregate         macro-averages over T (one per task) and over the tasks -> data/aggregates_e2.npz

For input u (kind Z, Ctr, C or H at its level) given at time t', with q its weights, x the answer
and y' the output's top token, over the slots of a region (all generated slots, or the content
slots: Sudoku's blank cells, Maze's open cells), pooled over the problems (counts summed):
  keep      #{input correct, output correct} / #{input correct}   (1 - keep is the damage)
  repair    #{input wrong, output correct} / #{input wrong}       (NaN without wrong slots)
  share     #{output correct} / #slots; the best t' maximizes it over the 12 times of the grid
  change    mean JS(p_hat', q) (nats) and mean ||p_hat' E - u|| / D_E
  entropy   mean entropy of the output (nats)
Input correct: argmax q = x (the token itself for Z and H). The per-problem values are stored too.
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
RECORDINGS = DATA / 'time_response'
DERIVED = DATA / 'derived_e2'
AGGREGATES = DATA / 'aggregates_e2.npz'
TASK_OF = {'sudoku-hard': 'sudoku', 'maze-hard': 'maze'}
REGIONS = ('all', 'content')
MEASURES = ('keep', 'repair', 'share', 'change_js', 'change_vec', 'entropy')


def content_mask(task, puzzle):
  if task == 'sudoku':
    sep = np.zeros(puzzle.shape, bool)
    sep[:, [10 * r + 9 for r in range(8)]] = True
    return (puzzle == 0) & ~sep
  return puzzle == 2


def derive(rec):
  rec = Path(rec)
  meta = json.load(open(rec / 'meta.json'))
  task = TASK_OF[meta['model']]
  a = np.load(rec / 'probe_time.npz')
  probs = [json.loads(line) for line in open(rec / 'problems.jsonl')]
  x = a['answer'].astype(np.int64)                                  # (P, J)
  puzzle = np.array([p['puzzle_tokens'] for p in probs])
  if not (np.array([p['solution_tokens'] for p in probs]) == x).all():
    raise SystemExit(f'{rec}: the probe answer differs from problems.jsonl solution_tokens')
  masks = {'all': np.ones(x.shape, bool), 'content': content_mask(task, puzzle)}
  m = np.load(rec / 'metrics.npz')
  out = {'task': task, 'model': meta['model'], 'T': meta['temperature'], 'seed': meta['seed'], 'N': meta['steps'],
         'kind': a['kind'], 'level': a['level'], 'own_time': a['own_time'], 't_prime': a['t_prime'],
         'times': np.array(meta['probe_time']['times']), 'dataset_index': a['dataset_index'],
         'final_correct_argmax': m['correct_argmax'][:, -1], 'final_correct_sample': m['correct_sample'][:, -1]}
  c_in = a['input_id'] == x[None]                                    # (n, P, J)
  c_out = a['out_top1'] == x[None, None]                             # (n, n_t, P, J)
  n_grid = len(out['times'])
  for region, M in masks.items():
    w = M[None, None].astype(np.float64)
    cin = c_in[:, None] & M[None, None]
    win = ~c_in[:, None] & M[None, None]
    kept = (cin & c_out).sum(-1)                                     # (n, n_t, P)
    fixed = (win & c_out).sum(-1)
    n_in, n_wrong = cin.sum(-1), win.sum(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
      per = {'keep': kept / n_in, 'repair': fixed / n_wrong,
             'share': (c_out * w).sum(-1) / w.sum(-1),
             'change_js': (a['change_js'] * w).sum(-1) / w.sum(-1),
             'change_vec': (a['change_vec'] * w).sum(-1) / w.sum(-1),
             'entropy': (a['out_entropy'] * w).sum(-1) / w.sum(-1)}
      pooled = {'keep': kept.sum(-1) / n_in.sum(-1), 'repair': fixed.sum(-1) / n_wrong.sum(-1),
                'share': per['share'].mean(-1), 'change_js': per['change_js'].mean(-1),
                'change_vec': per['change_vec'].mean(-1), 'entropy': per['entropy'].mean(-1)}
    for key in MEASURES:
      out[f'{key}_{region}'] = pooled[key]                           # (n, n_t)
      out[f'{key}_{region}_per_problem'] = per[key]                   # (n, n_t, P)
    out[f'input_share_{region}'] = (c_in & M[None]).sum(-1).sum(-1) / M.sum()          # (n,)
    out[f'input_share_{region}_per_problem'] = (c_in & M[None]).sum(-1) / M.sum(-1)    # (n, P)
    out[f'input_wrong_{region}'] = n_wrong[:, 0].sum(-1)                               # (n,) slots
    share = pooled['share'][:, :n_grid]
    out[f'best_t_{region}'] = out['times'][np.nanargmax(share, axis=1)]                # (n,)
    out[f'best_share_{region}'] = np.nanmax(share, axis=1)
  target = DERIVED / meta['model'] / f'{rec.name}.npz'
  target.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(target, **{k: np.asarray(v) for k, v in out.items()})
  return target


def load_derived():
  runs = {}
  for path in sorted(DERIVED.glob('*/*.npz')):
    d = dict(np.load(path))
    runs[(str(d['task']), float(d['T']))] = d
  return runs


def matched_pairs(d, region, tol=0.02):
  """(i_Z, i_C) pairs of a run: a token input Z(s) and a sampler state C(k) whose shares correct
  differ by less than tol (2 points), each C(k) with its closest Z(s)."""
  share, kind = d[f'input_share_{region}'], d['kind']
  zs, cs = np.flatnonzero(kind == 'Z'), np.flatnonzero(kind == 'C')
  pairs = []
  for ic in cs:
    iz = zs[np.argmin(np.abs(share[zs] - share[ic]))]
    if abs(share[iz] - share[ic]) < tol:
      pairs.append((int(iz), int(ic)))
  return pairs


def aggregate():
  runs = load_derived()
  if not runs:
    raise SystemExit(f'no derived E2 runs in {DERIVED}')
  store = {}
  for region in REGIONS:
    for key in MEASURES + ('best_t', 'input_share'):
      name = f'{key}_{region}'
      by_task = {}
      for (task, T), d in runs.items():
        by_task.setdefault(task, []).append(d[name])
      for task, vals in by_task.items():
        store[f'{name}|task|{task}|mean'] = np.nanmean(vals, 0)
        store[f'{name}|task|{task}|children'] = np.array(vals)
      if len(by_task) > 1:
        task_means = [np.nanmean(v, 0) for v in by_task.values()]
        store[f'{name}|all|mean'] = np.nanmean(task_means, 0)
  store['index_json'] = np.array(json.dumps({'runs': [list(k) for k in runs]}))
  np.savez_compressed(AGGREGATES, **store)
  print(f'wrote {AGGREGATES.relative_to(ROOT)}: {len(runs)} runs, {len(store)} arrays')


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('what', choices=('derive', 'aggregate'))
  ap.add_argument('recordings', nargs='*')
  args = ap.parse_args()
  if args.what == 'derive':
    recs = [Path(r) for r in args.recordings] or sorted(p.parent for p in RECORDINGS.glob('*/*/meta.json'))
    for rec in recs:
      print(f'{rec.name} -> {derive(rec).relative_to(ROOT)}')
  else:
    aggregate()


if __name__ == '__main__':
  main()
