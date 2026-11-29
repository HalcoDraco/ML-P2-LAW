#!/usr/bin/env python
"""Settle detection: the split of each task and its recordings (made 2026-11-19 and 20, for the
held-out stopping study, which this folder held as heldout_stopping/ until 2026-11-24).

Each task's whole evaluation set is split once, at random, into two halves: A, on which the
threshold of a stopping rule is chosen, and B, on which it is tested (settle_detection.ipynb).
Both halves are recorded with scripts/record_trajectories.py at the same settings, in chunks:
each chunk is one recording of the next `chunk` problems of its half, with its own seed. The
recordings go to data/<model>/<half><k>_.../ next to this file, which git ignores; they are
not in raw_data/, so the dashboard does not show them. The chunks run in rounds (round k:
chunk k of A and of B for every task), so the recorded parts of A and B stay the same size
whenever the queue stops.

The split: perm = numpy.random.default_rng(PERM_SEED).permutation(size), A = perm[:ceil(size/2)],
B = perm[ceil(size/2):], kept in permutation order; chunk k of a half is its problems
k*chunk .. (k+1)*chunk - 1. It is written once to splits.json, which is in git, and checked
against a regeneration on every call.

Usage (from the repo root):
  .venv/bin/python experiments_pablo/learned_detection/old/settle_detection/run_recordings.py          # the queue and its status
  .venv/bin/python experiments_pablo/learned_detection/old/settle_detection/run_recordings.py --run    # record what is missing
  ... --run --rounds 2 --only sudoku,maze
To stop after the current chunk: touch experiments_pablo/learned_detection/old/settle_detection/data/STOP
"""
import argparse
import datetime
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'models.toml').is_file())  # the repo root
DATA = HERE / 'data'
SPLITS = HERE / 'splits.json'
RECORDER = ROOT / 'scripts' / 'record_trajectories.py'
PERM_SEED = 20261119
SEED_BASE = {'A': 100, 'B': 200}  # chunk k of half A is recorded with seed 100 + k, of B with 200 + k
ORDER = ('sudoku', 'maze', 'gsm8k')
PLAN = {  # size = the whole evaluation set; chunks = chunks recorded per half
  'sudoku': dict(model='sudoku-hard', size=2000, steps=512, temperature=1.0, batch_size=64, chunk=250, chunks=4,
                 what='hard Sudoku validation puzzles of the lab (scripts/sudoku_data.py)'),
  'maze': dict(model='maze-hard', size=1000, steps=512, temperature=1.0, batch_size=16, chunk=125, chunks=4,
               what='Maze-Hard 20x20 validation mazes of the lab (scripts/maze_data.py)'),
  'gsm8k': dict(model='gsm8k-ft50k', size=1319, steps=256, temperature=0.1, batch_size=4, chunk=64, chunks=4,
                what='GSM8K test problems (github/law/data/gsm8k_test.json)'),
}
# GPU stage per problem and step, measured on the RTX 2060 (AGENT_DOCUMENTATION.md §4.6), plus
# about 30 s per recording for loading and scoring: for the time estimates only.
SECONDS_PER_PROBLEM_STEP = {'gsm8k': 0.157, 'sudoku': 0.0052, 'maze': 0.015}


def make_splits():
  out = {'what': ('Random split of each evaluation set into halves A (choose the stopping threshold) and '
                  'B (test it); see run_recordings.py'),
         'permutation': f'numpy.random.default_rng({PERM_SEED}).permutation(size); A = perm[:ceil(size/2)], '
                        'B = the rest, in permutation order',
         'permutation_seed': PERM_SEED, 'seeds': 'chunk k of A: seed 100 + k; of B: seed 200 + k',
         'tasks': {}}
  for task in ORDER:
    p = PLAN[task]
    perm = np.random.default_rng(PERM_SEED).permutation(p['size'])
    half = math.ceil(p['size'] / 2)
    out['tasks'][task] = {**{k: v for k, v in p.items()}, 'A': perm[:half].tolist(), 'B': perm[half:].tolist()}
  return out


def load_splits():
  fresh = make_splits()
  if not SPLITS.exists():
    SPLITS.write_text(json.dumps(fresh, indent=1) + '\n')
    print(f'wrote {SPLITS.relative_to(ROOT)}')
  saved = json.loads(SPLITS.read_text())
  for task in ORDER:
    for half in 'AB':
      if saved['tasks'][task][half] != fresh['tasks'][task][half]:
        raise SystemExit(f'{SPLITS}: the {task} half {half} differs from its regeneration')
  return saved


def chunks(splits, only=None, rounds=None):
  """The queue: (task, half, k, ids, seed, out) in recording order."""
  queue = []
  n_rounds = max(PLAN[t]['chunks'] for t in ORDER)
  for k in range(n_rounds if rounds is None else min(rounds, n_rounds)):
    for task in ORDER:
      p = PLAN[task]
      if (only and task not in only) or k >= p['chunks']:
        continue
      for half in 'AB':
        ids = splits['tasks'][task][half][k * p['chunk']:(k + 1) * p['chunk']]
        if not ids:
          continue
        seed = SEED_BASE[half] + k
        name = (f"{half}{k}_steps{p['steps']}_T{p['temperature']:g}_n{len(ids)}_bs{p['batch_size']}"
                f'_seed{seed}')
        queue.append((task, half, k, ids, seed, DATA / p['model'] / name))
  return queue


def estimate_s(task, n):
  return SECONDS_PER_PROBLEM_STEP[task] * n * PLAN[task]['steps'] + 30


def status(out):
  if (out / 'meta.json').is_file():
    return 'done'
  return 'incomplete' if out.exists() else 'pending'


def gpu_busy(min_mib=500):
  """Processes holding at least min_mib of GPU memory (the desktop's own take about 100 MiB)."""
  try:
    res = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout
  except (OSError, subprocess.CalledProcessError):
    return None
  big = [line.strip() for line in res.splitlines() if line.strip() and int(line.split(',')[1]) >= min_mib]
  return '; '.join(f'pid {b.split(",")[0]}, {b.split(",")[1].strip()} MiB' for b in big) or None


def log(msg):
  DATA.mkdir(parents=True, exist_ok=True)
  line = f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
  print(line, flush=True)
  with open(DATA / 'queue.log', 'a') as f:
    f.write(line + '\n')


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('--run', action='store_true', help='record the pending chunks, in order')
  ap.add_argument('--rounds', type=int, help='only the first R rounds')
  ap.add_argument('--only', default='', help='comma-separated tasks (sudoku, maze, gsm8k)')
  args = ap.parse_args()
  only = set(filter(None, args.only.split(',')))
  splits = load_splits()
  queue = chunks(splits, only, args.rounds)
  left = 0.0
  for task, half, k, ids, seed, out in queue:
    st = status(out)
    extra = ''
    if st == 'done':
      meta = json.loads((out / 'meta.json').read_text())
      extra = f"{round(meta['accuracy_final'] * meta['num_problems'])}/{meta['num_problems']} correct, {meta['duration_s'] / 60:.1f} min"
    else:
      left += estimate_s(task, len(ids))
      extra = f'about {estimate_s(task, len(ids)) / 60:.0f} min'
    print(f'  {st:10s} {out.relative_to(HERE)}  ({len(ids)} problems; {extra})')
  print(f'pending: about {left / 3600:.1f} h of GPU')
  if not args.run:
    return
  busy = gpu_busy()
  if busy:
    raise SystemExit(f'the GPU is in use by another process ({busy}); only one run fits on 6 GB')
  for task, half, k, ids, seed, out in queue:
    if (DATA / 'STOP').exists():
      log(f'STOP file found: stopping before {out.relative_to(HERE)}')
      (DATA / 'STOP').unlink()
      return
    st = status(out)
    if st == 'done':
      continue
    if st == 'incomplete':
      aside = out.with_name(out.name + f'.failed-{datetime.datetime.now():%Y%m%d-%H%M%S}')
      shutil.move(str(out), str(aside))
      log(f'moved an incomplete recording aside: {aside.relative_to(HERE)}')
    p = PLAN[task]
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(RECORDER), p['model'], '--problems', ','.join(map(str, ids)),
           '--steps', str(p['steps']), '--temperature', repr(float(p['temperature'])),
           '--batch-size', str(p['batch_size']), '--seed', str(seed), '--out-dir', str(out)]
    log(f'start {out.relative_to(HERE)} ({len(ids)} problems, about {estimate_s(task, len(ids)) / 60:.0f} min)')
    tick = time.time()
    res = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or status(out) != 'done':
      log(f'FAILED {out.relative_to(HERE)} (exit {res.returncode}); see its run.log')
      raise SystemExit(1)
    meta = json.loads((out / 'meta.json').read_text())
    log(f"done {out.relative_to(HERE)} in {(time.time() - tick) / 60:.1f} min: "
        f"{round(meta['accuracy_final'] * meta['num_problems'])}/{meta['num_problems']} correct at the last step")
  log('queue finished')


if __name__ == '__main__':
  main()
