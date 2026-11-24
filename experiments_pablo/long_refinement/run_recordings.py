#!/usr/bin/env python
"""Long refinement: does further refinement change the correctness? The recordings and their queue.

Pablo's three tests (2026-11-23), on the first 16 problems of each task, N = 2048 passes, with
the settings of the held-out study (GSM8K T = 0.1; Sudoku and Maze T = 1), seed 1 and the
default batch sizes:
  1  lab           the lab's time grid over all 2048 passes (t = 1 down to about 1/2048)
  2  lab<M>-const0 the lab's grid of an M-step run, M = the context length (prompt included:
                   180 Sudoku, 800 Maze, 512 GSM8K), then t = 0 for passes M+1..2048 (until
                   2026-11-24 it was lab<M>-const1, t = 1 after the full run: a mistake in the
                   request, corrected by Pablo; those two recordings were deleted)
  3  const1        t = 1 at every pass
(scripts/record_trajectories.py --time; NOTATION.md §3, "Variants of the time conditioning").
The recordings go to raw_data/<model>/ with the recorder's default tags, so the dashboard shows
them. A test is done when a folder of its tag (any date) holds a meta.json; an incomplete one
is moved aside (suffix .failed-<date>) before it is recorded again.

Usage (from the repo root):
  .venv/bin/python experiments_pablo/long_refinement/run_recordings.py          # the queue and its status
  .venv/bin/python experiments_pablo/long_refinement/run_recordings.py --run    # record what is missing
  ... --run --only sudoku,maze --tests 1,3
To stop after the current recording: touch experiments_pablo/long_refinement/STOP
"""
import argparse
import datetime
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / 'raw_data'
RECORDER = ROOT / 'scripts' / 'record_trajectories.py'
LOG = HERE / 'queue.log'   # git-ignored
STOP = HERE / 'STOP'
STEPS, N_PROBLEMS, SEED = 2048, 16, 1
ORDER = ('sudoku', 'maze', 'gsm8k')
PLAN = {  # context = generated sequence length, prompt included: M of test 2
  'sudoku': dict(model='sudoku-hard', temperature=1.0, batch_size=64, context=180),
  'maze': dict(model='maze-hard', temperature=1.0, batch_size=16, context=800),
  'gsm8k': dict(model='gsm8k-ft50k', temperature=0.1, batch_size=4, context=512),
}
TESTS = {1: lambda p: 'lab', 2: lambda p: f"lab{p['context']}-const0", 3: lambda p: 'const1'}
# Recorder GPU stage per problem and step on the RTX 2060 (held-out study), for estimates only.
SECONDS_PER_PROBLEM_STEP = {'gsm8k': 0.157, 'sudoku': 0.0052, 'maze': 0.015}


def queue(only=None, tests=None):
  out = []
  for task in ORDER:
    if only and task not in only:
      continue
    p = PLAN[task]
    for test, spec in TESTS.items():
      if tests and test not in tests:
        continue
      time_spec = spec(p)
      prefix = (f"steps{STEPS}_T{p['temperature']:g}_n{N_PROBLEMS}_bs{p['batch_size']}_seed{SEED}"
                + ('' if time_spec == 'lab' else f'_time-{time_spec}') + '_2')   # _<date>
      out.append((task, test, time_spec, RAW / p['model'], prefix))
  return out


def folders(parent, prefix):
  return sorted(d for d in parent.glob(prefix + '*') if d.is_dir() and '.failed-' not in d.name)


def status(parent, prefix):
  found = folders(parent, prefix)
  done = [d for d in found if (d / 'meta.json').is_file()]
  if done:
    return 'done', done[-1]
  return ('incomplete', found[-1]) if found else ('pending', None)


def estimate_s(task):
  return SECONDS_PER_PROBLEM_STEP[task] * N_PROBLEMS * STEPS + 60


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
  line = f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
  print(line, flush=True)
  with open(LOG, 'a') as f:
    f.write(line + '\n')


def summary(meta):
  n = meta['num_problems']
  acc = meta['accuracy_per_step_sample']
  m = meta.get('time_lab_passes') or 0
  at_m = f", {round(acc[m - 1] * n)}/{n} at pass {m}" if 0 < m < len(acc) else ''
  return f"{round(meta['accuracy_final'] * n)}/{n} correct at pass {meta['steps']}{at_m}"


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('--run', action='store_true', help='record the pending tests, in order')
  ap.add_argument('--only', default='', help='comma-separated tasks (sudoku, maze, gsm8k)')
  ap.add_argument('--tests', default='', help='comma-separated tests (1, 2, 3)')
  args = ap.parse_args()
  only = set(filter(None, args.only.split(',')))
  tests = {int(t) for t in args.tests.split(',') if t}
  q = queue(only, tests)
  left = 0.0
  for task, test, time_spec, parent, prefix in q:
    st, d = status(parent, prefix)
    if st == 'done':
      meta = json.loads((d / 'meta.json').read_text())
      extra = f"{summary(meta)}, {meta['duration_s'] / 60:.1f} min"
    else:
      left += estimate_s(task)
      extra = f'about {estimate_s(task) / 60:.0f} min'
    shown = d.relative_to(ROOT) if d else (parent / prefix).relative_to(ROOT)
    print(f'  {st:10s} test {test} {task:6s} --time {time_spec:15s} {shown}  ({extra})')
  print(f'pending: about {left / 3600:.1f} h of GPU')
  if not args.run:
    return
  busy = gpu_busy()
  if busy:
    raise SystemExit(f'the GPU is in use by another process ({busy}); only one run fits on 6 GB')
  for task, test, time_spec, parent, prefix in q:
    if STOP.exists():
      log(f'STOP file found: stopping before test {test} {task}')
      STOP.unlink()
      return
    st, d = status(parent, prefix)
    if st == 'done':
      continue
    if st == 'incomplete':
      aside = d.with_name(d.name + f'.failed-{datetime.datetime.now():%Y%m%d-%H%M%S}')
      shutil.move(str(d), str(aside))
      log(f'moved an incomplete recording aside: {aside.relative_to(ROOT)}')
    p = PLAN[task]
    cmd = [sys.executable, str(RECORDER), p['model'], '--num-examples', str(N_PROBLEMS),
           '--steps', str(STEPS), '--temperature', repr(float(p['temperature'])),
           '--batch-size', str(p['batch_size']), '--seed', str(SEED), '--time', time_spec]
    log(f'start test {test} {task} --time {time_spec} (about {estimate_s(task) / 60:.0f} min)')
    tick = time.time()
    res = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    st, d = status(parent, prefix)
    if res.returncode != 0 or st != 'done':
      log(f'FAILED test {test} {task} (exit {res.returncode}); see the run.log of '
          f'{d.relative_to(ROOT) if d else prefix}')
      raise SystemExit(1)
    meta = json.loads((d / 'meta.json').read_text())
    log(f'done test {test} {task} in {(time.time() - tick) / 60:.1f} min: {summary(meta)} '
        f'-> {d.relative_to(ROOT)}')
  log('queue finished')


if __name__ == '__main__':
  main()
