#!/usr/bin/env python
"""Config sweep: the recordings and their queue (PLAN.md §7).

E1 (--part e1): the sweep of PLAN.md §7 without GSM8K (Pablo, 2026-11-29: Sudoku and Maze only,
  on this machine), 64 runs. Each records the first 8 problems of the evaluation set x 2 replicas
  (--replicas 2) with the lab's sampler, and 2 training first passes at about 40 of its passes
  (--probe-train 2):
    sudoku-hard  N = 64, 128, 256, 512   batch 64
    maze-hard    N = 32, 64, 128, 256    batch 16
  each at T = 0.1, 0.5, 1, 2 and sampling seeds 1 and 100.
E2 (--part e2): 8 runs, the response to t (--probe-time) at N = 128, seed 1, the four T, on the
  first 8 problems and 8 that the model failed once (PLAN.md §4).
E3 (--part e3): 24 runs, E2's runs (16 problems, N = 128, seed 1, the four T) with another clock
  (--time), decided after E2 (notebook 2026-11-29 23:30): eff, the clock matched to the state by
  E1's effective time (clocks.py), and the two ends, const1 (t = 1 at every pass) and
  lab1-const0.001 (pass 1 at t = 1, then t = 0.001). E2's own runs are the lab clock's baseline.
  The recordings go to data/e3/<model>/<tag>/; clocks.py must run first.

Order: Sudoku, then Maze (cheapest first); within a task by seed, T, N. A run is done when its
folder holds meta.json; an incomplete folder is moved aside (suffix .failed-<date>) before the
run is recorded again. The recordings go to data/recordings/<model>/<tag>/ (E1) and
data/time_response/<model>/<tag>/ (E2), git-ignored and outside raw_data/ (so not in the dashboard).

Usage (from the repo root):
  .venv/bin/python other_experiments/config_sweep/run_recordings.py                 # status of every run
  .venv/bin/python other_experiments/config_sweep/run_recordings.py --run --pilot   # the 3 pilot runs
  .venv/bin/python other_experiments/config_sweep/run_recordings.py --run --part e1 --only sudoku
  .venv/bin/python other_experiments/config_sweep/run_recordings.py --run           # E1 and E2 missing
  .venv/bin/python other_experiments/config_sweep/run_recordings.py --run --part e3 # E3, after clocks.py
To stop after the current run: touch other_experiments/config_sweep/STOP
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
DATA = HERE / 'data'
LOG = DATA / 'queue.log'
STOP = HERE / 'STOP'
RECORDER = ROOT / 'scripts' / 'record_trajectories.py'

TASKS = {   # model, N of E1, batch size, E2's extra problems (PLAN.md §4)
  'sudoku': dict(model='sudoku-hard', steps=(64, 128, 256, 512), batch_size=64,
                 e2_extra=(24, 39, 59, 95, 123, 174, 187, 197)),
  'maze': dict(model='maze-hard', steps=(32, 64, 128, 256), batch_size=16,
               e2_extra=(9, 35, 41, 48, 49, 51, 53, 55)),
}
ORDER = ('sudoku', 'maze')
TEMPERATURES = (0.1, 0.5, 1.0, 2.0)
SEEDS = (1, 100)
E1_PROBLEMS, E1_REPLICAS, E1_DRAWS = 8, 2, 2
E2_STEPS, E2_SEED = 128, 1
PILOT = {('e1', 'sudoku', 1, 1.0, 64), ('e1', 'maze', 1, 1.0, 32), ('e2', 'sudoku', 1, 1.0, 128)}
# Seconds per row and pass on the RTX 2060 (PLAN.md §8; the pilot of 2026-11-29 updates them), for estimates.
ROW_PASS_S = {'sudoku': 0.0045, 'maze': 0.0125}
STARTUP_S = 10


class Run:
  def __init__(self, part, task, seed, temperature, steps):
    self.part, self.task, self.seed, self.temperature, self.steps = part, task, seed, temperature, steps
    p = TASKS[task]
    self.model, self.batch_size = p['model'], p['batch_size']
    if part == 'e1':
      self.tag = f'steps{steps}_T{temperature:g}_n{E1_PROBLEMS}x{E1_REPLICAS}_bs{self.batch_size}_seed{seed}'
      self.folder = DATA / 'recordings' / self.model / self.tag
      self.args = ['--num-examples', str(E1_PROBLEMS), '--replicas', str(E1_REPLICAS),
                   '--probe-train', str(E1_DRAWS)]
    else:
      problems = list(range(8)) + list(p['e2_extra'])
      self.tag = f'steps{steps}_T{temperature:g}_n{len(problems)}_bs{self.batch_size}_seed{seed}'
      self.folder = DATA / 'time_response' / self.model / self.tag
      self.args = ['--problems', ','.join(map(str, problems)), '--probe-time']

  @property
  def key(self):
    return (self.part, self.task, self.seed, self.temperature, self.steps)

  def command(self):
    return [sys.executable, str(RECORDER), self.model, *self.args, '--steps', str(self.steps),
            '--temperature', repr(float(self.temperature)), '--batch-size', str(self.batch_size),
            '--seed', str(self.seed), '--out-dir', str(self.folder)]

  def estimate_s(self):
    per = ROW_PASS_S[self.task]
    if self.part == 'e1':
      rows = E1_PROBLEMS * E1_REPLICAS
      return per * rows * (self.steps + 40) + STARTUP_S
    return per * 16 * (self.steps + 13 * 32 + 8) + STARTUP_S

  def status(self):
    if (self.folder / 'meta.json').is_file():
      return 'done'
    return 'incomplete' if self.folder.exists() else 'pending'


E3_CLOCKS = ('eff', 'const1', 'lab1-const0.001')   # decided after E2 (notebook): PLAN.md §5


class E3Run(Run):
  """E3: an E2 run's sampler (same 16 problems, N = 128, T, seed 1, batch) with another clock."""

  def __init__(self, task, temperature, clock):
    super().__init__('e2', task, E2_SEED, temperature, E2_STEPS)
    self.part, self.clock = 'e3', clock
    p = TASKS[task]
    problems = list(range(8)) + list(p['e2_extra'])
    self.tag = (f'steps{E2_STEPS}_T{temperature:g}_n{len(problems)}_bs{self.batch_size}_seed{E2_SEED}'
                f'_time-{clock}')
    self.folder = DATA / 'e3' / self.model / self.tag
    spec = f'@{DATA / "clocks" / f"{task}_T{temperature:g}_{clock}.json"}' if clock == 'eff' else clock
    self.args = ['--problems', ','.join(map(str, problems)), '--time', spec]

  @property
  def key(self):
    return ('e3', self.task, self.seed, self.temperature, self.steps, self.clock)

  def estimate_s(self):
    return ROW_PASS_S[self.task] * 16 * self.steps + STARTUP_S

def queue(parts, only):
  runs = []
  for task in ORDER:
    if only and task not in only:
      continue
    if 'e1' in parts:
      for seed in SEEDS:
        for temperature in TEMPERATURES:
          for steps in TASKS[task]['steps']:
            runs.append(Run('e1', task, seed, temperature, steps))
    if 'e2' in parts:
      for temperature in TEMPERATURES:
        runs.append(Run('e2', task, E2_SEED, temperature, E2_STEPS))
    if 'e3' in parts:
      for temperature in TEMPERATURES:
        for clock in E3_CLOCKS:
          runs.append(E3Run(task, temperature, clock))
  return runs


def gpu_busy(min_mib=500):
  """Processes holding at least min_mib of GPU memory (the desktop's own take about 200 MiB each)."""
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
  DATA.mkdir(parents=True, exist_ok=True)
  with open(LOG, 'a') as f:
    f.write(line + '\n')


def summary(meta):
  n = meta['num_problems']
  acc = round(meta['accuracy_final'] * n)
  extra = ''
  if 'probe_train' in meta:
    pt = meta['probe_train']
    extra = (f", {len(pt['probed_passes'])} probed passes, sigma dev {pt['sigma_check']['max_abs_dev']:.0e}, "
             f"carry dev {pt['carry_check']['max_rel_dev']:.1e}")
  if 'probe_time' in meta:
    extra = f", own-time check {meta['probe_time']['own_time_check']['all_bit_identical']}"
  return f"{acc}/{n} rows correct at pass {meta['steps']}{extra}"


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('--run', action='store_true', help='record the pending runs, in order')
  ap.add_argument('--part', default='e1,e2', help='comma-separated parts: e1, e2, e3 (default e1,e2)')
  ap.add_argument('--only', default='', help='comma-separated tasks: sudoku, maze')
  ap.add_argument('--pilot', action='store_true', help='only the three pilot runs (PLAN.md §13, step 2)')
  args = ap.parse_args()
  parts = set(filter(None, args.part.split(',')))
  if not parts <= {'e1', 'e2', 'e3'}:
    raise SystemExit('--part: e1, e2 and/or e3')
  if 'e3' in parts:
    missing = [r for r in queue({'e3'}, set()) if r.clock == 'eff' and not Path(r.args[-1][1:]).is_file()]
    if missing:
      raise SystemExit(f'--part e3: no clock file {missing[0].args[-1][1:]}; run clocks.py first')
  runs = queue(parts, set(filter(None, args.only.split(','))))
  if args.pilot:
    runs = [r for r in runs if r.key in PILOT]
  left = 0.0
  for r in runs:
    st = r.status()
    if st == 'done':
      meta = json.loads((r.folder / 'meta.json').read_text())
      extra = f"{summary(meta)}, {meta['duration_s'] / 60:.1f} min"
    else:
      left += r.estimate_s()
      extra = f'about {r.estimate_s() / 60:.1f} min'
    print(f'  {st:10s} {r.part} {r.folder.relative_to(HERE)}  ({extra})')
  print(f'{len(runs)} runs, {sum(r.status() == "done" for r in runs)} done; pending: about {left / 60:.0f} min of GPU')
  if not args.run:
    return
  busy = gpu_busy()
  if busy:
    raise SystemExit(f'the GPU is in use by another process ({busy}); only one run fits on 6 GB')
  for r in runs:
    if STOP.exists():
      log(f'STOP file found: stopping before {r.part} {r.tag} ({r.model})')
      STOP.unlink()
      return
    st = r.status()
    if st == 'done':
      continue
    if st == 'incomplete':
      aside = r.folder.with_name(r.folder.name + f'.failed-{datetime.datetime.now():%Y%m%d-%H%M%S}')
      shutil.move(str(r.folder), str(aside))
      log(f'moved an incomplete recording aside: {aside.relative_to(ROOT)}')
    r.folder.parent.mkdir(parents=True, exist_ok=True)
    log(f'start {r.part} {r.model} {r.tag} (about {r.estimate_s() / 60:.1f} min)')
    tick = time.time()
    res = subprocess.run(r.command(), cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or r.status() != 'done':
      log(f'FAILED {r.part} {r.model} {r.tag} (exit {res.returncode}); see {r.folder.relative_to(ROOT)}/run.log')
      raise SystemExit(1)
    meta = json.loads((r.folder / 'meta.json').read_text())
    log(f'done {r.part} {r.model} {r.tag} in {(time.time() - tick) / 60:.1f} min: {summary(meta)}')
  log('queue finished')


if __name__ == '__main__':
  main()
