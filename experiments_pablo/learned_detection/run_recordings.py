#!/usr/bin/env python
"""Learned detection: every recording of the study, and the queue that makes them (PLAN.md §2).

The study needs recordings of three kinds, all made on one kind of GPU (the A100s of sciCORE,
AGENT_DOCUMENTATION.md §10), so that no comparison mixes machines:
  phase 1   the halves A and B of each task at its base setting, the problems and seeds of the
            settle-detection study (old/settle_detection/splits.json; chunk k of A has seed 100 + k,
            of B 200 + k): 4 + 4 chunks per task, 24 recordings. The study's own recordings of them
            (old/settle_detection/data/, RTX 2060, 2026-11-20) stay where they are, unused here.
  phase 2   the grid of N and T (PLAN.md §2.2) on some chunks of the halves, with the chunk's seed:
            Sudoku and Maze 10 settings x chunks A0, B0; GSM8K 4 settings x A0, A1, B0, B1; 56.
  seed2     optional (PLAN.md §2.2, restart policy): half B again at the base setting with seed
            300 + k; 12 recordings.
They go to data/recordings/<model>/<chunk>_steps<N>_T<T>_n<P>_bs<b>_seed<s>/ (git-ignored, not in
raw_data/, so not in the dashboard). Every recording of a task uses the same batch size, one chunk per
batch, so a chunk starts from the same random tokens z at every N and T: the sampler draws z and the
final decode's noise from the global stream, the same amount whatever N and T.

The queue runs on any number of GPUs, with several recordings per GPU at once (--per-gpu), so that
one recording's CPU work (loading, GSM8K's sandbox scoring, writing its files) overlaps another's GPU
work. It starts a recording on the GPU with the fewest running ones whose estimated memory still fits,
the dearest recordings first. It
  - lists the recordings with their status and estimated cost (the default);
  - --run records what is missing; it refuses to start if nvidia-smi shows another process on the GPUs;
  - moves an incomplete folder aside before recording it again;
  - logs to data/queue.log (start, end, GPU, duration, accuracy) and keeps each recording's run.log;
  - starts recordings on one GPU at least --stagger seconds apart (default 30), so that their CPU parts
    do not coincide;
  - stops starting new recordings when data/STOP exists (it deletes it), after a failure
    (--max-failures), or when a recording would not end before the Slurm job's time limit;
  - never deletes a recording.

Usage (from the repo root; on sciCORE inside a GPU job, scripts/scicore/queue.sbatch):
  .venv/bin/python experiments_pablo/learned_detection/run_recordings.py              # status and estimates
  .venv/bin/python experiments_pablo/learned_detection/run_recordings.py --phase 2 --only sudoku,maze
  .venv/bin/python experiments_pablo/learned_detection/run_recordings.py --run --phase 1 --per-gpu 2
  .venv/bin/python experiments_pablo/learned_detection/run_recordings.py --run --dry-run   # the plan only
  .venv/bin/python experiments_pablo/learned_detection/run_recordings.py --phase 1,2 --simulate 4
      # the queue's wall time, GPU-hours and CPU-hours on 4 GPUs, simulated from the cost model
  .venv/bin/python experiments_pablo/learned_detection/run_recordings.py --run --pilot --only sudoku,maze
      # a pilot of the queue itself: each run cut to its first 8 problems x 8 passes, into data/pilot/
"""
import argparse
import dataclasses
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'models.toml').is_file())  # the repo root
DATA = HERE / 'data'
RECORDINGS = DATA / 'recordings'
SPLITS = HERE / 'old' / 'settle_detection' / 'splits.json'
RECORDER = ROOT / 'scripts' / 'record_trajectories.py'
ORDER = ('sudoku', 'maze', 'gsm8k')
SEED_BASE = {'A': 100, 'B': 200, 'seed2': 300}   # chunk k: seed SEED_BASE + k

# Base setting (that of the halves), chunks and batch size per task. One chunk per batch.
TASKS = {
  'sudoku': dict(model='sudoku-hard', N=512, T=1.0, chunk=250, chunks=4, batch_size=250, metrics='batched'),
  'maze': dict(model='maze-hard', N=512, T=1.0, chunk=125, chunks=4, batch_size=125, metrics='batched'),
  'gsm8k': dict(model='gsm8k-ft50k', N=256, T=0.1, chunk=64, chunks=4, batch_size=32, metrics='loop'),
}
# Batch sizes: one batch per chunk for Sudoku and Maze (1.5 GiB on the GPU); two of 32 per chunk for
# GSM8K, 16 GiB each (64 would take 30 GiB), so that two GSM8K recordings fit on one A100 40 GB and one
# samples while the other scores. The per problem-pass cost is the same at 32 and 64. Metrics
# 'batched' (bit-identical to 'loop', checked on the A100) needs equal prompt lengths, so not GSM8K.
# Phase 2 (PLAN.md §2.2): the settings beyond the base one, and the chunks that get them.
_GRID_SETTINGS = [(32, 1.0), (64, 1.0), (128, 1.0), (256, 1.0),
                  (32, 0.1), (32, 0.5), (32, 2.0), (128, 0.1), (128, 0.5), (128, 2.0)]
GRID = {
  'sudoku': dict(chunks=('A0', 'B0'), settings=_GRID_SETTINGS),
  'maze': dict(chunks=('A0', 'B0'), settings=_GRID_SETTINGS),
  'gsm8k': dict(chunks=('A0', 'A1', 'B0', 'B1'), settings=[(64, 0.1), (128, 0.1), (64, 0.3), (64, 1.0)]),
}

# Cost model on one A100-SXM4-40GB of sciCORE, from the smoke jobs of 2026-11-29 (AGENT_DOCUMENTATION.md
# §10.4), for the estimates and the scheduling only. Seconds of one recording run alone:
#   start + gpu * P * N + tail * P * N (+ GSM8K: sandbox * distinct programs, with 16 sandbox processes),
# gpu = its GPU stage per problem-pass, tail = scoring and writing its files (CPU only). GSM8K's distinct
# programs per problem grow with T and N: a + b * N (64 problems: 924 at N = 32 and 1,381 at N = 256 for
# T = 0.1, 5,043 at N = 64 for T = 1; T = 0.3 interpolated). mem_gib: GPU memory as nvidia-smi counts it.
COST = {
  'sudoku': dict(start=20.0, gpu=0.00027, tail=0.0013, mem_gib=2.5),
  'maze': dict(start=20.0, gpu=0.0006, tail=0.0015, mem_gib=2.5),
  'gsm8k': dict(start=20.0, gpu=0.0182, tail=0.006, mem_gib=18.5, sandbox=0.035,
                distinct={0.1: (14.0, 0.03), 0.3: (25.0, 0.1), 1.0: (60.0, 0.35)}),
}
GPU_MEM_GIB = 39.0   # what the scheduler may fill of an A100 40 GB


@dataclasses.dataclass
class Run:
  phase: str
  task: str
  chunk: str        # A0..A3, B0..B3
  N: int
  T: float
  seed: int
  ids: list
  root: Path = RECORDINGS

  @property
  def spec(self):
    return TASKS[self.task]

  @property
  def name(self):
    s = self.spec
    return f'{self.chunk}_steps{self.N}_T{self.T:g}_n{len(self.ids)}_bs{s["batch_size"]}_seed{self.seed}'

  @property
  def out(self):
    return self.root / self.spec['model'] / self.name

  def status(self):
    if (self.out / 'meta.json').is_file():
      return 'done'
    return 'incomplete' if self.out.exists() else 'pending'

  def estimate_s(self):
    c = COST[self.task]
    P = len(self.ids)
    s = c['start'] + (c['gpu'] + c['tail']) * P * self.N
    if 'distinct' in c:
      a, b = c['distinct'][min(c['distinct'], key=lambda t: abs(t - self.T))]
      s += c['sandbox'] * P * (a + b * self.N)
    return s

  def gpu_s(self):
    return COST[self.task]['gpu'] * len(self.ids) * self.N

  def mem_gib(self):
    return COST[self.task]['mem_gib']

  def command(self, workers):
    s = self.spec
    cmd = [sys.executable, str(RECORDER), s['model'], '--problems', ','.join(map(str, self.ids)),
           '--steps', str(self.N), '--temperature', repr(float(self.T)), '--batch-size', str(s['batch_size']),
           '--seed', str(self.seed), '--metrics', s['metrics'], '--out-dir', str(self.out)]
    if self.task == 'gsm8k':
      cmd += ['--workers', str(workers)]
    return cmd


def load_splits():
  splits = json.loads(SPLITS.read_text())
  for task in ORDER:
    t, s = splits['tasks'][task], TASKS[task]
    if t['model'] != s['model'] or len(t['A']) < s['chunk'] * s['chunks'] or len(t['B']) < s['chunk'] * s['chunks']:
      raise SystemExit(f'{SPLITS}: unexpected split for {task}')
  return splits


def chunk_ids(splits, task, chunk):
  half, k = chunk[0], int(chunk[1:])
  c = TASKS[task]['chunk']
  return splits['tasks'][task][half][k * c:(k + 1) * c]


def all_runs(splits):
  runs = []
  for task in ORDER:
    s = TASKS[task]
    for half in 'AB':
      for k in range(s['chunks']):
        chunk = f'{half}{k}'
        runs.append(Run('1', task, chunk, s['N'], s['T'], SEED_BASE[half] + k, chunk_ids(splits, task, chunk)))
    for N, T in GRID[task]['settings']:
      for chunk in GRID[task]['chunks']:
        runs.append(Run('2', task, chunk, N, T, SEED_BASE[chunk[0]] + int(chunk[1:]), chunk_ids(splits, task, chunk)))
    for k in range(s['chunks']):
      chunk = f'B{k}'
      runs.append(Run('seed2', task, chunk, s['N'], s['T'], SEED_BASE['seed2'] + k, chunk_ids(splits, task, chunk)))
  names = [r.out for r in runs]
  assert len(set(names)) == len(names), 'two runs with the same folder'
  return runs


def visible_gpus():
  env = os.environ.get('CUDA_VISIBLE_DEVICES')
  if env:
    return [g for g in env.split(',') if g.strip()]
  try:
    out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, check=True).stdout
    return [str(i) for i, line in enumerate(out.splitlines()) if line.startswith('GPU')]
  except (OSError, subprocess.CalledProcessError):
    return []


def gpu_busy(min_mib=500):
  """Processes holding at least min_mib of GPU memory (a display server holds about 100 MiB)."""
  try:
    res = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout
  except (OSError, subprocess.CalledProcessError):
    return None
  big = [line.strip() for line in res.splitlines() if line.strip() and int(line.split(',')[1]) >= min_mib]
  return '; '.join(f'pid {b.split(",")[0]}, {b.split(",")[1].strip()} MiB' for b in big) or None


def slurm_end():
  """End of the Slurm job this runs in (epoch seconds), or None."""
  job = os.environ.get('SLURM_JOB_ID')
  if not job:
    return None
  try:
    out = subprocess.run(['squeue', '-h', '-j', job, '-o', '%e'], capture_output=True, text=True,
                         check=True).stdout.strip()
    return datetime.datetime.strptime(out, '%Y-%m-%dT%H:%M:%S').timestamp()
  except (OSError, subprocess.CalledProcessError, ValueError):
    return None


def log(msg, data=DATA):
  data.mkdir(parents=True, exist_ok=True)
  line = f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
  print(line, flush=True)
  with open(data / 'queue.log', 'a') as f:
    f.write(line + '\n')


def show(runs):
  by_phase = {}
  for r in runs:
    st = r.status()
    if st == 'done':
      m = json.loads((r.out / 'meta.json').read_text())
      extra = (f"{round(m['accuracy_final'] * m['num_problems'])}/{m['num_problems']} correct, "
               f"{m['duration_s'] / 60:.1f} min on {m.get('versions', {}).get('gpu', '?')}")
    else:
      extra = f'about {r.estimate_s() / 60:.1f} min, {r.gpu_s() / 60:.1f} min of it on the GPU'
    print(f'  {r.phase:5s} {st:10s} {r.out.relative_to(HERE)}  ({extra})')
    ph = by_phase.setdefault(r.phase, [0, 0, 0.0, 0.0])
    ph[0] += 1
    if st != 'done':
      ph[1] += 1
      ph[2] += r.estimate_s()
      ph[3] += r.gpu_s()
  for phase, (n, left, est, gpu) in by_phase.items():
    print(f'phase {phase}: {n} recordings, {left} to do: about {est / 3600:.2f} h of recording time '
          f'({gpu / 3600:.2f} h of it on the GPU)')


def simulate(runs, n_gpu, per_gpu, stagger, cpus_per_gpu=32):
  """The queue's schedule from the cost model, for estimates before asking for a job: each recording is
  its start (CPU), its GPU stage (sharing the GPU equally with the recordings in theirs, no gain from
  sharing: conservative), then its tail (CPU). Returns (wall s, allocated GPU-h, allocated CPU-h)."""
  todo = sorted([r for r in runs if r.status() != 'done'], key=lambda r: -r.estimate_s())
  active = {g: [] for g in range(n_gpu)}       # [run, phase 0/1/2, seconds left in it]
  last = {g: -math.inf for g in range(n_gpu)}
  t, dt = 0.0, 1.0
  while todo or any(active.values()):
    for g in range(n_gpu):
      while todo and t - last[g] >= stagger and len(active[g]) < per_gpu:
        mem = sum(x[0].mem_gib() for x in active[g])
        pick = next((r for r in todo if not active[g] or mem + r.mem_gib() <= GPU_MEM_GIB), None)
        if pick is None:
          break
        todo.remove(pick)
        c = COST[pick.task]
        active[g].append([pick, 0, c['start'], pick.gpu_s(), pick.estimate_s() - c['start'] - pick.gpu_s()])
        last[g] = t
    for g in range(n_gpu):
      sharing = max(1, sum(x[1] == 1 for x in active[g]))
      for x in list(active[g]):
        x[2 + x[1]] -= dt / sharing if x[1] == 1 else dt
        if x[2 + x[1]] <= 0:
          x[1] += 1
          if x[1] == 3:
            active[g].remove(x)
    t += dt
  return t, n_gpu * t / 3600, n_gpu * cpus_per_gpu * t / 3600


def run_queue(runs, gpus, per_gpu, workers, max_failures, dry_run, margin, stagger, *, data=DATA):
  here = data.parent

  def record_log(message):
    log(message, data)

  todo = sorted([r for r in runs if r.status() != 'done'], key=lambda r: -r.estimate_s())
  if not todo:
    record_log('queue: nothing to record')
    return 0
  if not gpus:
    raise SystemExit('no GPU visible (CUDA_VISIBLE_DEVICES or nvidia-smi -L)')
  busy = gpu_busy()
  if busy and not dry_run:
    raise SystemExit(f'the GPU is in use by another process ({busy})')
  end = slurm_end()
  (print if dry_run else record_log)(
    f'queue: {len(todo)} recordings on GPUs {",".join(gpus)}, {per_gpu} per GPU, {workers} GSM8K '
    f'sandbox processes each; about {sum(r.estimate_s() for r in todo) / 3600:.2f} h of recording time'
    + (f'; Slurm job ends {datetime.datetime.fromtimestamp(end):%H:%M}' if end else ''))
  if dry_run:
    for r in todo:
      print(f'  {r.out.relative_to(here)}: about {r.estimate_s() / 60:.1f} min, {r.mem_gib():.0f} GiB\n    '
            + ' '.join(r.command(workers)))
    return 0
  running = {}          # Popen -> (run, gpu, start)
  load = {g: [] for g in gpus}
  last_start = {g: -math.inf for g in gpus}   # recordings on one GPU start --stagger s apart
  failures, stop_reason = 0, None
  while todo or running:
    for proc in [p for p in running if p.poll() is not None]:
      r, g, t0 = running.pop(proc)
      load[g].remove(r)
      if proc.returncode == 0 and r.status() == 'done':
        m = json.loads((r.out / 'meta.json').read_text())
        record_log(f"done {r.out.relative_to(here)} on GPU {g} in {(time.time() - t0) / 60:.1f} min (GPU stage "
            f"{m['gpu_stage_s'] / 60:.1f} min, peak {m['peak_gpu_gib']} GiB): "
            f"{round(m['accuracy_final'] * m['num_problems'])}/{m['num_problems']} correct at the last step")
      else:
        failures += 1
        record_log(f'FAILED {r.out.relative_to(here)} on GPU {g} (exit {proc.returncode}); see its run.log')
    if stop_reason is None:
      if (data / 'STOP').exists():
        (data / 'STOP').unlink()
        stop_reason = 'the STOP file'
      elif failures >= max_failures:
        stop_reason = f'{failures} failure(s)'
      if stop_reason and todo:
        record_log(f'queue: {stop_reason}: no new recordings; waiting for the {len(running)} running')
    while todo and stop_reason is None:
      now = time.time()
      if end is not None:
        fits = [r for r in todo if now + r.estimate_s() * margin < end]
        if not fits:
          stop_reason = 'the Slurm time limit'
          record_log(f'queue: none of the {len(todo)} left would end before the time limit; waiting for the running')
          break
      else:
        fits = todo
      choice = None
      for r in fits:
        free = [g for g in gpus if len(load[g]) < per_gpu and now - last_start[g] >= stagger
                and (not load[g] or sum(x.mem_gib() for x in load[g]) + r.mem_gib() <= GPU_MEM_GIB)]
        if free:
          choice = (r, min(free, key=lambda g: (len(load[g]), sum(x.mem_gib() for x in load[g]))))
          break
      if choice is None:
        break
      r, g = choice
      todo.remove(r)
      if r.status() == 'incomplete':
        aside = r.out.with_name(r.out.name + f'.failed-{datetime.datetime.now():%Y%m%d-%H%M%S}')
        shutil.move(str(r.out), str(aside))
        record_log(f'moved an incomplete recording aside: {aside.relative_to(here)}')
      r.out.parent.mkdir(parents=True, exist_ok=True)
      env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
      proc = subprocess.Popen(r.command(workers), cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
      running[proc] = (r, g, time.time())
      load[g].append(r)
      last_start[g] = time.time()
      record_log(f'start {r.out.relative_to(here)} on GPU {g} ({len(r.ids)} problems x {r.N} passes, T = {r.T:g}; '
                 f'about {r.estimate_s() / 60:.1f} min)')
    time.sleep(2)
  record_log(f'queue: finished, {failures} failure(s)' + (f', stopped by {stop_reason}' if stop_reason else ''))
  return 1 if failures else 0


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--run', action='store_true', help='record the missing recordings')
  ap.add_argument('--phase', default='1,2', help="comma-separated: 1, 2, seed2 (default 1,2; 'all' = every one)")
  ap.add_argument('--only', default='', help='comma-separated tasks (sudoku, maze, gsm8k)')
  ap.add_argument('--gpus', help='GPU indices to use (default: every visible one)')
  ap.add_argument('--per-gpu', type=int, default=3,
                  help='recordings at once per GPU (default 3; GPU memory permitting: two GSM8K fill one)')
  ap.add_argument('--workers', type=int, help='GSM8K sandbox processes per recording (default: the CPUs '
                                              'of the job over twice its GPUs, at least 8)')
  ap.add_argument('--stagger', type=float, default=30.0,
                  help='seconds between two starts on one GPU (default 30), so that recordings sharing it '
                       'do not run their CPU parts at the same time')
  ap.add_argument('--max-failures', type=int, default=1, help='stop starting recordings after this many failures')
  ap.add_argument('--margin', type=float, default=1.5,
                  help='start a recording only if its estimate times this ends before the Slurm time limit')
  ap.add_argument('--dry-run', action='store_true', help='with --run: print the plan and the commands only')
  ap.add_argument('--simulate', type=int, metavar='GPUS',
                  help='simulate the queue of the pending recordings on this many GPUs (with --per-gpu and '
                       '--stagger, 32 CPUs per GPU): wall time, allocated GPU-hours and CPU-hours')
  ap.add_argument('--pilot', action='store_true',
                  help='a pilot of the queue: every selected run cut to its first 8 problems and 8 passes, '
                       'into data/pilot/ (not data/recordings/)')
  args = ap.parse_args()
  phases = {'1', '2', 'seed2'} if args.phase == 'all' else set(args.phase.split(','))
  if not phases <= {'1', '2', 'seed2'}:
    raise SystemExit(f'--phase: expected 1, 2, seed2 or all, got {args.phase}')
  only = set(filter(None, args.only.split(',')))
  runs = [r for r in all_runs(load_splits()) if r.phase in phases and (not only or r.task in only)]
  if args.pilot:
    runs = [dataclasses.replace(r, N=8, ids=r.ids[:8], root=DATA / 'pilot') for r in runs]
    runs = list({r.out: r for r in runs}.values())     # runs that differ only in N become one
  show(runs)
  if args.simulate:
    wall, gpu_h, cpu_h = simulate(runs, args.simulate, args.per_gpu, args.stagger)
    gpu_work = sum(r.gpu_s() for r in runs if r.status() != 'done') / 3600
    print(f'simulated on {args.simulate} GPU(s), {args.per_gpu} per GPU, starts {args.stagger:g} s apart: '
          f'{wall / 60:.0f} min, {gpu_h:.2f} GPU-h and {cpu_h:.0f} CPU-h allocated for {gpu_work:.2f} h of '
          f'GPU stage; CHF {0.2 * gpu_h + 0.002 * cpu_h:.2f} internal, {0.8 * gpu_h + 0.008 * cpu_h:.2f} '
          'external academic (no gain from sharing assumed: an upper bound)')
  if not args.run:
    return
  gpus = args.gpus.split(',') if args.gpus else visible_gpus()
  cpus = int(os.environ.get('SLURM_CPUS_PER_TASK') or os.cpu_count() or 8)
  workers = args.workers or max(8, cpus // max(1, 2 * len(gpus)))
  sys.exit(run_queue(runs, gpus, args.per_gpu, workers, args.max_failures, args.dry_run, args.margin,
                     args.stagger))


if __name__ == '__main__':
  main()
