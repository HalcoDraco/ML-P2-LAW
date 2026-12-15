#!/usr/bin/env python
"""One reset of every run of A, for the first two figures of the reset report (Pablo's request of 2026-12-12).

A reset starts a run again: new initial noise z, t = 1 and the pass count back to 0, at the same problem, N and T
(reset_runs.py). The fresh runs of B and C (reset_runs.py) cover only the runs that a rule flagged doomed. Here every
run of A gets one fresh run, whatever its flags. Each recording of A (chunk Ak of a task at one setting, stage 12's
sources) is recorded again with seed SEED_BASE + k = 500 + k, with the same problems in the same order and the same
batch size, exactly like the fresh runs of B and C (p2_recordings, mode first_v2). Seeds already used: the recorded
runs 100 + k (A) and 200 + k (B), earlier repeats 300 + k, and the fresh runs of B and C 401-405.
Output: data/p2/resets_a/recordings/<model>/A<k>_steps<N>_T<T>_n<n>_bs<b>_seed<500 + k>/, 98 recordings (44 Sudoku,
44 Maze, 10 GSM8K), 17,140 fresh runs, 2,281,728 problem-passes.

--run, in one or more approved GPU jobs, on any A100 40 GB nodes: the jobs share the list of recordings (run_shared). Each job
starts a recording, longest first, only after claiming it (an exclusive file in data/p2/resets_a/claims/), so every
recording is made once, by whichever job is free first, whenever the jobs start.

--check, on the login CPU after the GPU jobs:
- every recording passes stage 12's check of a new recording (p2_postflight.verify_new);
- every fresh run starts from initial tokens that differ from its recorded run's.
It then writes data/p2/resets_a/runs.npz, one row per run of A: task, problem, N, T, the first pass at which the
recorded run's argmax answer is right (0 if never) and whether it ends right, and the same two for its fresh run.
It also writes verification.json.

From the repo root (sciCORE, after `source scripts/scicore/env.sh`):
    .venv/bin/python experiments_pablo/settled_wrong_detection/lib/reset_runs_a.py [--commands]
    sbatch ... scripts/scicore/queue.sbatch experiments_pablo/settled_wrong_detection/lib/reset_runs_a.py --run
    .venv/bin/python -u experiments_pablo/settled_wrong_detection/lib/reset_runs_a.py --check
"""

import argparse
import datetime
import json
import math
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))

from experiments_pablo.settled_wrong_detection.lib.p2_recordings import (  # noqa: E402
    P2, P2Recording, chosen_loss, queue)


RESETS_A = P2 / 'resets_a'
RUNS = RESETS_A / 'runs.npz'
VERIFICATION = RESETS_A / 'verification.json'
SEED_BASE = 500     # chunk Ak: seed SEED_BASE + k (the recorded runs: 100 + k)
TASKS = ('sudoku', 'maze', 'gsm8k')
COLUMNS = ('task', 'problem', 'N', 'T', 'first_right', 'ends_right', 'fresh_first_right', 'fresh_ends_right')
# Minutes per recording: start + rate x problem-passes / 1000 (GSM8K's rate by T), fitted on stage 12's whole chunks
# (Sudoku, Maze) and job 36241331's fresh runs (GSM8K, sandbox scoring at every pass), 3 recordings per A100
ESTIMATE = {'sudoku': (0.2, 0.034), 'maze': (0.2, 0.052), 'gsm8k': (0.3, {0.1: 0.9, 0.3: 1.3, 1.0: 2.0})}


@dataclass
class FreshRecording(P2Recording):
    """The fresh runs of one recording of A: every problem of chunk Ak at one setting, with seed SEED_BASE + k."""

    @property
    def split(self):
        return 'A'

    @property
    def seed(self):
        return SEED_BASE + int(self.chunk[1:])

    @property
    def out(self):
        return RESETS_A / 'recordings' / self.spec['model'] / self.name


def fresh_recordings(loss=None, tasks=TASKS):
    """[(fresh recording, recorded source)]: one fresh recording per recording of A, in task and source order."""
    from experiments_pablo.settled_wrong_detection.lib.p2_rows import sources

    losses = (loss or chosen_loss(),)
    pairs = []
    for task in tasks:
        for source in sources(task, 'A'):
            run = FreshRecording(task, source.chunk, source.N, source.T, list(source.ids), 'first_v2', losses)
            recorded = (f'{source.chunk}_steps{source.N}_T{source.T:g}_n{len(source.ids)}_bs{run.batch_size}'
                        f'_seed{queue.SEED_BASE["A"] + int(source.chunk[1:])}')
            if source.chunk[0] != 'A' or source.name != recorded:
                raise ValueError(f'{task}: {source.name}: expected {recorded} (another chunk, batch size or seed)')
            pairs.append((run, source))
    names = [(r.task, r.name) for r, _ in pairs]
    if len(set(names)) != len(names):
        raise ValueError('two fresh recordings share a name')
    return pairs


def estimate_minutes(run):
    start, rate = ESTIMATE[run.task]
    if isinstance(rate, dict):
        rate = rate.get(run.T, max(rate.values()))
    return start + rate * len(run.ids) * run.N / 1000


def claim(run, folder):
    """Claim a recording for this job: True for the first job that asks, False for every other (an exclusive
    create, atomic across nodes on the repo's NFSv3 file system)."""
    folder.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(folder / f'{run.spec["model"]}__{run.name}', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, 'w') as stream:
        stream.write(f'job {os.environ.get("SLURM_JOB_ID", "none")} on {socket.gethostname()} '
                     f'at {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n')
    return True


def run_shared(runs, gpus, per_gpu, workers, stagger, margin=2.0, data=RESETS_A, *, claims=None, retries=0):
    """Schedule several jobs sharing one list of recordings. This job starts a recording
    (longest first, at most per_gpu per GPU within its memory, stagger seconds apart on a GPU, only if margin times
    its estimate ends before the job's time limit) only after claiming it in data/claims/, and skips those claimed
    by another job. After a failure it starts no more; a failed recording keeps its claim. Returns 1 after a
    failure, else 0."""
    job = os.environ.get('SLURM_JOB_ID', 'none')

    def note(message):
        queue.log(f'job {job}: {message}', data)

    if not gpus:
        raise SystemExit('no GPU visible (CUDA_VISIBLE_DEVICES or nvidia-smi -L)')
    busy = queue.gpu_busy()
    if busy:
        raise SystemExit(f'the GPU is in use by another process ({busy})')
    end = queue.slurm_end()
    todo = sorted([r for r in runs if r.status() != 'done'], key=lambda r: -estimate_minutes(r))
    note(f'{len(todo)} recordings not done, shared with any other job; GPUs {",".join(gpus)}, {per_gpu} per GPU, '
         f'{workers} GSM8K sandbox processes each' + (f'; Slurm job ends {datetime.datetime.fromtimestamp(end):%H:%M}'
                                                      if end else ''))
    running, load = {}, {g: [] for g in gpus}
    last_start = {g: -math.inf for g in gpus}
    claims = claims or data / 'claims'
    attempts = Counter()
    failures, made, stop = 0, 0, None
    while running or (todo and stop is None):
        for proc in [p for p in running if p.poll() is not None]:
            r, g, t0 = running.pop(proc)
            load[g].remove(r)
            if proc.returncode == 0 and r.status() == 'done':
                made += 1
                meta = json.loads((r.out / 'meta.json').read_text())
                note(f"done {r.out.relative_to(data)} on GPU {g} in {(time.time() - t0) / 60:.1f} min (GPU stage "
                     f"{meta['gpu_stage_s'] / 60:.1f} min): {round(meta['accuracy_final'] * meta['num_problems'])}/"
                     f"{meta['num_problems']} right at the last pass")
            elif attempts[r.out] <= retries:
                note(f'Retrying {r.out.relative_to(data)} after exit {proc.returncode}')
                todo.insert(0, r)
            else:
                failures += 1
                note(f'FAILED {r.out.relative_to(data)} on GPU {g} (exit {proc.returncode}); see its run.log')
        if failures and stop is None:
            stop = f'{failures} failure(s)'
        while todo and stop is None:
            now = time.time()
            in_time = [r for r in todo if end is None or now + 60 * margin * estimate_minutes(r) < end]
            if not in_time:
                stop = 'the Slurm time limit'
                break
            free = [g for g in gpus if len(load[g]) < per_gpu and now - last_start[g] >= stagger]
            choice = None
            for r in in_time:
                fits = [g for g in free if sum(x.mem_gib() for x in load[g]) + r.mem_gib() <= queue.GPU_MEM_GIB]
                if fits:
                    choice = r, min(fits, key=lambda g: (len(load[g]), sum(x.mem_gib() for x in load[g])))
                    break
            if choice is None:
                break
            r, g = choice
            todo.remove(r)
            if r.status() == 'done' or (not attempts[r.out] and not claim(r, claims)):
                continue
            attempts[r.out] += 1
            if r.out.exists():
                aside = r.out.with_name(r.out.name + f'.failed-{datetime.datetime.now():%Y%m%d-%H%M%S}')
                shutil.move(str(r.out), str(aside))
                note(f'moved an incomplete recording aside: {aside.relative_to(data)}')
            r.out.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
            proc = subprocess.Popen(r.command(workers), cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
            running[proc] = (r, g, time.time())
            load[g].append(r)
            last_start[g] = time.time()
            note(f'start {r.out.relative_to(data)} on GPU {g} ({len(r.ids)} problems x {r.N} passes, T = {r.T:g}; '
                 f'about {estimate_minutes(r):.1f} min)')
        time.sleep(2)
    note(f'finished: {made} recording(s) made by this job, {failures} failure(s)'
         + (f'; stopped starting by {stop}, {len(todo)} left to the other jobs' if stop and todo else ''))
    return 1 if failures else 0


def right_passes(folder, n, N):
    """For each run of a recording: the first pass (1..N) at which its argmax answer is right, 0 if never, and
    whether it is right at pass N."""
    import numpy as np

    with np.load(Path(folder) / 'metrics.npz', allow_pickle=False) as metrics:
        right = metrics['correct_argmax']
    if right.shape != (n, N) or not np.isin(right, (0, 1)).all():
        raise ValueError(f'{folder}: correct_argmax has shape {right.shape}, expected {(n, N)} of 0 and 1')
    right = right.astype(bool)
    return np.where(right.any(axis=1), right.argmax(axis=1) + 1, 0), right[:, -1]


def save_npz(path, **arrays):
    """Write an .npz file whole or not at all."""
    import numpy as np
    from tempfile import TemporaryDirectory

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)


def problem_ids(folder, task):
    """The problem ids of a recording, in its order (problems.jsonl)."""
    key = 'gsm8k_test_index' if task == 'gsm8k' else 'dataset_index'
    with (Path(folder) / 'problems.jsonl').open() as stream:
        return [json.loads(line)[key] for line in stream]


def check(pairs):
    """Stage 12's check of each fresh recording and its new noise, then the table of runs (runs.npz) and a
    summary."""
    import numpy as np

    from experiments_pablo.settled_wrong_detection.lib.p2_postflight import verify_new
    from experiments_pablo.settled_wrong_detection.lib.reset_runs import initial_tokens

    counts, sizes, hosts, jobs, gpus = Counter(), Counter(), Counter(), Counter(), Counter()
    columns = {name: [] for name in COLUMNS}
    recording = []
    for done, (run, source) in enumerate(pairs, 1):
        try:
            meta, _ = verify_new(run)
        except (AssertionError, OSError, ValueError, KeyError) as exc:
            raise RuntimeError(f'{run.out}: {exc}') from exc
        if problem_ids(source.trajectory, run.task) != run.ids:
            raise RuntimeError(f'{source.trajectory}: holds other problems than its fresh recording')
        z, original = initial_tokens(run.out), initial_tokens(source.trajectory)
        for i, problem in enumerate(run.ids):
            if z[i].shape != original[i].shape:
                raise RuntimeError(f'{run.out}: problem {problem} generates {len(z[i])} slots, '
                                   f'{len(original[i])} recorded')
            if np.array_equal(z[i], original[i]):
                raise RuntimeError(f"{run.out}: problem {problem} starts from its recorded run's tokens")
        n = len(run.ids)
        first, ends = right_passes(source.trajectory, n, run.N)
        fresh_first, fresh_ends = right_passes(run.out, n, run.N)
        for name, values in zip(COLUMNS, ([run.task] * n, run.ids, [run.N] * n, [run.T] * n, first, ends,
                                          fresh_first, fresh_ends), strict=True):
            columns[name].extend(values)
        recording += [run.name] * n
        counts[run.task] += 1
        hosts[meta['machine']['host']] += 1
        jobs[meta['machine']['slurm_job_id']] += 1
        gpus[meta['versions']['gpu']] += 1
        sizes[run.task] += sum(f.stat().st_size for f in run.out.iterdir() if f.is_file())
        print(f'Verified {done}/{len(pairs)} {run.task}/{run.name}', flush=True)
    table = {name: np.array(values) for name, values in columns.items()}
    table['recording'] = np.array(recording)
    for name in ('ends_right', 'fresh_ends_right'):
        table[name] = table[name].astype(bool)
    keys = list(zip(table['task'].tolist(), table['problem'].tolist(), table['N'].tolist(), table['T'].tolist()))
    if len(set(keys)) != len(keys):
        raise RuntimeError('a run of A appears twice')
    save_npz(RUNS, **table)
    reset_right = {}
    for task in TASKS:
        at = table['task'] == task
        reset_right[task] = {
            label: dict(runs=int((at & (table['ends_right'] == ends)).sum()),
                        fresh_runs_ending_right=int((at & (table['ends_right'] == ends) & table['fresh_ends_right']).sum()))
            for label, ends in (('ends_wrong', False), ('ends_right', True))}
    summary = dict(recordings=dict(counts), fresh_runs=len(keys), problem_passes=int(table['N'].sum()),
                   seeds={task: sorted({r.seed for r, _ in pairs if r.task == task}) for task in TASKS},
                   bytes=dict(sizes), hosts=dict(hosts), jobs=dict(jobs), gpus=dict(gpus), loss=pairs[0][0].losses[0],
                   runs=RUNS.name, reset_right=reset_right)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', choices=TASKS, action='append', help='only these tasks')
    parser.add_argument('--commands', action='store_true', help='print every recorder command')
    parser.add_argument('--run', action='store_true',
                        help='record, sharing the queue with any other job of it (inside approved sciCORE A100 jobs)')
    parser.add_argument('--check', action='store_true', help='check the finished recordings, then write runs.npz')
    parser.add_argument('--per-gpu', type=int, default=3, help='maximum simultaneous recordings per GPU')
    parser.add_argument('--workers', type=int, help='GSM8K scoring processes per recording')
    parser.add_argument('--stagger', type=float, default=15.0, help='seconds between starts on the same GPU')
    args = parser.parse_args()
    if args.per_gpu < 1 or (args.workers is not None and args.workers < 1):
        parser.error('--per-gpu and --workers must be positive')
    pairs = fresh_recordings(tasks=tuple(args.only) if args.only else TASKS)
    runs = [run for run, _ in pairs]
    if args.check:
        if args.only:
            parser.error('--check covers every task')
        if any(r.status() != 'done' for r in runs):
            raise SystemExit('some fresh recordings are not done')
        VERIFICATION.write_text(json.dumps(check(pairs), indent=2) + '\n')
        print(f'Wrote {VERIFICATION} and {RUNS}', flush=True)
        return 0
    gpu_ids = queue.visible_gpus() if args.run else []
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 32))
    workers = args.workers or max(1, cpus // max(2, 2 * len(gpu_ids)))
    for r in runs:
        print(f'{r.status():10} {r.out.relative_to(STUDY)}')
        if args.commands:
            print('  ' + shlex.join(r.command(workers)))
    counts = Counter(r.task for r in runs)
    print(f'{len(runs)} recordings (' + ', '.join(f'{n} {task}' for task, n in counts.items())
          + f'), {sum(len(r.ids) for r in runs):,} fresh runs, {sum(len(r.ids) * r.N for r in runs):,} problem-passes')
    if not args.run:
        return 0
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_PARTITION') not in {
            'a100', 'a100-fast', 'a100-80g'}:
        parser.error('--run belongs inside a sciCORE A100 job')
    for r in runs:
        missing = [path for path in (*r.bundles().values(), r.part1_bundle) if not path.is_file()]
        if missing:
            parser.error(f'missing per-slot bundles {missing}')
    return run_shared(runs, gpu_ids, args.per_gpu, workers, args.stagger)


if __name__ == '__main__':
    sys.exit(main())
