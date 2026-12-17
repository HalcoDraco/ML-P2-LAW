"""Problem splits, recording settings and A100 scheduling for the study."""

import datetime
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from law_refinement import paths
from law_refinement.adaptive_stopping.config import MODELS

ROOT = paths.ROOT
SPLITS = paths.DATA / 'adaptive_stopping' / 'splits.json'
RECORDER = paths.ROOT / 'src' / 'law_refinement' / 'common' / 'record_trajectories.py'
SEED_BASE = {'A': 100, 'B': 200}  # chunk k: seed SEED_BASE + k

# One batch per chunk for Sudoku and Maze. GSM8K uses two batches of 32 so that
# two recordings fit on one A100. Batched metrics require equal prompt lengths.
TASKS = {
    'sudoku': dict(model=MODELS['sudoku'], N=512, T=1.0, chunk=250, chunks=4, batch_size=250, metrics='batched'),
    'maze': dict(model=MODELS['maze'], N=512, T=1.0, chunk=125, chunks=4, batch_size=125, metrics='batched'),
    'gsm8k': dict(model=MODELS['gsm8k'], N=256, T=0.1, chunk=64, chunks=4, batch_size=32, metrics='loop'),
}
_GRID_SETTINGS = (
    (32, 1.0), (64, 1.0), (128, 1.0), (256, 1.0),
    (32, 0.1), (32, 0.5), (32, 2.0), (128, 0.1), (128, 0.5), (128, 2.0),
)
GRID = {
    'sudoku': _GRID_SETTINGS,
    'maze': _GRID_SETTINGS,
    'gsm8k': ((64, 0.1), (128, 0.1), (64, 0.3), (64, 1.0)),
}

# Cost model for scheduling on an A100 40 GB, measured in short test jobs. Start is in
# seconds, gpu and tail in seconds per problem-pass. The GSM8K estimate adds sandbox seconds per distinct program at
# 16 workers. At each T, distinct programs per problem grow as a + b * N.
COST = {
    'sudoku': dict(start=20.0, gpu=0.00027, tail=0.0013),
    'maze': dict(start=20.0, gpu=0.0006, tail=0.0015),
    'gsm8k': dict(start=20.0, gpu=0.0182, tail=0.006, sandbox=0.035,
                  distinct={0.1: (14.0, 0.03), 0.3: (25.0, 0.1), 1.0: (60.0, 0.35)}),
}
GPU_MEM_GIB = 39.0


def load_splits():
    """The A/B problem split of each task. It belongs to the task's dataset, not to a checkpoint: its 'model' field
    names the model it was first drawn for, and each task's entry is relabeled with the model studied now."""
    splits = json.loads(SPLITS.read_text())
    for task, spec in TASKS.items():
        split = splits['tasks'][task]
        size = spec['chunk'] * spec['chunks']
        used = spec['chunk'] * (2 if task == 'gsm8k' else 4)  # problems recorded per half
        if (len(split['A']) < size or len(split['B']) < size
                or len(set(split['A'][:used] + split['B'][:used])) != 2 * used):
            raise SystemExit(f'{SPLITS}: unexpected split for {task}')
        split['model'] = spec['model']
    return splits


def chunk_ids(splits, task, chunk):
    half, k = chunk[0], int(chunk[1:])
    size = TASKS[task]['chunk']
    return splits['tasks'][task][half][k * size:(k + 1) * size]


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
    """Processes holding at least min_mib of GPU memory."""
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


def log(msg, data):
    data.mkdir(parents=True, exist_ok=True)
    line = f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
    print(line, flush=True)
    with open(data / 'queue.log', 'a') as f:
        f.write(line + '\n')


def run_queue(runs, gpus, per_gpu, workers, max_failures, margin, stagger, *, data):
    """Schedule pending recordings and wait for all started processes to finish."""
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
    if busy:
        raise SystemExit(f'the GPU is in use by another process ({busy})')
    end = slurm_end()
    record_log(
        f'queue: {len(todo)} recordings on GPUs {",".join(gpus)}, {per_gpu} per GPU, {workers} GSM8K '
        f'sandbox processes each; about {sum(r.estimate_s() for r in todo) / 3600:.2f} h of recording time'
        + (f'; Slurm job ends {datetime.datetime.fromtimestamp(end):%H:%M}' if end else '')
    )
    running = {}  # Popen -> (run, gpu, start)
    load = {g: [] for g in gpus}
    last_start = {g: -math.inf for g in gpus}
    failures, stop_reason = 0, None
    while running or (todo and stop_reason is None):
        for proc in [p for p in running if p.poll() is not None]:
            r, g, t0 = running.pop(proc)
            load[g].remove(r)
            if proc.returncode == 0 and r.status() == 'done':
                m = json.loads((r.out / 'meta.json').read_text())
                record_log(
                    f"done {r.out.relative_to(here)} on GPU {g} in {(time.time() - t0) / 60:.1f} min (GPU stage "
                    f"{m['gpu_stage_s'] / 60:.1f} min, peak {m['peak_gpu_gib']} GiB): "
                    f"{round(m['accuracy_final'] * m['num_problems'])}/{m['num_problems']} correct at the last step"
                )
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
                    record_log(f'queue: none of the {len(todo)} left would end before the time limit; '
                               'waiting for the running')
                    break
            else:
                fits = todo
            choice = None
            for r in fits:
                free = [
                    g for g in gpus
                    if len(load[g]) < per_gpu and now - last_start[g] >= stagger
                    and (not load[g] or sum(x.mem_gib() for x in load[g]) + r.mem_gib() <= GPU_MEM_GIB)
                ]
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
