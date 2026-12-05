#!/usr/bin/env python
"""List the 69 settled and wrong detection recordings, or queue them in a sciCORE A100 job."""

import argparse
import hashlib
import json
import os
import shlex
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


STUDY = Path(__file__).resolve().parents[1]  # settled_wrong_detection/; this file is in its lib/
ROOT = STUDY.parents[1]
DATA = STUDY / 'data'
sys.path.insert(0, str(ROOT))

from experiments_pablo.learned_detection import run_recordings as queue


CHUNKS = {'sudoku': ('A0', 'B0'), 'maze': ('A0', 'B0'),
          'gsm8k': ('A0', 'A1', 'B0', 'B1', 'B4')}
# The extra GSM8K test replaces three problems from earlier recordings (SKETCH.md, Data).
GSM8K_EXTRA_TEST_REPLACEMENTS = {6: 569, 17: 370, 56: 258}


@dataclass
class Recording:
    task: str
    chunk: str
    planned_steps: int
    T: float
    ids: list[int]
    pilot: bool
    models_dir: Path | None

    @property
    def spec(self):
        return queue.TASKS[self.task]

    @property
    def N(self):
        return 8 if self.pilot else self.planned_steps

    @property
    def seed(self):
        return queue.SEED_BASE[self.chunk[0]] + int(self.chunk[1:])

    @property
    def batch_size(self):
        return min(self.spec['batch_size'], len(self.ids))

    @property
    def name(self):
        pilot = f'_fromN{self.planned_steps}' if self.pilot else ''
        return (f'{self.chunk}_steps{self.N}_T{self.T:g}_n{len(self.ids)}_bs{self.batch_size}_seed{self.seed}'
                f'{pilot}')

    @property
    def data(self):
        return DATA / 'pilot' if self.pilot else DATA

    @property
    def first(self):
        return self.data / 'recordings' / self.spec['model'] / self.name

    @property
    def out(self):
        if self.models_dir is None:
            return self.first
        return self.data / 'repeats' / self.spec['model'] / self.name

    @property
    def models(self):
        return self.models_dir / f'{self.spec["model"]}.npz'

    def first_metadata(self):
        names = ['meta.json', 'metrics.npz', 'topk.npz', 'step0.npz', 'route_a.npz']
        if self.chunk.startswith('A'):
            names += ['hidden.npy', 'hidden_index.npz']
        if not all((self.first / name).is_file() for name in names):
            return None
        meta = json.loads((self.first / 'meta.json').read_text())
        settings = (self.ids, self.N, self.T, self.batch_size, self.seed, self.spec['metrics'])
        keys = ('problem_ids', 'steps', 'temperature', 'batch_size', 'seed', 'metrics')
        if tuple(meta.get(key) for key in keys) == settings:
            return meta.get('settled_wrong_detection')
        return None

    def status(self):
        if not self.out.exists():
            return 'pending'
        first = self.first_metadata()
        if self.models_dir is None:
            return 'done' if first is not None else 'incomplete'
        if (first is not None and self.models.is_file() and
                (self.out / 'route_b.npz').is_file() and (self.out / 'meta.json').is_file()):
            actual = json.loads((self.out / 'meta.json').read_text())['settled_wrong_detection']
            if (actual['trajectory_hashes'] == first['trajectory_hashes'] and
                    actual['route_b_models_sha256'] == hashlib.sha256(self.models.read_bytes()).hexdigest()):
                return 'done'
        return 'incomplete'

    def gpu_s(self):
        return queue.COST[self.task]['gpu'] * len(self.ids) * self.N

    def estimate_s(self):
        cost = queue.COST[self.task]
        seconds = cost['start'] + self.gpu_s() + cost['tail'] * len(self.ids) * self.N
        if self.task == 'gsm8k' and self.models_dir is None:
            a, b = cost['distinct'][self.T]
            seconds += cost['sandbox'] * len(self.ids) * (a + b * self.N)
        return seconds

    def mem_gib(self):
        if self.task == 'gsm8k':
            return 6.0 if self.pilot else 19.5
        return 4.0  # includes the block outputs on a grid pass

    def command(self, workers):
        cmd = [sys.executable, str(queue.RECORDER), self.spec['model'], '--problems', ','.join(map(str, self.ids)),
               '--steps', str(self.N), '--temperature', str(self.T), '--batch-size', str(self.batch_size),
               '--seed', str(self.seed), '--metrics', self.spec['metrics'], '--out-dir', str(self.out)]
        if self.task == 'gsm8k':
            cmd += ['--workers', str(workers)]
        if self.models_dir is None:
            cmd += ['--route-a']
            if self.chunk.startswith('A'):
                cmd += ['--sample-hidden']
        else:
            cmd += ['--route-b', str(self.models), '--repeat-from', str(self.first)]
        return cmd


def recordings(pilot=False, models_dir=None):
    splits = queue.load_splits()
    runs = []
    for task, chunks in CHUNKS.items():
        spec = queue.TASKS[task]
        settings = [(spec['N'], spec['T']), *queue.GRID[task]['settings']]
        seen = set()
        for chunk in chunks:
            ids = queue.chunk_ids(splits, task, chunk)
            if task == 'gsm8k' and chunk == 'B4':
                ids = [GSM8K_EXTRA_TEST_REPLACEMENTS.get(i, i) for i in ids]
            if len(set(ids)) != spec['chunk'] or seen.intersection(ids):
                raise ValueError(f'the {task} split is missing distinct problems for {chunk}')
            seen.update(ids)
            for N, T in settings:
                runs.append(Recording(task, chunk, N, T, ids[:8] if pilot else ids, pilot, models_dir))
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true', help='cut each recording to 8 problems and 8 passes')
    parser.add_argument('--route-b', type=Path, metavar='MODELS_DIR',
                        help='repeat the first recordings and apply the models in <model>.npz for each task')
    parser.add_argument('--only', choices=CHUNKS, action='append', help='list or run only these tasks')
    parser.add_argument('--commands', action='store_true', help='print every recorder command')
    parser.add_argument('--run', action='store_true', help='run the queue inside an approved sciCORE A100 job')
    parser.add_argument('--per-gpu', type=int, default=3, help='maximum simultaneous recordings per GPU')
    parser.add_argument('--workers', type=int, help='GSM8K scoring processes per recording')
    parser.add_argument('--stagger', type=float, help='seconds between starts on the same GPU (pilot 0, full 30)')
    args = parser.parse_args()
    if args.per_gpu < 1 or (args.workers is not None and args.workers < 1):
        parser.error('--per-gpu and --workers must be positive')
    models_dir = args.route_b.resolve() if args.route_b else None
    runs = [r for r in recordings(args.pilot, models_dir) if not args.only or r.task in args.only]
    gpu_ids = queue.visible_gpus() if args.run else []
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 32))
    workers = args.workers or max(1, cpus // max(2, 2 * len(gpu_ids)))
    for r in runs:
        print(f'{r.status():10} {r.out.relative_to(STUDY)}')
        if args.commands:
            print('  ' + shlex.join(r.command(workers)))
    counts = Counter(r.task for r in runs)
    print(f'{len(runs)} recordings (' + ', '.join(f'{count} {task}' for task, count in counts.items()) + ')')
    if not args.run:
        return 0
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_PARTITION') not in {
            'a100', 'a100-fast', 'a100-80g'}:
        parser.error('--run belongs inside a sciCORE A100 job')
    if models_dir is not None:
        for r in runs:
            if r.first_metadata() is None:
                parser.error(f'missing or incomplete first recording {r.first}')
            if not r.models.is_file():
                parser.error(f'missing per-slot models {r.models}')
    stagger = args.stagger if args.stagger is not None else (0 if args.pilot else 30)
    from filelock import FileLock
    with FileLock(str(DATA / 'queue.lock'), timeout=0):
        status = queue.run_queue(runs, gpu_ids, args.per_gpu, workers, 1, False, 1.5, stagger, data=DATA)
    return status or int(any(r.status() != 'done' for r in runs))


if __name__ == '__main__':
    sys.exit(main())
