#!/usr/bin/env python
"""Stage 12 (part 2): list part 2's 196 recordings, or run them inside a sciCORE A100 job (--run).

Every recording has the study block version 2 and Route A's nine vectors and Route B's features of part 2's per-slot
bundles (<output>/p2/route_b_models/<model>_plus_<loss>.npz, stored in route_b.npz as the versions 'plus_<loss>';
B-s was dropped at stage 11, hidden_states.P2_ROUTE_B_VERSIONS):
  (a) third     32 replays of stage 3's first recordings (Sudoku and Maze A0, GSM8K A0-A1) with the same seeds and
                batches. The recorder stops unless the trajectory hashes equal the first recording's. Only
                route_a.npz and route_b.npz are written, in <output>/p2/replays/<model>/<recording>/.
  (b) first_v2  164 new recordings: the B chunks of part 1's queue (Sudoku and Maze B0, GSM8K B0-B1), and Sudoku and
                Maze chunks A1-A3 and B1-B3 of the splits, at part 1's settings (11 for Sudoku and Maze, 5 for GSM8K),
                seeds 100 + k (A) and 200 + k (B). Every file of a first recording except the sample of block outputs,
                in <output>/p2/recordings/<model>/<recording>/.
The original study also replayed part 1's B chunks and saved part 1's Route B features (route_b_part1.npz) with each
new recording; the delivered version does neither (PART1_REFERENCE = False).
The per-slot loss is the one chosen at stage 11 (<output>/p2/route_b_models/loss.json, or --loss); --both-losses also
applies the other loss's bundles. --pilot cuts every recording to its first 8 problems and 8 passes, into
<output>/p2/pilot/ (the replays repeat the pilot first recordings).

From the repo root:
    python -m law_refinement.adaptive_stopping.p2_recordings --commands   # list them with their recorder commands
On the cluster, pipeline.sample (originals) records them and pipeline.recordings (originals) checks them, both
submitted by scripts/adaptive_stopping/submit.py.
"""

import argparse
import hashlib
import json
import os
import shlex
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


from law_refinement.paths import ROOT  # noqa: E402

from law_refinement.adaptive_stopping import recording_queue as queue  # noqa: E402
from law_refinement.adaptive_stopping import run_recordings as part1  # noqa: E402
from law_refinement.adaptive_stopping.hidden_states import (  # noqa: E402
    P2_ROUTE_B_VERSIONS, ROUTE_B_LOSSES, VERSION_2)


# The delivered study has no Part 1 per-slot models to compare with: only the sampled A chunks are replayed.
PART1_REFERENCE = False
DATA = part1.DATA
P2 = DATA / 'p2'
MODELS_P2 = P2 / 'route_b_models'
MODELS_P1 = DATA / 'route_b_models'
LOSS_CHOICE = MODELS_P2 / 'loss.json'
NEW_CHUNKS = {'sudoku': ('A1', 'A2', 'A3', 'B1', 'B2', 'B3'), 'maze': ('A1', 'A2', 'A3', 'B1', 'B2', 'B3')}
MODES = ('third', 'first_v2')
FIRST_FILES = ('meta.json', 'metrics.npz', 'topk.npz', 'step0.npz', 'problems.jsonl', 'decodes.jsonl',
               'decodes_step0.jsonl')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def chosen_loss():
    """The per-slot loss chosen at stage 11 (LOSS_CHOICE), or None before it."""
    if not LOSS_CHOICE.is_file():
        return None
    loss = json.loads(LOSS_CHOICE.read_text())['loss']
    if loss not in ROUTE_B_LOSSES:
        raise ValueError(f'{LOSS_CHOICE}: unknown loss {loss}')
    return loss


@dataclass
class P2Recording:
    task: str
    chunk: str
    planned_steps: int
    T: float
    ids: list[int]
    mode: str
    losses: tuple
    pilot: bool = False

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
        return P2 / 'pilot' if self.pilot else P2

    @property
    def out(self):
        return self.data / ('replays' if self.mode == 'third' else 'recordings') / self.spec['model'] / self.name

    @property
    def first(self):
        """The recording whose trajectory files the rows read: part 1's first recording (third), or this one."""
        if self.mode == 'first_v2':
            return self.out
        return (DATA / 'pilot' if self.pilot else DATA) / 'recordings' / self.spec['model'] / self.name

    @property
    def part1(self):
        """Part 1's queue entry of a replay."""
        return part1.Recording(self.task, self.chunk, self.planned_steps, self.T, self.ids, self.pilot, None)

    def bundles(self):
        return {f'{version}_{loss}': MODELS_P2 / f'{self.spec["model"]}_{version}_{loss}.npz'
                for loss in self.losses for version in P2_ROUTE_B_VERSIONS}

    @property
    def part1_bundle(self):
        return MODELS_P1 / f'{self.spec["model"]}.npz'

    def study(self):
        """The version-2 study block of a finished recording, or None."""
        path = self.out / 'meta.json'
        if not path.is_file():
            return None
        meta = json.loads(path.read_text())
        keys = ('problem_ids', 'steps', 'temperature', 'batch_size', 'seed')
        if tuple(meta.get(key) for key in keys) != (self.ids, self.N, self.T, self.batch_size, self.seed):
            return None
        study = meta.get('settled_wrong_detection', {})
        if study.get('version') != VERSION_2 or study.get('mode') != self.mode:
            return None
        return study

    def status(self):
        if not self.out.exists():
            return 'pending'
        study = self.study()
        if study is None or not all((self.out / name).is_file() for name in ('route_a.npz', 'route_b.npz')):
            return 'incomplete'
        expected = {name: sha256(path) for name, path in self.bundles().items() if path.is_file()}
        saved = {name: entry['sha256'] for name, entry in study.get('route_b_bundles', {}).items()}
        if len(expected) != len(self.bundles()) or saved != expected:
            return 'incomplete'
        if self.mode == 'third':
            first = self.part1.first_metadata()
            if first is None or first['trajectory_hashes'] != study['trajectory_hashes']:
                return 'incomplete'
            return 'done'
        if (study['settings'].get('metrics') != self.spec['metrics']
                or not all((self.out / name).is_file() for name in FIRST_FILES)):
            return 'incomplete'
        if PART1_REFERENCE and (not (self.out / 'route_b_part1.npz').is_file()
                or study.get('route_b_part1', {}).get('sha256') != (sha256(self.part1_bundle)
                                                                     if self.part1_bundle.is_file() else None)):
            return 'incomplete'
        return 'done'

    def gpu_s(self):
        return queue.COST[self.task]['gpu'] * len(self.ids) * self.N

    def estimate_s(self):
        cost = queue.COST[self.task]
        return cost['start'] + self.gpu_s() + cost['tail'] * len(self.ids) * self.N

    def mem_gib(self):
        if self.task == 'gsm8k':
            return 6.0 if self.pilot else 19.5
        return 4.0

    def command(self, workers):
        cmd = [sys.executable, str(queue.RECORDER), self.spec['model'], '--problems', ','.join(map(str, self.ids)),
               '--steps', str(self.N), '--temperature', str(self.T), '--batch-size', str(self.batch_size),
               '--seed', str(self.seed), '--metrics', self.spec['metrics'], '--out-dir', str(self.out)]
        if self.task == 'gsm8k':
            cmd += ['--workers', str(workers)]
        cmd += ['--p2-route-b', *(f'{name}={path}' for name, path in self.bundles().items())]
        if self.mode == 'third':
            cmd += ['--repeat-from', str(self.first)]
        elif PART1_REFERENCE:
            cmd += ['--p2-part1-route-b', str(self.part1_bundle)]
        return cmd


def recordings_p2(losses=('focal',), pilot=False):
    """Part 2's queue: part 1's queue in its order (A chunks replayed; B chunks recorded anew unless PART1_REFERENCE),
    then the 132 new Sudoku and Maze recordings."""
    runs = [P2Recording(r.task, r.chunk, r.planned_steps, r.T, r.ids, 'third', tuple(losses), pilot)
            for r in part1.recordings(pilot=pilot)]
    if not PART1_REFERENCE:
        for r in runs:
            if r.chunk.startswith('B'):
                r.mode = 'first_v2'
    splits = queue.load_splits()
    for task, chunks in NEW_CHUNKS.items():
        spec = queue.TASKS[task]
        settings = [(spec['N'], spec['T']), *queue.GRID[task]]
        seen = {p for r in part1.recordings() if r.task == task for p in r.ids}  # part 1's full chunks
        for chunk in chunks:
            ids = queue.chunk_ids(splits, task, chunk)
            if len(set(ids)) != spec['chunk'] or seen.intersection(ids):
                raise ValueError(f'the {task} split is missing distinct problems for {chunk}')
            seen.update(ids)
            for N, T in settings:
                runs.append(P2Recording(task, chunk, N, T, ids[:8] if pilot else ids, 'first_v2', tuple(losses), pilot))
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--loss', choices=ROUTE_B_LOSSES,
                        help=f'the per-slot loss chosen at stage 11 (default: {LOSS_CHOICE})')
    parser.add_argument('--both-losses', action='store_true', help="also apply the other loss's bundles")
    parser.add_argument('--pilot', action='store_true', help='cut each recording to 8 problems and 8 passes')
    parser.add_argument('--mode', choices=MODES, action='append', help='list or run only these modes')
    parser.add_argument('--only', choices=part1.CHUNKS, action='append', help='list or run only these tasks')
    parser.add_argument('--commands', action='store_true', help='print every recorder command')
    parser.add_argument('--run', action='store_true', help='run the queue inside an approved sciCORE A100 job')
    parser.add_argument('--per-gpu', type=int, default=3, help='maximum simultaneous recordings per GPU')
    parser.add_argument('--workers', type=int, help='GSM8K scoring processes per recording')
    parser.add_argument('--stagger', type=float, help='seconds between starts on the same GPU (pilot 0, full 30)')
    args = parser.parse_args()
    if args.per_gpu < 1 or (args.workers is not None and args.workers < 1):
        parser.error('--per-gpu and --workers must be positive')
    loss = args.loss or chosen_loss()
    if loss is None and args.run:
        parser.error(f'--run needs the loss chosen at stage 11 ({LOSS_CHOICE}) or --loss')
    losses = (loss or 'focal',) + ((tuple(l for l in ROUTE_B_LOSSES if l != loss)) if args.both_losses else ())
    if loss is None:
        print('No loss chosen yet: listing with the focal bundles.')
    runs = [r for r in recordings_p2(losses, args.pilot)
            if (not args.only or r.task in args.only) and (not args.mode or r.mode in args.mode)]
    gpu_ids = queue.visible_gpus() if args.run else []
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 32))
    workers = args.workers or max(1, cpus // max(2, 2 * len(gpu_ids)))
    for r in runs:
        print(f'{r.status():10} {r.mode:8} {r.out}')
        if args.commands:
            print('  ' + shlex.join(r.command(workers)))
    counts = Counter((r.mode, r.task) for r in runs)
    print(f'{len(runs)} recordings (' + ', '.join(f'{n} {mode} {task}' for (mode, task), n in counts.items()) + ')')
    print(f'about {sum(r.gpu_s() for r in runs if r.status() != "done") / 3600:.2f} h of GPU stage left '
          '(estimated from the A100 recording timings)')
    if not args.run:
        return 0
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_PARTITION') not in {
            'a100', 'a100-fast', 'a100-80g'}:
        parser.error('--run belongs inside a sciCORE A100 job')
    for r in runs:
        missing = [path for path in r.bundles().values() if not path.is_file()]
        if missing:
            parser.error(f'missing per-slot bundles {missing}')
        if r.mode == 'third' and r.part1.first_metadata() is None:
            parser.error(f'missing or incomplete first recording {r.first}')
        if r.mode == 'first_v2' and not r.part1_bundle.is_file():
            parser.error(f"missing part 1's per-slot bundle {r.part1_bundle}")
    stagger = args.stagger if args.stagger is not None else (0 if args.pilot else 30)
    data = P2 / 'pilot' if args.pilot else P2
    data.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock
    with FileLock(str(data / 'queue.lock'), timeout=0):
        status = queue.run_queue(runs, gpu_ids, args.per_gpu, workers, 1, 1.5, stagger, data=data)
    return status or int(any(r.status() != 'done' for r in runs))


if __name__ == '__main__':
    sys.exit(main())
