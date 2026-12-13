#!/usr/bin/env python
"""Fresh runs for the frontier of passes taken against accuracy under the reset policies (Pablo's request of
2026-12-12, late evening; reset_frontier.py).

For each target accuracy, the frontier chooses a rule's cutoffs on A for the fewest passes under a reset policy, then
replays them on B and C. Its cutoffs range over every value, so any run of A, B or C may be reset, and policy k takes
up to k fresh runs, taken in turn (reset_policies.chain, averaged over the 5 starting fresh runs). Every run therefore
needs 5 fresh runs. Before this request:
- A: one per run (reset_runs_a.py, chunk Ak with seed 500 + k, data/p2/resets_a/recordings/);
- B and C: five per run that a rule flagged doomed first at stage 15's or the keep-answer cutoffs (reset_runs.py,
  data/p2/resets/selection.json, seeds 401-405, data/p2/resets/recordings/).
This queue records the rest, mode first_v2 like every fresh run (p2_recordings: the signals, the correctness at every
pass, Route A's nine vectors, Route B+s's and part 1's Route B features), into
data/p2/reset_frontier/recordings/<model>/<name>/:
- A, replicas r = 2..5: each recording of A (chunk Ak at one setting, stage 12's sources) again with seed
  100 (r + 4) + k (600 + k to 900 + k), the same problems in the same order and the same batch size.
- B and C, replicas r = 1..5: each recording of B or C (chunk Bk at one setting; GSM8K's C is chunk B4) with the
  problems the selection did not take, in the recording's order, seed 1000 + 100 r + k.
Seeds already used: the recorded runs 100 + k (A) and 200 + k (B, C), the learned-detection study's seed2 300 + k,
the fresh runs of B and C 401-405, those of A 500 + k.

--run, in approved GPU jobs on any A100 40 GB node: the jobs share the list of recordings through claims in
data/p2/reset_frontier/claims/ (reset_runs_a.run_shared), longest first; the queue log is
data/p2/reset_frontier/queue.log.
--check, after the jobs (a CPU job or the login CPU): stage 12's check of each recording (p2_postflight.verify_new),
its problems against its recorded run's, and every fresh run's initial tokens against its recorded run's and its
other replicas' (A's replica 1 included). Writes data/p2/reset_frontier/verification.json.

From the repo root (sciCORE, after `source scripts/scicore/env.sh`):
    .venv/bin/python experiments_pablo/settled_wrong_detection/lib/reset_frontier_runs.py [--commands] [--only-split A]
    sbatch ... scripts/scicore/queue.sbatch experiments_pablo/settled_wrong_detection/lib/reset_frontier_runs.py --run
    .venv/bin/python -u experiments_pablo/settled_wrong_detection/lib/reset_frontier_runs.py --check
"""

import argparse
import json
import os
import shlex
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))

from experiments_pablo.settled_wrong_detection.lib.p2_recordings import (  # noqa: E402
    P2, P2Recording, chosen_loss, queue)
from experiments_pablo.settled_wrong_detection.lib.reset_runs_a import (  # noqa: E402
    estimate_minutes, problem_ids, run_shared)


FRONTIER = P2 / 'reset_frontier'
VERIFICATION = FRONTIER / 'verification.json'
TASKS = ('sudoku', 'maze', 'gsm8k')
REPLICAS = 5            # fresh runs per run: policy 5 resets at most 5 times
A_REPLICAS = (2, 3, 4, 5)  # replica 1 of A is reset_runs_a.py's
TEST_REPLICAS = (1, 2, 3, 4, 5)


def a_seed(replica, k):
    return 100 * (replica + 4) + k


def test_seed(replica, k):
    return 1000 + 100 * replica + k


@dataclass
class FrontierRecording(P2Recording):
    """One replica of the fresh runs of one recording of A, B or C (chunk Ak or Bk at one setting)."""
    test: str = 'A'     # the split: 'A', 'B' or 'C' (GSM8K's C is chunk B4)
    replica: int = 1

    @property
    def split(self):
        return self.test

    @property
    def seed(self):
        k = int(self.chunk[1:])
        return a_seed(self.replica, k) if self.test == 'A' else test_seed(self.replica, k)

    @property
    def out(self):
        return FRONTIER / 'recordings' / self.spec['model'] / self.name


def selected_ids():
    """{(task, split, N, T): set of problems} that already have 5 fresh runs (data/p2/resets/selection.json)."""
    from experiments_pablo.settled_wrong_detection.lib.reset_runs import read_selection

    out = {}
    for task, splits in read_selection()['tasks'].items():
        for split, entry in splits.items():
            for setting in entry['settings']:
                out[task, split, setting['N'], float(setting['T'])] = set(setting['ids'])
    return out


def frontier_recordings(tasks=TASKS, splits=('A', 'B', 'C'), loss=None):
    """[(fresh recording, recorded source)] in task, split, source and replica order."""
    from experiments_pablo.settled_wrong_detection.lib.p2_evaluate import SPLITS
    from experiments_pablo.settled_wrong_detection.lib.p2_rows import sources
    from experiments_pablo.settled_wrong_detection.lib.reset_runs_a import SEED_BASE as A_FIRST

    losses = (loss or chosen_loss(),)
    taken = selected_ids()
    pairs = []
    for task in tasks:
        for split in ('A', *SPLITS[task]):
            if split not in splits:
                continue
            for source in sources(task, split):
                k = int(source.chunk[1:])
                recorded = queue.SEED_BASE[source.chunk[0]] + k
                if not source.name.endswith(f'_seed{recorded}'):
                    raise ValueError(f'{task} {split}: {source.name}: expected seed {recorded}')
                if split == 'A':
                    ids, replicas = list(source.ids), A_REPLICAS
                    if any(a_seed(r, k) == A_FIRST + k for r in replicas):
                        raise ValueError('a replica of A would reuse the first fresh run of A')
                else:
                    done = taken[task, split, source.N, float(source.T)]
                    ids, replicas = [i for i in source.ids if i not in done], TEST_REPLICAS
                if not ids:
                    continue
                for r in replicas:
                    pairs.append((FrontierRecording(task, source.chunk, source.N, source.T, ids, 'first_v2', losses,
                                                    test=split, replica=r), source))
    names = [(run.task, run.name) for run, _ in pairs]
    if len(set(names)) != len(names):
        raise ValueError('two fresh recordings share a name')
    seeds = Counter((run.task, run.N, run.T, run.seed) for run, _ in pairs)
    if max(seeds.values(), default=1) > 1:
        raise ValueError('two fresh recordings of one setting share a seed')
    return pairs


def first_fresh_of_a():
    """{(task, N, T, chunk): folder} of A's replica 1 (reset_runs_a.py)."""
    from experiments_pablo.settled_wrong_detection.lib.reset_runs_a import fresh_recordings

    return {(run.task, run.N, float(run.T), run.chunk): run.out for run, _ in fresh_recordings()}


def verify_one(job):
    """One fresh recording: stage 12's check, its problems, and its initial tokens against its recorded run's.
    Returns its machine, size and initial tokens {problem: z}. job: (fresh recording, recorded source) or, for A's
    replica 1, (None, folder, task, ids)."""
    import numpy as np

    from experiments_pablo.settled_wrong_detection.lib.p2_postflight import verify_new
    from experiments_pablo.settled_wrong_detection.lib.reset_runs import initial_tokens

    if job[0] is None:
        _, folder, task, ids = job
        if problem_ids(folder, task) != ids:
            raise RuntimeError(f'{folder}: holds other problems than its recorded run')
        return dict(z=dict(zip(ids, initial_tokens(folder), strict=True)))
    run, source = job
    try:
        meta, _ = verify_new(run)
    except (AssertionError, OSError, ValueError, KeyError) as exc:
        raise RuntimeError(f'{run.out}: {exc}') from exc
    if problem_ids(run.out, run.task) != run.ids:
        raise RuntimeError(f'{run.out}: holds other problems than its queue entry')
    original = dict(zip(problem_ids(source.trajectory, run.task), initial_tokens(source.trajectory), strict=True))
    z = dict(zip(run.ids, initial_tokens(run.out), strict=True))
    for problem, tokens in z.items():
        if tokens.shape != original[problem].shape:
            raise RuntimeError(f'{run.out}: problem {problem} generates {len(tokens)} slots, '
                               f'{len(original[problem])} recorded')
        if np.array_equal(tokens, original[problem]):
            raise RuntimeError(f"{run.out}: problem {problem} starts from its recorded run's tokens")
    return dict(z=z, host=meta['machine']['host'], job=meta['machine']['slurm_job_id'], gpu=meta['versions']['gpu'],
                size=sum(f.stat().st_size for f in run.out.iterdir() if f.is_file()))


def check(pairs, workers=1):
    """Stage 12's check of each fresh recording, its problems, and its new noise against its recorded run and the
    other replicas (A's replica 1 included), the recordings read by `workers` processes."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    first_a = first_fresh_of_a()
    jobs = list(pairs)
    firsts = sorted({(run.task, run.N, float(run.T), run.chunk): (None, first_a[run.task, run.N, float(run.T), run.chunk],
                                                                  run.task, list(source.ids))
                     for run, source in pairs if run.split == 'A'}.items())
    jobs += [job for _, job in firsts]
    keys = [(run.task, run.N, float(run.T)) for run, _ in pairs] + [key[:3] for key, _ in firsts]
    counts, sizes, hosts, slurm, gpus = Counter(), Counter(), Counter(), Counter(), Counter()
    starts = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for done, (job, key, result) in enumerate(zip(jobs, keys, pool.map(verify_one, jobs, chunksize=1)), 1):
            for problem, z in result['z'].items():
                seen = starts.setdefault((*key, problem), set())
                code = (z.shape, z.tobytes())
                if code in seen:
                    raise RuntimeError(f'{job[1] if job[0] is None else job[0].out}: problem {problem} starts like '
                                       'another fresh run')
                seen.add(code)
            if job[0] is not None:
                run = job[0]
                counts[run.task, run.split] += 1
                hosts[result['host']] += 1
                slurm[result['job']] += 1
                gpus[result['gpu']] += 1
                sizes[run.task] += result['size']
            if done % 50 == 0 or done == len(jobs):
                print(f'Verified {done}/{len(jobs)}', flush=True)
    per_run = Counter(len(v) for v in starts.values())
    summary = dict(recordings={f'{task} {split}': n for (task, split), n in counts.items()},
                   fresh_runs=sum(len(r.ids) for r, _ in pairs), problem_passes=sum(len(r.ids) * r.N for r, _ in pairs),
                   distinct_starts_per_run={str(k): v for k, v in sorted(per_run.items())}, bytes=dict(sizes),
                   hosts=dict(hosts), jobs=dict(slurm), gpus=dict(gpus), loss=pairs[0][0].losses[0])
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', choices=TASKS, action='append', help='only these tasks')
    parser.add_argument('--only-split', choices=('A', 'B', 'C'), action='append', help='only these splits')
    parser.add_argument('--commands', action='store_true', help='print every recorder command')
    parser.add_argument('--run', action='store_true',
                        help='record, sharing the queue with any other job of it (inside approved sciCORE A100 jobs)')
    parser.add_argument('--check', action='store_true', help='check the finished recordings')
    parser.add_argument('--per-gpu', type=int, default=3, help='maximum simultaneous recordings per GPU')
    parser.add_argument('--workers', type=int, help='GSM8K scoring processes per recording')
    parser.add_argument('--stagger', type=float, default=15.0, help='seconds between starts on the same GPU')
    parser.add_argument('--check-workers', type=int, default=1, help='processes reading the recordings in --check')
    args = parser.parse_args()
    if args.per_gpu < 1 or (args.workers is not None and args.workers < 1):
        parser.error('--per-gpu and --workers must be positive')
    pairs = frontier_recordings(tasks=tuple(args.only) if args.only else TASKS,
                                splits=tuple(args.only_split) if args.only_split else ('A', 'B', 'C'))
    runs = [run for run, _ in pairs]
    if args.check:
        if any(r.status() != 'done' for r in runs):
            raise SystemExit('some fresh recordings are not done')
        summary = check(pairs, args.check_workers)
        if not args.only and not args.only_split:
            VERIFICATION.write_text(json.dumps(summary, indent=2) + '\n')
            print(f'Wrote {VERIFICATION}', flush=True)
        return 0
    gpu_ids = queue.visible_gpus() if args.run else []
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 32))
    workers = args.workers or max(1, cpus // max(2, 2 * len(gpu_ids)))
    for r in runs:
        print(f'{r.status():10} {r.out.relative_to(STUDY)}')
        if args.commands:
            print('  ' + shlex.join(r.command(workers)))
    counts = Counter((r.task, r.split) for r in runs)
    left = [r for r in runs if r.status() != 'done']
    print(f'{len(runs)} recordings (' + ', '.join(f'{n} {task} {split}' for (task, split), n in counts.items())
          + f'), {sum(len(r.ids) for r in runs):,} fresh runs, {sum(len(r.ids) * r.N for r in runs):,} problem-passes; '
          f'{len(left)} not done, about {sum(estimate_minutes(r) for r in left) / 60:.1f} h of recording time '
          '(reset_runs_a.ESTIMATE)')
    if not args.run:
        return 0
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_PARTITION') not in {'a100', 'a100-fast'}:
        parser.error('--run belongs inside a sciCORE A100 40 GB job (a100 or a100-fast)')
    for r in runs:
        missing = [path for path in (*r.bundles().values(), r.part1_bundle) if not path.is_file()]
        if missing:
            parser.error(f'missing per-slot bundles {missing}')
    return run_shared(runs, gpu_ids, args.per_gpu, workers, args.stagger, data=FRONTIER)


if __name__ == '__main__':
    sys.exit(main())
