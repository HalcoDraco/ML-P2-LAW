#!/usr/bin/env python
"""The fresh runs of the reset policies (reset_policies.py; Pablo's request of 2026-12-10): list them, queue them in
an approved sciCORE A100 job, then check them.

A reset starts a run again: new initial noise z, t = 1 and the pass count back to 0, at the same problem, N and T. A
fresh run does not depend on the way that flagged the run, so one set serves every way and policy. Every run that any
of the four ways flags doomed first on B or C, with stage 15's per-action cutoffs or the decisions report's
keep-answer cutoffs (data/p2/resets/selection.json, written by `reset_policies --select` before this job), is
recorded REPLICAS = 5 times with new noise. One recording per task, test set (B, or GSM8K's C), setting and replica r
holds the selected problems of that setting in increasing order, with seed SEED_BASE + r (401-405; the recorded runs
used 100 + k and 200 + k, the learned-detection study's seed2 300 + k). Each is made exactly like stage 12's new
recordings (p2_recordings, mode first_v2): the signals and the correctness at every pass, Route A's nine vectors,
Route B+s's features of the kept per-slot bundles and part 1's Route B features, in
data/p2/resets/recordings/<model>/<B|C>_steps<N>_T<T>_n<n>_bs<b>_seed<400 + r>/.

--check, in a CPU job after the recordings: every recording passes stage 12's check of a new recording
(p2_postflight.verify_new), and every fresh run starts from initial tokens that differ from its recorded run's and
from the other replicas'. Writes data/p2/resets/verification.json. --dashboard then refreshes the dashboard with
links named resets_<recording> in data/dashboard_recordings/ (only what changed is rebuilt).

From the repo root (sciCORE, after `source scripts/scicore/env.sh`):
    .venv/bin/python experiments_pablo/settled_wrong_detection/lib/reset_runs.py [--commands]
    sbatch ... scripts/scicore/queue.sbatch experiments_pablo/settled_wrong_detection/lib/reset_runs.py --run
    .venv/bin/python -u experiments_pablo/settled_wrong_detection/lib/reset_runs.py --check
    .venv/bin/python -u experiments_pablo/settled_wrong_detection/lib/reset_runs.py --dashboard
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))

from experiments_pablo.settled_wrong_detection.lib.p2_recordings import (  # noqa: E402
    P2, P2Recording, chosen_loss, queue)


RESETS = P2 / 'resets'
SELECTION = RESETS / 'selection.json'
VERIFICATION = RESETS / 'verification.json'
REPLICAS = 5        # fresh runs recorded per selected run: policy 3 resets at most 5 times
SEED_BASE = 400     # replica r has seed SEED_BASE + r
DASHBOARD_PREFIX = 'resets_'


@dataclass
class ResetRecording(P2Recording):
    """One replica of the selected runs of a setting: chunk is the test set ('B' or 'C')."""
    replica: int = 1

    @property
    def split(self):
        return self.chunk

    @property
    def seed(self):
        return SEED_BASE + self.replica

    @property
    def name(self):
        return f'{self.chunk}_steps{self.N}_T{self.T:g}_n{len(self.ids)}_bs{self.batch_size}_seed{self.seed}'

    @property
    def out(self):
        return RESETS / 'recordings' / self.spec['model'] / self.name


def read_selection():
    if not SELECTION.is_file():
        raise SystemExit(f'{SELECTION} is missing: run `reset_policies --select` first')
    return json.loads(SELECTION.read_text())


def reset_recordings(selection=None, loss=None):
    """Every fresh recording, in task, test set, setting and replica order."""
    selection = selection or read_selection()
    losses = (loss or chosen_loss(),)
    if selection['replicas'] != REPLICAS or selection['seed_base'] != SEED_BASE:
        raise ValueError(f'{SELECTION}: other replicas or seeds than this queue')
    runs = []
    for task, splits in selection['tasks'].items():
        for split, entry in splits.items():
            for setting in entry['settings']:
                if setting['ids']:
                    runs += [ResetRecording(task, split, setting['N'], setting['T'], setting['ids'], 'first_v2', losses,
                                            replica=r) for r in range(1, REPLICAS + 1)]
    names = [(r.task, r.name) for r in runs]
    if len(set(names)) != len(names):
        raise ValueError('two fresh recordings share a name')
    return runs


def initial_tokens(folder):
    """The first pass's input tokens z of every problem of a recording (step 0's decode), each over its own generated
    slots: GSM8K pads every problem to the recording's longest generation with -1, so widths differ between
    recordings."""
    import numpy as np

    folder = Path(folder)
    with np.load(folder / 'step0.npz', allow_pickle=False) as data, \
            np.load(folder / 'metrics.npz', allow_pickle=False) as metrics:
        z, gen_len = data['sample_id'], metrics['gen_len']
    assert z.shape[0] == len(gen_len) and z.shape[1] == gen_len.max()
    return [z[i, :g] for i, g in enumerate(gen_len)]


def recorded_tokens(task, split):
    """{(N, T, problem): z} of the recorded runs of a test set (stage 12's sources)."""
    from experiments_pablo.settled_wrong_detection.lib.p2_rows import sources

    tokens = {}
    for source in sources(task, split):
        z = initial_tokens(source.trajectory)
        for i, problem in enumerate(source.ids):
            tokens[source.N, source.T, problem] = z[i]
    return tokens


def check(runs):
    """Stage 12's check of each fresh recording, and its new noise; then the dashboard."""
    import numpy as np

    from experiments_pablo.settled_wrong_detection.lib.p2_postflight import verify_new

    counts, sizes, hosts, jobs, gpus = Counter(), Counter(), Counter(), Counter(), Counter()
    recorded = {}
    fresh = {}
    for run in runs:
        try:
            meta, _ = verify_new(run)
        except (AssertionError, OSError, ValueError, KeyError) as exc:
            raise RuntimeError(f'{run.out}: {exc}') from exc
        key = (run.task, run.split)
        if key not in recorded:
            recorded[key] = recorded_tokens(*key)
        z = initial_tokens(run.out)
        for i, problem in enumerate(run.ids):
            original = recorded[key][run.N, run.T, problem]
            if z[i].shape != original.shape:
                raise RuntimeError(f'{run.out}: problem {problem} generates {len(z[i])} slots, {len(original)} recorded')
            if np.array_equal(z[i], original):
                raise RuntimeError(f'{run.out}: problem {problem} starts from its recorded run\'s tokens')
            for other in fresh.setdefault((*key, run.N, run.T, problem), []):
                if np.array_equal(z[i], other):
                    raise RuntimeError(f'{run.out}: problem {problem} starts like another replica')
            fresh[key + (run.N, run.T, problem)].append(z[i])
        counts[run.task, run.split] += 1
        hosts[meta['machine']['host']] += 1
        jobs[meta['machine']['slurm_job_id']] += 1
        gpus[meta['versions']['gpu']] += 1
        sizes[run.task] += sum(f.stat().st_size for f in run.out.iterdir() if f.is_file())
        print(f'Verified {sum(counts.values())}/{len(runs)} {run.task}/{run.name}', flush=True)
    summary = dict(recordings={f'{task} {split}': n for (task, split), n in counts.items()},
                   fresh_runs=sum(len(r.ids) for r in runs), problem_passes=sum(len(r.ids) * r.N for r in runs),
                   distinct_starts=sum(len(v) for v in fresh.values()), bytes=dict(sizes), hosts=dict(hosts),
                   jobs=dict(jobs), gpus=dict(gpus), loss=runs[0].losses[0])
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def refresh_dashboard(runs):
    """Link the fresh recordings into the dashboard's sources and rebuild it (only what changed is rebuilt)."""
    from experiments_pablo.settled_wrong_detection.lib.run_recordings import DATA

    source = DATA / 'dashboard_recordings'
    links = []
    for run in runs:
        link = source / run.spec['model'] / f'{DASHBOARD_PREFIX}{run.name}'
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            assert link.resolve() == run.out.resolve(), f'{link}: unexpected target'
        else:
            link.symlink_to(run.out, target_is_directory=True)
        links.append(f'{run.spec["model"]}/{link.name}')
    subprocess.run([sys.executable, '-u', 'scripts/build_dashboard.py', '--raw-dir', str(source), '--offline'],
                   cwd=ROOT, check=True)
    index = (ROOT / 'dashboard/data/index.js').read_text().strip()
    payload = json.loads(index.removeprefix('LAWDash.addIndex(').removesuffix(');'))
    missing = set(links) - {e['path'] for e in payload['experiments']}
    if missing:
        raise RuntimeError(f'the dashboard misses {len(missing)} fresh recordings, e.g. {sorted(missing)[0]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', choices=('sudoku', 'maze', 'gsm8k'), action='append', help='only these tasks')
    parser.add_argument('--commands', action='store_true', help='print every recorder command')
    parser.add_argument('--run', action='store_true', help='run the queue inside an approved sciCORE A100 job')
    parser.add_argument('--check', action='store_true', help='check the finished recordings')
    parser.add_argument('--dashboard', action='store_true', help='refresh the dashboard with the finished recordings')
    parser.add_argument('--per-gpu', type=int, default=3, help='maximum simultaneous recordings per GPU')
    parser.add_argument('--workers', type=int, help='GSM8K scoring processes per recording')
    parser.add_argument('--stagger', type=float, default=30.0, help='seconds between starts on the same GPU')
    args = parser.parse_args()
    if args.per_gpu < 1 or (args.workers is not None and args.workers < 1):
        parser.error('--per-gpu and --workers must be positive')
    runs = [r for r in reset_recordings() if not args.only or r.task in args.only]
    if args.check or args.dashboard:
        if any(r.status() != 'done' for r in runs):
            raise SystemExit('some fresh recordings are not done')
        if args.check:
            summary = check(runs)
            if not args.only:
                VERIFICATION.write_text(json.dumps(summary, indent=2) + '\n')
                print(f'Wrote {VERIFICATION}', flush=True)
        if args.dashboard:
            refresh_dashboard(runs)
        return 0
    gpu_ids = queue.visible_gpus() if args.run else []
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 32))
    workers = args.workers or max(1, cpus // max(2, 2 * len(gpu_ids)))
    for r in runs:
        print(f'{r.status():10} {r.out.relative_to(STUDY)}')
        if args.commands:
            print('  ' + shlex.join(r.command(workers)))
    counts = Counter((r.task, r.split) for r in runs)
    print(f'{len(runs)} recordings (' + ', '.join(f'{n} {task} {split}' for (task, split), n in counts.items())
          + f'), {sum(len(r.ids) for r in runs):,} fresh runs, {sum(len(r.ids) * r.N for r in runs):,} problem-passes')
    print(f'about {sum(r.gpu_s() for r in runs if r.status() != "done") / 3600:.2f} h of GPU stage left '
          '(cost model of the learned-detection queue)')
    if not args.run:
        return 0
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_PARTITION') not in {
            'a100', 'a100-fast', 'a100-80g'}:
        parser.error('--run belongs inside a sciCORE A100 job')
    for r in runs:
        missing = [path for path in (*r.bundles().values(), r.part1_bundle) if not path.is_file()]
        if missing:
            parser.error(f'missing per-slot bundles {missing}')
    RESETS.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock
    with FileLock(str(RESETS / 'queue.lock'), timeout=0):
        status = queue.run_queue(runs, gpu_ids, args.per_gpu, workers, 1, False, 1.5, args.stagger, data=RESETS)
    return status or int(any(r.status() != 'done' for r in runs))


if __name__ == '__main__':
    sys.exit(main())
