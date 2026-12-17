"""Submit the adaptive-stopping study to Slurm as one graph of dependent jobs, from the repository root:

    SLURM_ACCOUNT=<account> .venv/bin/python scripts/adaptive_stopping/submit.py all     # or one group: initial, ...

Each job runs scripts/adaptive_stopping/job.sh <pipeline module> <arguments> with the resources below (CPUs, memory
in GB, minutes), after the jobs it depends on succeed. The append-only manifest <output folder>/jobs.jsonl lets a
partial submission resume: a job already in it is skipped. The models and the output folder come from
configs/adaptive_stopping.toml (or ADAPTIVE_STOPPING_CONFIG), so set them before submitting.

The partition and QoS names are those of sciCORE (University of Basel), where the study ran on A100 40 GB GPUs and
CPU nodes: change them for another cluster. The stages and their order are described in the study's README.md
(src/law_refinement/adaptive_stopping/README.md).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from law_refinement.adaptive_stopping.config import DATA
from law_refinement.paths import ROOT

JOB = Path(__file__).resolve().with_name('job.sh')
MANIFEST = DATA / 'jobs.jsonl'
LOGS = ROOT / '.cache' / 'slurm'
PARTITIONS = dict(gpu=('a100,a100-fast', 'a100-6hours'),  # one A100 40 GB per job
                  cpu=('scicore-fast', 'fast'),           # CPU jobs up to 6 h
                  long=('scicore', '1day'))               # longer CPU jobs
TASKS = ('sudoku', 'maze', 'gsm8k')
jobs = {}  # name -> Slurm job id, from the manifest


def submit(name, command, cpus, gb, minutes, after=(), array=None, kind='cpu', on_failure=False):
    if name in jobs:
        return
    partition, qos = PARTITIONS[kind]
    log = LOGS / ('adaptive-' + name + ('-%A_%a.out' if array else '-%j.out'))
    args = ['sbatch', '--parsable', '--account=' + os.environ['SLURM_ACCOUNT'], '--partition=' + partition,
            '--qos=' + qos, '--job-name=adaptive-' + name, '--chdir=' + str(ROOT), '--cpus-per-task=' + str(cpus),
            f'--mem={gb}G', f'--time={minutes // 60:02}:{minutes % 60:02}:00', '--output=' + str(log),
            '--kill-on-invalid-dep=yes']
    if kind == 'gpu':
        args += ['--gres=gpu:1']
    if after:
        condition = 'afterany' if on_failure else 'afterok'
        args += [f'--dependency={condition}:' + ':'.join(jobs[k] for k in after)]
    if array:
        args += [f'--array=0-{array - 1}']
    args.extend([str(JOB), *command.split()])
    jid = subprocess.check_output(args, text=True).strip().split(';')[0]
    assert jid.isdigit(), jid
    jobs[name] = jid
    print(jid, name, after, flush=True)
    with MANIFEST.open('a') as f:
        print(json.dumps(dict(id=jid, name=name, after=after, args=args)), file=f)


def initial():
    """The checkpoints' check, stage 3 (first recordings of A, 8 GPU workers) and stage 11 (per-slot models)."""
    submit('check', 'check_models', 4, 32, 20)
    submit('first', 'sample first', 16, 96, 75, ['check'], array=8, kind='gpu')
    submit('slots', 'slots', 4, 64, 60, ['first'], kind='gpu')


def recordings():
    """Stage 12: the recordings of A and B with the per-slot models, and 5 fresh runs of every run; their checks."""
    submit('originals', 'sample originals', 16, 96, 125, ['slots'], array=12, kind='gpu')
    submit('postflight', 'recordings originals', 12, 64, 120, ['originals'])
    submit('fresh', 'sample fresh', 16, 96, 240, ['slots'], array=20, kind='gpu')
    submit('verify5', 'recordings fresh', 16, 64, 150, ['fresh', 'postflight'])
    submit('verify1', 'recordings one', 4, 32, 150, ['fresh', 'postflight'])


def training():
    """Stages 13 and 14: every head configuration cross-validated on A, then refit on all of A."""
    submit('sudoku-grid', 'heads full sudoku', 12, 144, 720, ['postflight'], array=5, kind='long')
    submit('sudoku-base', 'heads base sudoku', 20, 80, 240, ['postflight'])
    for task, cores, gb in zip(TASKS, (28, 24, 20), (192, 96, 80), strict=True):
        deps = ['sudoku-base', 'sudoku-grid'] if task == 'sudoku' else ['postflight']
        submit('cv-' + task, 'heads cv ' + task, cores, gb, 600 if task == 'sudoku' else 355, deps,
               kind='long' if task == 'sudoku' else 'cpu')
        submit('refit-' + task, 'heads refit ' + task, 12, 96, 350, ['cv-' + task])


def evaluation():
    """Stage 15 (cutoffs on A), stage 16 (scores on B), settled detection and the reset policies."""
    submit('freeze', 'evaluate freeze', 2, 24, 60, ['refit-' + t for t in TASKS])
    submit('settled', 'evaluate settled', 24, 96, 240, ['freeze'])
    for task in TASKS:
        submit('score-' + task, 'evaluate score ' + task, 4, 64, 180, ['freeze'])
        submit('folds-' + task, 'heads folds ' + task, 6, 96, 350, ['freeze'])
        submit('tables-' + task, 'evaluate tables ' + task, 8, 96, 300,
               ['score-' + task, 'folds-' + task, 'verify5', 'verify1'])
    submit('policy', 'evaluate results', 4, 48, 120, ['tables-' + t for t in TASKS])


def reporting():
    """The three notebooks, the final audit, and the figure data of the report."""
    submit('models', 'reports models_report', 4, 48, 150, ['policy'])
    submit('reset', 'reports reset_policies', 4, 48, 150, ['policy', 'settled'])
    submit('detection', 'reports settled_detection', 4, 64, 150, ['settled', *['score-' + t for t in TASKS]])
    submit('audit', 'audit', 4, 32, 60, ['models', 'reset', 'detection'])
    submit('figures', 'figures --export', 2, 16, 30, ['audit'])


GROUPS = (initial, recordings, training, evaluation, reporting)

if __name__ == '__main__':
    if 'SLURM_ACCOUNT' not in os.environ:
        raise SystemExit('Set SLURM_ACCOUNT to your Slurm account')
    DATA.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    MANIFEST.touch(exist_ok=True)
    jobs.update({row['name']: row['id'] for row in map(json.loads, MANIFEST.read_text().splitlines())})
    if sys.argv[1:] == ['all']:
        for group in GROUPS:
            group()
    else:
        {group.__name__: group for group in GROUPS}[sys.argv[1]]()
