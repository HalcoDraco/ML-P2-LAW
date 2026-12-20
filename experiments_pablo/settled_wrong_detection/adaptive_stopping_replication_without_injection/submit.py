"""Submit from the repo root. The append-only manifest supports resuming a partial submission.

Failed attempts are kept in the manifest as '<name>-attemptK' (attempt 1: the recorder crashed on
the metadata of a direct download, notebook 2026-12-20), so 'all' submits them again.

Run reuse.py first: Maze and GSM8K recordings come from the first replication, so the A100
arrays only record Sudoku and are smaller than the first replication's (8, 12 and 20 tasks).
"""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
MANIFEST = DATA / 'jobs.jsonl'
PREFIX = 'law-noinj-'


def completed(jid):
    states = subprocess.run(['sacct', '-X', '-n', '-P', '-j', jid, '-o', 'State'], capture_output=True,
                            text=True).stdout.split()
    return bool(states) and set(states) == {'COMPLETED'}


def submit(name, command, cpus, gb, minutes, after=(), array=None, gpu=False, partition=None, on_failure=False,
           script=None):
    if name in jobs:
        return
    partition = partition or ('a100,a100-fast' if gpu else 'scicore-fast')
    qos = 'a100-6hours' if gpu else ('fast' if partition == 'scicore-fast' else '1day')
    log = '.cache/slurm/' + PREFIX + name + ('-%A_%a.out' if array else '-%j.out')
    args = ['sbatch', '--parsable', '--account=boguno0000', '--partition=' + partition, '--qos=' + qos,
            '--job-name=' + PREFIX + name, '--cpus-per-task=' + str(cpus), f'--mem={gb}G',
            f'--time={minutes//60:02}:{minutes%60:02}:00', '--output=' + log, '--kill-on-invalid-dep=yes']
    if gpu:
        args += ['--gres=gpu:1']
    # A job that already completed may be gone from the controller, which would reject the dependency.
    after = [k for k in after if not completed(jobs[k])]
    if after:
        condition = 'afterany' if on_failure else 'afterok'
        args += [f'--dependency={condition}:' + ':'.join(jobs[k] for k in after)]
    if array:
        args += [f'--array=0-{array-1}']
    args.extend([str(script or HERE / 'job.sh'), *command.split()])
    jid = subprocess.check_output(args, text=True).strip().split(';')[0]
    assert jid.isdigit(), jid
    jobs[name] = jid
    print(jid, name, after, flush=True)
    with MANIFEST.open('a') as f:
        print(json.dumps(dict(id=jid, name=name, after=after, args=args)), file=f)


def initial():
    assert (DATA / 'reused.json').is_file(), 'run reuse.py first'
    submit('tests', '', 4, 16, 30, script=HERE / 'tests.sh')
    submit('check', 'check_models', 4, 32, 20, ['tests'])
    submit('first', 'sample first', 16, 96, 75, ['check'], array=2, gpu=True)
    submit('slots', 'slots', 4, 64, 60, ['first'], gpu=True)


def recordings():
    submit('originals', 'sample originals', 16, 96, 125, ['slots'], array=4, gpu=True)
    submit('postflight', 'replication originals', 12, 64, 120, ['originals'])
    submit('fresh', 'sample fresh', 16, 96, 240, ['slots'], array=8, gpu=True)
    submit('verify5', 'replication fresh', 16, 64, 150, ['fresh', 'postflight'])
    submit('verify1', 'replication one', 4, 32, 150, ['fresh', 'postflight'])


TASKS = ('sudoku', 'maze', 'gsm8k')


def training():
    submit('sudoku-grid', 'heads full sudoku', 12, 144, 720, ['postflight'], array=5, partition='scicore')
    submit('sudoku-base', 'heads base sudoku', 20, 80, 240, ['postflight'])
    for task, cores, gb in zip(TASKS, (28, 24, 20), (192, 96, 80), strict=True):
        deps = ['sudoku-base', 'sudoku-grid'] if task == 'sudoku' else ['postflight']
        submit('cv-' + task, 'heads cv ' + task, cores, gb, 600 if task == 'sudoku' else 355, deps,
               partition='scicore' if task == 'sudoku' else 'scicore-fast')
        submit('refit-' + task, 'heads refit ' + task, 12, 96, 350, ['cv-' + task])


def evaluation():
    submit('freeze', 'evaluate freeze', 2, 24, 60, ['refit-' + t for t in TASKS])
    submit('settled', 'evaluate settled', 24, 96, 240, ['freeze'])
    for task in TASKS:
        submit('score-' + task, 'evaluate score ' + task, 4, 64, 180, ['freeze'])
        submit('folds-' + task, 'heads folds ' + task, 6, 96, 350, ['freeze'])
        submit('tables-' + task, 'evaluate tables ' + task, 8, 96, 300,
               ['score-' + task, 'folds-' + task, 'verify5', 'verify1'])
    submit('policy', 'evaluate results', 4, 48, 120, ['tables-' + t for t in TASKS])


def reporting():
    submit('dashboard', 'dashboard', 16, 160, 360, ['verify5', 'verify1'])
    submit('models', 'reports models_report', 4, 48, 150, ['policy'])
    submit('reset', 'reports reset_policies', 4, 48, 150, ['policy', 'settled'])
    submit('detection', 'reports settled_detection', 4, 64, 150, ['settled', *['score-' + t for t in TASKS]])
    submit('audit', 'audit', 4, 32, 60, ['models', 'reset', 'detection'])
    submit('ledger', 'status --finish', 1, 4, 10,
           ['dashboard', 'audit', 'models', 'reset', 'detection', 'policy', 'settled', 'verify5', 'verify1',
            'sudoku-grid', 'sudoku-base', *[f'{phase}-{t}' for t in TASKS
                                          for phase in ('cv', 'refit', 'score', 'folds', 'tables')]],
           on_failure=True)


if __name__ == '__main__':
    DATA.mkdir(parents=True, exist_ok=True)
    Path('.cache/slurm').mkdir(parents=True, exist_ok=True)
    MANIFEST.touch(exist_ok=True)
    jobs = {row['name']: row['id'] for row in map(json.loads, MANIFEST.read_text().splitlines())}
    groups = (initial, recordings, training, evaluation, reporting)
    if sys.argv[1:] == ['all']:
        for group in groups:
            group()
    else:
        {group.__name__: group for group in groups}[sys.argv[1]]()
