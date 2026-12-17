"""List, verify, compose, run or submit the recorded schedule-sweep jobs.

configs/schedule_sweep/catalog.json lists the 48 Slurm jobs of the sweep on sciCORE (Sudoku-Hard and Maze-Hard;
the GSM8K runs have no recipe), with their resources and the sha256 of their recipe. A recipe
(configs/schedule_sweep/evaluation/<task>/schedule-sweeps/<name>.yaml) names the sweep module, the model and the
arguments: `small` is the pilot, `full` the whole grid at 256 passes, `cosine-<T>` one cell of the cosine row,
`sublinear<e>-<T>` and `endpoint08` the linear schedules that end at e (not in Figure A3).

    python -m law_refinement.schedule_sweep.run list cosine          # recipes whose ID contains the text
    python -m law_refinement.schedule_sweep.run verify               # recipes unchanged (sha256 of the catalog)
    python -m law_refinement.schedule_sweep.run compose evaluation/maze/schedule-sweeps/cosine-const2
    python -m law_refinement.schedule_sweep.run run evaluation/sudoku/schedule-sweeps/full
    python -m law_refinement.schedule_sweep.run submit evaluation/sudoku/schedule-sweeps/full   # sbatch, its resources

Each run writes to a new folder under outputs/schedule_sweep/. `small` and `full` run under
scripts/schedule_sweep/watch.sh, as on the cluster: it logs GPU use and ends a job whose GPU stays idle.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import yaml

from law_refinement import paths

CONFIGS = paths.CONFIGS / 'schedule_sweep'
CATALOG = json.loads((CONFIGS / 'catalog.json').read_text())
OUTPUT = paths.OUTPUTS / 'schedule_sweep'
WATCH = paths.ROOT / 'scripts' / 'schedule_sweep' / 'watch.sh'
BATCH_SCRIPT = paths.ROOT / 'scripts' / 'training' / 'batch.sh'   # the cluster environment, then the command
MODULES = {'schedule_sweep.py': 'law_refinement.schedule_sweep.pilot',      # the scripts the recipes name
           'full_schedule_sweep.py': 'law_refinement.schedule_sweep.full'}


def recipe(key):
    path = CONFIGS / (key + '.yaml')
    return yaml.safe_load(path.read_text()), CATALOG[key]


def command(key, output):
    """The command of a recipe, as the original launcher composed it (with the module for the script)."""
    cfg, _ = recipe(key)
    line = [sys.executable, '-m', MODULES[cfg['script']], cfg['model'], str(output), *cfg['arguments']]
    kind = key.rsplit('/', 1)[-1]
    if kind in ('small', 'full'):
        line = ['bash', str(WATCH), kind, str(output), *line]
    return line


def environment():
    return dict(os.environ, MKL_NUM_THREADS='2', OMP_NUM_THREADS='2',
                PYTHONPATH=os.pathsep.join([str(paths.ROOT / 'src'), os.environ.get('PYTHONPATH', '')]))


def verify():
    for key, item in CATALOG.items():
        digest = hashlib.sha256((CONFIGS / (key + '.yaml')).read_bytes()).hexdigest()
        if digest != item['sha256']:
            raise SystemExit(f'{key}: recipe changed')
    print(f'{len(CATALOG)} recipes match the catalog')


def execute(key):
    _, record = recipe(key)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"{record['job']}-", dir=OUTPUT))
    (output / 'origin.json').write_text(json.dumps(dict(recipe=key, **record), indent=2))
    print(f'Output: {output}', flush=True)
    subprocess.run(command(key, output), cwd=paths.ROOT, env=environment(), check=True)


def submit(key):
    item = CATALOG[key]
    r = item['resources']
    OUTPUT.mkdir(parents=True, exist_ok=True)
    line = [str(paths.ROOT / '.venv/bin/python'), '-m', 'law_refinement.schedule_sweep.run', 'run', key]
    # The cluster's default account is used unless SLURM_ACCOUNT names one.
    account = [f"--account={os.environ['SLURM_ACCOUNT']}"] if os.environ.get('SLURM_ACCOUNT') else []
    subprocess.run(['sbatch', '--parsable', *account, f'--chdir={paths.ROOT}', f'--output={OUTPUT}/%j.log',
                    f"--job-name=sweep-{item['job']}", f"--partition={r['partition']}", f"--qos={r['qos']}",
                    f"--time={r['time']}", '--nodes=1', '--ntasks=1', f"--cpus-per-task={r['cpus']}",
                    f"--mem={r['memory']}", f"--gpus-per-task={r['gpus']}", str(BATCH_SCRIPT), *line],
                   check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['list', 'verify', 'compose', 'run', 'submit'])
    parser.add_argument('recipe', nargs='?', default='', help='Recipe ID, or substring for list')
    args = parser.parse_args()
    if args.action == 'list':
        for key, item in CATALOG.items():
            if args.recipe in key or args.recipe == item['job']:
                print(key, item['job'], item['resources']['partition'])
    elif args.action == 'verify':
        verify()
    elif args.recipe not in CATALOG:
        parser.error('unknown recipe (use list)')
    elif args.action == 'compose':
        print(yaml.safe_dump(recipe(args.recipe)[0], sort_keys=False), end='')
        print(shlex.join(command(args.recipe, OUTPUT / '<new folder>')))
    elif args.action == 'run':
        execute(args.recipe)
    else:
        submit(args.recipe)


if __name__ == '__main__':
    main()
