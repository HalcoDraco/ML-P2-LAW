"""Inspect, run or submit historical Maze and Sudoku recipes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REMOTE = '/scicore/home/boguno0000/romero0004/ML-P2-LAW'
CONFIGS = HERE / 'configs'
CATALOG = json.loads((HERE / 'manifests/catalog.json').read_text())


def recipe(key):
    path = CONFIGS / (key + '.yaml')
    return yaml.safe_load(path.read_text()), CATALOG[key]


def install_model(method, cfg):
    import algo
    import hybrid
    import persistent
    import rollout

    if method == 'mixed':
        settings = cfg['algo']
        algo.LAW = rollout.mixed_model(settings['mixed_prior_percent'], cfg['data']['train'],
                                       settings.get('mixed_multinomial_prior', False))
    else:
        algo.LAW = {
            'law': algo.LAW,
            'rollout': rollout.FixedGridPriorRolloutLAW,
            'rollout-nelbo': rollout.FixedGridDiffusionLossLAW,
            'fixed-lifetime': persistent.PersistentLAW,
            'sampled-lifetime': persistent.PersistentLAW,
            'scaled-lifetime': persistent.PersistentLAW,
            'hybrid-scratch': hybrid.HybridLAW,
            'hybrid-finetune': hybrid.HybridLAW,
        }[method]


def runtime_config(cfg, record, output, checkpoint):
    # Only relocate storage. Relative Hydra interpolations are interpreted in the new run.
    original = f"{REMOTE}/{record['source']}"
    for section, field in [('data','cache_dir'), ('eval','gen_ppl_eval_model_name_or_path'),
                           ('eval','checkpoint_path'), ('training','finetune_path'),
                           ('checkpointing','resume_ckpt_path')]:
        value = cfg[section][field]
        if isinstance(value, str) and value.startswith(REMOTE + '/'):
            if field == 'resume_ckpt_path' and value.startswith(original + '/'):
                cfg[section][field] = str(output / Path(value).relative_to(original))
            else:
                relative = Path(value).relative_to(REMOTE)
                replay_root = os.environ.get('LAW_REPLAY_GROUP')
                replay_file = Path(replay_root, relative) if replay_root else None
                cfg[section][field] = str(replay_file if replay_file and replay_file.is_file()
                                          else ROOT / relative)
    if record['method'] in ('evaluate','diagnostic'):
        cfg[cfg['data']['train']]['output_dir'] = str(output)
        if checkpoint:
            cfg['eval']['checkpoint_path'] = str(checkpoint.resolve())
    elif checkpoint:
        raise ValueError('--checkpoint applies to evaluations')


def execute(key, checkpoint, compose_only):
    cfg, record = recipe(key)
    if compose_only:
        temporary = tempfile.TemporaryDirectory()
        output = Path(temporary.name)
    elif os.environ.get('LAW_REPLAY_GROUP'):
        output = Path(os.environ['LAW_REPLAY_GROUP']) / record['source']
        output.mkdir(parents=True, exist_ok=False)
    else:
        parent = ROOT / 'runs/maze-sudoku-replays'
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"{record['job']}-", dir=parent))
    if record['method'] == 'sweep':
        if checkpoint:
            raise ValueError('Schedule sweeps use the checkpoint in models.toml')
        script = HERE / 'code/sweeps' / cfg['script']
        command = [sys.executable, str(script), cfg['model'], str(output), *cfg['arguments']]
        kind = key.rsplit('/', 1)[-1]
        if kind in ('small', 'full'):
            command = ['bash', str(HERE/'code/sweeps/watch.sh'), kind, str(output), *command]
        environment = dict(os.environ, MKL_NUM_THREADS='2', OMP_NUM_THREADS='2',
                           PYTHONPATH=os.pathsep.join([str(ROOT/'scripts'), str(ROOT/'github/law'),
                                                      str(ROOT/'shims'), os.environ.get('PYTHONPATH','')]))
        if compose_only:
            if not script.is_file():
                raise FileNotFoundError(script)
            print(yaml.safe_dump(cfg, sort_keys=False), end='')
        else:
            (output / 'origin.json').write_text(json.dumps(dict(recipe=key, **record), indent=2))
            subprocess.run(command, cwd=ROOT, env=environment, check=True)
        return
    runtime_config(cfg, record, output, checkpoint)
    if record['method'] == 'evaluate' and record.get('planned') and not compose_only and not checkpoint:
        pattern = Path(cfg['eval']['checkpoint_path'])
        matches = list(pattern.parent.glob(pattern.name))
        if len(matches) != 1:
            raise ValueError(f'Expected one final checkpoint matching {pattern}, found {len(matches)}')
        cfg['eval']['checkpoint_path'] = str(matches[0])
    (output / 'replay.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    (output / 'origin.json').write_text(json.dumps(dict(recipe=key, **record), indent=2))
    if not compose_only:
        print(f'Replay output: {output}', flush=True)
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT / 'github/law'), str(HERE / 'code'), str(ROOT/'shims'),
                       str(ROOT/'.cache/law-rollout-python')]
    import main as lab
    lab.omegaconf.OmegaConf.register_new_resolver(
        'law_warmup', lambda steps: max(1, round(0.16 * steps)), replace=True)
    sys.argv = [str(ROOT/'github/law/main.py'), '--config-path', str(output), '--config-name', 'replay',
                f'hydra.run.dir={output}', 'hydra.job.chdir=true']
    if compose_only:
        sys.argv += ['--cfg', 'job']
    if record['method'] == 'diagnostic':
        os.environ['MAZE_FIRST_PREDICTIONS'] = str(output / 'first-pass.json')
        os.environ.pop('LAW_TIME_GRID', None)
        runpy.run_path(str(HERE/'code/maze_two_pass.py'), run_name='__main__')
    elif record['method'] == 'evaluate':
        os.environ['LAW_TIME_GRID'] = record['grid']
        if key.split('/')[2] == 'law-sudoku-validation':
            lab.main()
        else:
            runpy.run_path(str(HERE / 'code/evaluate.py'), run_name='__main__')
    else:
        install_model(record['method'], cfg)
        lab.main()


def run_group(keys, checkpoint):
    """Replay one Slurm allocation in isolated Python processes, preserving resume inputs."""
    record = CATALOG[keys[0]]
    parent = ROOT/'runs/maze-sudoku-replays'
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"{record['job']}-", dir=parent))
    environment = dict(os.environ, LAW_REPLAY_GROUP=str(output))
    print(f'Replay output: {output}', flush=True)
    summary = {}
    for key in keys:
        command = [sys.executable, str(HERE/'run.py'), 'run', key]
        if checkpoint:
            command += ['--checkpoint', str(checkpoint.resolve())]
        subprocess.run(command, cwd=ROOT, env=environment, check=True)
        item = CATALOG[key]
        if item['method'] == 'evaluate':
            results = json.loads((output/item['source']/'results.json').read_text())
            correct = results.get('num_valid_solution', results.get('num_correct'))
            summary[key] = dict(correct=correct, total=results['num_total'],
                                accuracy=correct/results['num_total'])
            (output/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


def job_order(key):
    item = CATALOG[key]
    if item['method'] == 'evaluate':
        cfg, _ = recipe(key)
        return (str(Path(item['source']).parent), item['grid'] != 'official', cfg['sampler']['steps'])
    # A resume smoke test consumes the checkpoint produced by the initial phase.
    return ('', key.endswith('-resume') or key.endswith('-resume-check'), key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['list','verify','compose','run','submit'])
    parser.add_argument('recipe', nargs='?', default='', help='Recipe ID, or substring for list')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    if args.action == 'list':
        for key, item in CATALOG.items():
            if args.recipe in key or args.recipe == item['job']:
                print(key, item['method'], item['job'], item['resources']['partition'])
        return
    if args.action == 'verify':
        for line in (HERE/'manifests/law-source.sha256').read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Base LAW source differs from sciCORE: {name}')
        with (HERE / 'manifests/slurm.psv').open() as receipt:
            jobs = {row['job']: row for row in csv.DictReader(receipt, delimiter='|')}
        for key, item in CATALOG.items():
            if item['state'] != 'NOT_SUBMITTED':
                job = jobs[item['job']]
                allocated = dict(partition=job['partition'], qos=job['qos'], time=job['walltime'],
                                 cpus=int(job['cpus']), memory=job['memory'])
                tres = dict(field.split('=') for field in job['resources'].split(','))
                allocated['gpus'] = int(tres['gres/gpu'])
                if item['resources'] != allocated:
                    raise ValueError(f'Slurm resources differ for {key}')
            path = CONFIGS / (key + '.yaml')
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f'YAML differs from recorded recipe: {key}')
        print(f'{len(CATALOG)} recipes verified')
        return
    if args.recipe.endswith('.yaml'):
        path = Path(args.recipe).resolve()
        if not path.is_relative_to(CONFIGS):
            parser.error(f'choose a recipe under {CONFIGS}')
        args.recipe = str(path.relative_to(CONFIGS).with_suffix(''))
    if args.recipe in CATALOG:
        keys = [args.recipe]
    else:
        keys = sorted((k for k,v in CATALOG.items() if v['job'] == args.recipe), key=job_order)
    if not keys:
        parser.error('unknown recipe or Slurm job ID (use list)')
    if args.action == 'run' and args.recipe not in CATALOG:
        run_group(keys, args.checkpoint)
        return
    if args.action == 'compose' and len(keys) > 1:
        parser.error('compose accepts one recipe at a time')
    if args.action == 'submit':
        item = CATALOG[keys[0]]
        r = item['resources']
        logdir = ROOT/'runs/maze-sudoku-replays'
        logdir.mkdir(parents=True, exist_ok=True)
        command = [str(ROOT/'.venv/bin/python'),str(HERE/'run.py'),'run',args.recipe]
        if args.checkpoint:
            command += ['--checkpoint',str(args.checkpoint.resolve())]
        subprocess.run(['sbatch','--parsable',f'--chdir={ROOT}',f'--output={logdir}/%j.log',
                        f"--job-name=replay-{item['job']}",f"--partition={r['partition']}",
                        f"--qos={r['qos']}",f"--time={r['time']}",'--nodes=1','--ntasks=1',
                        f"--cpus-per-task={r['cpus']}",f"--mem={r['memory']}",
                        f"--gpus-per-task={r['gpus']}",str(HERE/'batch.sh'),*command],check=True)
    else:
        execute(keys[0], args.checkpoint, args.action == 'compose')


if __name__ == '__main__':
    main()
