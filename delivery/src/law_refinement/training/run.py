"""List, verify, compose, run or submit the Maze and Sudoku training and evaluation recipes.

A recipe is the full Hydra configuration of one phase of a Slurm job (a training, or one evaluation condition),
under configs/training/{training,evaluation}/<task>/<family>/. configs/training/catalog.json gives each recipe its
method (which training strategy, or evaluation), the Slurm job it ran in, its final state and its resources.
A Slurm job ID selects every phase of that allocation; a recipe ID selects one phase.

    python -m law_refinement.training.run list table2-from-scratch        # recipes whose ID contains the text
    python -m law_refinement.training.run verify                          # LAW source and recipes unchanged
    python -m law_refinement.training.run compose training/sudoku/table2-from-scratch/36327396-train
    python -m law_refinement.training.run run training/sudoku/table2-from-scratch/36327396-train
    python -m law_refinement.training.run submit 36327396                 # one Slurm job, its catalog resources
    python -m law_refinement.training.run run 36327404 --checkpoint path/to/new.ckpt   # evaluate another checkpoint
    python -m law_refinement.training.run run <recipe> --set algo.persistent_steps=16  # a variant of a recipe

The recipes keep the absolute paths of the cluster checkout where they ran. Before a run, the launcher points
them at this repository: checkpoints/, data_cache/ and .cache/ keep their place, and the historical run folders
runs/... map to outputs/training/runs/.... Each run writes to a new folder under outputs/training/replays/.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile

import yaml

from law_refinement import paths
from law_refinement.paths import LAB, OUTPUTS, ROOT, SHIMS

CONFIGS = paths.CONFIGS / 'training'
CATALOG = json.loads((CONFIGS / 'catalog.json').read_text())
OUTPUT = OUTPUTS / 'training'
REPLAYS = OUTPUT / 'replays'          # one folder per new run
BATCH_SCRIPT = ROOT / 'scripts' / 'training' / 'batch.sh'


def recipe(key):
    path = CONFIGS / (key + '.yaml')
    return yaml.safe_load(path.read_text()), CATALOG[key]


def install_model(method, cfg):
    """Make the lab's main.py train with the model class of a training method."""
    from law_refinement.training import hybrid, persistent, rollout
    import algo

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


def historical_root(cfg):
    """The cluster checkout whose absolute paths a recipe stores, or None for a recipe with local paths.

    Every recipe keeps its dataset cache at <checkout>/data_cache, so the checkout is read from there.
    """
    cache = PurePosixPath(str(cfg['data']['cache_dir']))
    return str(cache.parent) if cache.is_absolute() and cache.name == 'data_cache' else None


def local_path(relative):
    """Where a path relative to the historical checkout lives in this repository."""
    return OUTPUT / relative if relative.parts[0] == 'runs' else ROOT / relative


def runtime_config(cfg, record, output, checkpoint):
    # Only relocate storage. Relative Hydra interpolations are interpreted in the new run.
    remote = historical_root(cfg)
    original = f"{remote}/{record['source']}"
    for section, field in [('data','cache_dir'), ('eval','gen_ppl_eval_model_name_or_path'),
                           ('eval','checkpoint_path'), ('training','finetune_path'),
                           ('checkpointing','resume_ckpt_path')]:
        value = cfg[section][field]
        if remote and isinstance(value, str) and value.startswith(remote + '/'):
            if field == 'resume_ckpt_path' and value.startswith(original + '/'):
                cfg[section][field] = str(output / Path(value).relative_to(original))
            else:
                relative = Path(value).relative_to(remote)
                replay_root = os.environ.get('LAW_REPLAY_GROUP')
                replay_file = Path(replay_root, relative) if replay_root else None
                cfg[section][field] = str(replay_file if replay_file and replay_file.is_file()
                                          else local_path(relative))
    if record['method'] in ('evaluate','diagnostic'):
        cfg[cfg['data']['train']]['output_dir'] = str(output)
        if checkpoint:
            cfg['eval']['checkpoint_path'] = str(checkpoint.resolve())
    elif checkpoint:
        raise ValueError('--checkpoint applies to evaluations')


def apply_overrides(cfg, overrides):
    """Set existing dotted keys of a recipe, e.g. 'algo.persistent_steps=16'. Values are read as YAML."""
    for override in overrides:
        dotted, separator, value = override.partition('=')
        *parents, leaf = dotted.split('.')
        section = cfg
        for name in parents:
            section = section[name]
        if not separator or leaf not in section:
            raise KeyError(f'--set needs an existing key of the recipe and a value: {override}')
        section[leaf] = yaml.safe_load(value)


def register_callback_modules():
    """Recipes name their timing callbacks by their modules' former top-level names (`sudoku_smoke.SudokuTiming`,
    `persistent_timing.PersistentTiming`): make those names resolve to the package's modules."""
    from law_refinement.training import persistent_timing, sudoku_smoke
    sys.modules.setdefault('sudoku_smoke', sudoku_smoke)
    sys.modules.setdefault('persistent_timing', persistent_timing)


def execute(key, checkpoint, compose_only, overrides=()):
    cfg, record = recipe(key)
    apply_overrides(cfg, overrides)
    temporary = tempfile.TemporaryDirectory() if compose_only else None
    if compose_only:
        output = Path(temporary.name)
    elif os.environ.get('LAW_REPLAY_GROUP'):
        output = Path(os.environ['LAW_REPLAY_GROUP']) / record['source']
        output.mkdir(parents=True, exist_ok=False)
    else:
        REPLAYS.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"{record['job']}-", dir=REPLAYS))
    runtime_config(cfg, record, output, checkpoint)
    if record['method'] == 'evaluate' and record.get('planned') and not compose_only and not checkpoint:
        pattern = Path(cfg['eval']['checkpoint_path'])
        matches = list(pattern.parent.glob(pattern.name))
        if len(matches) != 1:
            raise ValueError(f'Expected one final checkpoint matching {pattern}, found {len(matches)}')
        cfg['eval']['checkpoint_path'] = str(matches[0])
    (output / 'replay.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    origin = dict(recipe=key, overrides=list(overrides), **record) if overrides else dict(recipe=key, **record)
    (output / 'origin.json').write_text(json.dumps(origin, indent=2))
    if not compose_only:
        print(f'Replay output: {output}', flush=True)
    os.chdir(ROOT)
    # The recipes name the W&B project they logged to: log offline unless WANDB_MODE says otherwise.
    os.environ.setdefault('WANDB_MODE', 'offline')
    # The lab's modules (main, algo, ...) are top-level modules of external/law, not a package.
    sys.path[:0] = [folder for folder in (str(LAB), str(SHIMS)) if folder not in sys.path]
    import main as lab
    from law_refinement.training import evaluate, maze_two_pass
    register_callback_modules()
    lab.omegaconf.OmegaConf.register_new_resolver(
        'law_warmup', lambda steps: max(1, round(0.16 * steps)), replace=True)
    sys.argv = [str(LAB / 'main.py'), '--config-path', str(output), '--config-name', 'replay',
                f'hydra.run.dir={output}', 'hydra.job.chdir=true']
    if compose_only:
        sys.argv += ['--cfg', 'job']
    if record['method'] == 'diagnostic':
        os.environ['MAZE_FIRST_PREDICTIONS'] = str(output / 'first-pass.json')
        os.environ.pop('LAW_TIME_GRID', None)
        maze_two_pass.main()
    elif record['method'] == 'evaluate':
        os.environ['LAW_TIME_GRID'] = record['grid']
        if key.split('/')[2] == 'law-sudoku-validation':
            lab.main()
        else:
            evaluate.main()
    else:
        install_model(record['method'], cfg)
        lab.main()
    if temporary:
        temporary.cleanup()


def run_group(keys, checkpoint, overrides=()):
    """Replay one Slurm allocation in isolated Python processes, preserving resume inputs."""
    record = CATALOG[keys[0]]
    REPLAYS.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"{record['job']}-", dir=REPLAYS))
    environment = dict(os.environ, LAW_REPLAY_GROUP=str(output))
    print(f'Replay output: {output}', flush=True)
    summary = {}
    for key in keys:
        command = [sys.executable, '-m', 'law_refinement.training.run', 'run', key]
        if checkpoint:
            command += ['--checkpoint', str(checkpoint.resolve())]
        for override in overrides:
            command += ['--set', override]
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


def verify():
    """Check the lab's code against the hashes it ran with, and every recipe against its catalog hash."""
    for line in (CONFIGS / 'law-source.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((LAB / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'The LAW source differs from the one the recipes ran with: {name}')
    for key, item in CATALOG.items():
        path = CONFIGS / (key + '.yaml')
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'YAML differs from recorded recipe: {key}')
    print(f'{len(CATALOG)} recipes verified')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['list','verify','compose','run','submit'])
    parser.add_argument('recipe', nargs='?', default='', help='Recipe ID, or substring for list')
    parser.add_argument('--checkpoint', type=Path, help='Checkpoint to evaluate instead of the recipe\'s')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='KEY=VALUE',
                        help='Change one setting of the recipe, e.g. algo.persistent_steps=16 (repeatable)')
    args = parser.parse_args()
    if args.action == 'list':
        for key, item in CATALOG.items():
            if args.recipe in key or args.recipe == item['job']:
                print(key, item['method'], item['job'], item['resources']['partition'])
        return
    if args.action == 'verify':
        verify()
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
        run_group(keys, args.checkpoint, args.overrides)
        return
    if args.action == 'compose' and len(keys) > 1:
        parser.error('compose accepts one recipe at a time')
    if args.action == 'submit':
        item = CATALOG[keys[0]]
        r = item['resources']
        REPLAYS.mkdir(parents=True, exist_ok=True)
        command = [str(ROOT/'.venv/bin/python'), '-m', 'law_refinement.training.run', 'run', args.recipe]
        if args.checkpoint:
            command += ['--checkpoint',str(args.checkpoint.resolve())]
        for override in args.overrides:
            command += ['--set', override]
        # The cluster's default account is used unless SLURM_ACCOUNT names one.
        account = [f"--account={os.environ['SLURM_ACCOUNT']}"] if os.environ.get('SLURM_ACCOUNT') else []
        subprocess.run(['sbatch','--parsable',*account,f'--chdir={ROOT}',f'--output={REPLAYS}/%j.log',
                        f"--job-name=replay-{item['job']}",f"--partition={r['partition']}",
                        f"--qos={r['qos']}",f"--time={r['time']}",'--nodes=1','--ntasks=1',
                        f"--cpus-per-task={r['cpus']}",f"--mem={r['memory']}",
                        f"--gpus-per-task={r['gpus']}",str(BATCH_SCRIPT),*command],check=True)
    else:
        execute(keys[0], args.checkpoint, args.action == 'compose', args.overrides)


if __name__ == '__main__':
    main()
