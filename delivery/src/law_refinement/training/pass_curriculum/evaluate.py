"""Evaluate a checkpoint with the lab's own sampling script of its task, on the whole validation set.

The lab evaluates its hard-Sudoku and Maze-Hard checkpoints with the shell scripts external/law/scripts/sample/<task>/
<run>.sh, which run `python -u -m main mode=<task>_eval ...` with fixed Hydra overrides. This module reads those
overrides from the script of the task's released model in configs/models.toml (sudoku-hard, maze-hard), fills in the
checkpoint, the number of passes (NFE), the temperature and the folders, sets the batch size and the sampling seed, and
runs the lab's main in this process. The pass-curriculum checkpoints and the released controls were scored with these
settings: exact solution match on 2,000 Sudoku puzzles at 180 NFE in batches of 250, valid shortest path on 1,000
mazes at 800 NFE in batches of 125, temperature 1, seed 1.

    python -m law_refinement.training.pass_curriculum.evaluate <sudoku|maze> <checkpoint|released> <output folder>
        [--steps N] [--batch-size B] [--temperature T] [--seed 1] [--compose]

writes the lab's results.json (one record per problem) to the output folder. `released` stands for the task's released
checkpoint (scripts/download.sh sudoku-hard or maze-hard). --compose prints the resolved Hydra config and stops (no GPU
needed).
"""

import argparse
import os
from pathlib import Path
import re
import shlex
import sys

from law_refinement.common import registry
from law_refinement.paths import DATA_CACHE, LAB, SHIMS

SETTINGS = {
    'sudoku': dict(model='sudoku-hard', steps=180, batch_size=250),
    'maze': dict(model='maze-hard', steps=800, batch_size=125),
}


def script_overrides(script, variables):
    """The Hydra overrides of a lab sampling script's `python -u -m main` command, its ${VARIABLES} filled in."""
    lines = Path(script).read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith('python -u -m main'))
    command = []
    for line in lines[start:]:
        command.append(line.strip().removesuffix('\\'))
        if not line.rstrip().endswith('\\'):
            break
    text = re.sub(r'\$\{(\w+)\}', lambda match: variables[match.group(1)], ' '.join(command))
    return shlex.split(text)[4:]  # drop `python -u -m main`


def evaluation_overrides(task, checkpoint, output, steps, batch_size, temperature, seed):
    """The lab script's overrides for this checkpoint and output folder, with the batch size and seed replaced."""
    variables = dict(REPO_ROOT=str(LAB), DIFFICULTY='hard', CKPT_PATH=str(checkpoint), CACHE_DIR=str(DATA_CACHE),
                     OUTPUT_DIR=str(output), NUM_NODES='1', DEVICES='1', STEPS=str(steps),
                     TEMPERATURE=str(temperature))
    overrides = dict(item.split('=', 1) for item in script_overrides(
        registry.get(SETTINGS[task]['model']).script, variables))
    overrides.update({'loader.eval_batch_size': str(batch_size), f'{task}.batch_size': str(batch_size),
                      'seed': str(seed)})
    return [f'{key}={value}' for key, value in overrides.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('task', choices=SETTINGS)
    parser.add_argument('checkpoint', type=Path, help="a .ckpt file, or `released` for the task's released model")
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, help='passes (NFE); default 180 for Sudoku, 800 for Maze')
    parser.add_argument('--batch-size', type=int, help='default 250 for Sudoku, 125 for Maze')
    parser.add_argument('--temperature', default='1.0')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--compose', action='store_true', help='print the resolved Hydra config and stop')
    args = parser.parse_args()
    settings = SETTINGS[args.task]
    output = args.output.resolve()
    released = str(args.checkpoint) == 'released'
    checkpoint = registry.get(settings['model']).checkpoint if released else args.checkpoint.resolve()
    overrides = evaluation_overrides(args.task, checkpoint, output,
                                     args.steps or settings['steps'], args.batch_size or settings['batch_size'],
                                     args.temperature, args.seed)

    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'  # as the lab's script
    os.chdir(LAB)                                          # as the lab's script
    sys.path[:0] = [str(SHIMS), str(LAB)]                  # the flash-attn stand-in, then the lab's modules
    import main as lab

    sys.argv = [str(LAB / 'main.py'), *overrides]
    if args.compose:
        sys.argv += ['--cfg', 'job', '--resolve']
    else:
        output.mkdir(parents=True, exist_ok=True)
    lab.main()


if __name__ == '__main__':
    main()
