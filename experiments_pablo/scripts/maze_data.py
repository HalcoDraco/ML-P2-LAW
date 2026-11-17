#!/usr/bin/env python
"""Maze data for local runs: the lab's Maze-Hard dataset, generated once, and its check against
the lab's own evaluation output.

The lab generates its mazes instead of downloading them (github/law/dataloader.py,
get_maze_dataset; github/law/build_maze_hard_dataset.py): 20 x 20 grids with random walls,
start S and goal G on open cells, kept when the shortest S -> G path has at least 71 cells;
1,000 training and 1,000 validation mazes from data.data_seed (42). Each example is the maze
(400 tokens, the prompt) followed by the same maze with one shortest path marked (400 tokens,
the target). The generator's output depends only on the seed, not on the number of worker
processes. This script:

  1. generates the dataset with the lab's own function and config (data=maze), into
     experiments_pablo/data_cache/maze_hrmhard_twocopy_grid20_rating71_train1000_valid1000_seed42/,
     unless it is already there (the lab's maze_eval and the recorder both read that folder);
  2. with --check FILE (a results.json of the lab's maze_eval, e.g. the ones released next to
     the checkpoints in hf/LAW-cs433/maze/*/), checks the validation mazes: each record's
     ground_truth must equal our target of the same index, the prompt must be the target with
     the path unmarked, the labelled path must be a valid shortest path (the lab's
     utils.maze_solution_validity), and no validation maze may appear in the training split.

A subset needs no copy (unlike Sudoku): the lab's maze_eval takes maze.max_examples=N, the
first N validation mazes, and the recorder slices the same N.

Usage (from the repo root). The first call generates the 2,000 mazes: 21.5 min here, on the 8
processes the generator always uses (102.8 million trials at an acceptance of about 2e-5).
  experiments_pablo/.venv/bin/python experiments_pablo/scripts/maze_data.py
  experiments_pablo/.venv/bin/python experiments_pablo/scripts/maze_data.py \\
      --check hf/LAW-cs433/maze/rho2-seed1/results.json
The last line printed on stdout is the folder to pass as data.cache_dir (CACHE_DIR); the
progress goes to stderr.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # experiments_pablo/
LAB = HERE.parent / 'github' / 'law'
CACHE = HERE / 'data_cache'

os.environ.setdefault('HF_HOME', str(HERE / '.cache' / 'huggingface'))
sys.pycache_prefix = str(HERE / '.cache' / 'pycache')
if str(LAB) not in sys.path:
  sys.path.insert(0, str(LAB))


def lab_config(cache_dir=CACHE):
  """The lab's composed config for data=maze (only config.data is used here)."""
  from hydra import compose, initialize_config_dir
  with initialize_config_dir(config_dir=str(LAB / 'configs'), version_base=None):
    return compose(config_name='config', overrides=['data=maze', f'data.cache_dir={cache_dir}'])


def dataset_dir_name(config):
  """Folder name get_maze_dataset uses under data.cache_dir."""
  d = config.data
  return (f'maze_hrmhard_twocopy_grid{d.grid_size}_rating{d.min_rating}'
          f'_train{d.num_train}_valid{d.num_valid}_seed{d.data_seed}')


def full_dataset():
  """The lab's DatasetDict (train, validation), generated on first use; logs go to stderr.
  Returns it with the config and the tokenizer."""
  import dataloader
  config = lab_config(CACHE)
  tokenizer = dataloader.MazeTokenizer(grid_size=config.data.grid_size)
  stdout, sys.stdout = sys.stdout, sys.stderr  # the lab's generator and tqdm print
  try:
    return dataloader.get_maze_dataset(config, tokenizer), config, tokenizer
  finally:
    sys.stdout = stdout


def check(results_path, full, tokenizer):
  """Compare the validation split with a results.json of the lab's maze_eval; returns the
  number of problems found (0 = all good)."""
  import numpy as np
  import utils
  valid, train = full['validation'], full['train']
  n_cells = tokenizer.seq_len
  ids = np.array(valid['input_ids'], dtype=np.int64)
  prompts, targets = ids[:, :n_cells], ids[:, n_cells:]
  problems = []
  # 1. the prompt is the target with the path unmarked; S and G once each
  unmarked = np.where(targets == tokenizer.path_id, tokenizer.open_id, targets)
  bad = np.flatnonzero((unmarked != prompts).any(1))
  problems += [f'validation {i}: the prompt is not the target with its path unmarked' for i in bad]
  for name, tid in (('S', tokenizer.start_id), ('G', tokenizer.goal_id)):
    bad = np.flatnonzero((prompts == tid).sum(1) != 1)
    problems += [f'validation {i}: {name} appears {int((prompts[i] == tid).sum())} times' for i in bad]
  # 2. the labelled path is a valid shortest path (the lab's own checker), and its length
  cells = []
  for i in range(len(targets)):
    gt = tokenizer.decode(targets[i])
    valid_path, solved = utils.maze_solution_validity(gt, gt)
    if not (valid_path and solved):
      problems.append(f'validation {i}: the labelled path is not a valid shortest path')
    cells.append(int((targets[i] == tokenizer.path_id).sum()) + 2)  # path cells incl. S and G
  # 3. no validation maze in the training split
  train_prompts = {bytes(np.array(x[:n_cells], dtype=np.uint8)) for x in train['input_ids']}
  dup = [i for i in range(len(prompts)) if bytes(prompts[i].astype(np.uint8)) in train_prompts]
  problems += [f'validation {i}: also in the training split' for i in dup]
  # 4. the lab's evaluation output: every record's ground truth equals our target
  results = json.load(open(results_path))
  records = results['records']
  mismatched = [r['index'] for r in records
                if r['ground_truth'] != tokenizer.decode(targets[r['index']])]
  problems += [f'validation {i}: ground_truth differs from {results_path}' for i in mismatched]
  cells = np.array(cells)
  print(f'[maze_data] validation: {len(valid)} mazes; shortest path {cells.min()}-{cells.max()} cells '
        f'(median {int(np.median(cells))}), i.e. {cells.min() - 1}-{cells.max() - 1} moves; '
        f'walls {np.mean(prompts == tokenizer.wall_id):.3f} of the cells', file=sys.stderr)
  print(f'[maze_data] {results_path}: {len(records)} records, {len(records) - len(mismatched)} '
        f'ground truths identical to ours; its scores: '
        + ', '.join(f'{k} {results[k]}' for k in ('accuracy', 'path_accuracy', 'valid_solution_accuracy',
                                                  'valid_path_accuracy') if k in results), file=sys.stderr)
  for p in problems[:20]:
    print(f'[maze_data] PROBLEM: {p}', file=sys.stderr)
  print(f'[maze_data] check {"passed" if not problems else f"FAILED ({len(problems)} problems)"}',
        file=sys.stderr)
  return len(problems)


def main():
  p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  p.add_argument('--check', metavar='RESULTS_JSON', action='append', default=[],
                 help="a results.json of the lab's maze_eval to check the dataset against (repeatable)")
  args = p.parse_args()
  full, config, tokenizer = full_dataset()
  print(f'[maze_data] {CACHE / dataset_dir_name(config)}: train {len(full["train"])}, '
        f'validation {len(full["validation"])}', file=sys.stderr)
  failures = sum(check(path, full, tokenizer) for path in args.check)
  print(CACHE)
  sys.exit(1 if failures else 0)


if __name__ == '__main__':
  main()
