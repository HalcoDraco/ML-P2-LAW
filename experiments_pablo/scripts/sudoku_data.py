#!/usr/bin/env python
"""Sudoku data for local runs: the lab's full dataset, and copies holding only its first N
validation puzzles.

The lab generates its Sudoku data instead of downloading them (github/law/dataloader.py,
get_sudoku_dataset; github/law/sudoku_generator.py): num_train + num_valid puzzles with a
unique solution, from data.data_seed, shuffled together and then split. A validation puzzle
therefore depends on the whole generation, and data.num_valid=16 would give 16 other
puzzles, not the first 16 of the 2000 the checkpoints are evaluated on. This script:

  1. generates the full dataset with the lab's own function and config (data=sudoku), into
     experiments_pablo/data_cache/sudoku_<difficulty>_train48000_valid2000_seed42/, unless it
     is already there (the lab's sudoku_eval reads the same folder);
  2. with --first N, writes a copy that holds only the first N validation puzzles, for the
     lab's sudoku_eval (scripts/run_lab_sample.sh with NUM_EXAMPLES=N):
       data_cache/sudoku_<difficulty>_first<N>/sudoku_<difficulty>_train48000_valid2000_seed42/
         train/       1 row (sudoku_eval never reads it, but get_sudoku_dataset checks that
                      it exists, and datasets cannot reload an empty split)
         validation/  the first N validation puzzles of the full dataset

The puzzles do not depend on the number of worker processes: the generator seeds each puzzle
by its index and Pool.imap returns them in order.

Usage (from the repo root). The first call generates 50,000 puzzles: about 10 min for 'hard'
on 16 processes (132 ms per puzzle and process).
  experiments_pablo/.venv/bin/python experiments_pablo/scripts/sudoku_data.py --difficulty hard
  experiments_pablo/.venv/bin/python experiments_pablo/scripts/sudoku_data.py --difficulty hard --first 16
The last line printed on stdout is the folder to pass as data.cache_dir (CACHE_DIR); the
progress goes to stderr.
"""
import argparse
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


def lab_config(difficulty, cache_dir=CACHE, workers=None):
  """The lab's composed config for data=sudoku (only config.data is used here)."""
  from hydra import compose, initialize_config_dir
  overrides = ['data=sudoku', f'data.difficulty={difficulty}', f'data.cache_dir={cache_dir}',
               f'data.sudoku_num_workers={workers or os.cpu_count() or 1}']
  with initialize_config_dir(config_dir=str(LAB / 'configs'), version_base=None):
    return compose(config_name='config', overrides=overrides)


def dataset_dir_name(config):
  """Folder name get_sudoku_dataset uses under data.cache_dir."""
  d = config.data
  return f'sudoku_{d.difficulty}_train{d.num_train}_valid{d.num_valid}_seed{d.data_seed}'


def full_dataset(difficulty, workers=None):
  """The lab's DatasetDict (train, validation), generated on first use. Logs go to stderr."""
  import dataloader
  config = lab_config(difficulty, CACHE, workers)
  stdout, sys.stdout = sys.stdout, sys.stderr  # the lab's generator and tqdm print
  try:
    return dataloader.get_sudoku_dataset(config, dataloader.SudokuTokenizer()), config
  finally:
    sys.stdout = stdout


def subset_cache_dir(difficulty, n, workers=None):
  """data.cache_dir whose Sudoku dataset holds only the first n validation puzzles."""
  import datasets
  full, config = full_dataset(difficulty, workers)
  if not 0 < n <= len(full['validation']):
    raise SystemExit(f'--first must be between 1 and {len(full["validation"])}')
  cache_dir = CACHE / f'sudoku_{difficulty}_first{n}'
  target = cache_dir / dataset_dir_name(config)
  if not ((target / 'train').exists() and (target / 'validation').exists()):
    subset = datasets.DatasetDict({'train': full['train'].select([0]),  # an empty split cannot be reloaded
                                   'validation': full['validation'].select(range(n))})
    subset.save_to_disk(str(target))
    print(f'[sudoku_data] wrote the first {n} validation puzzles to {target}', file=sys.stderr)
  return cache_dir


def main():
  p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  p.add_argument('--difficulty', default='hard', choices=['easy', 'medium', 'hard'])
  p.add_argument('--first', type=int, help='also write a copy with only the first N validation puzzles')
  p.add_argument('--workers', type=int, help='generator processes (default: all CPUs)')
  args = p.parse_args()
  if args.first:
    print(subset_cache_dir(args.difficulty, args.first, args.workers))
  else:
    full, config = full_dataset(args.difficulty, args.workers)
    print(f'[sudoku_data] {CACHE / dataset_dir_name(config)}: train {len(full["train"])}, '
          f'validation {len(full["validation"])}', file=sys.stderr)
    print(CACHE)


if __name__ == '__main__':
  main()
