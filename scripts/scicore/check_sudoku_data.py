#!/usr/bin/env python
"""Check that the Sudoku dataset in data_cache/ is the one Pablo's machine generated.

The lab generates its puzzles (scripts/sudoku_data.py), so a new machine must regenerate them.
Each puzzle is seeded by its index, so the result should not depend on the machine. This
compares the first N validation solutions, decoded as main._sudoku_eval writes them, with the
`ground_truth` of a lab evaluation made on Pablo's machine (its results.json is in git under
runs/). It never generates anything: it fails if the dataset is missing.

  .venv/bin/python scripts/scicore/check_sudoku_data.py \\
      runs/sudoku-hard/steps256_T1_n128_bs64_check-recorder/results.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'github' / 'law')]
sys.dont_write_bytecode = True


def main():
  import sudoku_data
  import dataloader
  results = json.loads(Path(sys.argv[1]).read_text())
  records = results['records'] if isinstance(results, dict) else results
  config = sudoku_data.lab_config('hard', sudoku_data.CACHE, 1)
  folder = sudoku_data.CACHE / sudoku_data.dataset_dir_name(config)
  if not (folder / 'validation').exists():
    raise SystemExit(f'no dataset at {folder}: generate it first (scripts/scicore/make_dataset.sbatch sudoku)')
  full, _ = sudoku_data.full_dataset('hard', 1)
  tok = dataloader.SudokuTokenizer()
  valid = full['validation']
  bad = []
  for i, rec in enumerate(records):
    ids = valid[i]['input_ids']
    ids = ids.tolist() if hasattr(ids, 'tolist') else list(ids)
    solution = tok.decode(ids[tok.prompt_len:])
    if solution != rec['ground_truth']:
      bad.append(i)
  print(f'[check_sudoku] {folder.relative_to(ROOT)}: train {len(full["train"])}, validation {len(valid)}; '
        f'the first {len(records)} validation solutions against {sys.argv[1]}: '
        f'{len(records) - len(bad)} identical, {len(bad)} different' + (f' (first: {bad[:5]})' if bad else ''))
  sys.exit(1 if bad else 0)


if __name__ == '__main__':
  main()
