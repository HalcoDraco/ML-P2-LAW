"""Print a Markdown table of finished evaluation runs (results.json + run_info.txt under runs/<model>/).

    experiments_pablo/.venv/bin/python experiments_pablo/scripts/summarize_runs.py            # all runs
    experiments_pablo/.venv/bin/python experiments_pablo/scripts/summarize_runs.py <run dir>  # some runs

accuracy = num_correct / num_total. The 95% CI is the lab's test-set bootstrap
(gsm8k.bootstrap_size resamples, percentile method), read from results.json.
Maze: the lab's num_correct is exact match with the labelled path; the paper reports the
valid-solution accuracy (any shortest path), so accuracy is num_valid_solution / num_total,
with the exact-match count in parentheses.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # experiments_pablo/
RUNS = os.path.join(HERE, 'runs')


def read_info(run_dir):
  info = {}
  path = os.path.join(run_dir, 'run_info.txt')
  if os.path.exists(path):
    for line in open(path):
      key, _, value = line.partition(':')
      info[key.strip()] = value.strip()
  return info


def main(dirs):
  if not dirs:
    dirs = sorted(os.path.dirname(p) for p in glob.glob(f'{RUNS}/**/results.json', recursive=True))
  rows = []
  for run_dir in dirs:
    path = os.path.join(run_dir, 'results.json')
    if not os.path.exists(path):
      print(f'(no results.json in {run_dir})', file=sys.stderr)
      continue
    res = json.load(open(path))
    info = read_info(run_dir)
    correct = res.get('num_valid_solution', res['num_correct'])  # Maze: the paper's metric
    acc = correct / res['num_total']
    ci = (f"[{res['accuracy_ci_lo'] * 100:.1f}, {res['accuracy_ci_hi'] * 100:.1f}]"
          if res.get('accuracy_ci_hi', acc) != res.get('accuracy_ci_lo', acc) else '-')
    note = f" (exact {res['num_correct']})" if 'num_valid_solution' in res else ''
    rows.append([os.path.relpath(os.path.abspath(run_dir), RUNS), info.get('steps', '?'),
                 info.get('temperature', '?'), f"{correct}/{res['num_total']}{note}",
                 f'{acc * 100:.2f}%', ci, info.get('duration', '?')])
  header = ['run (under runs/)', 'steps', 'T', 'correct', 'accuracy', '95% CI', 'duration']
  print('| ' + ' | '.join(header) + ' |')
  print('|' + '---|' * len(header))
  for row in rows:
    print('| ' + ' | '.join(str(x) for x in row) + ' |')


if __name__ == '__main__':
  main(sys.argv[1:])
