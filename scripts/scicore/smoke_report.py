#!/usr/bin/env python
"""Checks and numbers of a smoke job on sciCORE (scripts/scicore/smoke.sbatch; AGENT_DOCUMENTATION.md §10).

  smoke_report.py faithful LAB REC   the recorder's final decodes against the lab's evaluation of the
                                     same settings (results.json records vs problems.jsonl)
  smoke_report.py cross LAB1 LAB2    two lab evaluations of the same settings, e.g. the A100 against a
                                     committed run of the RTX 2060 (runs/): identical final answers
  smoke_report.py same A B           two recordings that must be identical (--metrics loop / batched):
                                     every array of metrics.npz, topk.npz and step0.npz, and the jsonl files
  smoke_report.py summary DIR        per test: wall time, GPU stage, scoring, per pass and per problem-pass
                                     cost, peak memory, and the GPU's mean utilization over the test
                                     (DIR/timeline.tsv and DIR/gpu.csv, written by the job)
Exit status 1 when a check fails.
"""
import datetime
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.dont_write_bytecode = True


def lab_answers(run):
  data = json.loads((Path(run) / 'results.json').read_text())
  records = data['records'] if isinstance(data, dict) else data
  key = 'response' if 'response' in records[0] else 'generated'
  correct = data.get('num_correct') if isinstance(data, dict) else None
  return [r[key] for r in records], correct, data


def faithful(lab, rec):
  answers, _, data = lab_answers(lab)
  finals = [json.loads(line)['final_response'] for line in open(Path(rec) / 'problems.jsonl')]
  meta = json.loads((Path(rec) / 'meta.json').read_text())
  same = sum(a == b for a, b in zip(answers, finals))
  ok = same == len(answers) == len(finals)
  acc = data.get('valid_solution_accuracy', data.get('accuracy')) if isinstance(data, dict) else None
  print(f'[faithful] {Path(rec).name} vs lab {Path(lab).name}: {same}/{len(finals)} final decodes identical; '
        f'recorder accuracy {meta["accuracy_final"]:.4f}, lab {acc}  -> {"OK" if ok else "FAILED"}')
  return ok


def cross(lab1, lab2):
  a, _, d1 = lab_answers(lab1)
  b, _, d2 = lab_answers(lab2)
  n = min(len(a), len(b))
  same = sum(x == y for x, y in zip(a[:n], b[:n]))
  # Per record: Maze's valid_solution (the paper's metric), Sudoku's correct; GSM8K records have none.
  per = lambda d: [r.get('valid_solution', r.get('correct')) for r in d['records']][:n]
  c1, c2 = per(d1), per(d2)
  if None in c1 or None in c2:
    print(f'[cross] {lab1} vs {lab2}: {same}/{n} final answers identical; num_correct '
          f'{d1.get("num_correct")} vs {d2.get("num_correct")}')
  else:
    agree = sum(x == y for x, y in zip(c1, c2))
    print(f'[cross] {lab1} vs {lab2}: {same}/{n} final answers identical, correctness agrees on {agree}/{n}; '
          f'correct {sum(map(bool, c1))} vs {sum(map(bool, c2))}')
  return True


def same(a, b):
  import add_step0
  a, b = Path(a), Path(b)
  problems, checked = add_step0.compare(a, b)
  problems += [f'step0.npz {d}' for d in add_step0._same_npz(a / 'step0.npz', b / 'step0.npz')]
  problems += add_step0._same_jsonl(a / 'decodes_step0.jsonl', b / 'decodes_step0.jsonl')
  print(f'[same] {a.name} vs {b.name}: ' + ('identical (' + '; '.join(checked) + '; step0.npz, '
        'decodes_step0.jsonl)' if not problems else f'{len(problems)} DIFFERENCES: ' + '; '.join(problems[:8])))
  return not problems


def gpu_trace(path):
  rows = []
  for line in open(path):
    parts = [p.strip() for p in line.split(',')]
    try:
      t = datetime.datetime.strptime(parts[0], '%Y/%m/%d %H:%M:%S.%f').timestamp()
      rows.append((t, float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    except (ValueError, IndexError):
      continue
  return np.array(rows) if rows else np.zeros((0, 5))


def summary(folder):
  folder = Path(folder)
  trace = gpu_trace(folder / 'gpu.csv') if (folder / 'gpu.csv').is_file() else np.zeros((0, 5))
  print(f'{"test":34s} {"exit":>4s} {"wall s":>7s} {"GPU%":>5s} {"memGiB":>6s} {"W":>4s} | '
        f'{"P":>4s} {"N":>4s} {"bs":>4s} {"metrics":7s} {"gpu_s":>6s} {"score_s":>7s} {"samp_ms":>7s} '
        f'{"metr_ms":>7s} {"ms/prob-pass":>12s} {"peakGiB":>7s}')
  for line in open(folder / 'timeline.tsv'):
    name, t0, t1, status = line.rstrip('\n').split('\t')
    t0, t1 = float(t0), float(t1)
    sel = trace[(trace[:, 0] >= t0) & (trace[:, 0] <= t1)] if len(trace) else trace
    util = f'{sel[:, 1].mean():5.0f}' if len(sel) else '    -'
    mem = f'{sel[:, 3].max() / 1024:6.1f}' if len(sel) else '     -'
    watt = f'{sel[:, 4].mean():4.0f}' if len(sel) else '   -'
    out = f'{name:34s} {status:>4s} {t1 - t0:7.0f} {util} {mem} {watt} | '
    meta_path = folder / name / 'meta.json'
    if meta_path.is_file():
      m = json.loads(meta_path.read_text())
      n_prob, steps = m['num_problems'], m['steps']
      out += (f'{n_prob:4d} {steps:4d} {m["batch_size"]:4d} {m.get("metrics", "loop"):7s} {m["gpu_stage_s"]:6.0f} '
              f'{m["scoring_s"]:7.0f} {m["mean_sampler_step_s"] * 1e3:7.1f} '
              f'{m.get("mean_metrics_step_s", float("nan")) * 1e3:7.1f} '
              f'{m["gpu_stage_s"] / (n_prob * steps) * 1e3:12.3f} {m["peak_gpu_gib"]:7.2f}')
      extra = {k: m[k] for k in ('distinct_responses_scored', 'distinct_decodes_scored') if k in m}
      if extra:
        out += f'  {extra}'
    print(out)
  if len(trace):
    print(f'GPU over the whole job: mean utilization {trace[:, 1].mean():.0f}%, '
          f'max memory {trace[:, 3].max() / 1024:.1f} GiB, {len(trace)} samples')
  return True


def main():
  cmd, args = sys.argv[1], sys.argv[2:]
  ok = {'faithful': faithful, 'cross': cross, 'same': same, 'summary': summary}[cmd](*args)
  sys.exit(0 if ok else 1)


if __name__ == '__main__':
  main()
