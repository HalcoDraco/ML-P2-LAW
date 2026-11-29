#!/usr/bin/env python
"""Put a few problems of the study's recordings in the dashboard (Pablo's request, 2026-11-20, when this
folder was heldout_stopping/; renamed settle_detection/ on 2026-11-24 and moved to
learned_detection/old/ on 2026-11-29).

The study's recordings stay in data/, out of the dashboard. This copies the first n problems of
one recording per task (by default 32 problems of chunk A0) into raw_data/<model>/ as a recording
of its own, which scripts/build_dashboard.py then shows. Nothing is re-run: every array entry and
every line of those problems is copied unchanged, the slot axis is trimmed to the longest of
them (GSM8K pads it to the chunk's longest program), and meta.json gets the recomputed per-step
accuracies, a `sliced_from` block and a `note`, which the dashboard shows. The timings, the
command and the scoring counts in meta.json stay those of the whole recording; the note says so.

Re-recording the same problems would not give the same trajectories in general: the random
tokens z are drawn per batch, so a batch of 32 instead of the recording's 64 (Sudoku) draws other
ones.

  .venv/bin/python experiments_pablo/learned_detection/old/settle_detection/to_dashboard.py            # A0, 32 problems
  .venv/bin/python experiments_pablo/learned_detection/old/settle_detection/to_dashboard.py --chunk B1 --n 16
then .venv/bin/python scripts/build_dashboard.py
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'models.toml').is_file())  # the repo root
sys.path.insert(0, str(HERE))
sys.pycache_prefix = str(ROOT / '.cache' / 'pycache')
import settle as H  # noqa: E402  (TASKS, recordings)


def slot_axis(fname, key, arr):
  """The slot axis of an array of a recording, or None."""
  if fname == 'metrics.npz':
    return 1 if key == 'gen_mask' else (2 if arr.ndim == 3 else None)
  if fname == 'topk.npz':
    return 2
  return 1 if arr.ndim >= 2 else None  # step0.npz


def slice_npz(src, dst, n, P, J):
  out = {}
  with np.load(src) as z:
    for k in z.files:
      a = z[k]
      if k != 't' and a.ndim >= 1 and a.shape[0] == P:
        a = a[:n]
        ax = slot_axis(src.name, k, a)
        if ax is not None:
          a = np.take(a, np.arange(J), axis=ax)
      out[k] = a
  np.savez_compressed(dst, **out)
  return out


def slice_jsonl(src, dst, n):
  kept = []
  with open(src) as f, open(dst, 'w') as g:
    for line in f:
      if line.strip() and json.loads(line)['problem'] < n:
        g.write(line)
        kept.append(json.loads(line))
  return kept


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('--chunk', default='A0', help='the chunk of each task, e.g. A0 or B2')
  ap.add_argument('--n', type=int, default=32, help='its first n problems')
  ap.add_argument('--tasks', default='gsm8k,sudoku,maze')
  args = ap.parse_args()
  for task in args.tasks.split(','):
    model = H.TASKS[task]['model']
    runs = [r for r in H.recordings(task, args.chunk[0]) if r.name.startswith(args.chunk + '_')]
    if not runs:
      raise SystemExit(f'{task}: no finished recording {args.chunk}')
    src = runs[0]
    meta = json.loads((src / 'meta.json').read_text())
    P, n = meta['num_problems'], args.n
    if not 0 < n <= P:
      raise SystemExit(f'{src}: has {P} problems, asked for {n}')
    with np.load(src / 'metrics.npz') as z:
      J = int(z['gen_len'][:n].max())
      J_full = int(z['gen_mask'].shape[1])
    start = meta['started'].replace('-', '').replace(':', '').replace(' ', '-')
    # The tag keeps "heldout" (the study's name on 2026-11-20): the three copies made that day are
    # named so, and their dashboard ids come from their folder names.
    tag = (f"steps{meta['steps']}_T{meta['temperature']:g}_n{n}_heldout{args.chunk}_bs{meta['batch_size']}"
           f"_seed{meta['seed']}_{start}")
    dst = ROOT / 'raw_data' / model / tag
    if dst.exists():
      raise SystemExit(f'{dst} exists; delete it first to redo it')
    dst.mkdir(parents=True)
    arrays = {f: slice_npz(src / f, dst / f, n, P, J) for f in ('metrics.npz', 'topk.npz', 'step0.npz')}
    rows = {f: slice_jsonl(src / f, dst / f, n) for f in ('problems.jsonl', 'decodes.jsonl', 'decodes_step0.jsonl')}
    for f in ('config.yaml', 'run.log'):
      shutil.copy2(src / f, dst / f)
    m, s0 = arrays['metrics.npz'], arrays['step0.npz']
    # Checks: the problems copied are the recording's first n, row by row.
    assert [r['problem'] for r in rows['problems.jsonl']] == list(range(n))
    assert len(rows['decodes.jsonl']) == n * meta['steps'] * 2 and len(rows['decodes_step0.jsonl']) == n * 2
    with np.load(src / 'metrics.npz') as z:
      for k in ('entropy', 'tv_prev', 'sample_id'):
        full = z[k][:n]
        assert np.array_equal(m[k], full[:, :, :J], equal_nan=True)
        pad = full[:, :, J:]
        assert (np.isnan(pad).all() if pad.dtype.kind == 'f' else (pad == -1).all())
    out = dict(meta)
    for key in ('problem_ids', 'dataset_indices', 'gsm8k_test_indices'):
      if out.get(key) is not None:
        out[key] = out[key][:n]
    out['num_problems'] = n
    out['accuracy_final'] = float(m['correct_sample'][:, -1].mean())
    out['accuracy_per_step_sample'] = [round(float(a), 4) for a in m['correct_sample'].mean(0)]
    out['accuracy_per_step_argmax'] = [round(float(a), 4) for a in m['correct_argmax'].mean(0)]
    out['nfe_per_batch'] = meta['nfe_per_batch'][:-(-n // meta['batch_size'])]
    step0 = dict(meta['step0'])
    gm = m['gen_mask']
    step0.update(accuracy_sample=float(s0['correct_sample'].mean()), accuracy_argmax=float(s0['correct_argmax'].mean()),
                 entropy_nats_mean=round(float(s0['entropy'][gm].mean()), 4),
                 tv_step1_mean=round(float(s0['tv_step1'][gm].mean()), 4))
    out['step0'] = step0
    if 'malformed_decodes' in meta:
      out['malformed_decodes'] = sum(r.get('status') == 'malformed' for r in rows['decodes.jsonl'])
    if 'violations_correct_inconsistencies' in meta:
      out['violations_correct_inconsistencies'] = int(sum(
        (m[f'correct_{d}'].astype(bool) != (m[f'violations_{d}'] == 0)).sum() for d in ('sample', 'argmax')))
    if 'final_scores' in meta:
      fs = dict(meta['final_scores'])
      fs.update({k: int(m[f'{k}_sample' if k != 'correct' else 'correct_sample'][:, -1].sum())
                 for k in ('correct', 'valid_path', 'path_correct', 'exact')})
      out['final_scores'] = fs
    rel = src.relative_to(ROOT)
    out['sliced_from'] = {
      'recording': str(rel), 'rows': f'0-{n - 1}', 'num_problems_of_recording': P,
      'slots': f'{J} of {J_full} (trimmed to the longest of these problems)',
      'by': 'experiments_pablo/learned_detection/old/settle_detection/to_dashboard.py',
      'what': ('every array entry and line of these problems copied unchanged; the per-step accuracies, '
               'final scores and step-0 summaries recomputed on them; durations, command, GPU figures, '
               'state_check and scoring counts (distinct_*) are those of the whole recording')}
    out['note'] = (f'The first {n} of the {P} problems of {rel}, chunk {args.chunk} of the settle-detection study '
                   '(experiments_pablo/learned_detection/old/settle_detection/), copied unchanged. The timings, the command and the '
                   'scoring counts below are those of the whole recording.')
    out['description'] = f'{n} problems of the settle-detection study (chunk {args.chunk}). ' + meta['description']
    (dst / 'meta.json').write_text(json.dumps(out, indent=1))
    print(f"{task}: {dst.relative_to(ROOT)}  ({n} of {P} problems, {J} slots; "
          f"{int(m['correct_sample'][:, -1].sum())}/{n} correct at pass {meta['steps']})")


if __name__ == '__main__':
  main()
