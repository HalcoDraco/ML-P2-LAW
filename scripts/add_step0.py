#!/usr/bin/env python
"""Add step 0 (the first pass's input) to recordings made before the recorder stored it.

Since 2026-11-17, record_trajectories.py also records step 0, the input c_N = q_0 E of the
first pass (one-hot on the random tokens z, or the --init weights), in two extra files:
step0.npz and decodes_step0.jsonl (AGENT_DOCUMENTATION.md §5.2). Older recordings lack them,
and they cannot be computed afterwards: z comes from the global RNG stream, which moves on
with every batch. So this script re-runs the recorder with the recording's own settings
(model, problems, steps, T, batch size, seed, --init, --state-update, top-K) into
.cache/step0_rerun/, and checks that the rerun reproduces the recording:
every array of metrics.npz and topk.npz bit-identical (NaN = NaN), decodes.jsonl and
problems.jsonl with the same records. Only then does it copy step0.npz and
decodes_step0.jsonl into the recording, and add the rerun's "step0" block (plus a
"step0_added" note) to its meta.json. Nothing else in the recording changes. A rerun that
does not reproduce the recording is kept for inspection, and nothing is added.

A rerun takes as long as the recording did (meta.json duration_s) and needs the GPU.

Usage (from the repo root)
  .venv/bin/python scripts/add_step0.py --list
  .venv/bin/python scripts/add_step0.py \\
      sudoku-hard/steps100_T0.3_n16_bs64_seed1_20261116-154742
  .venv/bin/python scripts/add_step0.py --all
  .venv/bin/python scripts/add_step0.py --compare A B
      (only the check: does recording B reproduce recording A?)
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the repo root
RAW = ROOT / 'raw_data'
RERUNS = ROOT / '.cache' / 'step0_rerun'
RECORDER = Path(__file__).resolve().with_name('record_trajectories.py')
STEP0_FILES = ('step0.npz', 'decodes_step0.jsonl')
sys.pycache_prefix = str(ROOT / '.cache' / 'pycache')
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402

import registry  # noqa: E402


def recordings():
  return sorted(Path(d) for d, _, files in os.walk(RAW) if 'meta.json' in files and 'metrics.npz' in files)


def resolve(arg):
  p = Path(arg)
  for cand in (p, RAW / p, Path.cwd() / p):
    if (cand / 'meta.json').is_file():
      return cand.resolve()
  raise SystemExit(f'no recording (meta.json) at {arg}')


def recorder_command(rec, out):
  """The record_trajectories.py command that reproduces recording `rec` into `out`."""
  meta = json.load(open(rec / 'meta.json'))
  model = registry.find(meta)
  if model is None:
    raise SystemExit(f'{rec}: no model of models.toml matches its meta.json (model, checkpoint)')
  cmd = [sys.executable, str(RECORDER), model.name,
         '--num-examples', str(meta['num_problems']), '--steps', str(meta['steps']),
         '--temperature', repr(float(meta['temperature'])), '--batch-size', str(meta['batch_size']),
         '--seed', str(meta['seed']), '--topk', str(meta['topk']),
         '--init', meta.get('init') or 'tokens',                 # recordings before 2026-11-16 21:30
         '--state-update', meta.get('state_update') or 'law',    # before 2026-11-16 18:50
         '--time', meta.get('time') or 'lab',                    # before 2026-11-23
         '--out-dir', str(out)]
  if meta.get('problem_ids'):                                # --problems (since 2026-11-19)
    cmd += ['--problems', ','.join(str(i) for i in meta['problem_ids'])]
  ckpt = meta.get('checkpoint')
  if ckpt and ckpt != model.checkpoint_rel:
    cmd += ['--ckpt', str(ROOT / ckpt) if not Path(ckpt).is_absolute() else ckpt]
  return cmd, meta


def _same_npz(a, b):
  """Differences between two .npz files: [] when they hold the same arrays, bit for bit."""
  out = []
  with np.load(a) as x, np.load(b) as y:
    if set(x.files) != set(y.files):
      out.append(f'arrays {sorted(set(x.files) ^ set(y.files))} in only one of them')
    for k in sorted(set(x.files) & set(y.files)):
      u, v = x[k], y[k]
      if u.dtype != v.dtype or u.shape != v.shape:
        out.append(f'{k}: {u.dtype}{u.shape} vs {v.dtype}{v.shape}')
      elif not np.array_equal(u, v, equal_nan=u.dtype.kind == 'f'):
        n = int((~((u == v) | (np.isnan(u) & np.isnan(v)) if u.dtype.kind == 'f' else u == v)).sum())
        out.append(f'{k}: {n} of {u.size} values differ')
  return out


def _same_jsonl(a, b):
  """Differences between two .jsonl files: [] when byte-identical or, failing that, when every
  record of `a` equals the record of `b` on the keys of `a` (an older recorder wrote fewer keys)."""
  if a.read_bytes() == b.read_bytes():
    return []
  ra = [json.loads(line) for line in open(a) if line.strip()]
  rb = [json.loads(line) for line in open(b) if line.strip()]
  if len(ra) != len(rb):
    return [f'{a.name}: {len(ra)} vs {len(rb)} records']
  bad = sum(any(r.get(k) != s.get(k) for k in r) for r, s in zip(ra, rb))
  return [f'{a.name}: {bad} of {len(ra)} records differ'] if bad else []


def compare(old, new):
  """Check that recording `new` reproduces recording `old`. Returns (problems, what was checked)."""
  problems, checked = [], []
  for name in ('metrics.npz', 'topk.npz'):
    diff = _same_npz(old / name, new / name)
    problems += [f'{name} {d}' for d in diff]
    checked.append(f'{name}: every array bit-identical')
  for name in ('decodes.jsonl', 'problems.jsonl'):
    diff = _same_jsonl(old / name, new / name)
    problems += diff
    exact = (old / name).read_bytes() == (new / name).read_bytes()
    checked.append(f'{name}: {"byte-identical" if exact else "the same records"}')
  mo, mn = json.load(open(old / 'meta.json')), json.load(open(new / 'meta.json'))
  for key in ('accuracy_per_step_sample', 'accuracy_per_step_argmax', 'accuracy_final'):
    if mo.get(key) != mn.get(key):
      problems.append(f'meta.json {key} differs')
  return problems, checked


def add_step0(rec, keep=False):
  rel = rec.relative_to(RAW) if rec.is_relative_to(RAW) else rec
  if all((rec / f).is_file() for f in STEP0_FILES):
    print(f'[step0] {rel}: has step 0 already')
    return True
  out = RERUNS / str(rel).replace('/', '__')
  if out.exists():
    shutil.rmtree(out)
  out.parent.mkdir(parents=True, exist_ok=True)
  cmd, meta = recorder_command(rec, out)
  print(f'[step0] {rel}: rerunning the recorder (the recording took {meta.get("duration_s", "?")} s)\n'
        f'[step0]   {" ".join(cmd)}', flush=True)
  start = time.perf_counter()
  with open(RERUNS / f'{out.name}.log', 'w') as log:
    proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
  if proc.returncode != 0:
    print(f'[step0] {rel}: the recorder failed (exit {proc.returncode}); log: {RERUNS / (out.name + ".log")}')
    return False
  problems, checked = compare(rec, out)
  if problems:
    print(f'[step0] {rel}: the rerun does NOT reproduce the recording; nothing added. Rerun kept in {out}')
    for p in problems:
      print(f'[step0]   {p}')
    return False
  new_meta = json.load(open(out / 'meta.json'))
  for f in STEP0_FILES:
    shutil.copy2(out / f, rec / f)
  meta['step0'] = new_meta['step0']
  meta['step0_added'] = {
    'date': f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}',
    'by': 'scripts/add_step0.py: step0.npz and decodes_step0.jsonl come from a '
          'rerun of the recorder with this recording\'s settings, which reproduced it',
    'rerun_command': ' '.join(cmd[1:]),
    'checked': checked,
    'rerun_git': new_meta.get('git'),
  }
  if isinstance(meta.get('files'), dict):
    for f in STEP0_FILES:
      meta['files'][f] = new_meta['files'][f]
  json.dump(meta, open(rec / 'meta.json', 'w'), indent=1)
  s0 = new_meta['step0']
  print(f'[step0] {rel}: reproduced ({"; ".join(checked)}); added step 0 in '
        f'{time.perf_counter() - start:.0f} s: correct {s0["accuracy_sample"]:.2f} (eta_raw), '
        f'{s0["accuracy_argmax"]:.2f} (argmax), mean entropy {s0["entropy_nats_mean"]} nats', flush=True)
  if not keep:
    shutil.rmtree(out)
    (RERUNS / f'{out.name}.log').unlink(missing_ok=True)
  return True


def main():
  p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('recordings', nargs='*', help='recordings (raw_data/<model>/<tag>, or paths)')
  p.add_argument('--all', action='store_true', help='every recording without step 0')
  p.add_argument('--list', action='store_true', help='list the recordings and whether they have step 0')
  p.add_argument('--compare', nargs=2, metavar=('OLD', 'NEW'), help='only check that NEW reproduces OLD')
  p.add_argument('--keep', action='store_true', help='keep the rerun folders after a success')
  args = p.parse_args()
  if args.compare:
    problems, checked = compare(resolve(args.compare[0]), resolve(args.compare[1]))
    print('\n'.join(problems) if problems else 'reproduced: ' + '; '.join(checked))
    sys.exit(1 if problems else 0)
  if args.list:
    for rec in recordings():
      has = all((rec / f).is_file() for f in STEP0_FILES)
      dur = json.load(open(rec / 'meta.json')).get('duration_s')
      print(f'{"step 0" if has else "  –   "}  {dur or "?":>7} s  {rec.relative_to(RAW)}')
    return
  todo = ([r for r in recordings() if not all((r / f).is_file() for f in STEP0_FILES)] if args.all
          else [resolve(r) for r in args.recordings])
  if not todo:
    print('[step0] nothing to do')
    return
  # Shortest first, so that a problem shows up early.
  todo.sort(key=lambda r: json.load(open(r / 'meta.json')).get('duration_s') or 0)
  failed = [r for r in todo if not add_step0(r, keep=args.keep)]
  print(f'[step0] {len(todo) - len(failed)} of {len(todo)} recordings have step 0 now'
        + (f'; failed: {", ".join(str(r.relative_to(RAW)) for r in failed)}' if failed else ''))
  sys.exit(1 if failed else 0)


if __name__ == '__main__':
  main()
