#!/usr/bin/env python
"""Checks of the config sweep's recordings (PLAN.md §3.5 and §7). No GPU.

  same A B         the sampler's files of B reproduce recording A: every array of metrics.npz,
                   topk.npz and step0.npz bit-identical, decodes.jsonl, decodes_step0.jsonl and
                   problems.jsonl byte-identical, and the per-step accuracies of meta.json equal.
                   Used for the default mode against the faithfulness-checked pilots, and for a
                   run with a probe against the same run without it.
  e1 REC [REC ...] an E1 recording (--probe-train): the recorder's own checks (sigma equal to
                   _pass_schedule's, the training state equal to the lab's _build_carry up to
                   bf16 rounding); the draws' share of correct slots against b(t), binomial;
                   pass 1, where both sides start from pure noise: the energy distance, D_x - D_tr
                   (the typicality ratio r = 1) and the difference of the shares correct, each
                   within its 99% t-interval over the problems around 0; and
                   the stored distances recomputed from the stored p_hat (|V| <= 64).
  e2 REC [REC ...] an E2 recording (--probe-time): Z(s)'s share of correct slots against b(s),
                   binomial; C(k) at its own time bit-identical to the sampler's pass k + 1
                   (the recorder's check); and each Z(s) at its own time equal to the same time
                   of the grid (a repeated pass gives the same output).

Usage (from the repo root):
  .venv/bin/python other_experiments/config_sweep/checks.py same raw_data/sudoku-hard/<old> <new>
  .venv/bin/python other_experiments/config_sweep/checks.py e1 other_experiments/config_sweep/data/recordings/sudoku-hard/*
Exit status 1 if any check fails.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NPZ = ('metrics.npz', 'topk.npz', 'step0.npz')
JSONL = ('decodes.jsonl', 'decodes_step0.jsonl', 'problems.jsonl')
Z_MAX = 4.0          # |z| of a binomial share beyond which a draw check fails
NOTES = []           # what `same` accepted without byte identity


def same(a, b):
  """Problems found when B should reproduce A's sampler files ([] if none)."""
  a, b = Path(a), Path(b)
  bad = []
  for name in NPZ:
    if not (a / name).is_file():
      bad.append(f'{name}: missing in {a}')
      continue
    x, y = dict(np.load(a / name)), dict(np.load(b / name))
    for key in x:
      if key not in y:
        bad.append(f'{name} {key}: missing in B')
      elif x[key].dtype != y[key].dtype or x[key].shape != y[key].shape:
        bad.append(f'{name} {key}: {x[key].dtype}{x[key].shape} vs {y[key].dtype}{y[key].shape}')
      elif x[key].tobytes() != y[key].tobytes():
        bad.append(f'{name} {key}: not bit-identical')
    extra = sorted(set(y) - set(x))
    if extra:
      bad.append(f'{name}: arrays only in B: {extra}')
  for name in JSONL:
    if (a / name).read_bytes() == (b / name).read_bytes():
      continue
    # Not byte-identical: the same records, but B may have fields the recorder gained after A
    # was made (problems.jsonl prompt_tokens, since 2026-11-17 22:00)?
    ra = [json.loads(line) for line in open(a / name)]
    rb = [json.loads(line) for line in open(b / name)]
    differ = len(ra) != len(rb) or any(set(x) - set(y) or any(x[k] != y[k] for k in x) for x, y in zip(ra, rb))
    if differ:
      bad.append(f'{name}: different records')
    else:
      added = sorted(set().union(*(set(y) - set(x) for x, y in zip(ra, rb))))
      NOTES.append(f'{name}: the same records; B also has {added}')
  ma, mb = json.load(open(a / 'meta.json')), json.load(open(b / 'meta.json'))
  for key in ('accuracy_final', 'accuracy_per_step_sample', 'accuracy_per_step_argmax'):
    if ma.get(key) != mb.get(key):
      bad.append(f'meta.json {key} differs')
  return bad


def b_line(t, vocab, eps=1e-3):
  """Expected share of correct slots of training's corruption at t."""
  return 1 - (1 - eps) * (1 - 1 / vocab) * np.asarray(t, dtype=float)


def binomial_z(correct, expected):
  n = correct.size
  return (correct.mean() - expected) / np.sqrt(expected * (1 - expected) / n) if 0 < expected < 1 else 0.0


def t_ci(values, level=0.99):
  """t-interval of the mean over the problems. With 8 problems a percentile bootstrap is too
  narrow (about 90% coverage for a nominal 95%), and each recording runs five such checks, so the
  sanity checks use 99% t-intervals; the figures' bands are the plan's bootstrap (PLAN.md §9)."""
  from scipy import stats
  values = np.asarray(values, dtype=float)
  half = stats.t.ppf(0.5 + level / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
  return float(values.mean() - half), float(values.mean() + half)


def full_logp(topk_logp, topk_id, vocab):
  """All of log p_hat from the sorted top-K arrays (K = |V|)."""
  out = np.full(topk_logp.shape[:-1] + (vocab,), -np.inf)
  np.put_along_axis(out, topk_id.astype(np.int64), topk_logp.astype(np.float64), axis=-1)
  return out


def js_tv64(lp, lq):
  p, q = np.exp(lp), np.exp(lq)
  m = 0.5 * (p + q)
  with np.errstate(divide='ignore', invalid='ignore'):
    kl = lambda a, la: np.where(a > 0, a * (la - np.log(m)), 0.0).sum(-1)
    js = 0.5 * kl(p, lp) + 0.5 * kl(q, lq)
  return np.maximum(js, 0), 0.5 * np.abs(p - q).sum(-1)


def check_e1(rec):
  rec = Path(rec)
  meta = json.load(open(rec / 'meta.json'))
  pt, vocab = meta['probe_train'], meta['vocab_size']
  a = dict(np.load(rec / 'probe_train.npz'))   # in memory: an NpzFile decompresses on every access
  m = dict(np.load(rec / 'metrics.npz'))
  R, D = pt['replicas'], pt['draws']
  out, bad = [], []
  # 1. the recorder's own checks
  if pt['sigma_check']['max_abs_dev'] != 0:
    bad.append(f"sigma differs from _pass_schedule's by {pt['sigma_check']['max_abs_dev']:.2e}")
  if pt['carry_check']['max_rel_dev'] > 1e-2:
    bad.append(f"training state off the lab's _build_carry by {pt['carry_check']['max_rel_dev']:.2e}")
  out.append(f"sigma dev {pt['sigma_check']['max_abs_dev']:.1e}, carry dev {pt['carry_check']['max_rel_dev']:.1e}")
  # 2. the draws against b(t)
  x = a['answer'].astype(np.int64)
  correct_in = a['tr_input_id'] == x[None, :, None, :]                 # (n, P, D, J)
  zs = [binomial_z(correct_in[j], b_line(a['t'][j], vocab)) for j in range(len(a['t']))]
  worst = int(np.argmax(np.abs(zs)))
  if abs(zs[worst]) > Z_MAX:
    bad.append(f'draws: share of correct input slots off b(t) by z = {zs[worst]:.1f} at t = {a["t"][worst]:.4f}')
  out.append(f'draws vs b(t): max |z| {abs(zs[worst]):.2f} over {len(zs)} passes')
  # 3. pass 1: both sides from pure noise
  j0 = int(np.flatnonzero(a['pass_index'] == 0)[0])
  kind = a['pair_kind']
  for key in ('d_js', 'd_c'):
    d = a[key][j0].astype(np.float64).mean(-1)                         # (P, m): mean over slots
    cross, train = d[:, kind == 'cross'].mean(1), d[:, kind == 'train'].mean(1)
    if R > 1:
      samp = d[:, kind == 'sampler'].mean(1)
      energy = 2 * cross - train - samp
      lo, hi = t_ci(energy)
      if not lo <= 0 <= hi:
        bad.append(f'pass 1 {key}: energy distance {energy.mean():.4f}, band [{lo:.4f}, {hi:.4f}] excludes 0')
      out.append(f'pass 1 {key}: energy {energy.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]')
    # r = D_x / D_tr = 1 tested as D_x - D_tr = 0 (a per-problem ratio is undefined where the two
    # training draws give identical outputs, D_tr = 0, as on Maze at T = 0.1); r is a ratio of means.
    lo, hi = t_ci(cross - train)
    out.append(f'pass 1 {key}: typicality ratio {cross.mean() / train.mean():.3f} (ratio of means); '
               f'D_x - D_tr {np.mean(cross - train):+.4f} [{lo:+.4f}, {hi:+.4f}]')
    if not lo <= 0 <= hi:
      bad.append(f'pass 1 {key}: D_x - D_tr = {np.mean(cross - train):+.4f}, band [{lo:+.4f}, {hi:+.4f}] excludes 0')
  P = x.shape[0]
  s_share = (m['top1_id'][:, 0] == np.repeat(x, R, axis=0)).reshape(P, R, -1).mean((1, 2))
  tr_share = (a['tr_top1_id'][j0] == x[:, None, :]).mean((1, 2))
  lo, hi = t_ci(s_share - tr_share)
  out.append(f'pass 1 share correct: sampler {s_share.mean():.3f}, training {tr_share.mean():.3f}, '
             f'difference band [{lo:+.3f}, {hi:+.3f}]')
  if not lo <= 0 <= hi:
    bad.append('pass 1: the two shares correct differ')
  # 4. the distances recomputed from the stored p_hat
  if 'tr_logp' in a:
    tk = dict(np.load(rec / 'topk.npz'))
    if tk['topk_id'].shape[-1] != vocab:
      out.append('distances not recomputed: topk.npz holds fewer than |V| tokens')
    else:
      embed, d_e = a['embed'].astype(np.float64), float(a['d_e'])
      worst = {'d_js': 0.0, 'd_tv': 0.0, 'd_c': 0.0}
      for j, k in enumerate(a['pass_index']):
        s_lp = full_logp(tk['topk_logp'][:, k], tk['topk_id'][:, k], vocab).reshape(P, R, -1, vocab)
        tr_lp = a['tr_logp'][j].astype(np.float64)                     # (P, D, J, V)
        side = lambda name: s_lp[:, int(name[1:])] if name[0] == 's' else tr_lp[:, int(name[2:])]
        for mi, (na, nb) in enumerate(zip(a['pair_a'], a['pair_b'])):
          la, lb = side(str(na)), side(str(nb))
          js, tv = js_tv64(la, lb)
          dc = np.linalg.norm(np.exp(la) @ embed - np.exp(lb) @ embed, axis=-1) / d_e
          for key, ref in (('d_js', np.sqrt(js)), ('d_tv', tv), ('d_c', dc)):
            worst[key] = max(worst[key], float(np.nanmax(np.abs(a[key][j, :, mi] - ref))))
      tol = {'d_js': 2e-3, 'd_tv': 1e-5, 'd_c': 1e-5}
      for key, w in worst.items():
        if w > tol[key]:
          bad.append(f'{key} recomputed from the stored p_hat differs by up to {w:.2e}')
      out.append('recomputed from p_hat: max |diff| ' + ', '.join(f'{k} {v:.1e}' for k, v in worst.items()))
  return out, bad


def check_e2(rec):
  rec = Path(rec)
  meta = json.load(open(rec / 'meta.json'))
  pt, vocab = meta['probe_time'], meta['vocab_size']
  a = dict(np.load(rec / 'probe_time.npz'))
  out, bad = [], []
  own = pt['own_time_check']
  if not own['all_bit_identical']:
    bad.append(f"C(k) at its own time differs from the sampler's next pass: {own['checks']}")
  out.append(f"C(k) at tau_k bit-identical to the sampler's pass k + 1: {own['all_bit_identical']} "
             f"(k = {[c['k'] for c in own['checks']]})")
  x = a['answer'].astype(np.int64)
  kinds, levels = a['kind'], a['level']
  zs = []
  for i in np.flatnonzero(kinds == 'Z'):
    zs.append(binomial_z(a['input_id'][i] == x, b_line(levels[i], vocab)))
  worst = float(np.max(np.abs(zs)))
  out.append(f'Z(s) vs b(s): max |z| {worst:.2f} over {len(zs)} levels')
  if worst > Z_MAX:
    bad.append(f'Z(s): share of correct input slots off b(s), |z| = {worst:.1f}')
  dup = 0
  for i in np.flatnonzero(kinds == 'Z'):
    ti = int(np.flatnonzero(np.isclose(a['t_prime'][i, :-1], a['own_time'][i]))[0])
    keys = ['out_top1', 'out_entropy'] + (['out_logp'] if 'out_logp' in a else [])
    dup += sum(a[k][i, ti].tobytes() != a[k][i, -1].tobytes() for k in keys)
  out.append(f'Z(s) at its own time equal to the grid time: {dup == 0}')
  if dup:
    bad.append('a repeated pass gave a different output')
  return out, bad


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('what', choices=('same', 'e1', 'e2'))
  ap.add_argument('paths', nargs='+')
  args = ap.parse_args()
  failed = False
  if args.what == 'same':
    if len(args.paths) != 2:
      raise SystemExit('same: give two recordings, A and B')
    bad = same(*args.paths)
    print(f"{'OK  ' if not bad else 'FAIL'} {args.paths[1]} reproduces {args.paths[0]}"
          + ('' if not bad else ':\n  ' + '\n  '.join(bad)))
    for note in NOTES:
      print(f'       {note}')
    failed = bool(bad)
  else:
    for rec in args.paths:
      lines, bad = (check_e1 if args.what == 'e1' else check_e2)(rec)
      print(f"{'OK  ' if not bad else 'FAIL'} {rec}")
      for line in lines:
        print(f'       {line}')
      for line in bad:
        print(f'  FAIL {line}')
      failed |= bool(bad)
  sys.exit(1 if failed else 0)


if __name__ == '__main__':
  main()
