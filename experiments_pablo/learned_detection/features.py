#!/usr/bin/env python
"""Learned detection: the labels and features of every (problem, pass) of a recording (PLAN.md §1.3, §3).

Labels (PLAN.md §1.3). For problem i at pass s = 1..N, a_i(s) = correct_argmax[i, s - 1] (the argmax
decode of p_s, NOTATION.md §5 item 1) and s*_i its settling pass (the first pass from which a_i keeps
its value at pass N). Then
  S_i(s) = 1[s >= s*_i]           settled
  W_i(s) = 1 - a_i(s)             wrong now
  F_i    = 1 - a_i(N)             ends wrong
  Y_i(s) = S_i(s) W_i(s)          wrong at every pass from s to N: wrong, and not corrected
and the four states: done (S = 1, a = 1), doomed (S = 1, a = 0), on its way (S = 0, a = 0), at risk
(S = 0, a = 1). W F (wrong now and at N, the brief's "doomed") is kept as a check.

Features (PLAN.md §3), all causal: a feature at pass s reads passes 0..s only, step 0 being the first
pass's input (step0.npz, decodes_step0.jsonl). Slot statistics are taken over a region read from the
current argmax decode: the task's default (GSM8K's program, the slots before the first EOS or [PAD];
Sudoku's blank cells; Maze's open cells), and again over all generated slots ('@all', an ablation).
Every metric enters as log10, floored at 1e-45 (the float32 floor), like the threshold studies'
scores q; shares and counts enter as they are, or as ln(1 + count).
  C  confidence   entropy mean, max, p90; log-gap mean, min, p10; top-1 surprisal mean, max; share of
                  near ties (log-gap < 1 nat); margin mean, min (Sudoku, Maze)
  D  change       TV and JS to the previous pass (pass 1: to step 0) mean, max; share of slots with TV
                  exactly 0; share whose argmax token changed; whether the answer changed (GSM8K: the
                  program's status and returned value; Sudoku, Maze: the decoded grid)
  H  history      ln(1 + passes since the answer last changed), the same in t (passes / N); ln(1 +
                  answer changes so far); token changes so far (the sum of the shares); over the last
                  4 passes the max of the max TV, the max and the slope (per pass) of the log mean
                  entropy; over the last 8 passes the number of distinct answers and their entropy
  V  checks       Sudoku, Maze: ln(1 + violations) of the argmax grid, 1[0 violations], its change
                  since s - 1; Maze also ln(1 + each of its three terms). GSM8K: the program's status
                  (ok, no answer, error)
  Z  size         GSM8K: ln(1 + program length), ln(question length); Sudoku: clue count; Maze: open
                  cells, shortest-path moves
  t  clock        s, ln s, t_s, ln N, T
  U  untempered   (Phase 2 ablation) log10 of the mean and max entropy of softmax(g) = p^T / sum p^T
                  over the default region: exact for Sudoku and Maze (topk.npz holds all of p), from the
                  top 16 for GSM8K
The logit gap T * log-gap and change per unit time follow from these, so they are not stored.

The features of a recording are cached in data/features/<model>/<recording>.npz (VERSION; recomputed
when the recording's `finished` stamp changes). compute(run, cut=s) computes them from the first s
passes only, to check causality.

Usage (from the repo root; on sciCORE inside a CPU job, scripts/scicore/cpu.sbatch):
  .venv/bin/python experiments_pablo/learned_detection/features.py --phase 1 --jobs 8   # cache them
  .venv/bin/python experiments_pablo/learned_detection/features.py --all --jobs 16
  .venv/bin/python experiments_pablo/learned_detection/features.py --list
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'models.toml').is_file())  # the repo root
DATA = HERE / 'data'
RECORDINGS = DATA / 'recordings'
FEATURES = DATA / 'features'
sys.pycache_prefix = str(ROOT / '.cache' / 'pycache')

VERSION = 1
FLOOR = 1e-45                      # the float32 floor: log10 of a metric is at least -45
LOG_FLOOR = float(np.log10(FLOOR))
TASK_OF = {'gsm8k-ft50k': 'gsm8k', 'sudoku-hard': 'sudoku', 'maze-hard': 'maze'}
MODEL_OF = {v: k for k, v in TASK_OF.items()}
TASKS = ('gsm8k', 'sudoku', 'maze')
TASK_LABEL = {'gsm8k': 'GSM8K', 'sudoku': 'Sudoku', 'maze': 'Maze'}
BASE = {'gsm8k': (256, 0.1), 'sudoku': (512, 1.0), 'maze': (512, 1.0)}   # the halves' setting
SEED_BASE = {'A': 100, 'B': 200}                                         # chunk k: seed base + k
DEFAULT_REGION = {'gsm8k': 'content', 'sudoku': 'blank', 'maze': 'open'}
SUDOKU_BLANK, MAZE_OPEN, MAZE_PATH = 0, 2, 5
NAME_RE = re.compile(r'(?P<chunk>(?P<half>[AB])(?P<k>\d+))_steps(?P<N>\d+)_T(?P<T>[0-9.]+)_n(?P<n>\d+)'
                     r'_bs(?P<bs>\d+)_seed(?P<seed>\d+)')
STATES = ('done', 'doomed', 'on its way', 'at risk')   # state codes 0..3
PASS_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 64), (65, None))   # None: up to N


# ------------------------------------------------------------------------- recordings
def parse(run):
  """Setting of a recording from its folder name: model, task, chunk, half, k, N, T, n, bs, seed, and
  `kind`: 'base' (the halves' setting and seed), 'grid' (another N or T) or 'seed2' (seed 300 + k)."""
  run = Path(run)
  m = NAME_RE.fullmatch(run.name)
  if not m:
    return None
  model = run.parent.name
  task = TASK_OF.get(model)
  info = dict(run=run, model=model, task=task, chunk=m['chunk'], half=m['half'], k=int(m['k']),
              N=int(m['N']), T=float(m['T']), n=int(m['n']), bs=int(m['bs']), seed=int(m['seed']))
  base_seed = SEED_BASE[info['half']] + info['k']
  if info['seed'] == base_seed:
    info['kind'] = 'base' if (info['N'], info['T']) == BASE[task] else 'grid'
  elif info['seed'] == 300 + info['k']:
    info['kind'] = 'seed2'
  else:
    info['kind'] = 'other'
  return info


def recordings(task=None, kind=None, half=None, N=None, T=None, root=RECORDINGS, finished=True):
  """Recordings of the study (data/recordings/<model>/<name>/), filtered, in (task, N, T, chunk) order."""
  out = []
  for meta in root.glob('*/*/meta.json'):
    info = parse(meta.parent)
    if info is None or info['task'] is None:
      continue
    if finished and not json.loads(meta.read_text()).get('finished'):
      continue
    if ((task and info['task'] != task) or (kind and info['kind'] != kind) or (half and info['half'] != half)
        or (N and info['N'] != N) or (T is not None and abs(info['T'] - T) > 1e-9)):
      continue
    out.append(info)
  return sorted(out, key=lambda i: (TASKS.index(i['task']), i['N'], i['T'], i['seed'] // 100, i['half'], i['k']))


# ------------------------------------------------------------------------- labels
def settle_pass(correct):
  """(P,) settling pass s*_i in 1..N: the first pass from which correct[i] keeps its value at pass N
  (the same as settle.py's)."""
  c = np.asarray(correct, bool)
  N = c.shape[1]
  diff = c != c[:, -1:]
  last = np.where(diff.any(1), N - 1 - np.argmax(diff[:, ::-1], 1), -1)
  return (last + 2).astype(np.int64)


def labels(correct):
  """The labels of PLAN.md §1.3 from the argmax correctness (P, N): S, W, Y, WF (P, N) bool, F (P,)
  bool, sstar (P,) and state (P, N) int8 (0 done, 1 doomed, 2 on its way, 3 at risk)."""
  a = np.asarray(correct, bool)
  N = a.shape[1]
  sstar = settle_pass(a)
  S = np.arange(1, N + 1)[None, :] >= sstar[:, None]
  W = ~a
  F = ~a[:, -1]
  state = np.where(S, np.where(a, 0, 1), np.where(a, 3, 2)).astype(np.int8)
  return dict(S=S, W=W, F=F, Y=S & W, WF=W & F[:, None], sstar=sstar, state=state)


def pass_grid(N):
  """The passes a fit uses (PLAN.md §7): every pass up to 16, then 8 per octave, and pass N (48 passes
  at N = 256, 56 at N = 512)."""
  s = set(range(1, min(16, N) + 1))
  if N > 16:
    k = np.arange(1, int(np.ceil(8 * np.log2(N / 16))) + 1)
    s |= set(np.minimum(np.round(16 * 2.0 ** (k / 8)).astype(int), N).tolist())
  s.add(N)
  return np.array(sorted(s))


def pass_bin_masks(N):
  """[(label, (N,) bool)] of the pass bins of PLAN.md §6: 1, 2, 3-4, 5-8, 9-16, 17-64, 65-N."""
  s = np.arange(1, N + 1)
  out = []
  for lo, hi in PASS_BINS:
    hi = N if hi is None else min(hi, N)
    if lo > N:
      continue
    out.append((f'{lo}' if lo == hi else f'{lo}–{hi}', (s >= lo) & (s <= hi)))
  return out


# ------------------------------------------------------------------------- slot statistics
def _log10(x):
  """log10, floored at 1e-45; in float64, where 1e-45 is exact (float32 would round it to 1.4e-45)."""
  with np.errstate(divide='ignore', invalid='ignore'):
    return np.log10(np.maximum(np.asarray(x, np.float64), FLOOR))


def _stats(x, valid):
  """Over the last axis, the slots where `valid`: count, mean, max, min (NaN without slots)."""
  n = valid.sum(-1)
  s = np.where(valid, x, 0).sum(-1, dtype=np.float64)
  with np.errstate(invalid='ignore', divide='ignore'):
    mean = np.where(n > 0, s / np.maximum(n, 1), np.nan)
  mx = np.where(n > 0, np.where(valid, x, -np.inf).max(-1), np.nan)
  mn = np.where(n > 0, np.where(valid, x, np.inf).min(-1), np.nan)
  return n, mean, mx, mn


def _quantile(x, valid, q):
  """Over the last axis, the q-quantile of the slots where `valid` (numpy's linear interpolation)."""
  n = valid.sum(-1)
  xs = np.sort(np.where(valid, x, np.inf), axis=-1)
  pos = (n - 1) * q
  lo = np.clip(np.floor(pos).astype(np.int64), 0, x.shape[-1] - 1)
  hi = np.clip(np.ceil(pos).astype(np.int64), 0, x.shape[-1] - 1)
  vlo = np.take_along_axis(xs, lo[..., None], -1)[..., 0].astype(np.float64)
  vhi = np.take_along_axis(xs, hi[..., None], -1)[..., 0].astype(np.float64)
  with np.errstate(invalid='ignore'):
    out = vlo + (vhi - vlo) * (pos - lo)
  return np.where(n > 0, out, np.nan)


def _rolling(y, w, fn):
  """fn-reduction (np.fmax) over the window of the last w passes (axis 1), NaN-ignoring."""
  out = y.copy()
  for k in range(1, w):
    sh = np.full_like(y, np.nan)
    sh[:, k:] = y[:, :-k]
    out = fn(out, sh)
  return out


def _slope(y, w):
  """Least-squares slope per pass of y over the last w passes (axis 1), from the passes of the window
  where y is defined; 0 with one such pass, NaN where y itself is NaN (an empty region)."""
  P, N = y.shape
  n, sx, sy, sxy, sxx = (np.zeros((P, N)) for _ in range(5))
  for k in range(min(w, N)):
    yk = np.full((P, N), np.nan)
    yk[:, k:] = y[:, :N - k] if k else y
    ok = ~np.isnan(yk)
    x = -float(k)
    n += ok
    sx += np.where(ok, x, 0)
    sxx += np.where(ok, x * x, 0)
    sy += np.where(ok, yk, 0)
    sxy += np.where(ok, x * yk, 0)
  den = n * sxx - sx * sx
  with np.errstate(invalid='ignore', divide='ignore'):
    s = np.where(den > 0, (n * sxy - sx * sy) / np.where(den > 0, den, 1), 0.0)
  return np.where(np.isnan(y), np.nan, s)


def _untempered_entropy(lp, T):
  """Entropy (nats) of softmax(g) = p^T / sum p^T over the last axis, from log p sorted in descending
  order (topk.npz), computed relative to the top token so that it stays exact near one-hot."""
  d = (lp[..., 1:].astype(np.float64) - lp[..., :1]) * T          # <= 0; -inf for p = 0
  e = np.exp(d)
  log_top = -np.log1p(e.sum(-1))                                   # log q of the top token
  q_top = np.exp(log_top)
  with np.errstate(invalid='ignore'):
    rest = np.where(e > 0, e * (d + log_top[..., None]), 0.0).sum(-1)
  return -(q_top * log_top + q_top * rest)


def _window_answers(codes, w):
  """Over the last w passes (axis 1; passes 1..s only): the number of distinct answer codes and the
  entropy (nats) of their empirical distribution."""
  P, N = codes.shape
  win = np.full((P, N, w), -1, np.int64)
  valid = np.zeros((N, w), bool)
  for k in range(min(w, N)):
    win[:, k:, k] = codes[:, :N - k] if k else codes
    valid[k:, k] = True
  eq = (win[..., :, None] == win[..., None, :]) & valid[None, :, :, None] & valid[None, :, None, :]
  c = eq.sum(-1)                                      # (P, N, w): how many in the window share it
  wn = valid.sum(1)[None, :]                          # (1, N) window length
  with np.errstate(invalid='ignore', divide='ignore'):
    distinct = np.where(valid[None], 1.0 / np.maximum(c, 1), 0).sum(-1)
    ent = -np.where(valid[None], np.log(np.maximum(c, 1) / wn[..., None]) / wn[..., None], 0).sum(-1)
  return distinct, ent


# ------------------------------------------------------------------------- one recording
def _read_decodes(run, P, N, cut):
  """The argmax decodes of passes 0..N (step 0 from decodes_step0.jsonl): answer keys (P, N + 1) as
  per-problem integer codes, status (P, N + 1) str, and for Maze the three violation terms (P, N + 1)."""
  keys = [[None] * (N + 1) for _ in range(P)]
  status = np.full((P, N + 1), '', object)
  terms = {}
  for name in ('decodes_step0.jsonl', 'decodes.jsonl'):
    with open(run / name) as f:
      for line in f:
        if '"argmax"' not in line:
          continue
        d = json.loads(line)
        if d['decoder'] != 'argmax' or d['step'] > cut:
          continue
        i, s = d['problem'], d['step']
        keys[i][s] = json.dumps([d['status'], d['answer']])
        status[i, s] = d['status']
        if 'structure_errors' in d:
          for t in ('structure_errors', 'path_cells', 'breaks'):
            terms.setdefault(t, np.zeros((P, N + 1), np.int64))[i, s] = d[t]
  codes = np.zeros((P, N + 1), np.int64)
  for i in range(P):
    seen = {}
    for s in range(cut + 1):
      assert keys[i][s] is not None, f'{run.name}: no argmax decode of problem {i} at step {s}'
      codes[i, s] = seen.setdefault(keys[i][s], len(seen))
  return codes[:, :cut + 1], status[:, :cut + 1], {k: v[:, :cut + 1] for k, v in terms.items()}


def compute(run, cut=None, untempered=True):
  """Labels and features of one recording, from passes 0..cut only (default: all N). Returns a dict:
  names (F,), group (F,), X (P, cut, F) float32, the labels' inputs (correct_argmax, correct_sample
  (P, cut) int8; violations_argmax for the grids), ids (P,), and the recording's setting."""
  run = Path(run)
  info = parse(run)
  task = info['task']
  meta = json.loads((run / 'meta.json').read_text())
  N = int(meta['steps'])                                   # the run's N, known before it starts
  m = np.load(run / 'metrics.npz')
  z = np.load(run / 'step0.npz')
  cut = N if cut is None else int(cut)
  sl = slice(0, cut)
  gen = m['gen_mask'].astype(bool)
  P, J = gen.shape
  T = float(meta['temperature'])
  problems = [json.loads(line) for line in open(run / 'problems.jsonl')]
  assert len(problems) == P

  # per-slot metrics of passes 1..cut (display values, as scripts/stopping_rules.py: float32)
  top1 = m['top1_id'][:, sl]
  ent = m['entropy'][:, sl].astype(np.float32)
  lp1 = m['top1_logp'][:, sl].astype(np.float32)
  gap = lp1 - m['top2_logp'][:, sl]
  s1 = -lp1
  tv = m['tv_prev'][:, sl].astype(np.float32)
  js = m['js_prev'][:, sl].astype(np.float32)
  tv[:, 0] = z['tv_step1']
  js[:, 0] = z['js_step1']
  margin = m['margin'][:, sl].astype(np.float32) if task != 'gsm8k' else None
  for a in (ent, gap, s1, tv, js) + ((margin,) if margin is not None else ()):
    a[~np.isfinite(a)] = np.nan
  prev1 = np.concatenate([z['top1_id'][:, None], top1[:, :-1]], 1)
  tok_changed = top1 != prev1

  # regions (P, cut, J): the default one, read from the argmax decode at each pass, and all slots
  if task == 'gsm8k':
    stops = np.isin(top1, [meta['eos_id'], meta['pad_id']]) & gen[:, None, :]
    clen = np.where(stops.any(-1), stops.argmax(-1), gen.sum(1)[:, None])
    region = (np.arange(J)[None, None, :] < clen[..., None]) & gen[:, None, :]
  else:
    puz = np.array([p['puzzle_tokens'] for p in problems], np.int64)
    region = np.broadcast_to(((puz == (SUDOKU_BLANK if task == 'sudoku' else MAZE_OPEN)) & gen)[:, None, :],
                             top1.shape)
  regions = {'': region, '@all': np.broadcast_to(gen[:, None, :], top1.shape)}

  feats = {}

  def put(name, group, x):
    feats[name] = (group, np.asarray(x, np.float32))

  for suffix, R in regions.items():
    def stat(x):
      return _stats(x, R & ~np.isnan(x))
    n, me, mx, _ = stat(ent)
    put('C_ent_mean' + suffix, 'C', _log10(me))
    put('C_ent_max' + suffix, 'C', _log10(mx))
    put('C_ent_p90' + suffix, 'C', _log10(_quantile(ent, R & ~np.isnan(ent), 0.9)))
    _, me, _, mn = stat(gap)
    put('C_lg_mean' + suffix, 'C', _log10(me))
    put('C_lg_min' + suffix, 'C', _log10(mn))
    put('C_lg_p10' + suffix, 'C', _log10(_quantile(gap, R & ~np.isnan(gap), 0.1)))
    _, me, mx, _ = stat(s1)
    put('C_s1_mean' + suffix, 'C', _log10(me))
    put('C_s1_max' + suffix, 'C', _log10(mx))
    ng, tie, _, _ = _stats((gap < 1).astype(np.float32), R & ~np.isnan(gap))
    put('C_ties' + suffix, 'C', tie)
    if margin is not None:
      _, me, _, mn = stat(margin)
      put('C_mg_mean' + suffix, 'C', _log10(me))
      put('C_mg_min' + suffix, 'C', _log10(mn))
    _, me, mx, _ = stat(tv)
    put('D_tv_mean' + suffix, 'D', _log10(me))
    put('D_tv_max' + suffix, 'D', _log10(mx))
    tvmax = _log10(mx)
    _, me, mx, _ = stat(js)
    put('D_js_mean' + suffix, 'D', _log10(me))
    put('D_js_max' + suffix, 'D', _log10(mx))
    _, zero, _, _ = _stats((tv == 0).astype(np.float32), R & ~np.isnan(tv))
    put('D_tv_zero' + suffix, 'D', zero)
    nR = R.sum(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
      chg = np.where(nR > 0, (tok_changed & R).sum(-1) / np.maximum(nR, 1), np.nan)
    put('D_tok_change' + suffix, 'D', chg)
    put('H_tok_changes' + suffix, 'H', np.nancumsum(chg, 1))
    put('H_tvmax4' + suffix, 'H', _rolling(tvmax, 4, np.fmax))
    entm = feats['C_ent_mean' + suffix][1].astype(np.float64)
    put('H_entmax4' + suffix, 'H', _rolling(entm, 4, np.fmax))
    put('H_entslope4' + suffix, 'H', _slope(entm, 4))
    if suffix == '':
      region_size = nR

  # the answer of the argmax decode: changes and history
  codes, status, terms = _read_decodes(run, P, N, cut)
  changed = codes[:, 1:] != codes[:, :-1]                     # (P, cut): pass s against s - 1
  s_idx = np.arange(1, cut + 1)[None, :]
  last = np.maximum.accumulate(np.where(changed, s_idx, 0), axis=1)
  put('D_ans_change', 'D', changed)
  put('H_since', 'H', np.log1p(s_idx - last))
  put('H_since_t', 'H', (s_idx - last) / N)
  put('H_ans_changes', 'H', np.log1p(np.cumsum(changed, 1)))
  distinct, aent = _window_answers(codes[:, 1:], 8)
  put('H_distinct8', 'H', distinct)
  put('H_ansent8', 'H', aent)

  # checks without the answer key
  if task == 'gsm8k':
    st = status[:, 1:]
    ok = st == 'ok'
    noans = np.isin(st, ['no_answer', 'no_function'])
    put('V_ok', 'V', ok)
    put('V_noans', 'V', noans)
    put('V_err', 'V', ~ok & ~noans)
  else:
    v = np.concatenate([z['violations_argmax'][:, None], m['violations_argmax'][:, sl]], 1).astype(np.float64)
    lv = np.log1p(v)
    put('V_viol', 'V', lv[:, 1:])
    put('V_ok', 'V', v[:, 1:] == 0)
    put('V_dviol', 'V', lv[:, 1:] - lv[:, :-1])
    if task == 'maze':
      d1 = np.array([p['shortest_path_moves'] - 1 for p in problems], np.int64)[:, None]
      put('V_struct', 'V', np.log1p(terms['structure_errors'][:, 1:]))
      put('V_pathcnt', 'V', np.log1p(np.abs(terms['path_cells'][:, 1:] - d1)))
      put('V_breaks', 'V', np.log1p(terms['breaks'][:, 1:]))
      chk = terms['structure_errors'] + np.abs(terms['path_cells'] - d1) + terms['breaks']
      assert (chk[:, 1:] == m['violations_argmax'][:, sl]).all(), f'{run.name}: violation terms do not add up'

  # size
  ones = np.ones((P, cut))
  if task == 'gsm8k':
    put('Z_len', 'Z', np.log1p(region_size))
    put('Z_qlen', 'Z', np.log(m['prompt_len'].astype(np.float64))[:, None] * ones)
  elif task == 'sudoku':
    put('Z_clues', 'Z', np.array([p['n_clues'] for p in problems], np.float64)[:, None] * ones)
  else:
    put('Z_open', 'Z', region_size)
    put('Z_moves', 'Z', np.array([p['shortest_path_moves'] for p in problems], np.float64)[:, None] * ones)

  # clock
  s = np.arange(1, cut + 1, dtype=np.float64)[None, :] * ones
  put('t_s', 't', s)
  put('t_lns', 't', np.log(s))
  put('t_t', 't', m['t'][sl][None, :] * ones)
  put('t_lnN', 't', np.log(N) * ones)
  put('t_T', 't', T * ones)

  # untempered entropy (Phase 2): softmax(g) = p^T / sum p^T over the stored top-K
  if untempered:
    with np.load(run / 'topk.npz') as tk:
      lp = tk['topk_logp']
    hu = np.concatenate([_untempered_entropy(lp[i:i + 16, sl], T) for i in range(0, P, 16)])
    del lp
    _, me, mx, _ = _stats(hu, region & np.isfinite(hu))
    put('U_ent_mean', 'U', _log10(me))
    put('U_ent_max', 'U', _log10(mx))

  names = list(feats)
  X = np.stack([feats[k][1] for k in names], -1)
  out = dict(names=np.array(names), group=np.array([feats[k][0] for k in names]), X=X,
             correct_argmax=m['correct_argmax'][:, sl].astype(np.int8),
             correct_sample=m['correct_sample'][:, sl].astype(np.int8),
             correct0_argmax=z['correct_argmax'].astype(np.int8),
             ids=np.array(meta.get('problem_ids') or meta.get('dataset_indices') or meta.get('gsm8k_test_indices'), np.int64),
             N=np.array(N), T=np.array(T), finished=np.array(meta['finished']), version=np.array(VERSION),
             gpu=np.array(str(meta.get('versions', {}).get('gpu'))))
  if task != 'gsm8k':
    out['violations_argmax'] = m['violations_argmax'][:, sl].astype(np.int16)
  return out


def cache_path(run):
  run = Path(run)
  return FEATURES / run.parent.name / f'{run.name}.npz'


def load(run, verbose=False):
  """compute(run), cached in data/features/<model>/<recording>.npz."""
  run = Path(run)
  meta = json.loads((run / 'meta.json').read_text())
  path = cache_path(run)
  if path.is_file():
    with np.load(path) as zf:
      if int(zf['version']) == VERSION and str(zf['finished']) == meta['finished']:
        return {k: zf[k] for k in zf.files}
  t0 = time.time()
  res = compute(run)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix('.tmp.npz')
  np.savez_compressed(tmp, **res)
  os.replace(tmp, path)
  if verbose:
    print(f'features of {run.parent.name}/{run.name}: {res["X"].shape} in {time.time() - t0:.0f} s', flush=True)
  return res


# ------------------------------------------------------------------------- tables
def table(infos, verbose=False):
  """Recordings of one task and setting, concatenated over problems: X (P, N, F), names, labels of
  PLAN.md §1.3 (S, W, F, Y, WF, sstar, state), correct_argmax/_sample, ids, chunk, half, seed."""
  parts = [load(i['run'], verbose) for i in infos]
  names = parts[0]['names']
  assert all((p['names'] == names).all() for p in parts), 'recordings with different features'
  Ns = {int(p['N']) for p in parts}
  assert len(Ns) == 1, 'recordings with different N'
  out = dict(names=names, group=parts[0]['group'], N=Ns.pop(), T=float(parts[0]['T']),
             task=infos[0]['task'], infos=infos,
             X=np.concatenate([p['X'] for p in parts]),
             ids=np.concatenate([p['ids'] for p in parts]),
             chunk=np.concatenate([np.full(len(p['ids']), i['chunk']) for p, i in zip(parts, infos)]),
             half=np.concatenate([np.full(len(p['ids']), i['half']) for p, i in zip(parts, infos)]),
             seed=np.concatenate([np.full(len(p['ids']), i['seed']) for p, i in zip(parts, infos)]),
             gpu=sorted({str(p['gpu']) for p in parts}))
  for key in ('correct_argmax', 'correct_sample', 'correct0_argmax', 'violations_argmax'):
    if key in parts[0]:
      out[key] = np.concatenate([p[key] for p in parts])
  out.update(labels(out['correct_argmax']))
  out['P'] = len(out['ids'])
  out['sstar_sample'] = settle_pass(out['correct_sample'])
  return out


def half(task, h, verbose=False):
  """Half h ('A' or 'B') of a task at its base setting (Phase 1): its 4 chunks."""
  infos = [i for i in recordings(task, kind='base', half=h)]
  assert len(infos) == 4, f'{task} {h}: {len(infos)} base recordings, expected 4'
  return table(infos, verbose)


def feature_index(names, wanted):
  names = list(names)
  return [names.index(w) for w in wanted]


# ------------------------------------------------------------------------- main
def _job(run):
  try:
    load(run, verbose=True)
    return None
  except Exception as e:  # report, keep going
    return f'{run}: {type(e).__name__}: {e}'


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--phase', default=None, help="'1' (the halves' base recordings), '2' (the grid) or 'all'")
  ap.add_argument('--all', action='store_true', help='every recording in data/recordings/')
  ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK') or 1))
  ap.add_argument('--list', action='store_true', help='list the recordings and whether their features are cached')
  args = ap.parse_args()
  infos = recordings()
  if args.phase == '1':
    infos = [i for i in infos if i['kind'] == 'base']
  elif args.phase == '2':
    infos = [i for i in infos if i['kind'] in ('base', 'grid')]
  elif not args.all and args.phase != 'all':
    ap.error('give --phase 1|2|all or --all')
  if args.list:
    for i in infos:
      print(f"{i['kind']:5s} {'cached' if cache_path(i['run']).is_file() else '-':6s} {i['model']}/{i['run'].name}")
    return
  print(f'{len(infos)} recordings, {args.jobs} processes', flush=True)
  t0 = time.time()
  runs = [i['run'] for i in sorted(infos, key=lambda i: -i['n'] * i['N'] * (4 if i['task'] == 'maze' else 1))]
  if args.jobs > 1:
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(args.jobs) as pool:
      errors = [e for e in pool.imap_unordered(_job, runs) if e]
  else:
    errors = [e for e in map(_job, runs) if e]
  print(f'done in {time.time() - t0:.0f} s; {len(errors)} error(s)', flush=True)
  for e in errors:
    print('  ' + e)
  sys.exit(1 if errors else 0)


if __name__ == '__main__':
  main()
