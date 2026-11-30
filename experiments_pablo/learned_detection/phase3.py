#!/usr/bin/env python
"""Learned detection, Phase 3 (PLAN.md §5, Phase 3; Pablo's point 6): in a run that has settled on a
wrong answer (doomed), which slots are wrong? So that a later policy can change the temperature of only
those slots, or reset only them.

Labels (per slot and pass, from the argmax decode Y_s, NOTATION.md §5 items 7-8):
  Sudoku  the solution X is unique: a blank cell is wrong when Y_s(r, c) != X(r, c)
  Maze    any shortest path is correct, so the reference is the nearest correct grid: the maze M with a
          shortest S -> G path P marked, chosen to differ from Y_s in the fewest cells. Off P a cell
          should read M(x); on P's inner cells, 'o'. With D_0 the cells where Y_s differs from M, the
          grid of P differs from Y_s in D_0 + sum over P of delta(x), delta = -1 where Y_s marks x 'o',
          +1 where it reads '.', 0 otherwise; a minimum over the layers of the breadth-first DAG of
          shortest paths finds it. Where several paths tie, a cell is wrong when it differs in all of
          them ('ambiguous' when in some only; counted). A correct decode is at distance 0 (asserted).
  later   wrong now and at every later pass: not corrected
  settle  (token settling, every task, no reference needed) the slot's argmax changes again before N
Rows: (problem, pass, slot) on a coarse pass grid (P3_GRID), the slots of the task's region (Sudoku's
blank cells, Maze's non-wall cells, GSM8K's program). Wrong-slot models are fitted on the rows of runs
that are wrong at that pass (W = 1) of half A, and scored on half B's doomed rows (Y = 1) and at the
pass where Phase 1's doomed detector gives a run up (M2's chain rule, budget 1%; step 3b).

Per-slot features (causal: passes 0..s only): the slot's own confidence and change (log10 entropy,
log-gap, top-1 surprisal, margin, TV, JS; argmax changed; passes since it last changed; changes so
far; max TV over 4 passes), the run's context (violations, mean entropy, share of tokens changed,
passes since the answer changed) and the clock (ln s, t; on the grid also ln N, T). Sudoku: the
cell's conflicts with its row, column and box (peers holding its digit, a clue holding it), the
distinct digits its 20 peers hold, whether one of its units has a repeated or missing digit, its
peers' entropy. Maze: the cell's token, whether it is not copied from the maze, its path neighbours,
whether it is a path cell cut off from S and G (a break), its neighbours' entropy, and the run's
path-length deviation and breaks. (No feature reads the maze's shortest paths: that would solve it.)
Baselines with no model: the grid check per slot (Sudoku: the cells of a unit with a repeated or
missing digit, and the cells whose digit a peer repeats; Maze: the cells a violation term points at,
not copied or cut off from S and G).
Models: a logistic regression on the standardized features (LR, ridge C by the folds) and boosted
trees (M5); folds over problems; isotonic calibration on the out-of-fold predictions; the threshold
for F1 chosen on A's out-of-fold rows. Across settings: the wrong-slot model fitted on the grid's
other settings (with ln N and T) and tested on a setting left out (PLAN.md §5.4-5.6).

Stages (CPU jobs; results in data/fits/phase3/):
  --features   per-slot tables of every recording needed (data/phase3/<model>/<recording>.npz)
  --fit        every fit unit, in parallel processes, resumable
  --evaluate   the per-slot and per-problem measures on B: eval/<unit>.pkl
"""
import argparse
import functools
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as FT  # noqa: E402
import models as MD    # noqa: E402
import rules as R      # noqa: E402

CACHE = FT.DATA / 'phase3'
OUT = FT.DATA / 'fits' / 'phase3'
VERSION = 1
P3_GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
WALL, OPEN, START, GOAL, PATH = 1, 2, 3, 4, 5
SEP = 10
GRID_CHUNKS = {'sudoku': {'A': ('A0',), 'B': ('B0',)}, 'maze': {'A': ('A0',), 'B': ('B0',)}}
HGB_GRID3 = [dict(max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0),
             dict(max_leaf_nodes=31, min_samples_leaf=1000, l2_regularization=1.0)]
C_GRID3 = [dict(C=c) for c in (0.01, 0.1, 1.0)]
MAX_ITER3 = 300
STAGE = 10            # M5: the number of trees is chosen among multiples of 10
LR3 = 0.1


def passes_of(N):
  return np.array(sorted({s for s in P3_GRID if s <= N} | {N}))


# ------------------------------------------------------------------------- Maze: the nearest correct grid
def bfs(maze, src, n=20):
  """Breadth-first distances (moves) from src over the non-wall cells (4-neighbours); -1 unreachable."""
  dist = np.full(n * n, -1, np.int64)
  dist[src] = 0
  frontier = [src]
  while frontier:
    nxt = []
    for x in frontier:
      r, c = divmod(x, n)
      for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
        if 0 <= rr < n and 0 <= cc < n:
          y = rr * n + cc
          if maze[y] != WALL and dist[y] < 0:
            dist[y] = dist[x] + 1
            nxt.append(y)
    frontier = nxt
  return dist


@functools.lru_cache(maxsize=4096)
def maze_dag(maze_key, S, G, n=20):
  """The layers of the DAG of shortest S -> G paths and the adjacency between consecutive layers."""
  maze = np.frombuffer(maze_key, np.int64)
  dS, dG = bfs(maze, S, n), bfs(maze, G, n)
  d = int(dS[G])
  on = (dS >= 0) & (dG >= 0) & (dS + dG == d)
  layers = [np.flatnonzero(on & (dS == k)) for k in range(d + 1)]
  adj = [None]
  for k in range(1, d + 1):
    a, b = layers[k], layers[k - 1]
    ra, ca = np.divmod(a, n)
    rb, cb = np.divmod(b, n)
    adj.append((np.abs(ra[:, None] - rb[None, :]) + np.abs(ca[:, None] - cb[None, :])) == 1)
  return d, layers, adj, on


def maze_labels(Y, maze, S, G, n=20):
  """Per pass and cell of decodes Y (K, n*n): wrong (in every nearest correct grid), ambiguous (wrong
  in some only), the distance to the nearest correct grid, and the number of layers with ties."""
  maze = np.asarray(maze, np.int64)
  d, layers, adj, on = maze_dag(maze.tobytes(), int(S), int(G), n)
  Y = np.asarray(Y, np.int64)
  K = len(Y)
  delta = np.where(Y == PATH, -1, np.where(Y == OPEN, 1, 0))
  delta[:, [S, G]] = 0
  inf = 10 ** 9
  f = [delta[:, layers[0]]]
  for k in range(1, d + 1):
    prev = f[k - 1]
    best = np.where(adj[k][None], prev[:, None, :], inf).min(-1)
    f.append(delta[:, layers[k]] + best)
  opt = f[d][:, 0]
  b = [None] * (d + 1)
  b[d] = np.zeros((K, 1), np.int64)
  for k in range(d - 1, -1, -1):
    nxt = delta[:, layers[k + 1]] + b[k + 1]
    b[k] = np.where(adj[k + 1].T[None], nxt[:, None, :], inf).min(-1)
  U = np.zeros((K, n * n), bool)
  I = np.zeros((K, n * n), bool)
  ties = np.zeros(K, np.int64)
  for k in range(d + 1):
    onopt = (f[k] + b[k]) == opt[:, None]
    U[:, layers[k]] = onopt
    alone = onopt.sum(1) == 1
    I[:, layers[k]] = onopt & alone[:, None]
    ties += ~alone
  D0 = (Y != maze[None, :]).sum(1)
  dist = D0 + opt
  isopen = (maze == OPEN)[None, :]
  wrong = np.where(isopen, np.where(Y == PATH, ~U, np.where(Y == OPEN, I, True)), Y != maze[None, :])
  ambiguous = isopen & ((Y == PATH) | (Y == OPEN)) & U & ~I
  return wrong, ambiguous, dist, ties


# ------------------------------------------------------------------------- per-slot features
def _log10(x):
  return FT._log10(x).astype(np.float32)


SUDOKU_UNITS = ([[9 * r + c for c in range(9)] for r in range(9)] + [[9 * r + c for r in range(9)] for c in range(9)] +
                [[9 * (3 * br + i) + 3 * bc + j for i in range(3) for j in range(3)] for br in range(3) for bc in range(3)])
CELL_UNITS = [[u for u, cells in enumerate(SUDOKU_UNITS) if x in cells] for x in range(81)]
PEERS = np.array([sorted({y for u in CELL_UNITS[x] for y in SUDOKU_UNITS[u]} - {x}) for x in range(81)])   # (81, 20)
CELL_SLOT = np.array([10 * (x // 9) + x % 9 for x in range(81)])


def sudoku_cell_features(Yc, clue, ent_c):
  """Per (pair, cell) of 9x9 grids Yc (R, 81) with the clues of each row's puzzle clue (R, 81) (0 =
  blank) and log10 entropy ent_c (R, 81): duplicates of the cell's digit in its row, column and box; a
  clue with its digit among its peers; distinct digits its peers hold; a unit with a repeated or missing
  digit; peers' entropy."""
  R = len(Yc)
  units = np.array(SUDOKU_UNITS)                                  # (27, 9)
  U = Yc[:, units]                                                # (R, 27, 9)
  counts = np.stack([(U == v).sum(-1) for v in range(1, 10)], -1)  # (R, 27, 9 digits)
  bad_unit = (counts != 1).any(-1)                                # repeated or missing digit
  out = {}
  dup = np.zeros((R, 81, 3), np.float32)
  for x in range(81):
    v = Yc[:, x]
    for k, u in enumerate(CELL_UNITS[x]):
      c = counts[:, u, :]
      ok = (v >= 1) & (v <= 9)
      dup[:, x, k] = np.where(ok, c[np.arange(R), np.clip(v - 1, 0, 8)] - 1, 0)
  out['S_dup_row'], out['S_dup_col'], out['S_dup_box'] = dup[..., 0], dup[..., 1], dup[..., 2]
  out['S_dup_any'] = (dup.sum(-1) > 0).astype(np.float32)
  peerv = Yc[:, PEERS]                                            # (R, 81, 20)
  out['S_clue_conflict'] = ((peerv == Yc[:, :, None]) & (clue[:, PEERS] > 0)).any(-1).astype(np.float32)
  held = np.zeros((R, 81), np.float32)
  for v in range(1, 10):
    held += (peerv == v).any(-1)
  out['S_peer_digits'] = held
  out['S_unit_bad'] = np.stack([bad_unit[:, CELL_UNITS[x]].any(-1) for x in range(81)], 1).astype(np.float32)
  pe = ent_c[:, PEERS]
  out['S_peer_ent_mean'] = pe.mean(-1)
  out['S_peer_ent_max'] = pe.max(-1)
  return out


def maze_cell_features(Yg, maze, S, G, ent_g, d, n=20):
  """Per (pair, cell) of decoded mazes Yg (R, 400): the token, not copied, path neighbours, cut off from
  S and G, the component's size, the neighbours' entropy; and per pair the path-length deviation and
  the breaks."""
  from scipy import ndimage
  R = len(Yg)
  maze = np.asarray(maze)
  path = (Yg == PATH) | (Yg == START) | (Yg == GOAL)
  copied = np.where(maze[None] == OPEN, (Yg == OPEN) | (Yg == PATH), Yg == maze[None])
  out = {'Z_tok_path': (Yg == PATH).astype(np.float32), 'Z_tok_open': (Yg == OPEN).astype(np.float32),
         'Z_not_copied': (~copied).astype(np.float32)}
  P2d = path.reshape(R, n, n)
  pad = np.pad(P2d, ((0, 0), (1, 1), (1, 1)))
  nb = pad[:, :-2, 1:-1].astype(np.int8) + pad[:, 2:, 1:-1] + pad[:, 1:-1, :-2] + pad[:, 1:-1, 2:]
  out['Z_path_nb'] = nb.reshape(R, n * n).astype(np.float32)
  cut = np.zeros((R, n * n), np.float32)
  csize = np.zeros((R, n * n), np.float32)
  breaks = np.zeros(R, np.float32)
  for i in range(R):
    lab, k = ndimage.label(P2d[i])
    lab = lab.reshape(-1)
    sizes = np.bincount(lab, minlength=k + 1)
    keep = {lab[S], lab[G]} - {0}
    cut[i] = (lab > 0) & ~np.isin(lab, list(keep))
    csize[i] = np.where(lab > 0, sizes[lab], 0)
    breaks[i] = k - 1
  out['Z_cut_off'] = cut * (Yg == PATH)
  out['Z_comp_size'] = np.log1p(csize)
  E = ent_g.reshape(R, n, n)
  wall = (maze == WALL).reshape(n, n)
  Ep = np.pad(np.where(wall[None], np.nan, E), ((0, 0), (1, 1), (1, 1)), constant_values=np.nan)
  with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    stack = np.stack([Ep[:, :-2, 1:-1], Ep[:, 2:, 1:-1], Ep[:, 1:-1, :-2], Ep[:, 1:-1, 2:]], -1)
    out['Z_nb_ent_mean'] = np.nanmean(stack, -1).reshape(R, n * n)
    out['Z_nb_ent_max'] = np.nanmax(stack, -1).reshape(R, n * n)
  run = {'Z_path_dev': ((Yg == PATH).sum(1) - (d - 1)).astype(np.float32), 'Z_breaks': breaks}
  return out, run


def slot_table(info, pairs_extra=None, wrong_only=False, passes=None):
  """The per-slot rows of one recording at the passes of P3_GRID (and extra (problem, pass) pairs):
  features X (R, F) float32, names, and per row the problem, pass and slot, the labels (wrong, later,
  ambiguous for Maze; settle for every task) and the run's labels at that pass (W, Y, F)."""
  run, task = info['run'], info['task']
  meta = json.loads((run / 'meta.json').read_text())
  N = int(meta['steps'])
  T = float(meta['temperature'])
  m = np.load(run / 'metrics.npz')
  z = np.load(run / 'step0.npz')
  problems = [json.loads(l) for l in open(run / 'problems.jsonl')]
  P = len(problems)
  top1 = m['top1_id'].astype(np.int16)                           # (P, N, J)
  J = top1.shape[2]
  prev = np.concatenate([z['top1_id'][:, None].astype(np.int16), top1[:, :-1]], 1)
  changed = top1 != prev                                          # (P, N, J)
  s_idx = np.arange(1, N + 1)[None, :, None]
  last = np.maximum.accumulate(np.where(changed, s_idx, 0), axis=1)
  nchg = np.cumsum(changed, 1, dtype=np.int32)
  # the last pass at which each slot changes (for token settling)
  last_change = np.where(changed.any(1), N - np.argmax(changed[:, ::-1], 1), 0)   # (P, J), 1-based, 0 never
  correct = m['correct_argmax'].astype(bool)
  lab = FT.labels(correct)
  # which (problem, pass) pairs
  g = passes_of(N) if passes is None else np.asarray(passes)
  pairs = {(p, int(s)) for p in range(P) for s in g}
  if pairs_extra:
    pairs |= {(int(p), int(s)) for p, s in pairs_extra}
  pairs = sorted(pairs)
  if wrong_only:
    pairs = [(p, s) for p, s in pairs if not correct[p, s - 1]]
  if not pairs:
    return None
  pp = np.array([p for p, _ in pairs])
  ss = np.array([s for _, s in pairs])
  kk = ss - 1
  # per-slot metrics at the pairs (R, J)
  ent = _log10(m['entropy'][pp, kk])
  lp1, lp2 = m['top1_logp'][pp, kk].astype(np.float64), m['top2_logp'][pp, kk].astype(np.float64)
  gap = _log10(lp1 - lp2)
  s1 = _log10(-lp1)
  tv_all = m['tv_prev'].astype(np.float32)
  tv_all[:, 0] = z['tv_step1']
  js = m['js_prev'][pp, kk].astype(np.float32)
  js = np.where(kk[:, None] == 0, z['js_step1'][pp], js)
  tvl = FT._log10(tv_all).astype(np.float32)
  tv = tvl[pp, kk]
  tvmax4 = np.max(np.stack([tvl[pp, np.maximum(kk - i, 0)] for i in range(4)], 0), 0)
  feats = {'P_ent': ent, 'P_lg': gap, 'P_s1': s1, 'P_tv': tv, 'P_js': _log10(js), 'P_tvmax4': tvmax4,
           'P_chg': changed[pp, kk].astype(np.float32), 'P_since': np.log1p(ss[:, None] - last[pp, kk]).astype(np.float32),
           'P_nchg': np.log1p(nchg[pp, kk]).astype(np.float32)}
  if task != 'gsm8k':
    feats['P_mg'] = _log10(m['margin'][pp, kk])
  del tv_all, tvl
  # the region's slots per pair
  label_extra = {}
  if task == 'sudoku':
    puz = np.array([p['puzzle_tokens'] for p in problems], np.int64)
    sol = np.array([p['solution_tokens'] for p in problems], np.int64)
    Yc = top1[pp, kk][:, CELL_SLOT].astype(np.int64)             # (R, 81)
    clue_all = puz[:, CELL_SLOT]
    cf = {}
    for a in range(0, len(pp), 4000):
      sl = slice(a, a + 4000)
      part = sudoku_cell_features(Yc[sl], clue_all[pp[sl]], ent[sl][:, CELL_SLOT])
      for k_, v in part.items():
        cf.setdefault(k_, []).append(v)
    cf = {k_: np.concatenate(v) for k_, v in cf.items()}
    region = clue_all[pp] == 0                                    # blank cells (R, 81)
    wrong_c = Yc != sol[:, CELL_SLOT][pp]
    cell_slot = CELL_SLOT
    extra_cell = cf
    run_extra = {}
  elif task == 'maze':
    maze = np.array([p['puzzle_tokens'] for p in problems], np.int64)
    S = np.array([p['start'][0] * 20 + p['start'][1] for p in problems])
    G = np.array([p['goal'][0] * 20 + p['goal'][1] for p in problems])
    dmoves = np.array([p['shortest_path_moves'] for p in problems])
    Yg = top1[pp, kk].astype(np.int64)                            # (R, 400)
    region = maze[pp] != WALL
    wrong_c = np.zeros(Yg.shape, bool)
    amb_c = np.zeros(Yg.shape, bool)
    extra_cell, run_extra = {}, {}
    for p in np.unique(pp):
      rows_p = np.flatnonzero(pp == p)
      w, a, dist, ties = maze_labels(Yg[rows_p], maze[p], S[p], G[p])
      ok = correct[p, kk[rows_p]]
      assert (dist[ok] == 0).all() and not w[ok].any(), f'{run.name} problem {p}: a correct grid at distance > 0'
      wrong_c[rows_p], amb_c[rows_p] = w, a
      cfp, rfp = maze_cell_features(Yg[rows_p], maze[p], S[p], G[p], ent[rows_p], dmoves[p])
      for k_, v in cfp.items():
        extra_cell.setdefault(k_, np.zeros(Yg.shape, np.float32))[rows_p] = v
      for k_, v in rfp.items():
        run_extra.setdefault(k_, np.zeros(len(pp), np.float32))[rows_p] = v
      label_extra.setdefault('dist', np.zeros(len(pp), np.int32))[rows_p] = dist   # label quantities, not features
      label_extra.setdefault('ties', np.zeros(len(pp), np.int32))[rows_p] = ties
    cell_slot = np.arange(400)
  else:   # GSM8K: the program's slots at that pass (before the first EOS or PAD)
    T1 = top1[pp, kk]
    gen = m['gen_mask'].astype(bool)[pp]
    stops = np.isin(T1, [meta['eos_id'], meta['pad_id']]) & gen
    clen = np.where(stops.any(-1), stops.argmax(-1), gen.sum(1))
    region = (np.arange(J)[None, :] < clen[:, None]) & gen
    cell_slot = np.arange(J)
    extra_cell = {'G_pos': np.broadcast_to(np.arange(J)[None, :] / np.maximum(clen[:, None], 1), region.shape).astype(np.float32)}
    run_extra = {'G_len': np.log1p(clen).astype(np.float32)}
    wrong_c = None
  # run context from the per-pass feature table, and the clock
  tabf = FT.load(run)
  names_f = [str(x) for x in tabf['names']]
  ctx = {}
  for nm in ('V_viol', 'V_ok', 'C_ent_mean', 'D_tok_change', 'H_since', 'H_ans_changes'):
    if nm in names_f:
      ctx['R_' + nm] = tabf['X'][pp, kk, names_f.index(nm)].astype(np.float32)
  ctx['t_lns'] = np.log(ss).astype(np.float32)
  ctx['t_t'] = m['t'][kk].astype(np.float32)
  ctx['t_lnN'] = np.full(len(pp), np.log(N), np.float32)
  ctx['t_T'] = np.full(len(pp), T, np.float32)
  ctx.update(run_extra)
  # expand to rows (pair, cell of the region)
  ri, ci = np.nonzero(region)
  slots = cell_slot[ci]
  X, names = [], []
  for k_, v in feats.items():
    X.append(v[ri, slots]); names.append(k_)
  for k_, v in extra_cell.items():
    X.append(v[ri, ci]); names.append(k_)
  for k_, v in ctx.items():
    X.append(v[ri]); names.append(k_)
  out = dict(X=np.stack(X, 1).astype(np.float32), names=np.array(names), problem=pp[ri].astype(np.int32),
             s=ss[ri].astype(np.int32), slot=slots.astype(np.int16),
             settle=(last_change[pp[ri], slots] > ss[ri]),
             W=~correct[pp[ri], kk[ri]], Y=lab['Y'][pp[ri], kk[ri]], F=lab['F'][pp[ri]],
             N=np.array(N), T=np.array(T), version=np.array(VERSION), finished=np.array(meta['finished']))
  if wrong_c is not None:
    out['wrong'] = wrong_c[ri, ci]
    # wrong now and at every later pass: the per-cell labels at every pass (Sudoku exact; Maze via its DP)
    out['later'] = later_labels(info, problems, top1, correct, pp, ss, ri, ci, task)
  if task == 'maze':
    out['ambiguous'] = amb_c[ri, ci]
    out['pair_dist'] = label_extra['dist'][ri]      # the distance of the pair's grid to the nearest correct one
    out['pair_ties'] = label_extra['ties'][ri]
  if 'later' in out:
    last_rows = out['s'] == N
    assert (out['later'][last_rows] == out['wrong'][last_rows]).all(), f'{run.name}: later != wrong at pass N'
    assert not (out['later'] & ~out['wrong']).any(), f'{run.name}: later without wrong'
  return out


def later_labels(info, problems, top1, correct, pp, ss, ri, ci, task):
  """Wrong at this pass and at every later pass, per row: the cell's wrong labels at all passes from s
  to N, reduced with an AND (from the end)."""
  P, N, J = top1.shape
  res = np.zeros(len(ri), bool)
  for p in np.unique(pp[ri]):
    if task == 'sudoku':
      sol = np.array(problems[p]['solution_tokens'], np.int64)
      w_all = top1[p][:, CELL_SLOT] != sol[CELL_SLOT][None, :]      # (N, 81)
    else:
      maze = np.array(problems[p]['puzzle_tokens'], np.int64)
      S = problems[p]['start'][0] * 20 + problems[p]['start'][1]
      G = problems[p]['goal'][0] * 20 + problems[p]['goal'][1]
      w_all, _, _, _ = maze_labels(top1[p].astype(np.int64), maze, S, G)
    keep = np.flip(np.logical_and.accumulate(np.flip(w_all, 0), axis=0), 0)   # wrong from k to N
    rows_p = np.flatnonzero(pp[ri] == p)
    res[rows_p] = keep[ss[ri][rows_p] - 1, ci[rows_p]]
  return res


# ------------------------------------------------------------------------- caching the tables
def needed(tasks=('gsm8k', 'sudoku', 'maze')):
  """The recordings Phase 3 reads: the halves (base) of every task, and the grid's A0/B0 of the grid
  tasks (wrong rows only)."""
  out = []
  for task in tasks:
    for i in FT.recordings(task, kind='base'):
      out.append((i, False))
    if task in GRID_CHUNKS:
      for i in FT.recordings(task, kind='grid'):
        if i['chunk'] in GRID_CHUNKS[task][i['half']]:
          out.append((i, True))
  return out


def cache_path(info, wrong_only):
  return CACHE / info['model'] / (info['run'].name + ('_wrong' if wrong_only else '') + '.npz')


def giveup_pairs(info):
  """(problem index within the recording, pass) where Phase 1's doomed detector (M2's chain rule,
  budget 1%, step 3b) gives a run of half B up."""
  if info['half'] != 'B' or info['kind'] != 'base':
    return []
  e3 = MD.load_fit(info['task'], 'eval3b')
  pol = e3['policy'][('M2', 'chain', 0.01)]['B']
  B = FT.half(info['task'], 'B')
  idx = np.flatnonzero(B['chunk'] == info['chunk'])
  out = []
  for j, p in enumerate(idx):
    if pol['outcome'][p] == 1:
      out.append((j, int(pol['when'][p])))
  return out


def load_table(info, wrong_only=False):
  path = cache_path(info, wrong_only)
  meta = json.loads((info['run'] / 'meta.json').read_text())
  if path.is_file():
    with np.load(path) as z:
      if int(z['version']) == VERSION and str(z['finished']) == meta['finished']:
        return {k: z[k] for k in z.files}
  extra = giveup_pairs(info) if info['task'] != 'gsm8k' else None
  t = slot_table(info, extra, wrong_only)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix('.tmp.npz')
  np.savez_compressed(tmp, **t)
  os.replace(tmp, path)
  return t


def _feat_job(arg):
  info, wrong_only = arg
  try:
    t0 = time.time()
    t = load_table(info, wrong_only)
    return f"ok {info['model']}/{info['run'].name}{' (wrong rows)' if wrong_only else ''}: {len(t['X'])} rows in {time.time() - t0:.0f} s"
  except Exception as e:
    import traceback
    return f"FAILED {info['run']}: {type(e).__name__}: {e}\n{traceback.format_exc()}"


def run_features(tasks, jobs):
  todo = needed(tasks)
  print(f'{len(todo)} recordings, {jobs} processes', flush=True)
  import multiprocessing as mp
  failed = 0
  with mp.get_context('spawn').Pool(jobs) as pool:
    for msg in pool.imap_unordered(_feat_job, sorted(todo, key=lambda a: -a[0]['N'] * (4 if a[0]['task'] == 'maze' else 1))):
      failed += msg.startswith('FAILED')
      print(msg, flush=True)
  return failed


# ------------------------------------------------------------------------- assembling rows
import phase2 as P2  # noqa: E402  (the grid's settings)

DROP_AT_ONE_SETTING = ('t_lnN', 't_T')
SETTLE_PASSES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def tables(task, half, where):
  """The cached per-slot tables of a task: where = 'base' (the halves' 4 chunks) or a grid setting
  (N, T) (its A0/B0 recording; at the base setting the base chunk A0/B0, wrong rows)."""
  if where == 'base':
    infos = [i for i in FT.recordings(task, kind='base', half=half)]
    return [(i, load_table(i, False)) for i in infos]
  N, T = where
  chunk = GRID_CHUNKS[task][half][0]
  infos = [i for i in FT.recordings(task, N=N, T=T, half=half) if i['chunk'] == chunk and i['kind'] in ('base', 'grid')]
  assert len(infos) == 1, (task, where, half, len(infos))
  i = infos[0]
  return [(i, load_table(i, i['kind'] == 'grid'))]


def stack_rows(parts, target, rows='wrong', drop=()):
  """Rows of several tables: rows = 'wrong' (the run is wrong at that pass), 'doomed' (Y = 1) or 'all';
  for 'settle', the passes of SETTLE_PASSES only. Returns X, y, group (problem key), the row's labels and
  where it came from."""
  Xs, ys, gs, keep_info = [], [], [], []
  names = None
  for k, (info, t) in enumerate(parts):
    nm = [str(x) for x in t['names']]
    cols = [j for j, x in enumerate(nm) if x not in drop]
    if names is None:
      names = [nm[j] for j in cols]
    assert [nm[j] for j in cols] == names, 'tables with different features'
    if rows == 'wrong':
      sel = t['W'].astype(bool)
    elif rows == 'doomed':
      sel = t['Y'].astype(bool)
    else:
      sel = np.ones(len(t['W']), bool)
    if target == 'settle':
      sel &= np.isin(t['s'], SETTLE_PASSES)
    idx = np.flatnonzero(sel)
    Xs.append(t['X'][idx][:, cols])
    ys.append(t[target][idx].astype(np.int64))
    gs.append(info['k'] * 100000 + t['problem'][idx].astype(np.int64))
    keep_info.append(dict(part=np.full(len(idx), k, np.int32), problem=t['problem'][idx], s=t['s'][idx], slot=t['slot'][idx],
                          W=t['W'][idx], Y=t['Y'][idx], F=t['F'][idx], **({'wrong': t['wrong'][idx]} if 'wrong' in t else {})))
  meta = {key: np.concatenate([d[key] for d in keep_info]) for key in keep_info[0]}
  return np.concatenate(Xs).astype(np.float64), np.concatenate(ys), np.concatenate(gs), names, meta


# ------------------------------------------------------------------------- models (plain scikit-learn objects)
def prep_fit(X):
  med = np.nanmedian(X, 0)
  med = np.where(np.isnan(med), 0.0, med)
  nan_cols = np.flatnonzero(np.isnan(X).any(0))
  Z = prep_apply(dict(med=med, nan_cols=nan_cols, mu=0.0, sd=1.0), X)
  mu, sd = Z.mean(0), Z.std(0)
  return dict(med=med, nan_cols=nan_cols, mu=mu, sd=np.where(sd > 0, sd, 1.0))


def prep_apply(pr, X):
  Z = np.where(np.isnan(X), pr['med'][None, :], X)
  if len(pr['nan_cols']):
    Z = np.concatenate([Z, np.isnan(X[:, pr['nan_cols']]).astype(np.float64)], 1)
  return (Z - pr['mu']) / pr['sd']


def fit_one(kind, X, y, params):
  if kind == 'LR':
    from sklearn.linear_model import LogisticRegression
    pr = prep_fit(X)
    with warnings.catch_warnings():
      warnings.simplefilter('ignore')
      lr = LogisticRegression(C=params['C'], max_iter=2000).fit(prep_apply(pr, X), y)
    return dict(kind='LR', prep=pr, lr=lr)
  from sklearn.ensemble import HistGradientBoostingClassifier
  hgb = HistGradientBoostingClassifier(learning_rate=LR3, early_stopping=False, random_state=0,
                                       max_iter=params.get('max_iter', MAX_ITER3),
                                       **{k: v for k, v in params.items() if k != 'max_iter'}).fit(X, y)
  return dict(kind='M5', hgb=hgb)


def score(model, X, n_iter=None):
  out = []
  for a in range(0, len(X), 200000):
    Xa = X[a:a + 200000]
    if model['kind'] == 'LR':
      out.append(model['lr'].decision_function(prep_apply(model['prep'], Xa)))
    elif n_iter is None:
      out.append(model['hgb'].decision_function(Xa))
    else:
      for k, z in enumerate(model['hgb'].staged_decision_function(Xa)):
        if k + 1 == n_iter:
          out.append(z)
          break
  return np.concatenate(out) if out else np.zeros(0)


def folds_of(groups, y, k=5, seed=0):
  """5 folds over the groups (problems): stratified on whether the group has a positive row when both
  kinds of groups number at least 5, plain (shuffled) otherwise. A wrong run nearly always has a wrong
  slot, so there the groups without one are the rare kind."""
  from sklearn.model_selection import KFold, StratifiedKFold
  ug, inv = np.unique(groups, return_inverse=True)
  pos = np.zeros(len(ug), bool)
  np.logical_or.at(pos, inv, y == 1)
  fold_g = np.zeros(len(ug), np.int64)
  if min(pos.sum(), (~pos).sum()) >= k:
    split = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(ug)), pos)
  else:
    split = KFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(ug)))
  for f, (_, te) in enumerate(split):
    fold_g[te] = f
  return fold_g[inv], k


def cv_fit(kind, X, y, groups):
  """Grouped CV on the training rows: the grid's best setting by log-loss (and the number of trees),
  the out-of-fold raw scores, and the final model on every row."""
  fold, K = folds_of(groups, y)
  grid = C_GRID3 if kind == 'LR' else HGB_GRID3
  best = None
  oof_by = {}
  for gi, params in enumerate(grid):
    loss = None
    oofs = np.zeros(len(y))
    for f in range(K):
      tr, te = fold != f, fold == f
      m = fit_one(kind, X[tr], y[tr], params)
      if kind == 'M5':
        # the loss at every 10th tree, and the out-of-fold scores kept there only (memory)
        L, zs = [], []
        for k, z in enumerate(m['hgb'].staged_decision_function(X[te])):
          if (k + 1) % STAGE == 0:
            L.append(MD.logloss_rows(z, y[te], 2).sum())
            zs.append(z.astype(np.float32))
        L = np.array(L)
        loss = L if loss is None else loss + L
        oof_by[(gi, f)] = (np.flatnonzero(te), np.stack(zs, 0))
      else:
        z = score(m, X[te])
        L = np.array([MD.logloss_rows(z, y[te], 2).sum()])
        loss = L if loss is None else loss + L
        oofs[te] = z
    j = int(np.argmin(loss))
    row = (float(loss[j] / len(y)), gi, (j + 1) * (STAGE if kind == 'M5' else 1))
    if kind == 'LR':
      oof_by[gi] = oofs
    if best is None or row[0] < best[0]:
      best = row
  _, gi, n_iter = best
  params = dict(grid[gi])
  if kind == 'M5':
    oof = np.zeros(len(y))
    for f in range(K):
      te_idx, st = oof_by[(gi, f)]
      oof[te_idx] = st[n_iter // STAGE - 1]
    params['max_iter'] = n_iter
  else:
    oof = oof_by[gi]
  final = fit_one(kind, X, y, params)
  return dict(params=params, cv_logloss=best[0], oof=oof, final=final, folds=K)


def calibrate_iso(z, y):
  from sklearn.isotonic import IsotonicRegression
  iso = IsotonicRegression(y_min=MD.EPS, y_max=1 - MD.EPS, out_of_bounds='clip').fit(z, y)
  return dict(method='isotonic', x=iso.X_thresholds_, y=iso.y_thresholds_)


def apply_iso(c, z):
  return np.clip(np.interp(np.asarray(z, np.float64), c['x'], c['y']), MD.EPS, 1 - MD.EPS)


# ------------------------------------------------------------------------- units
def settings3(task):
  return P2.settings(task)


def units3(tasks=('gsm8k', 'sudoku', 'maze')):
  out = []
  for task in tasks:
    if task != 'gsm8k':
      for target in ('wrong', 'later'):
        for kind in ('LR', 'M5'):
          out.append(('base', task, target, kind, None))
      for held in settings3(task):
        for kind in ('LR', 'M5'):
          out.append(('grid', task, 'wrong', kind, held))
    for kind in ('LR', 'M5'):
      out.append(('base', task, 'settle', kind, None))
  return out


def unit_path3(u):
  where, task, target, kind, held = u
  tag = 'base' if held is None else P2.skey(held)
  return OUT / task / f'{where}_{tag}_{target}_{kind}.pkl'


def unit_data(u, half):
  """The rows of a unit for one half: base units read the halves; grid units read A0 (training: every
  other setting) or B0 (test: the setting left out)."""
  where, task, target, kind, held = u
  rows = 'all' if target == 'settle' else 'wrong'
  if where == 'base':
    return stack_rows(tables(task, half, 'base'), target, rows, DROP_AT_ONE_SETTING)
  sets = [s for s in settings3(task) if s != held] if half == 'A' else [held]
  parts = [p for s in sets for p in tables(task, half, s)]
  return stack_rows(parts, target, rows)


def fit_unit3(u):
  t0 = time.time()
  where, task, target, kind, held = u
  XA, yA, gA, names, mA = unit_data(u, 'A')
  res = cv_fit(kind, XA, yA, gA)
  calib = calibrate_iso(res['oof'], yA)
  pA = apply_iso(calib, res['oof'])
  # the threshold for F1 on A's out-of-fold rows of the test population (doomed rows for wrong slots)
  pop = mA['Y'].astype(bool) if target != 'settle' else np.ones(len(yA), bool)
  thr = float(R.best_splits(pA[pop], yA[pop].astype(bool), 'f1')['theta'][0]) if pop.any() else 0.5
  XB, yB, gB, namesB, mB = unit_data(u, 'B')
  assert namesB == names
  pB = apply_iso(calib, score(res['final'], XB))
  out = dict(unit=u, names=names, params=res['params'], cv_logloss=res['cv_logloss'], folds=res['folds'], calib=calib,
             threshold=thr, n_rows_A=int(len(yA)), pos_A=float(yA.mean()), pB=pB.astype(np.float32), yB=yB.astype(bool),
             metaB={k: v for k, v in mB.items()}, XB_baseline={n: XB[:, names.index(n)].astype(np.float32)
                                                              for n in ('S_unit_bad', 'S_dup_any', 'Z_not_copied', 'Z_cut_off', 'P_lg', 'P_since', 'P_ent')
                                                              if n in names},
             seconds=time.time() - t0)
  if where == 'base' and target == 'wrong':
    out['final'] = res['final']             # applied to the grid's settings as the floor
  path = unit_path3(u)
  path.parent.mkdir(parents=True, exist_ok=True)
  MD.save(out, path)
  return out


def _fit_job3(u):
  try:
    if unit_path3(u).is_file():
      return f'skip {unit_path3(u).name}'
    r = fit_unit3(u)
    return f"ok {unit_path3(u).name} ({r['seconds']:.0f} s, {r['n_rows_A']} rows of A, positives {r['pos_A']:.4f}, {r['params']})"
  except Exception as e:
    import traceback
    return f'FAILED {unit_path3(u).name}: {type(e).__name__}: {e}\n{traceback.format_exc()}'


def run_fits3(tasks, jobs):
  todo = [u for u in units3(tasks) if not unit_path3(u).is_file()]
  # dearest first: settle on Maze, then the base units, then the grid
  order = {('base', 'settle'): 0, ('base', 'wrong'): 1, ('base', 'later'): 1, ('grid', 'wrong'): 2}
  todo.sort(key=lambda u: (order[(u[0], u[2])], {'maze': 0, 'sudoku': 1, 'gsm8k': 2}[u[1]], u[3] != 'M5'))
  print(f'{len(todo)} fit units, {jobs} processes', flush=True)
  import multiprocessing as mp
  failed = 0
  with mp.get_context('spawn').Pool(jobs) as pool:
    for k, msg in enumerate(pool.imap_unordered(_fit_job3, todo)):
      failed += msg.startswith('FAILED')
      print(f'[{time.strftime("%H:%M:%S")} {k + 1}/{len(todo)}] {msg}', flush=True)
  return failed


# ------------------------------------------------------------------------- evaluation
def slot_metrics(p, y, thr, flags=None):
  """Per slot: base rate, PR-AUC, AUROC, and at the threshold (or for given flags) the F1, precision,
  recall and accuracy of "wrong"."""
  from sklearn.metrics import average_precision_score, roc_auc_score
  y = np.asarray(y, bool)
  out = dict(rows=int(len(y)), pos=int(y.sum()), base_rate=float(y.mean()) if len(y) else float('nan'))
  if p is not None and 0 < y.sum() < len(y):
    out['pr_auc'] = float(average_precision_score(y, p))
    out['auroc'] = float(roc_auc_score(y, p))
  f = (np.asarray(p) > thr) if flags is None else np.asarray(flags, bool)
  tp, fp, fn = int((f & y).sum()), int((f & ~y).sum()), int((~f & y).sum())
  out.update(flagged=int(f.sum()), precision=tp / (tp + fp) if tp + fp else float('nan'), recall=tp / (tp + fn) if tp + fn else float('nan'),
             f1=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0, accuracy=float((f == y).mean()) if len(y) else float('nan'))
  return out


def coverage(p, y, pair, flags=None):
  """Per (problem, pass) pair with wrong slots: rank its slots by p; R-precision (the share of its wrong
  slots among its top |wrong| slots), the share of its slots to flag to cover all its wrong slots, and
  the recall when flagging as many slots as `flags` does (for the grid check's flags, its own recall).
  Means over pairs."""
  y = np.asarray(y, bool)
  out_r, out_all, out_same, out_check, sizes, nwrong = [], [], [], [], [], []
  order = np.lexsort((-np.asarray(p, np.float64), pair))
  pair_s, y_s = pair[order], y[order]
  fl_s = None if flags is None else np.asarray(flags, bool)[order]
  starts = np.flatnonzero(np.r_[True, pair_s[1:] != pair_s[:-1]])
  ends = np.r_[starts[1:], len(pair_s)]
  for a, b in zip(starts, ends):
    yy = y_s[a:b]
    w = int(yy.sum())
    if w == 0:
      continue
    cum = np.cumsum(yy)
    out_r.append(cum[w - 1] / w)
    out_all.append((np.argmax(cum == w) + 1) / (b - a))
    sizes.append(b - a)
    nwrong.append(w)
    if fl_s is not None:
      k = int(fl_s[a:b].sum())
      out_same.append(cum[k - 1] / w if k > 0 else 0.0)
      out_check.append((fl_s[a:b] & yy).sum() / w)
  res = dict(pairs=len(out_r), r_precision=float(np.mean(out_r)) if out_r else float('nan'),
             share_to_cover_all=float(np.mean(out_all)) if out_all else float('nan'),
             mean_wrong=float(np.mean(nwrong)) if nwrong else float('nan'), mean_region=float(np.mean(sizes)) if sizes else float('nan'))
  if flags is not None:
    res['recall_same_size'] = float(np.mean(out_same)) if out_same else float('nan')
    res['recall_check'] = float(np.mean(out_check)) if out_check else float('nan')
  return res


def baselines(task, XB):
  """The grid checks per slot (no model): flags."""
  if task == 'sudoku':
    return {'unit with a repeated or missing digit': XB['S_unit_bad'] > 0.5, "the cell's digit repeated in a unit": XB['S_dup_any'] > 0.5}
  if task == 'maze':
    return {'a violation term points at the cell': (XB['Z_not_copied'] > 0.5) | (XB['Z_cut_off'] > 0.5)}
  return {}


def evaluate3(tasks=('gsm8k', 'sudoku', 'maze')):
  out = {}
  for task in tasks:
    res = {}
    for u in units3((task,)):
      path = unit_path3(u)
      if not path.is_file():
        continue
      import joblib
      r = joblib.load(path)
      where, _, target, kind, held = u
      mB, pB, yB = r['metaB'], r['pB'].astype(np.float64), r['yB']
      pair = mB['part'].astype(np.int64) * 10 ** 8 + mB['problem'].astype(np.int64) * 10 ** 3 + mB['s'].astype(np.int64)
      e = dict(params=r['params'], cv_logloss=r['cv_logloss'], threshold=r['threshold'], rows_A=r['n_rows_A'], seconds=r['seconds'])
      if target == 'settle':
        e['all'] = slot_metrics(pB, yB, r['threshold'])
        for n in ('P_lg', 'P_since', 'P_ent'):
          if n in r['XB_baseline']:
            v = r['XB_baseline'][n].astype(np.float64)
            # one feature: the direction that predicts "changes again" (low gap, short time since, high entropy)
            sgn = -1.0 if n in ('P_lg', 'P_since') else 1.0
            from sklearn.metrics import average_precision_score
            e[f'one feature: {n}'] = dict(pr_auc=float(average_precision_score(yB, sgn * np.nan_to_num(v, nan=-50))))
      else:
        doomed = mB['Y'].astype(bool)
        flags = baselines(task, r['XB_baseline'])
        e['doomed'] = slot_metrics(pB[doomed], yB[doomed], r['threshold'])
        e['doomed_coverage'] = coverage(pB[doomed], yB[doomed], pair[doomed],
                                        next(iter(flags.values()))[doomed] if flags else None)
        e['wrong_rows'] = slot_metrics(pB, yB, r['threshold'])
        e['baselines'] = {name: dict(doomed=slot_metrics(None, yB[doomed], 0, f[doomed]),
                                     doomed_coverage=coverage(np.asarray(f, np.float64)[doomed], yB[doomed], pair[doomed]))
                          for name, f in flags.items()}
        if where == 'base':
          # at the pass where Phase 1's doomed detector gives a run up (M2's chain rule, 1%)
          gp = set()
          for k, (info, _) in enumerate(tables(task, 'B', 'base')):
            gp |= {(k, p, s) for p, s in giveup_pairs(info)}
          at = np.array([(a, b, c) in gp for a, b, c in zip(mB['part'], mB['problem'], mB['s'])], bool)
          e['at_giveup'] = slot_metrics(pB[at], yB[at], r['threshold'])
          e['at_giveup_coverage'] = coverage(pB[at], yB[at], pair[at], next(iter(flags.values()))[at] if flags else None)
          e['at_giveup_runs'] = int(len({(a, b) for a, b, c in gp}))
        if where == 'grid':
          # the floor: the base unit's model (fitted on the halves at the base setting) applied as it is
          import joblib as jl
          bp = unit_path3(('base', task, 'wrong', kind, None))
          if bp.is_file():
            base = jl.load(bp)
            parts = tables(task, 'B', held)
            XBh, yBh, _, names_h, mBh = stack_rows(parts, 'wrong', 'wrong', DROP_AT_ONE_SETTING)
            assert names_h == base['names']
            pf = apply_iso(base['calib'], score(base['final'], XBh))
            dm = mBh['Y'].astype(bool)
            e['floor_doomed'] = slot_metrics(pf[dm], yBh[dm], base['threshold'])
            pair_h = mBh['problem'].astype(np.int64) * 10 ** 3 + mBh['s'].astype(np.int64)
            e['floor_coverage'] = coverage(pf[dm], yBh[dm], pair_h[dm])
      res[u] = e
      print(f'{task} {u[0]} {u[2]} {u[3]} {"" if held is None else P2.skey(held)}: ' +
            (f"PR-AUC {e['all'].get('pr_auc', float('nan')):.3f} F1 {e['all']['f1']:.3f}" if target == 'settle' else
             f"doomed rows {e['doomed']['rows']}: PR-AUC {e['doomed'].get('pr_auc', float('nan')):.3f} F1 {e['doomed']['f1']:.3f} "
             f"R-prec {e['doomed_coverage']['r_precision']:.3f}"), flush=True)
    out[task] = res
  OUT.mkdir(parents=True, exist_ok=True)
  MD.save(out, OUT / 'eval.pkl')
  return out


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--task', default='', help='comma-separated tasks (default: all)')
  ap.add_argument('--features', action='store_true')
  ap.add_argument('--fit', action='store_true')
  ap.add_argument('--evaluate', action='store_true')
  ap.add_argument('--list', action='store_true')
  ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK') or 1))
  args = ap.parse_args()
  tasks = tuple(t for t in args.task.split(',') if t) or ('gsm8k', 'sudoku', 'maze')
  if args.list:
    us = units3(tasks)
    print(f'{len(us)} fit units, {sum(unit_path3(u).is_file() for u in us)} done; {len(needed(tasks))} recordings to tabulate')
    return
  status = 0
  if args.features:
    status |= run_features(tasks, args.jobs) > 0
  if args.fit:
    status |= run_fits3(tasks, args.jobs) > 0
  if args.evaluate:
    evaluate3(tasks)
  sys.exit(int(status))


if __name__ == '__main__':
  main()
