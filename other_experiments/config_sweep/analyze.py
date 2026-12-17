#!/usr/bin/env python
"""Config sweep, E1: per-run curves, the common t grid, aggregates and bands (PLAN.md §3.3-3.4,
§6, §9). No GPU.

  derive [REC ...]  the curves of each E1 recording (default: every one in data/recordings/)
                    -> data/derived/<model>/<tag>.npz
  aggregate         the macro-averages over N, T, task and seed with their cluster-bootstrap
                    bands, the effective time, B1 between the seeds -> data/aggregates.npz

Definitions (PLAN.md; notation NOTATION.md). For problem i, region R_i and pass k + 1 (time
tau_k, input c_k):
  shares correct  of the sampler's output (argmax top1_id, and the sampled decode), mean over
                  the replicas; of training's output (argmax), mean over the draws; of the
                  sampler's input c_k (the argmax of p_hat_k; z at k = 0) and of the noise
                  z_tau (draw 1), with b(tau) = 1 - (1 - eps)(1 - 1/|V|) tau;
  distances       D_x (the mean over the cross pairs), D_tr, D_s, each a mean over the region's
                  slots, for d_js, d_tv, d_c, d_h; the energy distance E = 2 D_x - D_tr - D_s;
                  the typicality ratio r = D_x / D_tr, which aggregates as a ratio of means
                  (a mean of per-problem ratios blows up where D_tr ~ 0);
  marginals       entropy (sampler at T; training at T, 1/rho and rho) and softness;
  checks          figure 2's Hamming distance h between the sampler's input mask and the noise's
                  with its expectation e = a(1 - b) + (1 - a) b; B1's positional agreement
                  A = 1 - sum_i h_i / sum_i e_i between the replicas, the noise draws, the seeds.
Common grid: pass k of an N-step run is index g = k * 512 / N of linspace(1, 1e-5, 513); a
curve holds its last value between its own points (PLAN.md §9). Problems weigh equally; the
aggregate of a level is the unweighted mean of its children. Bands: 95% percentile intervals of
a cluster bootstrap over problems: one draw of each task's 8 problems per resample, shared by
every run of the task; tasks independent.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
RECORDINGS = DATA / 'recordings'
DERIVED = DATA / 'derived'
AGGREGATES = DATA / 'aggregates.npz'
GRID = 512                       # linspace(1, 1e-5, GRID + 1)
G_T = np.linspace(1, 1e-5, GRID + 1)
N_BOOT = 2000
MEASURES = ('js', 'tv', 'c', 'h')
TASK_OF = {'sudoku-hard': 'sudoku', 'maze-hard': 'maze'}
TASKS = ('sudoku', 'maze')
TEMPERATURES = (0.1, 0.5, 1.0, 2.0)
SEEDS = (1, 100)
SUDOKU_SEP = [10 * r + 9 for r in range(8)]
REGIONS = {'sudoku': ('all', 'content', 'clue', 'separator'),
           'maze': ('all', 'content', 'wall', 'path', 'offpath', 'endpoints')}


# ============================================================================== per run
def region_masks(task, puzzle, solution):
  """Slot regions (P, J) bool. content = Sudoku's blank cells, Maze's open cells."""
  P, J = puzzle.shape
  if task == 'sudoku':
    sep = np.zeros((P, J), bool)
    sep[:, SUDOKU_SEP] = True
    blank = (puzzle == 0) & ~sep
    return {'all': np.ones((P, J), bool), 'content': blank, 'clue': ~blank & ~sep, 'separator': sep}
  wall, opn = puzzle == 1, puzzle == 2
  path = opn & (solution == 5)
  return {'all': np.ones((P, J), bool), 'content': opn, 'wall': wall, 'path': path,
          'offpath': opn & ~path, 'endpoints': (puzzle == 3) | (puzzle == 4)}


def slot_types(task, regions):
  """One code per slot, with names: Sudoku clue/blank/separator, Maze wall/open/path/start-goal."""
  if task == 'sudoku':
    names = ('clue', 'blank', 'separator')
    code = np.where(regions['separator'], 2, np.where(regions['content'], 1, 0))
  else:
    names = ('wall', 'open', 'labelled path', 'start or goal')
    code = np.where(regions['path'], 2, np.where(regions['offpath'], 1, np.where(regions['endpoints'], 3, 0)))
  return code.astype(np.int8), names


def region_mean(values, mask):
  """Mean over a region's slots: values (P, X, J), mask (P, J) -> (P, X)."""
  w = mask[:, None, :].astype(np.float64)
  return (values * w).sum(-1) / np.maximum(w.sum(-1), 1)


def derive(rec):
  rec = Path(rec)
  meta = json.load(open(rec / 'meta.json'))
  model = meta['model']
  task = TASK_OF[model]
  pt = meta['probe_train']
  R, D, N, vocab = pt['replicas'], pt['draws'], meta['steps'], meta['vocab_size']
  eps = meta['training_settings']['noise']['eps']
  m = np.load(rec / 'metrics.npz')
  s0 = np.load(rec / 'step0.npz')
  a = np.load(rec / 'probe_train.npz')
  probs = [json.loads(line) for line in open(rec / 'problems.jsonl')]
  P = len(probs) // R
  x = a['answer'].astype(np.int64)                                   # (P, J)
  puzzle = np.array([probs[p * R]['puzzle_tokens'] for p in range(P)])
  solution = np.array([probs[p * R]['solution_tokens'] for p in range(P)])
  if not (solution == x).all():
    raise SystemExit(f'{rec}: the probe answer differs from problems.jsonl solution_tokens')
  regions = region_masks(task, puzzle, solution)
  types, type_names = slot_types(task, regions)
  J = x.shape[1]
  k_probe = a['pass_index'].astype(np.int64)
  n = len(k_probe)
  t_all = m['t'].astype(np.float64)
  if GRID % N:
    raise SystemExit(f'{rec}: N = {N} does not divide {GRID}')
  out = {'task': task, 'model': model, 'N': N, 'T': meta['temperature'], 'seed': meta['seed'], 'R': R, 'D': D,
         'P': P, 'vocab': vocab, 'eps': eps, 'rho': meta['training_settings']['rho'],
         'delta': meta['training_settings']['delta'], 'd_e': float(a['d_e']),
         't': t_all, 'grid': np.arange(N) * (GRID // N), 'probe_k': k_probe, 'probe_t': a['t'],
         'probe_grid': k_probe * (GRID // N), 'slot_type': types, 'slot_type_names': np.array(type_names),
         'region_names': np.array(REGIONS[task]), 'dataset_index': a['dataset_index'],
         'b_all': 1 - (1 - eps) * (1 - 1 / vocab) * t_all,
         'b_probe': 1 - (1 - eps) * (1 - 1 / vocab) * a['t'].astype(np.float64),
         'correct_argmax': m['correct_argmax'].reshape(P, R, N), 'correct_sample': m['correct_sample'].reshape(P, R, N)}
  xr = x[:, None, None, :]
  top1 = m['top1_id'].reshape(P, R, N, J)
  samp = m['sample_id'].reshape(P, R, N, J)
  z = s0['top1_id'].reshape(P, R, J)                                 # step 0: z itself
  out_arg = top1 == xr                                               # (P, R, N, J): output of pass k + 1
  out_smp = samp == xr
  in_arg = np.concatenate([(z == x[:, None])[:, :, None], out_arg[:, :, :-1]], axis=2)   # input c_k
  in_smp = np.concatenate([(s0['sample_id'].reshape(P, R, J) == x[:, None])[:, :, None], out_smp[:, :, :-1]], axis=2)
  entropy = m['entropy'].reshape(P, R, N, J).astype(np.float64)
  tr_out = a['tr_top1_id'] == x[None, :, None, :]                    # (n, P, D, J)
  tr_in = a['tr_input_id'] == x[None, :, None, :]
  kind = a['pair_kind']
  out['mask_out_argmax'] = np.packbits(out_arg, axis=-1)
  out['mask_noise'] = np.packbits(tr_in.transpose(1, 0, 2, 3), axis=-1)  # (P, n, D, J/8)
  out['J'] = J
  for name in REGIONS[task]:
    M = regions[name]
    out[f'size_{name}'] = M.sum(1)
    mean_pr = lambda v: region_mean(v.reshape(P, -1, J), M).reshape(v.shape[:-1])   # over slots
    out[f's_out_argmax_{name}'] = mean_pr(out_arg.astype(np.float64)).mean(1)      # (P, N)
    out[f's_out_sample_{name}'] = mean_pr(out_smp.astype(np.float64)).mean(1)
    out[f's_in_argmax_{name}'] = mean_pr(in_arg.astype(np.float64)).mean(1)
    out[f's_in_sample_{name}'] = mean_pr(in_smp.astype(np.float64)).mean(1)
    out[f's_entropy_{name}'] = mean_pr(entropy).mean(1)
    tp = lambda v: region_mean(v.transpose(1, 0, 2, 3).reshape(P, -1, J).astype(np.float64), M).reshape(P, n, -1)
    out[f'tr_out_{name}'] = tp(tr_out).mean(-1)                                     # (P, n)
    out[f'tr_in_{name}'] = tp(tr_in)[..., 0]                                         # draw 1
    out[f'tr_in_alldraws_{name}'] = tp(tr_in).mean(-1)
    for key, src in (('tr_entropy', 'tr_entropy'), ('tr_entropy_lo', 'tr_entropy_lo'),
                     ('tr_entropy_hi', 'tr_entropy_hi'), ('tr_softness', 'tr_softness'), ('s_softness', 's_softness')):
      out[f'{key}_{name}'] = tp(a[src]).mean(-1)
    for meas in MEASURES:
      d = tp(a[f'd_{meas}'])                                                         # (P, n, m)
      dx, dtr = d[..., kind == 'cross'].mean(-1), d[..., kind == 'train'].mean(-1)
      out[f'Dx_{meas}_{name}'], out[f'Dtr_{meas}_{name}'] = dx, dtr
      if (kind == 'sampler').any():
        ds = d[..., kind == 'sampler'].mean(-1)
        out[f'Ds_{meas}_{name}'] = ds
        out[f'E_{meas}_{name}'] = 2 * dx - dtr - ds
    # figure 2's check: the sampler's input mask (argmax) against the noise's (draw 1)
    m_in = in_arg[:, :, k_probe]                                                     # (P, R, n, J)
    m_noise = tr_in[:, :, 0].transpose(1, 0, 2)[:, None]                             # (P, 1, n, J)
    share = lambda v: region_mean(v.reshape(P, -1, J).astype(np.float64), M).reshape(v.shape[:-1])
    a_in, b_noise = share(m_in), share(np.broadcast_to(m_noise, m_in.shape))
    out[f'fig2_h_{name}'] = share(m_in != m_noise).mean(1)                           # (P, n)
    out[f'fig2_e_{name}'] = (a_in * (1 - b_noise) + (1 - a_in) * b_noise).mean(1)
    # B1 within the run: replica 0 against replica 1 (outputs, every pass); noise draws 1 and 2
    if R >= 2:
      a0, a1 = share(out_arg[:, 0]), share(out_arg[:, 1])
      out[f'b1_rep_h_{name}'] = share(out_arg[:, 0] != out_arg[:, 1])                # (P, N)
      out[f'b1_rep_e_{name}'] = a0 * (1 - a1) + a1 * (1 - a0)
    if D >= 2:
      n0, n1 = tr_in[:, :, 0].transpose(1, 0, 2), tr_in[:, :, 1].transpose(1, 0, 2)  # (P, n, J)
      b0, b1 = share(n0), share(n1)
      out[f'b1_noise_h_{name}'] = share(n0 != n1)
      out[f'b1_noise_e_{name}'] = b0 * (1 - b1) + b1 * (1 - b0)
  target = DERIVED / model / f'{rec.name}.npz'
  target.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(target, **{k: np.asarray(v) for k, v in out.items()})
  return target


# ============================================================================== common grid
def on_grid(values, points):
  """values (..., X) at grid indices `points` (X,), increasing from 0, held between points and
  after the last -> (..., GRID + 1)."""
  idx = np.searchsorted(points, np.arange(GRID + 1), side='right') - 1
  if (idx < 0).any():
    raise ValueError('a curve must start at grid index 0')
  return values[..., idx]


def run_key(d):
  return (str(d['task']), float(d['T']), int(d['seed']), int(d['N']))


def load_derived():
  runs = {}
  for path in sorted(DERIVED.glob('*/*.npz')):
    d = dict(np.load(path))
    runs[run_key(d)] = d
  return runs


def boot_indices(P, seed):
  return np.random.default_rng(seed).integers(0, P, (N_BOOT, P))


# ============================================================================== effective time
def isotonic_inverse(t_points, shares, targets, t_min):
  """Effective time: the largest t at which training's share correct reaches each target, on an
  isotonic (non-increasing in t) fit of the pooled points, interpolated linearly between the
  fitted points and clipped to [t_min, 1]: 1 when the target is at most training's share at
  t = 1, t_min when training never reaches it within the probed times. The largest t, because
  on a flat stretch of the fit (training at 100%, say) that is when training first gets there."""
  from sklearn.isotonic import IsotonicRegression
  order = np.argsort(-t_points, kind='stable')                     # t from 1 down
  ts, ys = t_points[order], shares[order]
  fit = IsotonicRegression(increasing=True).fit_transform(-ts, ys) # rises as t falls
  targets = np.asarray(targets, dtype=float)
  j = np.searchsorted(fit, targets, side='left')                   # first fitted point >= target
  out = np.empty_like(targets)
  first, never = j == 0, j >= len(fit)
  out[first], out[never] = ts[0], t_min
  mid = ~first & ~never
  jm = j[mid]
  y0, y1, t0, t1 = fit[jm - 1], fit[jm], ts[jm - 1], ts[jm]
  out[mid] = t0 + (targets[mid] - y0) / (y1 - y0) * (t1 - t0)       # y1 > y0 here
  return np.clip(out, t_min, 1.0)


def effective_time(group, region, idx=None):
  """tau' of every pass of every run in `group` (runs of one task, T and seed), the share of the
  sampler's output (argmax) mapped through training's curve pooled over the group's runs. With
  idx (B, P), one curve per resample of the problems, else the curve of the 8 problems."""
  pts_t = np.concatenate([g['probe_t'] for g in group])
  if idx is None:
    tr = np.concatenate([g[f'tr_out_{region}'].mean(0) for g in group])
    t_min = pts_t.min()
    return [isotonic_inverse(pts_t, tr, g[f's_out_argmax_{region}'].mean(0), t_min) for g in group]
  out = [np.empty((len(idx), g['N'])) for g in group]
  t_min = pts_t.min()
  for b, sel in enumerate(idx):
    tr = np.concatenate([g[f'tr_out_{region}'][sel].mean(0) for g in group])
    for gi, g in enumerate(group):
      out[gi][b] = isotonic_inverse(pts_t, tr, g[f's_out_argmax_{region}'][sel].mean(0), t_min)
  return out


# ============================================================================== aggregates
# A quantity is a per-problem curve of a run, on its probed passes ('probe') or every pass ('all').
LINEAR = {   # name -> (array key with {r} for the region, axis: 'probe' or 'all' passes)
  's_out_argmax': ('s_out_argmax_{r}', 'all'), 's_out_sample': ('s_out_sample_{r}', 'all'),
  's_in_argmax': ('s_in_argmax_{r}', 'all'), 's_in_sample': ('s_in_sample_{r}', 'all'),
  's_entropy': ('s_entropy_{r}', 'all'),
  'tr_out': ('tr_out_{r}', 'probe'), 'tr_in': ('tr_in_{r}', 'probe'),
  'tr_entropy': ('tr_entropy_{r}', 'probe'), 'tr_entropy_lo': ('tr_entropy_lo_{r}', 'probe'),
  'tr_entropy_hi': ('tr_entropy_hi_{r}', 'probe'), 'tr_softness': ('tr_softness_{r}', 'probe'),
  's_softness': ('s_softness_{r}', 'probe'),
  'fig2_h': ('fig2_h_{r}', 'probe'), 'fig2_e': ('fig2_e_{r}', 'probe'),
}
for _m in MEASURES:
  LINEAR.update({f'Dx_{_m}': (f'Dx_{_m}_{{r}}', 'probe'), f'Dtr_{_m}': (f'Dtr_{_m}_{{r}}', 'probe'),
                 f'Ds_{_m}': (f'Ds_{_m}_{{r}}', 'probe'), f'E_{_m}': (f'E_{_m}_{{r}}', 'probe')})
RATIOS = {f'r_{m}': (f'Dx_{m}', f'Dtr_{m}') for m in MEASURES}
B1 = {'b1_rep': ('b1_rep_h', 'b1_rep_e', 'all'), 'b1_noise': ('b1_noise_h', 'b1_noise_e', 'probe'),
      'fig2_A': ('fig2_h', 'fig2_e', 'probe')}
AGG_REGIONS = ('all', 'content')


def grid_curve(d, key, axis):
  points = d['grid'] if axis == 'all' else d['probe_grid']
  return on_grid(d[key], points)                                    # (P, GRID + 1)


def groups(runs):
  """The aggregation tree: level name -> {group key: [child keys]} (PLAN.md §9)."""
  lv1, lv2, lv3, lv4 = {}, {}, {}, {}
  for (task, T, seed, N) in runs:
    lv1.setdefault((task, T, seed), []).append((task, T, seed, N))
  for (task, T, seed) in lv1:
    lv2.setdefault((task, seed), []).append((task, T, seed))
  for (task, seed) in lv2:
    lv3.setdefault((seed,), []).append((task, seed))
  for (seed,) in lv3:
    lv4.setdefault((), []).append((seed,))
  return {'run': {k: [k] for k in runs}, 'N': lv1, 'T': lv2, 'task': lv3, 'seed': lv4}


def aggregate_quantity(runs, tree, idx, curve_of):
  """Mean and 95% band of a statistic at every level. curve_of(run) -> (P, G) per-problem curve,
  or a tuple of them for a ratio. Returns {level: {key: (mean (G,), lo, hi, children (C, G))}}."""
  # per run: mean curve and resample-mean curves (B, G), as float32
  per_run = {}
  for key, d in runs.items():
    c = curve_of(d)
    parts = c if isinstance(c, tuple) else (c,)
    per_run[key] = [(p.mean(0), p.astype(np.float32)[idx[key[0]]].mean(1)) for p in parts]
  result = {}
  level_vals = {'run': per_run}
  order = ('run', 'N', 'T', 'task', 'seed')
  for li, level in enumerate(order):
    if li > 0:
      prev = level_vals[order[li - 1]]
      cur = {}
      for gkey, children in tree[level].items():
        kids = [prev[c] for c in children if c in prev]
        if not kids:
          continue
        cur[gkey] = [(np.mean([k[pi][0] for k in kids], 0), np.mean([k[pi][1] for k in kids], 0))
                     for pi in range(len(kids[0]))]
      level_vals[level] = cur
    out = {}
    for gkey, parts in level_vals[level].items():
      if len(parts) == 2:     # ratio of means
        mean = parts[0][0] / parts[1][0]
        boot = parts[0][1] / parts[1][1]
      else:
        mean, boot = parts[0]
      lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
      children = []
      if level != 'run':
        prev = level_vals[order[li - 1]]
        for c in tree[level][gkey]:
          if c in prev:
            cp = prev[c]
            children.append(cp[0][0] / cp[1][0] if len(cp) == 2 else cp[0][0])
      out[gkey] = (mean.astype(np.float32), lo.astype(np.float32), hi.astype(np.float32),
                   np.array(children, dtype=np.float32))
    result[level] = out
  return result


def aggregate():
  import warnings
  # Expected: ratios where D_tr = 0 (outputs identical, late in a run) and B1 where no slot is
  # wrong (A undefined) give NaN, which the percentiles and means skip.
  warnings.filterwarnings('ignore', category=RuntimeWarning)
  runs = load_derived()
  if not runs:
    raise SystemExit(f'no derived runs in {DERIVED}; run `derive` first')
  tree = groups(runs)
  P = {task: next(int(d['P']) for k, d in runs.items() if k[0] == task) for task in {k[0] for k in runs}}
  idx_task = {task: boot_indices(P[task], 20261129 + i) for i, task in enumerate(TASKS) if task in P}
  idx = {task: idx_task[task] for task in idx_task}
  store = {'grid_t': G_T, 'n_boot': N_BOOT, 'levels': np.array(['run', 'N', 'T', 'task', 'seed'])}
  keys_json = {}

  def put(name, res):
    for level, groups_ in res.items():
      for gkey, (mean, lo, hi, children) in groups_.items():
        tag = f'{name}|{level}|' + '_'.join(str(v) for v in gkey)
        store[tag + '|mean'], store[tag + '|lo'], store[tag + '|hi'] = mean, lo, hi
        if len(children):
          store[tag + '|children'] = children
        keys_json.setdefault(name, {}).setdefault(level, []).append(list(gkey))

  for region in AGG_REGIONS:
    for qname, (pattern, axis) in LINEAR.items():
      key = pattern.format(r=region)
      if not all(key in d for d in runs.values()):
        continue
      put(f'{qname}_{region}', aggregate_quantity(runs, tree, idx, lambda d, k=key, a=axis: grid_curve(d, k, a)))
    for rname, (num, den) in RATIOS.items():
      kn, kd = LINEAR[num][0].format(r=region), LINEAR[den][0].format(r=region)
      put(f'{rname}_{region}', aggregate_quantity(
        runs, tree, idx, lambda d, a=kn, b=kd: (grid_curve(d, a, 'probe'), grid_curve(d, b, 'probe'))))
    for bname, (h, e, axis) in B1.items():
      kh, ke = f'{h}_{region}', f'{e}_{region}'
      if not all(kh in d for d in runs.values()):
        continue
      # A = 1 - sum h / sum e: a ratio of means, as 1 - mean(h) / mean(e)
      res = aggregate_quantity(runs, tree, idx, lambda d, a=kh, b=ke, ax=axis: (grid_curve(d, a, ax), grid_curve(d, b, ax)))
      for level in res:
        for gkey, (mean, lo, hi, ch) in res[level].items():
          res[level][gkey] = (1 - mean, 1 - hi, 1 - lo, 1 - ch if len(ch) else ch)
      put(f'{bname}_A_{region}', res)
    # effective time: per run, then aggregated like the others
    eff, eff_boot = {}, {}
    for (task, T, seed), members in tree['N'].items():
      group = [runs[m] for m in members]
      for m, curve, boot in zip(members, effective_time(group, region),
                                effective_time(group, region, idx[task])):
        eff[m], eff_boot[m] = curve, boot
    put(f'tau_eff_{region}', aggregate_precomputed(
      tree, {k: (on_grid(v, runs[k]['grid']), on_grid(eff_boot[k], runs[k]['grid'])) for k, v in eff.items()}))
  # B1 between the seeds: replica a of seed 1 against replica b of seed 100, same task, T, N
  for region in AGG_REGIONS:
    for (task, T, seed, N), d in runs.items():
      if seed != SEEDS[0] or (task, T, SEEDS[1], N) not in runs:
        continue
      e = runs[(task, T, SEEDS[1], N)]
      J = int(d['J'])
      m1 = np.unpackbits(d['mask_out_argmax'], axis=-1, count=J).astype(bool)   # (P, R, N, J)
      m2 = np.unpackbits(e['mask_out_argmax'], axis=-1, count=J).astype(bool)
      reg = region_from_derived(d, region)
      share = lambda v: (v * reg[:, None, :]).sum(-1) / reg.sum(-1)[:, None]
      hs, es = [], []
      for ra in range(m1.shape[1]):
        for rb in range(m2.shape[1]):
          a1, a2 = share(m1[:, ra]), share(m2[:, rb])
          hs.append(share(m1[:, ra] != m2[:, rb]))
          es.append(a1 * (1 - a2) + a2 * (1 - a1))
      h, ev = np.mean(hs, 0), np.mean(es, 0)                                     # (P, N)
      tag = f'b1_seeds_{region}|{task}_{T:g}_{N}'
      store[tag + '|h'], store[tag + '|e'] = h.astype(np.float32), ev.astype(np.float32)
      with np.errstate(invalid='ignore', divide='ignore'):
        store[tag + '|A'] = (1 - h.sum(0) / ev.sum(0)).astype(np.float32)
  store['index_json'] = np.array(json.dumps(keys_json))
  np.savez_compressed(AGGREGATES, **store)
  shown = AGGREGATES.relative_to(ROOT) if AGGREGATES.is_relative_to(ROOT) else AGGREGATES
  print(f'wrote {shown}: {len(runs)} runs, {len(store)} arrays')


def region_from_derived(d, region):
  """A region's mask (P, J) from a derived run's slot types."""
  st = d['slot_type']
  if region == 'all':
    return np.ones(st.shape, bool)
  if region == 'content':
    return st == 1 if str(d['task']) == 'sudoku' else (st == 1) | (st == 2)
  raise ValueError(region)


def aggregate_precomputed(tree, curves):
  """aggregate_quantity for a nonlinear statistic computed per run and per resample: curves
  {run key: (mean (G,), resamples (B, G))}."""
  result, level_vals = {}, {'run': {k: [v] for k, v in curves.items()}}
  order = ('run', 'N', 'T', 'task', 'seed')
  for li, level in enumerate(order):
    if li > 0:
      prev = level_vals[order[li - 1]]
      level_vals[level] = {g: [(np.mean([prev[c][0][0] for c in ch if c in prev], 0),
                                np.mean([prev[c][0][1] for c in ch if c in prev], 0))]
                           for g, ch in tree[level].items() if any(c in prev for c in ch)}
    out = {}
    for g, parts in level_vals[level].items():
      mean, boot = parts[0]
      lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
      children = ([] if level == 'run' else
                  [level_vals[order[li - 1]][c][0][0] for c in tree[level][g] if c in level_vals[order[li - 1]]])
      out[g] = (np.asarray(mean, np.float32), lo.astype(np.float32), hi.astype(np.float32),
                np.array(children, dtype=np.float32))
    result[level] = out
  return result


# ============================================================================== any set of runs
def combo(runs, keys, quantity, region='all', idx=None):
  """Macro-average and 95% band of a quantity of LINEAR or RATIOS over any set of runs (e.g. one
  task and T, over N and both seeds), on the common grid. Within a task the per-problem curves
  are averaged over its runs (each run weighs the same, as the aggregation levels do) and then
  resampled with the task's draws of problems; across tasks the task means are averaged, each
  task resampled independently. Returns (mean, lo, hi), each (GRID + 1,)."""
  if idx is None:
    tasks = sorted({k[0] for k in keys})
    P = {t: int(next(runs[k]['P'] for k in keys if k[0] == t)) for t in tasks}
    idx = {t: boot_indices(P[t], 20261129 + TASKS.index(t)) for t in tasks}
  parts = RATIOS.get(quantity, (quantity,))
  means, boots = [], []
  for name in parts:
    pattern, axis = LINEAR[name]
    by_task = {}
    for k in keys:
      by_task.setdefault(k[0], []).append(grid_curve(runs[k], pattern.format(r=region), axis))
    task_mean = {t: np.mean(c, 0) for t, c in by_task.items()}          # (P, G) per task
    means.append(np.mean([m.mean(0) for m in task_mean.values()], 0))
    boots.append(np.mean([m.astype(np.float32)[idx[t]].mean(1) for t, m in task_mean.items()], 0))
  with np.errstate(invalid='ignore', divide='ignore'):
    mean = means[0] / means[1] if len(parts) == 2 else means[0]
    boot = boots[0] / boots[1] if len(parts) == 2 else boots[0]
  lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
  return mean, lo, hi

def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('what', choices=('derive', 'aggregate'))
  ap.add_argument('recordings', nargs='*')
  args = ap.parse_args()
  if args.what == 'derive':
    recs = [Path(r) for r in args.recordings] or sorted(p.parent for p in RECORDINGS.glob('*/*/meta.json'))
    for rec in recs:
      target = derive(rec)
      print(f'{rec.relative_to(ROOT) if rec.is_relative_to(ROOT) else rec} -> {target.relative_to(ROOT)}')
  else:
    aggregate()


if __name__ == '__main__':
  main()
