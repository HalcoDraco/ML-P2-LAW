"""Settle detection: the analysis behind settle_detection.ipynb.

The question (Pablo, 2026-11-24). Problem i settles at pass s*_i, the first pass s >= 1 from which
the correctness of its decode no longer changes up to pass N. A stopping rule should stop each
problem only once it has settled, and as soon as possible after. If a constant threshold on one
per-problem signal is chosen on half A of a task's evaluation set, so that every problem of A (or
95% of them) stops at or after its settling pass at the fewest mean NFE, do the problems of the
other half, B, stop settled too, and how many passes does the rule spend after they settle?

This replaces the question of 2026-11-19 (this folder was heldout_stopping/ until 2026-11-24): keep
the full run's accuracy at the fewest NFE. A rule can keep the accuracy and still stop problems that
have not settled. Two problems whose correctness alternates 0, 1, 0, 1, ... and 1, 0, 1, 0, ... keep
it when both stop after pass 1, and neither has settled there. That criterion is kept here as
`criterion='accuracy'`, to compare the two.

Settling. For a decoder (eta_raw, the sampled decode, or argmax), a_i(s) = correct_<decoder>[i, s-1]
and s*_i = min{s >= 1 : a_i(s') = a_i(N) for every s' in [s, N]} (settle_pass). A stop after pass
sigma is settled when sigma >= s*_i, and early otherwise. A settled stop has the correctness of its
decoder's full run, and keeps it at every later pass up to N.

Rule. A rule is (decoder, region, signal, threshold theta). Its signal x_i(s), s = 1..N, is one of
scripts/stopping_rules.py (the dashboard's definitions: NOTATION.md §5, "Stopping rules"): a metric
reduced over the region's slots at pass s (worst slot or mean), or the share of the region's
decoded tokens that changed since pass s - 1. Write q_i(s) = +log10 x_i(s) for a metric whose low
values mean settled and -log10 x_i(s) for a high one (NaN -> +inf: never stops there). The rule
stops problem i after the first pass with q_i(s) <= theta, or after pass N if there is none, and
answers with the decoder's decode at that pass (correct_<decoder>[i, s - 1], as recorded); its
settling passes are those of its decoder. Stopping leaves the passes before the stop unchanged, so
this is exact.

Selection (on A), for a target f (1 or 0.95). For every (decoder, region, signal), sweep theta
exactly (sweep(), over the record lows of every problem's q) and keep the largest theta, i.e. the
fewest mean NFE, that stops at least the fraction f of A's problems settled; among thresholds with
the same stops on A, the smallest (the most conservative). Every stop moves earlier as theta grows,
so the share settled can only fall: this is the last threshold before it drops below f, and never
stopping early always qualifies. Then the rule with the fewest mean NFE over all (decoder, region,
signal); ties go to more settled stops on A, then to the order of configs().

Test (on B). The chosen rule, threshold included, applied as it is: the share of B's problems it
stops settled, the passes it spends after they settle, its mean NFE, and its accuracy against its
decoder's full run (which only an early stop can change) and against the lab's (eta_raw at pass N).

The recordings are data/<model>/<half><k>_.../ (run_recordings.py); the signals of each one are
cached in data/cache/<model>/<recording>.npz.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'models.toml').is_file())  # the repo root
DATA = HERE / 'data'
CACHE = DATA / 'cache'
sys.path.insert(0, str(ROOT / 'scripts'))
sys.pycache_prefix = str(ROOT / '.cache' / 'pycache')

import build_dashboard as bd  # noqa: E402  (METRICS, TASK_REGIONS)
import stopping_rules as sr   # noqa: E402  (load, signal: the dashboard's signals)

CACHE_VERSION = 1
DECODERS = ('sample', 'argmax')
DECODER_TEX = {'sample': r'$\eta_{\mathrm{raw}}$', 'argmax': r'$\eta_{\max}$'}
METRIC_KEYS = tuple(k for k, v in bd.METRICS.items() if v.get('settled'))
SPECS = tuple(f'{m}:{agg}' for m in METRIC_KEYS for agg in ('worst', 'mean')) + ('change',)
CRITERIA = ('settle', 'accuracy')
TASKS = {  # name: model, regions (the task's first is the dashboard's default)
  'gsm8k': {'model': 'gsm8k-ft50k', 'label': 'GSM8K'},
  'sudoku': {'model': 'sudoku-hard', 'label': 'Sudoku (hard)'},
  'maze': {'model': 'maze-hard', 'label': 'Maze-Hard 20×20'},
}
for _t, _v in TASKS.items():
  _v['regions'] = bd.TASK_REGIONS[_t]


def configs(task):
  """Every (decoder, region, signal) of a task, in a fixed order."""
  return [(d, r, s) for d in DECODERS for r in TASKS[task]['regions'] for s in SPECS]


def settled_of(spec):
  return 'low' if spec == 'change' else bd.METRICS[spec.split(':')[0]]['settled']


REGION_LABEL = {'content': 'program (before the first EOS)', 'tail': 'tail (from the first EOS)',
                'all': 'all generated slots', 'blank': 'blank cells', 'clue': 'clue cells',
                'open': 'open cells', 'path': 'path cells', 'fixed': 'walls, start and goal'}
DECODER_LABEL = {'sample': 'η_raw', 'argmax': 'argmax'}


def signal_label(spec):
  if spec == 'change':
    return 'share of changed tokens'
  m, agg = spec.split(':')
  how = 'mean' if agg == 'mean' else ('max' if bd.METRICS[m]['settled'] == 'low' else 'min')
  label = bd.METRICS[m]['label']
  if not label[:2].isupper():  # keep acronyms (JS, TV)
    label = label[0].lower() + label[1:]
  return f'{how} {label}'


def config_label(cfg):
  d, r, s = cfg
  return f"{signal_label(s)} · {REGION_LABEL[r]} · {DECODER_LABEL[d]}"


def tau_of(spec, theta):
  """The threshold in the signal's own units: stop when x <= tau (low) or x >= tau (high)."""
  if theta is None or np.isnan(theta):
    return None
  return 10.0 ** (theta if settled_of(spec) == 'low' else -theta)


def describe(cfg, theta):
  """The rule in words."""
  d, r, s = cfg
  if theta is None or np.isnan(theta):
    return 'never stop early (the full run)'
  op = '≤' if settled_of(s) == 'low' else '≥'
  tau = tau_of(s, theta)
  unit = '' if s == 'change' else (' ' + bd.METRICS[s.split(':')[0]]['unit']).rstrip()
  t = ('0' if tau == 0 else '∞' if np.isinf(tau) else f'{tau:.3g}')
  where = REGION_LABEL[r] if r == 'all' else 'the ' + REGION_LABEL[r]
  return (f"stop after the first pass where the {signal_label(s)} over {where} is {op} {t}{unit}; "
          f"answer with the {DECODER_LABEL[d]} decode there")


def wilson(k, n, z=1.959964):
  """95% Wilson interval of a proportion k/n."""
  if n == 0:
    return (float('nan'), float('nan'))
  p = k / n
  den = 1 + z * z / n
  mid = (p + z * z / (2 * n)) / den
  half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
  return (mid - half, mid + half)


# ------------------------------------------------------------------------- settling
def settle_pass(correct):
  """(P,) settling pass s*_i in 1..N: the first pass from which correct[i] keeps its value at pass N."""
  c = np.asarray(correct, bool)
  N = c.shape[1]
  diff = c != c[:, -1:]
  last = np.where(diff.any(1), N - 1 - np.argmax(diff[:, ::-1], 1), -1)  # last pass index that differs
  return (last + 2).astype(np.int64)


def settled_matrix(sstar, N):
  """(P, N) bool: a stop after pass k + 1 is settled (k + 1 >= s*_i)."""
  return np.arange(1, N + 1)[None, :] >= np.asarray(sstar)[:, None]


# ------------------------------------------------------------------------- recordings -> signals
def recordings(task, half):
  """The finished recordings of one half, in chunk order."""
  root = DATA / TASKS[task]['model']
  runs = [p.parent for p in root.glob(f'{half}*/meta.json')
          if re.fullmatch(rf'{half}\d+_.*', p.parent.name)]
  return sorted(runs, key=lambda p: int(re.match(rf'{half}(\d+)_', p.name).group(1)))


def _compute(run, task):
  meta = json.loads((run / 'meta.json').read_text())
  keys, X, out = [], [], {}
  for dec in DECODERS:
    d = sr.load(run, dec)
    out[f'correct_{dec}'] = d['correct'].astype(np.int8)
    if d['violations'] is not None:
      out[f'violations_{dec}'] = d['violations'].astype(np.int16)
    for region in TASKS[task]['regions']:
      for spec in SPECS:
        x, settled = sr.signal(d, region, spec)
        assert settled == settled_of(spec)
        keys.append('|'.join((dec, region, spec)))
        X.append(x.astype(np.float32))
    del d
  ids = meta.get('problem_ids') or meta.get('dataset_indices') or meta.get('gsm8k_test_indices')
  return dict(keys=np.array(keys), X=np.stack(X), ids=np.array(ids, np.int64),
              finished=np.array(meta['finished']), version=np.array(CACHE_VERSION), **out)


def chunk_signals(run, task, verbose=True):
  """Signals of one recording: X (configs, P, N) float32 in the order of configs(task), ids (P,),
  correct_<decoder> (P, N), violations_<decoder> (P, N) for the grid tasks. Cached."""
  meta = json.loads((run / 'meta.json').read_text())
  path = CACHE / TASKS[task]['model'] / f'{run.name}.npz'
  if path.is_file():
    with np.load(path) as z:
      if str(z['finished']) == meta['finished'] and int(z['version']) == CACHE_VERSION:
        return {k: z[k] for k in z.files}
  if verbose:
    print(f'computing the signals of {run.relative_to(HERE) if run.is_relative_to(HERE) else run} ...', flush=True)
  res = _compute(run, task)
  expected = ['|'.join(c) for c in configs(task)]
  assert list(res['keys']) == expected
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(path, **res)
  return res


def half_data(task, half, verbose=True):
  """All finished recordings of a half, concatenated over problems, with the settling passes
  sstar_<decoder> (P,) and the lab's full run `full` (eta_raw correct at pass N)."""
  runs = recordings(task, half)
  if not runs:
    return None
  parts = [chunk_signals(r, task, verbose) for r in runs]
  metas = [json.loads((r / 'meta.json').read_text()) for r in runs]
  N = {p['X'].shape[2] for p in parts}
  assert len(N) == 1, f'{task} {half}: recordings with different N'
  out = {'task': task, 'half': half, 'runs': runs, 'metas': metas, 'N': N.pop(),
         'configs': configs(task),
         'X': np.concatenate([p['X'] for p in parts], 1),
         'ids': np.concatenate([p['ids'] for p in parts]),
         'chunk': np.concatenate([np.full(len(p['ids']), k) for k, p in enumerate(parts)])}
  for key in parts[0]:
    if key.startswith(('correct_', 'violations_')):
      out[key] = np.concatenate([p[key] for p in parts]).astype(bool if key.startswith('correct') else np.int16)
  for dec in DECODERS:
    out[f'sstar_{dec}'] = settle_pass(out[f'correct_{dec}'])
  out['P'] = len(out['ids'])
  out['full'] = out['correct_sample'][:, -1]           # the lab's run: eta_raw at pass N
  assert len(set(out['ids'].tolist())) == out['P'], 'a problem recorded twice'
  return out


def pooled(a, b):
  """A and B as one set of problems (for the random re-splits)."""
  out = {k: a[k] for k in ('task', 'N', 'configs')}
  for k in a:
    if isinstance(a[k], np.ndarray) and k not in ('chunk',):
      out[k] = np.concatenate([a[k], b[k]], 1 if k == 'X' else 0)
  out['P'] = a['P'] + b['P']
  out['half'] = np.r_[np.zeros(a['P'], int), np.ones(b['P'], int)]
  return out


# ------------------------------------------------------------------------- rules
def q_of(x, settled):
  """Score q (float64): a rule stops at the first pass with q <= theta."""
  sign = -1.0 if settled == 'high' else 1.0
  with np.errstate(divide='ignore', invalid='ignore'):
    q = sign * np.log10(x.astype(np.float64))
  return np.where(np.isnan(q), np.inf, q)


def q_config(data, c):
  return q_of(data['X'][c], settled_of(data['configs'][c][2]))


def stops(q, theta):
  """0-based pass index at which every problem stops (theta NaN: never, i.e. after pass N)."""
  P, N = q.shape
  if theta is None or np.isnan(theta):
    return np.full(P, N - 1)
  hit = q <= theta
  return np.where(hit.any(1), hit.argmax(1), N - 1)


def good_matrix(data, decoder, criterion):
  """(P, N) 0/1: what a stop after each pass counts for. 'settle': settled there (the target is a
  share of all problems); 'accuracy': correct there (the target is a share of the lab's full run's
  correct answers, as on 2026-11-19)."""
  if criterion == 'settle':
    return settled_matrix(data[f'sstar_{decoder}'], data['N'])
  return data[f'correct_{decoder}']


def need_of(data, target, criterion, mask=None):
  """The number of good stops a rule needs on the problems of `mask`."""
  if criterion == 'settle':
    return target * (data['P'] if mask is None else int(mask.sum()))
  return target * int(data['full'].sum() if mask is None else data['full'][mask].sum())


def events(q, good):
  """What an exact sweep of theta needs, for any subset of the problems. Problem i stops at its
  first record low of q (running minimum) with value <= theta. Returns its stop at the largest
  theta (its first record low; N - 1 if q is +inf throughout) with good there, and one event per
  record low, sorted by value in descending order: once theta drops below the value, the problem's
  stop moves on to its next record low (or to the last pass), which changes its good stops by dg
  and its passes by dn."""
  P, N = q.shape
  m = np.minimum.accumulate(q, axis=1)
  prev = np.empty_like(m)
  prev[:, 0] = np.inf
  prev[:, 1:] = m[:, :-1]
  ii, ss = np.nonzero(m < prev)
  g = np.asarray(good).astype(np.int64)
  first = np.full(P, N - 1, np.int64)
  if len(ii):
    vals = m[ii, ss]
    is_first = np.r_[True, ii[1:] != ii[:-1]]
    is_last = np.r_[ii[1:] != ii[:-1], True]
    nxt = np.r_[ss[1:], 0]
    nxt[is_last] = N - 1
    first[ii[is_first]] = ss[is_first]
    dg, dn = g[ii, nxt] - g[ii, ss], nxt - ss
    order = np.argsort(-vals, kind='stable')
    ev = dict(val=vals[order], prob=ii[order].astype(np.int32), dg=dg[order].astype(np.int8),
              dn=dn[order].astype(np.int32))
  else:
    ev = dict(val=np.zeros(0), prob=np.zeros(0, np.int32), dg=np.zeros(0, np.int8), dn=np.zeros(0, np.int32))
  ev.update(first=first, first_g=g[np.arange(P), first], N=N, P=P)
  return ev


def sweep(ev, mask=None):
  """Exact sweep over the problems of `mask` (bool (P,); None = all). Returns the candidate
  thresholds theta (descending; NaN last = never stop), and for each the number of good stops and
  the total number of passes over those problems. Between two candidates the stops do not change;
  a candidate is the smallest threshold of its interval."""
  if mask is None:
    g0, n0 = int(ev['first_g'].sum()), int((ev['first'] + 1).sum())
    val, dg, dn = ev['val'], ev['dg'], ev['dn']
  else:
    g0, n0 = int(ev['first_g'][mask].sum()), int((ev['first'][mask] + 1).sum())
    keep = mask[ev['prob']]
    val, dg, dn = ev['val'][keep], ev['dg'][keep], ev['dn'][keep]
  if not len(val):
    return np.array([np.nan]), np.array([g0]), np.array([n0])
  starts = np.flatnonzero(np.r_[True, val[1:] != val[:-1]])
  cg = np.r_[0, np.cumsum(dg, dtype=np.int64)]
  cn = np.r_[0, np.cumsum(dn, dtype=np.int64)]
  return (np.r_[val[starts], np.nan], np.r_[g0 + cg[starts], g0 + cg[-1]],
          np.r_[n0 + cn[starts], n0 + cn[-1]])


def best_index(ngood, npass, need):
  """Index of the fewest passes with ngood >= need; among candidates with the same outcome, the
  last one (the smallest threshold). None if no candidate qualifies."""
  ok = ngood >= need - 1e-9
  if not ok.any():
    return None
  j = int(np.flatnonzero(ok)[0])
  diff = np.flatnonzero((npass[j:] != npass[j]) | (ngood[j:] != ngood[j]))
  return j + (int(diff[0]) - 1 if len(diff) else len(npass) - 1 - j)


def config_events(data, criterion='settle'):
  """events() of every configuration of `data`, for a criterion."""
  return [events(q_config(data, c), good_matrix(data, cfg[0], criterion)) for c, cfg in enumerate(data['configs'])]


# ------------------------------------------------------------------------- selection and test
def select(data, target, criterion='settle', mask=None, cfg_events=None):
  """Per config, the threshold chosen on the problems of `mask` of `data`: DataFrame-ready list of
  dicts (theta, good stops, passes, mean NFE), and the index of the best config."""
  P = data['P'] if mask is None else int(mask.sum())
  need = need_of(data, target, criterion, mask)
  evs = cfg_events if cfg_events is not None else config_events(data, criterion)
  rows, best = [], None
  for c, cfg in enumerate(data['configs']):
    th, ng, nf = sweep(evs[c], mask)
    j = best_index(ng, nf, need)
    if j is None:
      rows.append(dict(config=cfg, theta=None, ngood=None, npass=None, feasible=False))
      continue
    r = dict(config=cfg, theta=float(th[j]), ngood=int(ng[j]), npass=int(nf[j]), feasible=True, nfe=nf[j] / P)
    rows.append(r)
    key = (r['npass'], -r['ngood'], c)
    if best is None or key < best[0]:
      best = (key, c)
  return rows, (None if best is None else best[1]), dict(P=P, need=need)


def summary(stop, sstar, ans, final, lab, N):
  """A rule's stops (passes, 1..N) on a set of problems: settling, cost, and accuracy against its
  decoder's full run (`final`, correct at pass N) and the lab's (`lab`, eta_raw at pass N)."""
  stop, sstar = np.asarray(stop), np.asarray(sstar)
  ans, final, lab = np.asarray(ans, bool), np.asarray(final, bool), np.asarray(lab, bool)
  settled = stop >= sstar
  wait = (stop - sstar)[settled]
  P = len(stop)
  return dict(P=P, n_settled=int(settled.sum()), settled=settled.mean(), early=int((~settled).sum()),
              nfe=stop.mean(), nfe_median=float(np.median(stop)), nfe_max=int(stop.max()), saving=1 - stop.mean() / N,
              wait=float(wait.mean()) if len(wait) else float('nan'),
              wait_median=float(np.median(wait)) if len(wait) else float('nan'),
              oracle=float(sstar.mean()), n_rule=int(ans.sum()), acc=ans.mean(), n_final=int(final.sum()),
              acc_final=final.mean(), n_lab=int(lab.sum()), acc_lab=lab.mean(),
              lost=int((final & ~ans).sum()), gained=int((~final & ans).sum()),
              stops=stop, sstar=sstar, settled_mask=settled, ans=ans, final=final)


def evaluate(data, cfg_index, theta, mask=None):
  """The rule (config, theta) applied to the problems of `mask`."""
  dec = data['configs'][cfg_index][0]
  sel = np.ones(data['P'], bool) if mask is None else mask
  k = stops(q_config(data, cfg_index)[sel], theta)
  corr = data[f'correct_{dec}'][sel]
  return summary(k + 1, data[f'sstar_{dec}'][sel], corr[np.arange(len(k)), k], corr[:, -1], data['full'][sel], data['N'])


def bootstrap(res, reps=10000, seed=0):
  """Bootstrap over problems: 95% intervals of the mean NFE and of the mean wait after settling
  (over the settled stops). The share settled gets a Wilson interval (wilson())."""
  rng = np.random.default_rng(seed)
  P = res['P']
  idx = rng.integers(0, P, size=(reps, P))
  n = res['stops'][idx].mean(1)
  w = np.where(res['settled_mask'], res['stops'] - res['sstar'], 0)[idx].sum(1)
  k = res['settled_mask'][idx].sum(1)
  with np.errstate(invalid='ignore', divide='ignore'):
    wait = w / k
  q = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5]))
  return dict(nfe=q(n), wait=q(wait))


# ------------------------------------------------------------------------- references
def fixed_budget(data, target, decoder='sample', mask=None):
  """The first pass s by which at least the fraction `target` of the problems have settled: stopping
  every problem after pass s stops that fraction settled."""
  st = data[f'sstar_{decoder}'] if mask is None else data[f'sstar_{decoder}'][mask]
  need = math.ceil(target * len(st) - 1e-9)
  return int(np.sort(st)[need - 1]) if need else 1


def at_pass(data, s, decoder='sample', mask=None):
  """Every problem stopped after pass s."""
  sel = np.ones(data['P'], bool) if mask is None else mask
  corr = data[f'correct_{decoder}'][sel]
  return summary(np.full(len(corr), s), data[f'sstar_{decoder}'][sel], corr[:, s - 1], corr[:, -1], data['full'][sel], data['N'])


def verifier(data, decoder='sample', mask=None):
  """Stop at the first decode with 0 violations (Sudoku, Maze: 0 exactly when correct)."""
  key = f'violations_{decoder}'
  if key not in data:
    return None
  sel = np.ones(data['P'], bool) if mask is None else mask
  hit = data[key][sel] == 0
  k = np.where(hit.any(1), hit.argmax(1), data['N'] - 1)
  corr = data[f'correct_{decoder}'][sel]
  return summary(k + 1, data[f'sstar_{decoder}'][sel], corr[np.arange(len(k)), k], corr[:, -1], data['full'][sel], data['N'])


def oracle_nfe(data, target, decoder='sample', mask=None):
  """The fewest mean NFE of any per-problem choice of stops with at least the fraction `target`
  settled: the problems allowed to stop early are those that settle last, and they stop after pass
  1; every other problem stops at its settling pass."""
  st = np.sort(data[f'sstar_{decoder}'] if mask is None else data[f'sstar_{decoder}'][mask])[::-1]
  m = len(st) - math.ceil(target * len(st) - 1e-9)
  return (m + st[m:].sum()) / len(st)


def analyze(A, B, targets=(1.0, 0.95), criterion='settle'):
  """The study for one task: for each target, every config's threshold chosen on A, tested on B,
  and the chosen rule (overall, and with each decoder only)."""
  evA = config_events(A, criterion)
  out = {}
  for target in targets:
    rows, best, info = select(A, target, criterion, cfg_events=evA)
    for c, r in enumerate(rows):
      if r['feasible']:
        r['A'] = {k: v for k, v in evaluate(A, c, r['theta']).items() if not isinstance(v, np.ndarray)}
        r['B'] = {k: v for k, v in evaluate(B, c, r['theta']).items() if not isinstance(v, np.ndarray)}
    picks = {}
    for name, dec in (('best', None), ('best_eta_raw', 'sample'), ('best_argmax', 'argmax')):
      cand = [c for c, r in enumerate(rows) if r['feasible'] and (dec is None or r['config'][0] == dec)]
      if not cand:
        continue
      c = min(cand, key=lambda c: (rows[c]['npass'], -rows[c]['ngood'], c))
      res = evaluate(B, c, rows[c]['theta'])
      picks[name] = dict(index=c, config=rows[c]['config'], theta=rows[c]['theta'], A=evaluate(A, c, rows[c]['theta']),
                         B=res, ci=bootstrap(res), settled_ci=wilson(res['n_settled'], res['P']))
    out[target] = dict(rows=rows, info=info, picks=picks, best=best)
  return out


# ------------------------------------------------------------------------- random re-splits
def resplits(data, targets=(1.0, 0.95), reps=200, seed=0, criterion='settle', verbose=True):
  """Repeat the whole procedure on random halves of `data` (A and B pooled): choose the rule on
  one half, test it on the other. Returns a list of dicts, one per split and target."""
  P, C = data['P'], len(data['configs'])
  rng = np.random.default_rng(seed)
  train = np.zeros((reps, P), bool)
  for r in range(reps):
    train[r, rng.permutation(P)[:P // 2]] = True
  # best (npass, -ngood, theta) per split, config and target, one config at a time
  best = np.full((reps, C, len(targets), 3), np.nan)
  for c in range(C):
    ev = events(q_config(data, c), good_matrix(data, data['configs'][c][0], criterion))
    for r in range(reps):
      th, ng, nf = sweep(ev, train[r])
      for t, target in enumerate(targets):
        j = best_index(ng, nf, need_of(data, target, criterion, train[r]))
        if j is not None:
          best[r, c, t] = (nf[j], -ng[j], th[j])
    if verbose and (c + 1) % 30 == 0:
      print(f'  {data["task"]}: {c + 1}/{C} configs', flush=True)
  out = []
  for r in range(reps):
    te = ~train[r]
    for t, target in enumerate(targets):
      b = best[r, :, t]
      cand = np.flatnonzero(~np.isnan(b[:, 0]))
      c = int(cand[np.lexsort((cand, b[cand, 1], b[cand, 0]))[0]])
      res = evaluate(data, c, b[c, 2], te)
      out.append(dict(split=r, target=target, config=data['configs'][c], theta=b[c, 2],
                      train_nfe=b[c, 0] / train[r].sum(),
                      **{k: v for k, v in res.items() if not isinstance(v, np.ndarray)}))
  return out
