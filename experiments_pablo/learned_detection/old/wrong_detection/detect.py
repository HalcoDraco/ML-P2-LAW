"""Detecting wrong answers from LAW's per-pass signals: the analysis behind wrong_detection.ipynb.

The question (Pablo, 2026-11-20). In the dashboard's per-problem trajectories, the problems whose
final decode is correct and those whose final decode is wrong have clearly different median curves
on several metrics. Can a threshold on one signal, read at pass s, tell which problems the model
gets wrong? First with one threshold for every pass, then with a threshold that depends on s.

Data. The recordings of the settle-detection study (../settle_detection/, called heldout_stopping/
until 2026-11-24; read through its settle.py and its signal cache): halves A and B of each task's
evaluation set, recorded at GSM8K
N = 256, T = 0.1 and Sudoku, Maze N = 512, T = 1. Everything is fitted on A and tested on B.

Label. Problem i is wrong when the full run gets it wrong: y_i = 1 - a_i^raw(N), the eta_raw decode
at pass N (settle.half_data's 'full'). That is the answer the lab scores, and the split the
dashboard draws.

Signal. One configuration c = (decoder, region, signal) of settle.py, x_i(s) for s = 1..N, and its
score q_i(s) = +log10 x_i(s) for a metric whose low values mean settled, -log10 x_i(s) for a high
one (NaN -> +inf). A high q means unsettled.

Detector. At pass s, flag problem i as wrong when q_i(s) > theta(s):
  - constant:  theta(s) = theta, the same at every pass;
  - per pass:  theta(s) free at every pass;
  - schedule:  theta(s) = theta_1 + b phi(s), phi(s) = ln s / ln N, two parameters (the relaxing
               schedule of the stopping rules, NOTATION.md section 5, written for flagging).
Its accuracy at pass s on a set of problems S is (1/|S|) sum_{i in S} 1[flag_i(s) = y_i].

Fit on A, for a criterion: 'accuracy' (the share classified right), or 'balanced' (the mean of the
share of wrong problems flagged and the share of correct ones not flagged, which does not reward
saying "correct" to everything when wrong answers are rare).
  - constant: the theta with the best criterion over all (problem, pass) pairs of A;
  - per pass: at each pass, the theta with the best criterion on A at that pass;
  - schedule: the (theta_1, b) with the best criterion over all pairs of A (b on a grid, refined;
              theta_1 exact).
Every threshold is exact: the candidates are the splits between consecutive distinct values of A,
and a threshold sits halfway (in q) between the two values that bracket its split. Ties go to the
median of the tied splits. The configuration of each detector is the one with the best criterion
on A, averaged over passes (for the per-pass detector, with its in-sample thresholds).

Test on B: the fitted detector (configuration and thresholds) applied to B as it is.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'models.toml').is_file())  # the repo root
STUDY = HERE.parent / 'settle_detection'
sys.path.insert(0, str(STUDY))
sys.pycache_prefix = str(ROOT / '.cache' / 'pycache')

import settle as H  # noqa: E402  (halves, configurations, scores q, labels)

TASK_ORDER = ('gsm8k', 'sudoku', 'maze')
DETECTORS = ('constant', 'per_pass', 'schedule')
DETECTOR_LABEL = {'constant': 'constant threshold', 'per_pass': 'threshold per pass',
                  'schedule': 'threshold schedule (2 parameters)'}
CRITERIA = ('accuracy', 'balanced')
B_GRID = np.round(np.arange(-40, 40.01, 1.0), 6)  # decades of change of theta from pass 1 to pass N


# ------------------------------------------------------------------------- data
def load(task, verbose=False):
  """Halves A and B of a task (settle.half_data), each with 'wrong' (P,) bool added."""
  out = {}
  for h in 'AB':
    d = H.half_data(task, h, verbose=verbose)
    d['wrong'] = ~d['full']
    out[h] = d
  return out['A'], out['B']


def q_of(d, c):
  """Score q (P, N) of configuration c: high = unsettled (settle.q_config)."""
  return H.q_config(d, c)


def phi(N):
  s = np.arange(1, N + 1, dtype=np.float64)
  return np.log(s) / np.log(N)


# ------------------------------------------------------------------------- exact threshold fits
def _midpoint(a, b):
  """Threshold halfway between consecutive distinct sorted scores a < b (either may be infinite)."""
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  with np.errstate(invalid='ignore'):
    mid = 0.5 * (a + b)
  mid = np.where(np.isneginf(a) & np.isfinite(b), b - 1.0, mid)
  mid = np.where(np.isposinf(b) & np.isfinite(a), a + 1.0, mid)
  mid = np.where(np.isneginf(a) & np.isposinf(b), 0.0, mid)
  return mid


def best_splits(q, y, criterion='accuracy'):
  """For each column k of q (P, K): the threshold theta_k whose rule "flag i when q[i, k] > theta_k"
  scores best on the labels y (P,) bool (True = wrong), and its counts.

  The candidates flag the problems above a split of the sorted column: j = 0..P problems not
  flagged (the j lowest scores). A split is valid between two distinct values; j = 0 (flag all)
  needs no score of -inf, since -inf > theta never holds. Ties go to the median valid split.
  Returns dict(theta (K,), tp, tn (K,) int, score (K,) in the criterion's units)."""
  q = np.asarray(q, np.float64)
  if q.ndim == 1:
    q = q[:, None]
  P, K = q.shape
  y = np.asarray(y, bool)
  nw = int(y.sum())
  nc = P - nw
  o = np.argsort(q, axis=0, kind='stable')
  qs = np.take_along_axis(q, o, 0)
  ys = y[o]
  zero = np.zeros((1, K), np.int64)
  tn = np.vstack([zero, np.cumsum(~ys, 0)])            # correct among the j lowest: not flagged, right
  tp = nw - np.vstack([zero, np.cumsum(ys, 0)])        # wrong above the split: flagged, right
  valid = np.ones((P + 1, K), bool)
  valid[0] = qs[0] > -np.inf
  valid[1:P] = qs[:-1] < qs[1:]
  if criterion == 'accuracy':
    key = tp + tn                                       # integer, so ties are exact
  elif criterion == 'balanced':
    key = tp * max(nc, 1) + tn * max(nw, 1)             # proportional to the balanced accuracy
  else:
    raise ValueError(criterion)
  key = np.where(valid, key, -1)
  best = key.max(0)
  is_best = key == best[None]
  rank = np.cumsum(is_best, 0)
  j = np.argmax(rank >= ((is_best.sum(0) + 1) // 2)[None], 0)   # median of the tied splits
  cols = np.arange(K)
  lo = np.where(j > 0, qs[np.maximum(j - 1, 0), cols], -np.inf)
  hi = np.where(j < P, qs[np.minimum(j, P - 1), cols], np.inf)
  theta = np.where(j == 0, -np.inf, np.where(j == P, np.inf, _midpoint(lo, hi)))
  tp_b, tn_b = tp[j, cols], tn[j, cols]
  return dict(theta=theta, tp=tp_b, tn=tn_b, score=criterion_value(tp_b, tn_b, nw, nc, criterion))


def criterion_value(tp, tn, nw, nc, criterion):
  tp, tn = np.asarray(tp, np.float64), np.asarray(tn, np.float64)
  if criterion == 'accuracy':
    return (tp + tn) / (nw + nc)
  return 0.5 * ((tp / nw if nw else 1.0) + (tn / nc if nc else 1.0))


def fit_constant(q, y, criterion='accuracy'):
  """One theta for every pass: the best split of all (problem, pass) pairs pooled."""
  P, N = q.shape
  r = best_splits(q.reshape(-1), np.repeat(y, N), criterion)
  return dict(kind='constant', theta=float(r['theta'][0]), score_A=float(r['score'][0]))


def fit_per_pass(q, y, criterion='accuracy'):
  """A theta for every pass, each the best split of A at that pass."""
  r = best_splits(q, y, criterion)
  return dict(kind='per_pass', theta=r['theta'], score_A=float(r['score'].mean()), score_A_pass=r['score'])


def fit_schedule(q, y, criterion='accuracy', b_grid=B_GRID, refine=(0.25, 0.05)):
  """theta(s) = theta_1 + b phi(s): for each b, the best theta_1 is the best split of the pooled
  scores q_i(s) - b phi(s); b is chosen on the grid, then refined around the best (steps of
  0.25, then 0.05 decades). Ties in b go to the b closest to 0."""
  P, N = q.shape
  ph = phi(N)[None, :]
  yy = np.repeat(y, N)
  cache = {}

  def at(b):
    b = float(np.round(b, 6))
    if b not in cache:
      r = best_splits((q - b * ph).reshape(-1), yy, criterion)
      cache[b] = (float(r['score'][0]), float(r['theta'][0]))
    return cache[b]

  def pick(bs):
    return max(bs, key=lambda b: (at(b)[0], -abs(b)))

  b = pick(b_grid)
  step = float(b_grid[1] - b_grid[0]) if len(b_grid) > 1 else 1.0
  for fine in refine:
    b = pick(np.arange(b - step, b + step + fine / 2, fine))
    step = fine
  score, theta1 = at(b)
  return dict(kind='schedule', theta1=theta1, b=float(np.round(b, 6)), score_A=score)


def thresholds(fit, N):
  """theta(s) for s = 1..N, (N,) float64."""
  if fit['kind'] == 'constant':
    return np.full(N, fit['theta'])
  if fit['kind'] == 'per_pass':
    return np.asarray(fit['theta'], np.float64)
  return fit['theta1'] + fit['b'] * phi(N)


def fit(kind, q, y, criterion='accuracy'):
  return {'constant': fit_constant, 'per_pass': fit_per_pass, 'schedule': fit_schedule}[kind](q, y, criterion)


# ------------------------------------------------------------------------- scoring
def flags(q, theta):
  """(P, N) bool: flagged as wrong at each pass."""
  return q > np.asarray(theta, np.float64)[None, :]


def rates(flag, y):
  """Per pass (arrays of length N): accuracy, balanced accuracy, the share of wrong problems
  flagged (recall), the share of correct problems flagged (false alarms), the share of flags that
  are wrong problems (precision; NaN without flags), and the counts."""
  y = np.asarray(y, bool)
  nw, nc = int(y.sum()), int((~y).sum())
  tp = (flag & y[:, None]).sum(0)
  fp = (flag & ~y[:, None]).sum(0)
  tn = nc - fp
  with np.errstate(invalid='ignore', divide='ignore'):
    ppv = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)
  return dict(acc=(tp + tn) / (nw + nc), bacc=criterion_value(tp, tn, nw, nc, 'balanced'),
              recall=tp / nw if nw else np.full(len(tp), np.nan), false_alarm=fp / nc if nc else np.full(len(tp), np.nan),
              precision=ppv, tp=tp, fp=fp, tn=tn, fn=nw - tp, P=nw + nc, n_wrong=nw)


def auroc(q, y):
  """Per pass: the probability that a wrong problem scores higher (less settled) than a correct one,
  ties counted half (the Mann-Whitney statistic)."""
  from scipy.stats import rankdata
  y = np.asarray(y, bool)
  nw, nc = int(y.sum()), int((~y).sum())
  r = rankdata(q, axis=0, method='average')
  return (r[y].sum(0) - nw * (nw + 1) / 2) / (nw * nc)


def wilson(k, n, z=1.959964):
  return H.wilson(k, n, z)


# ------------------------------------------------------------------------- selection and test
def scan(A, criterion='accuracy', kinds=('constant', 'per_pass')):
  """Every configuration fitted on A: list of dicts (index, config, fits by kind with score_A)."""
  out = []
  for c, cfg in enumerate(A['configs']):
    q = q_of(A, c)
    out.append(dict(index=c, config=cfg, fits={k: fit(k, q, A['wrong'], criterion) for k in kinds}))
  return out


def choose(rows, kind):
  """The configuration with the best score on A for one detector; ties go to the order of configs."""
  return max(rows, key=lambda r: (r['fits'][kind]['score_A'], -r['index']))


def test(A, B, c, fitted):
  """A fitted detector of configuration c applied to A (in-sample) and to B (held out)."""
  N = A['N']
  th = thresholds(fitted, N)
  out = {}
  for name, d in (('A', A), ('B', B)):
    out[name] = rates(flags(q_of(d, c), th), d['wrong'])
  out['theta'] = th
  return out


def analyze(A, B, criterion='accuracy', schedule_top=8):
  """The study for one task and criterion. Fits the constant and per-pass detectors for every
  configuration; the schedule for the `schedule_top` configurations with the best constant or
  per-pass score on A (fitting it is about 100x costlier). Picks each detector's configuration on
  A and tests it on B. Also returns, for reference, the best per-pass threshold of B itself
  (in-sample on B) for each chosen configuration."""
  rows = scan(A, criterion)
  short = set()
  for kind in ('constant', 'per_pass'):
    short |= {r['index'] for r in sorted(rows, key=lambda r: -r['fits'][kind]['score_A'])[:schedule_top]}
  for r in rows:
    if r['index'] in short:
      r['fits']['schedule'] = fit('schedule', q_of(A, r['index']), A['wrong'], criterion)
  picks = {}
  for kind in DETECTORS:
    cand = [r for r in rows if kind in r['fits']]
    best = choose(cand, kind)
    res = test(A, B, best['index'], best['fits'][kind])
    oracle_B = best_splits(q_of(B, best['index']), B['wrong'], criterion)
    picks[kind] = dict(index=best['index'], config=best['config'], fit=best['fits'][kind],
                       A=res['A'], B=res['B'], theta=res['theta'],
                       auroc_A=auroc(q_of(A, best['index']), A['wrong']),
                       auroc_B=auroc(q_of(B, best['index']), B['wrong']),
                       oracle_B=rates(flags(q_of(B, best['index']), oracle_B['theta']), B['wrong']))
  return dict(rows=rows, picks=picks, criterion=criterion)


# ------------------------------------------------------------------------- references
def never_flag(d):
  """Say "correct" to every problem at every pass."""
  return rates(np.zeros((d['P'], d['N']), bool), d['wrong'])


def decode_check(d, decoder='sample'):
  """Flag problem i at pass s when its decode at pass s is wrong. On Sudoku and Maze this needs no
  answer key: the decode is wrong exactly when it has violations (NOTATION.md section 5, items 7
  and 8). On GSM8K it needs the reference answer, so it is an oracle there."""
  return rates(~d[f'correct_{decoder}'], d['wrong'])


def best_auroc(d, rows_idx=None):
  """Per pass, the best AUROC over configurations (in-sample: chosen at each pass on the same data)."""
  idx = range(len(d['configs'])) if rows_idx is None else rows_idx
  return np.max(np.stack([auroc(q_of(d, c), d['wrong']) for c in idx]), 0)


def bootstrap_acc(flag, y, reps=2000, seed=0, steps=None):
  """95% bootstrap interval of the per-pass accuracy, over B's problems with the detector fixed."""
  rng = np.random.default_rng(seed)
  y = np.asarray(y, bool)
  ok = (flag == y[:, None])
  if steps is not None:
    ok = ok[:, steps]
  P = ok.shape[0]
  idx = rng.integers(0, P, size=(reps, P))
  acc = ok[idx].mean(1)
  return np.percentile(acc, [2.5, 97.5], axis=0)


def mcnemar(a_ok, b_ok):
  """Exact two-sided McNemar p-value: two classifiers' right/wrong on the same problems."""
  from scipy.stats import binomtest
  a_ok, b_ok = np.asarray(a_ok, bool), np.asarray(b_ok, bool)
  n01, n10 = int((~a_ok & b_ok).sum()), int((a_ok & ~b_ok).sum())
  n = n01 + n10
  return 1.0 if n == 0 else float(binomtest(min(n01, n10), n, 0.5).pvalue)
