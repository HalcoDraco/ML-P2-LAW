#!/usr/bin/env python
"""Learned detection: decision rules on per-pass probabilities, their thresholds chosen on one set of
runs, and their evaluation on another (PLAN.md §5.1-5.2, §6). Used by evaluate.py (Phase 1, step 3b)
and phase2.py.

A set of runs is a list of settings, each a (P_k, N_k) array (scores or labels); Phase 1 has one
setting, Phase 2 pools settings with different N. A run is one problem at one setting.

Firing. A rule fires on a run at the first pass s with m(s) >= lam (m a score, higher = fire; NaN and
-inf never fire; +inf is not allowed). fire_sweep gives, for every candidate lam at once, the runs
fired, sums over the fired runs of per-pass values at their firing pass, and the passes run (a run
that never fires runs to its N). The candidates are the distinct record values of the running maxima,
in descending order, each the largest lam of its interval (the most conservative), after +inf
(nothing fires).

Rules (every threshold chosen on the fitting runs, then applied unchanged):
  stop      fire on P(S): the fewest passes run with at least a target share (100%, 95%) of the runs
            stopped settled, a run that never fires counting as settled at its N (O14's criterion;
            with one N, the same choice as settle.py's exact sweep)
  give-up   fire on P(doomed): the smallest lam with at most a budget (1%, 0) of the runs that end
            correct given up
  done      fire on P(done): the smallest lam with at most a budget (1%, 0) of all runs stopped on a
            wrong answer (PLAN.md §6)
  AND       two thresholds, lam_S on P(S) and one on P(F) (give-up: P(F) >= lam_F; done:
            P(F) < lam_F), chosen together: lam_S on a grid of quantiles, the other exact; the pair
            with the fewest passes run under the budget
  policy    done and give-up at once; the first to fire decides, a tie going to the more probable
            of done and doomed
Detector thresholds: "flag when q > theta", one theta for every row or one per pass, chosen by an
exact split of the sorted scores for accuracy, balanced accuracy or the F1 of the positive class
(F1 added to detect.py's two criteria, PLAN.md §6), with optional row weights.
"""
import math

import numpy as np


# ------------------------------------------------------------------------- sets of runs
def as_list(x):
  """A set of runs as a list of 2-D arrays (one per setting)."""
  if isinstance(x, (list, tuple)):
    return [np.asarray(a) for a in x]
  return [np.asarray(x)]


class Flat:
  """Index of a set of runs: per run its N, its offset into the settings' (P_k, N_k) arrays
  flattened and concatenated, and the offset of each setting's first run."""

  def __init__(self, shapes):
    self.shapes = [tuple(int(v) for v in s) for s in shapes]
    self.P = sum(s[0] for s in self.shapes)
    self.N = np.concatenate([np.full(s[0], s[1], np.int64) for s in self.shapes]) if self.P else np.zeros(0, np.int64)
    self.base = np.r_[0, np.cumsum(self.N)[:-1]].astype(np.int64) if self.P else np.zeros(0, np.int64)
    self.run_offset = np.r_[0, np.cumsum([s[0] for s in self.shapes])[:-1]].astype(np.int64)

  def values(self, v):
    """Per-pass values (a list of (P_k, N_k) like the scores, or one array) as one flat array;
    per-run values (P,) are repeated over each run's passes."""
    if isinstance(v, (list, tuple)) or (np.ndim(v) == 2):
      parts = as_list(v)
      assert [p.shape for p in parts] == self.shapes, 'values do not match the runs'
      return np.concatenate([p.reshape(-1) for p in parts])
    v = np.asarray(v)
    assert v.shape == (self.P,), 'per-run values must have one value per run'
    return np.repeat(v, self.N)


def per_run(x):
  """Per-run values of a set (a list of (P_k,) arrays, or one) concatenated."""
  return np.concatenate([np.asarray(a).reshape(-1) for a in as_list(x)]) if isinstance(x, (list, tuple)) else np.asarray(x)


# ------------------------------------------------------------------------- firing
def fire_events(ms):
  """The record highs of the running maximum of every run: entering a record (lam <= its value)
  moves the run's firing pass to the record's pass. Returns, sorted by value in descending order:
  val, run (index over the set), s (0-based pass), prev (0-based firing pass before, -1 if the run
  had not fired), and the set's Flat index."""
  ms = as_list(ms)
  fl = Flat([m.shape for m in ms])
  vals, runs, ss, prevs = [], [], [], []
  for k, m in enumerate(ms):
    m = np.asarray(m, np.float64)
    assert not np.isposinf(m).any(), '+inf scores are not allowed'
    m = np.where(np.isnan(m), -np.inf, m)
    M = np.maximum.accumulate(m, axis=1)
    before = np.full_like(M, -np.inf)
    before[:, 1:] = M[:, :-1]
    ii, s = np.nonzero(M > before)          # in (run, pass) order: a run's records are consecutive
    if len(ii):
      last = np.r_[ii[1:] != ii[:-1], True]
      nxt = np.where(last, -1, np.r_[s[1:], -1])
    else:
      nxt = np.zeros(0, np.int64)
    vals.append(M[ii, s])
    runs.append(ii + fl.run_offset[k])
    ss.append(s)
    prevs.append(nxt)
  val, run, s, prev = (np.concatenate(a) for a in (vals, runs, ss, prevs))
  order = np.argsort(-val, kind='stable')
  return dict(val=val[order], run=run[order].astype(np.int64), s=s[order].astype(np.int64),
              prev=prev[order].astype(np.int64), flat=fl)


def fire_sweep(ev, values=None):
  """For every candidate lam (descending; +inf first, nothing fires): 'fired' runs, 'passes' run in
  all, and for each named value the sum over the fired runs of its value at the firing pass.
  values: name -> per-pass values (like the scores) or per-run values (P,)."""
  fl = ev['flat']
  run, s, prev = ev['run'], ev['s'], ev['prev']
  had = prev >= 0
  d = {'fired': (~had).astype(np.int64),
       'passes': (s + 1) - np.where(had, prev + 1, fl.N[run])}
  for name, v in (values or {}).items():
    vf = fl.values(v)
    vf = vf.astype(np.int64) if vf.dtype == bool else vf
    at = vf[fl.base[run] + s]
    d[name] = at - np.where(had, vf[fl.base[run] + np.maximum(prev, 0)], 0)
  val = ev['val']
  out = {'lam': np.r_[np.inf, val[np.flatnonzero(np.r_[True, val[1:] != val[:-1]])]] if len(val) else np.array([np.inf])}
  ends = np.r_[np.flatnonzero(val[1:] != val[:-1]) + 1, len(val)] if len(val) else np.zeros(0, np.int64)
  for name, dv in d.items():
    c = np.cumsum(dv)
    out[name] = np.r_[0, c[ends - 1]] if len(val) else np.zeros(1, dv.dtype)
  out['passes'] = out['passes'] + int(fl.N.sum())
  out['runs'] = fl.P
  return out


def fire(ms, lam):
  """A rule applied: per run (over the set) whether it fired and its firing pass (1-based; its N if
  it never fired)."""
  fired, when = [], []
  for m in as_list(ms):
    m = np.asarray(m, np.float64)
    hit = (m >= lam) & ~np.isnan(m)
    f = hit.any(1)
    fired.append(f)
    when.append(np.where(f, hit.argmax(1) + 1, m.shape[1]))
  return np.concatenate(fired), np.concatenate(when).astype(np.int64)


def at_pass(values, when):
  """Per-pass values (a list of (P_k, N_k)) at each run's pass `when` (1-based)."""
  vf = np.concatenate([np.asarray(a).reshape(-1) for a in as_list(values)])
  fl = Flat([np.shape(a) for a in as_list(values)])
  return vf[fl.base + np.asarray(when) - 1]


# ------------------------------------------------------------------------- choosing lam on a set
def _first_best(ok, key):
  """Among the candidates where ok, the first index minimizing the tuple key (a list of arrays)."""
  idx = np.flatnonzero(ok)
  if not len(idx):
    return None
  order = np.lexsort(tuple(k[idx] for k in reversed(key)) + ())
  return int(idx[order[0]])


def stop_choice(sw, target):
  """The stopping rule's candidate: settled stops = fired runs settled at the firing pass + runs that
  never fire (settled at N); the fewest passes with settled >= target * runs, then the most settled,
  then the largest lam."""
  settled = sw['settled'] + (sw['runs'] - sw['fired'])
  ok = settled >= target * sw['runs'] - 1e-9
  j = _first_best(ok, [sw['passes'], -settled, np.arange(len(ok))])
  return j, settled


def budget_choice(loss, allowed):
  """The smallest lam (the last candidate) with loss <= allowed."""
  ok = np.flatnonzero(np.asarray(loss) <= allowed + 1e-9)
  return int(ok[-1])


def stop_rule(pS, S, targets=(1.0, 0.95)):
  """lam on P(S) for each target share of the runs stopped settled. pS and S: lists like the runs."""
  sw = fire_sweep(fire_events(pS), {'settled': S})
  out = {}
  for t in targets:
    j, settled = stop_choice(sw, t)
    out[t] = dict(lam=float(sw['lam'][j]), settled=float(settled[j] / sw['runs']), nfe=float(sw['passes'][j] / sw['runs']),
                  fired=int(sw['fired'][j]))
  return out


def giveup_rule(m, ends_correct, budgets=(0.01, 0.0)):
  """lam on a score of doomed: the smallest with at most budget * (runs that end correct) of them
  given up. ends_correct: per run (P,) over the set."""
  ends_correct = np.asarray(ends_correct, bool)
  sw = fire_sweep(fire_events(m), {'lost': ends_correct, 'caught': ~ends_correct})
  n_correct = int(ends_correct.sum())
  out = {}
  for b in budgets:
    j = budget_choice(sw['lost'], math.floor(b * n_correct + 1e-9))
    out[b] = dict(lam=float(sw['lam'][j]), lost=int(sw['lost'][j]), caught=int(sw['caught'][j]),
                  nfe=float(sw['passes'][j] / sw['runs']))
  out['curve'] = dict(lam=sw['lam'], lost=sw['lost'], caught=sw['caught'], nfe=sw['passes'] / sw['runs'])
  return out


def done_rule(m, correct, budgets=(0.01, 0.0)):
  """lam on a score of done: the smallest with at most budget * (all runs) stopped on a wrong answer.
  correct: per-pass correctness (a list like the runs)."""
  wrong = [~np.asarray(c, bool) for c in as_list(correct)]
  sw = fire_sweep(fire_events(m), {'wrong': wrong})
  out = {}
  for b in budgets:
    j = budget_choice(sw['wrong'], math.floor(b * sw['runs'] + 1e-9))
    out[b] = dict(lam=float(sw['lam'][j]), wrong=int(sw['wrong'][j]), stopped=int(sw['fired'][j]),
                  nfe=float(sw['passes'][j] / sw['runs']))
  out['curve'] = dict(lam=sw['lam'], wrong=sw['wrong'], stopped=sw['fired'], nfe=sw['passes'] / sw['runs'])
  return out


def and_rule(pS, pF, kind, labels, budgets=(0.01, 0.0), n_lam=120):
  """(a) AND, for give-up (kind 'giveup': P(S) >= lam_S and P(F) >= lam_F) or done (kind 'done':
  P(S) >= lam_S and P(F) < lam_F). lam_S on a grid of quantiles of P(S), the threshold on P(F) exact
  (the budget's rule), and the pair with the fewest passes run under the budget; ties: the most
  caught (give-up) or right stops (done), then the largest lam_S. labels: ends_correct (P,) for
  give-up, the per-pass correctness for done."""
  pS_all = np.concatenate([np.asarray(a, np.float64).reshape(-1) for a in as_list(pS)])
  grid = np.unique(np.quantile(pS_all, np.linspace(0, 1, n_lam)))
  best = {b: None for b in budgets}
  for lS in grid:
    if kind == 'giveup':
      m = [np.where(np.asarray(s) >= lS, np.asarray(f, np.float64), -np.inf) for s, f in zip(as_list(pS), as_list(pF))]
      ec = np.asarray(labels, bool)
      sw = fire_sweep(fire_events(m), {'lost': ec, 'caught': ~ec})
      n_ref, loss, gain = int(ec.sum()), sw['lost'], sw['caught']
    else:
      m = [np.where(np.asarray(s) >= lS, 1.0 - np.asarray(f, np.float64), -np.inf) for s, f in zip(as_list(pS), as_list(pF))]
      corr = [np.asarray(c, bool) for c in as_list(labels)]
      sw = fire_sweep(fire_events(m), {'wrong': [~c for c in corr], 'right': corr})
      n_ref, loss, gain = sw['runs'], sw['wrong'], sw['right']
    for b in budgets:
      j = budget_choice(loss, math.floor(b * n_ref + 1e-9))
      key = (int(sw['passes'][j]), -int(gain[j]), -float(lS))
      if best[b] is None or key < best[b][0]:
        lamF = float(sw['lam'][j]) if kind == 'giveup' else 1.0 - float(sw['lam'][j])
        best[b] = (key, dict(lam_S=float(lS), lam_F=lamF, lam=float(sw['lam'][j]), loss=int(loss[j]),
                             gain=int(gain[j]), fired=int(sw['fired'][j]), nfe=float(sw['passes'][j] / sw['runs'])))
  return {b: v[1] for b, v in best.items()}


def and_scores(pS, pF, kind, lam_S):
  """The AND's single score for a chosen lam_S; the rule fires when it is >= the pair's 'lam' (give-up:
  lam = lam_F; done: lam = 1 - lam_F, i.e. P(F) <= lam_F, where the strict < of the rule is
  immaterial for continuous scores)."""
  if kind == 'giveup':
    return [np.where(np.asarray(s) >= lam_S, np.asarray(f, np.float64), -np.inf) for s, f in zip(as_list(pS), as_list(pF))]
  return [np.where(np.asarray(s) >= lam_S, 1.0 - np.asarray(f, np.float64), -np.inf) for s, f in zip(as_list(pS), as_list(pF))]


# ------------------------------------------------------------------------- applying the rules
def eval_stop(pS, lam, sstar, correct):
  """A stopping rule on a set: per run the stop pass (1-based), settled there, correct there, and
  the summary (share settled, mean NFE, passes after settling, answers lost or gained against
  pass N)."""
  fired, when = fire(pS, lam)
  sstar = per_run(sstar)
  corr = at_pass(correct, when)
  final = at_pass(correct, Flat([np.shape(a) for a in as_list(correct)]).N)
  settled = when >= sstar
  N = Flat([np.shape(a) for a in as_list(correct)]).N
  wait = (when - sstar)[settled]
  return dict(P=len(when), n_settled=int(settled.sum()), settled=float(settled.mean()), nfe=float(when.mean()),
              nfe_rel=float((when / N).mean()), wait=float(wait.mean()) if len(wait) else float('nan'),
              oracle=float(sstar.mean()), acc=float(corr.mean()), acc_final=float(final.mean()),
              lost=int((final & ~corr).sum()), gained=int((~final & corr).sum()),
              stops=when, settled_mask=settled, fired=fired)


def eval_giveup(m, lam, ends_correct, N):
  """A give-up rule on a set: caught (end wrong, given up), lost (end correct, given up), their
  precision, recall and F1 (positive: ends wrong), the passes, coverage and selective accuracy."""
  fired, when = fire(m, lam)
  ec = np.asarray(ends_correct, bool)
  F = ~ec
  N = np.asarray(N)
  caught, lost = int((fired & F).sum()), int((fired & ec).sum())
  prec = caught / fired.sum() if fired.any() else float('nan')
  rec = caught / F.sum() if F.any() else float('nan')
  covered = ~fired
  return dict(P=len(fired), n_wrong=int(F.sum()), n_correct=int(ec.sum()), n_given=int(fired.sum()),
              caught=caught, lost=lost, precision=float(prec), recall=float(rec), f1=_f1(caught, int(fired.sum()) - caught, int(F.sum()) - caught),
              pass_caught_median=float(np.median(when[fired & F])) if (fired & F).any() else float('nan'),
              nfe=float(when.mean()), saved=float(((N - when) / N).mean()),
              coverage=float(covered.mean()), acc_all=float(ec.mean()),
              sel_acc=float(ec[covered].mean()) if covered.any() else float('nan'), given=fired, give_pass=when)


def eval_done(m, lam, correct, sstar):
  """A done rule (stop and answer) on a set. A stop is right if the argmax decode is correct there.
  Stops on a wrong answer split into on its way (ends correct: accuracy lost) and doomed (ends
  wrong: no accuracy lost, but the chance to intervene). precision = right stops / stops; recall =
  right stops of the runs that end correct / runs that end correct; F1. NFE: the passes run, a run
  not stopped running to its N; and against the oracle, which stops every run that ends correct at
  its settling pass."""
  fired, when = fire(m, lam)
  N = Flat([np.shape(a) for a in as_list(correct)]).N
  corr_at = at_pass(correct, when)
  final = at_pass(correct, N)
  sstar = per_run(sstar)
  right = fired & corr_at
  wrong = fired & ~corr_at
  on_way = wrong & final                        # wrong at the stop, correct at N
  doomed = wrong & ~final
  n_end_correct = int(final.sum())
  rec_hits = int((right & final).sum())
  prec = right.sum() / fired.sum() if fired.any() else float('nan')
  rec = rec_hits / n_end_correct if n_end_correct else float('nan')
  oracle_when = np.where(final, sstar, N)
  answered_correct = np.where(fired, corr_at, final)
  return dict(P=len(fired), stopped=int(fired.sum()), right=int(right.sum()), wrong=int(wrong.sum()),
              wrong_on_its_way=int(on_way.sum()), wrong_doomed=int(doomed.sum()),
              right_ends_wrong=int((right & ~final).sum()), n_end_correct=n_end_correct,
              stopped_end_correct=int((fired & final).sum()), precision=float(prec), recall=float(rec),
              f1=float(2 * prec * rec / (prec + rec)) if fired.any() and rec and (prec + rec) > 0 else 0.0,
              pass_right_median=float(np.median(when[right])) if right.any() else float('nan'),
              nfe=float(when.mean()), nfe_stopped=float(when[fired].mean()) if fired.any() else float('nan'),
              nfe_oracle=float(oracle_when.mean()), acc=float(answered_correct.mean()), acc_final=float(final.mean()),
              fired=fired, when=when)


def eval_policy(m_done, lam_D, m_doom, lam_Y, correct, p_done=None, p_doom=None):
  """Both branches at once on a set: per run the first pass where done fires (m_done >= lam_D) or
  doomed fires (m_doom >= lam_Y); if both fire at that pass, the larger of p_done and p_doom decides
  (done on a tie; p_* default to the m_*). Outcome per run: 0 stopped as done (answer: the argmax
  decode there), 1 given up as doomed (no answer), 2 ran to N (answer at N). Returns the outcomes,
  the passes, the table outcome x (ends correct, ends wrong), the mean NFE, the coverage and the
  accuracy of the answers given."""
  p_done = m_done if p_done is None else p_done
  p_doom = m_doom if p_doom is None else p_doom
  outs, whens = [], []
  for md, my, pd_, py, c in zip(as_list(m_done), as_list(m_doom), as_list(p_done), as_list(p_doom), as_list(correct)):
    md, my = np.asarray(md, np.float64), np.asarray(my, np.float64)
    hd, hy = (md >= lam_D) & ~np.isnan(md), (my >= lam_Y) & ~np.isnan(my)
    hit = hd | hy
    f = hit.any(1)
    k = np.where(f, hit.argmax(1), md.shape[1] - 1)
    rows = np.arange(len(k))
    both = hd[rows, k] & hy[rows, k]
    doom = np.where(both, np.asarray(py, np.float64)[rows, k] > np.asarray(pd_, np.float64)[rows, k], hy[rows, k])
    outs.append(np.where(f, np.where(doom, 1, 0), 2))
    whens.append(k + 1)
  out, when = np.concatenate(outs).astype(np.int8), np.concatenate(whens).astype(np.int64)
  N = Flat([np.shape(a) for a in as_list(correct)]).N
  corr_at = at_pass(correct, when)
  final = at_pass(correct, N)
  table = np.array([[int(((out == o) & final).sum()), int(((out == o) & ~final).sum())] for o in range(3)])
  answered = out != 1
  acc_ans = corr_at[answered].mean() if answered.any() else float('nan')
  return dict(outcome=out, when=when, table=table, P=len(out), nfe=float(when.mean()), nfe_full=float(N.mean()),
              coverage=float(answered.mean()), acc_answered=float(acc_ans), acc_final=float(final.mean()),
              acc_all=float((answered & corr_at).mean()),
              done_wrong=int(((out == 0) & ~corr_at).sum()), done_wrong_on_its_way=int(((out == 0) & ~corr_at & final).sum()),
              doomed_end_correct=int(((out == 1) & final).sum()))


def _f1(tp, fp, fn):
  den = 2 * tp + fp + fn
  return float(2 * tp / den) if den > 0 else 0.0


# ------------------------------------------------------------------------- detector thresholds
def _midpoint(a, b):
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  with np.errstate(invalid='ignore'):
    mid = 0.5 * (a + b)
  mid = np.where(np.isneginf(a) & np.isfinite(b), b - 1.0, mid)
  mid = np.where(np.isposinf(b) & np.isfinite(a), a + 1.0, mid)
  return np.where(np.isneginf(a) & np.isposinf(b), 0.0, mid)


def best_splits(q, y, criterion='accuracy', w=None):
  """For each column of q (R, K) (or q (R,)): the threshold theta of "flag when q > theta" with the
  best criterion ('accuracy', 'balanced' or 'f1' of the positive class y = True) on labels y (R,) or
  (R, K), with optional row weights w like y. As detect.best_splits: the candidates leave the j
  lowest scores unflagged (j = 0..R), a split is valid between two distinct values, and ties go to
  the median of the tied splits. Returns dict(theta (K,), score (K,), tp, fp, tn, fn (K,))."""
  q = np.asarray(q, np.float64)
  one = q.ndim == 1
  if one:
    q = q[:, None]
  R, K = q.shape
  y = np.broadcast_to(np.asarray(y, bool).reshape(R, -1), (R, K))
  w = np.ones((R, K)) if w is None else np.broadcast_to(np.asarray(w, np.float64).reshape(R, -1), (R, K))
  integer = np.all(w == 1)
  o = np.argsort(q, axis=0, kind='stable')
  qs = np.take_along_axis(q, o, 0)
  ys = np.take_along_axis(y, o, 0)
  ws = np.take_along_axis(w, o, 0)
  if integer:
    ws = ws.astype(np.int64)
  zero = np.zeros((1, K), ws.dtype)
  pos_low = np.vstack([zero, np.cumsum(ws * ys, 0)])
  neg_low = np.vstack([zero, np.cumsum(ws * ~ys, 0)])
  Wp, Wn = pos_low[-1], neg_low[-1]
  tp, fn = Wp - pos_low, pos_low
  fp, tn = Wn - neg_low, neg_low
  valid = np.ones((R + 1, K), bool)
  valid[0] = qs[0] > -np.inf
  valid[1:R] = qs[:-1] < qs[1:]
  if criterion == 'accuracy':
    key = (tp + tn).astype(np.float64)
  elif criterion == 'balanced':     # an empty class's rate counts as 1, as in detect.py
    key = (tp * np.maximum(Wn, 1) + tn * np.maximum(Wp, 1)).astype(np.float64) if integer else \
        0.5 * (np.where(Wp > 0, tp / np.where(Wp > 0, Wp, 1), 1.0) + np.where(Wn > 0, tn / np.where(Wn > 0, Wn, 1), 1.0))
  elif criterion == 'f1':
    den = (2 * tp + fp + fn).astype(np.float64)
    key = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
  else:
    raise ValueError(criterion)
  key = np.where(valid, key, -np.inf)
  best = key.max(0)
  is_best = key == best[None]
  rank = np.cumsum(is_best, 0)
  j = np.argmax(rank >= ((is_best.sum(0) + 1) // 2)[None], 0)
  cols = np.arange(K)
  lo = np.where(j > 0, qs[np.maximum(j - 1, 0), cols], -np.inf)
  hi = np.where(j < R, qs[np.minimum(j, R - 1), cols], np.inf)
  theta = np.where(j == 0, -np.inf, np.where(j == R, np.inf, _midpoint(lo, hi)))
  t, f_, n_, m_ = tp[j, cols], fp[j, cols], tn[j, cols], fn[j, cols]
  if criterion == 'accuracy':
    score = (t + n_) / (Wp + Wn)
  elif criterion == 'balanced':
    score = 0.5 * (np.where(Wp > 0, t / np.where(Wp > 0, Wp, 1), 1.0) + np.where(Wn > 0, n_ / np.where(Wn > 0, Wn, 1), 1.0))
  else:
    score = key[j, cols]
  return dict(theta=theta, score=np.asarray(score, np.float64), tp=t, fp=f_, tn=n_, fn=m_)


def fit_detector(q, y, criterion, kind='constant', w=None):
  """A detector threshold chosen on (P, N) scores q of one setting (or rows R for 'constant' with
  weights): 'constant' pools every row, 'per_pass' fits each pass. y: per run (P,), or per row."""
  q = np.asarray(q, np.float64)
  if kind == 'constant':
    yy = np.asarray(y, bool)
    yy = np.repeat(yy, q.shape[1]) if (q.ndim == 2 and yy.ndim == 1) else yy.reshape(-1)
    ww = None if w is None else np.asarray(w, np.float64).reshape(-1)
    r = best_splits(q.reshape(-1), yy, criterion, ww)
    return dict(kind='constant', theta=float(r['theta'][0]), score_A=float(r['score'][0]))
  r = best_splits(q, y, criterion)
  return dict(kind='per_pass', theta=r['theta'], score_A=float(r['score'].mean()), score_A_pass=r['score'])


def detector_rates(flag, y):
  """Per pass of (P, N) flags against per-run labels y (positive = True): accuracy, balanced
  accuracy, precision, recall and F1 of the positive class, and the counts."""
  y = np.asarray(y, bool)
  npos, nneg = int(y.sum()), int((~y).sum())
  tp = (flag & y[:, None]).sum(0)
  fp = (flag & ~y[:, None]).sum(0)
  fn = npos - tp
  tn = nneg - fp
  with np.errstate(invalid='ignore', divide='ignore'):
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)
    rec = tp / npos if npos else np.full(len(tp), np.nan)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
  bacc = 0.5 * ((tp / npos if npos else 1.0) + (tn / nneg if nneg else 1.0))
  return dict(acc=(tp + tn) / (npos + nneg), bacc=bacc, precision=prec, recall=rec, f1=f1,
              tp=tp, fp=fp, tn=tn, fn=fn, P=npos + nneg, n_pos=npos)
