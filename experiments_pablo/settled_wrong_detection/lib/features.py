"""Pass grid, labels and signals for the settled and wrong detection study."""

import json
import math
from pathlib import Path

import numpy as np


SLOT_NAMES = ('entropy', 'log_gap', 'surprisal', 'margin', 'js', 'tv', 'token_changed',
              'entropy_untempered')
CLOCK_NAMES = ('ln_s', 't_s', 'ln_N', 'ln_T')


def pass_grid(N):
    """One-based passes. After 8, take four equally spaced points per doubling in log space."""
    if N < 1:
        raise ValueError('a recording needs at least one pass')
    grid = list(range(1, min(N, 8) + 1))
    if N > 8:
        k = np.arange(1, math.ceil(4 * math.log2(N / 8)))
        grid.extend(np.round(8 * 2 ** (k / 4)).astype(int))
    return np.unique([*grid, N])


def labels(correct_argmax, passes):
    """W per problem and grid pass, F once per problem, from the full argmax correctness."""
    correct = np.asarray(correct_argmax, dtype=bool)
    return ~correct[:, passes - 1], ~correct[:, -1]


def slot_signals(metrics, step0, rows, s):
    """Signals at one pass, in SLOT_NAMES order, for the given rows and their generated slots.

    Slots beyond gen_len are padding. Callers mask them when using the result.
    """
    k = s - 1
    prev_top = metrics['top1_id'][rows, k - 1] if k else step0['top1_id'][rows]
    js = metrics['js_prev'][rows, k] if k else step0['js_step1'][rows]
    tv = metrics['tv_prev'][rows, k] if k else step0['tv_step1'][rows]
    logp = metrics['top1_logp'][rows, k]
    return np.stack((metrics['entropy'][rows, k], logp - metrics['top2_logp'][rows, k], -logp,
                     metrics['margin'][rows, k], js, tv, metrics['top1_id'][rows, k] != prev_top,
                     metrics['entropy_untempered'][rows, k]), axis=-1).astype(np.float32, copy=False)


def clock(t, T, passes):
    """The clock and setting for one recording, in CLOCK_NAMES order."""
    return np.column_stack((np.log(passes), t[passes - 1],
                            np.full(len(passes), math.log(len(t))),
                            np.full(len(passes), math.log(T)))).astype(np.float32)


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
    """Least-squares slope of y over the last w passes with defined values.

    Return 0 with one such pass and NaN where the current value is missing.
    """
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


def pooled_signals(metrics, step0, T, passes):
    """Causal features over all generated slots, in (problem, grid pass, feature) order."""
    top = metrics['top1_id']
    gen = metrics['gen_mask']
    p, N, _ = top.shape
    names = [f'{name}_mean' for name in SLOT_NAMES]
    names += ['entropy_max', 'entropy_p90', 'log_gap_min', 'log_gap_p10', 'surprisal_max',
              'margin_min', 'near_tie_fraction', 'js_max', 'tv_max', 'tv_zero_fraction',
              'entropy_untempered_max']
    pooled = []
    for s in passes:
        x = slot_signals(metrics, step0, slice(None), s)
        entropy, gap, surprisal, margin, js, tv, _, untempered = np.moveaxis(x, -1, 0)
        mean = x.mean(axis=1, where=gen[..., None], dtype=np.float64)
        pooled.append(np.column_stack((mean, entropy.max(axis=1, where=gen, initial=-np.inf),
                       _quantile(entropy, gen, 0.9), gap.min(axis=1, where=gen, initial=np.inf),
                       _quantile(gap, gen, 0.1), surprisal.max(axis=1, where=gen, initial=-np.inf),
                       margin.min(axis=1, where=gen, initial=np.inf), (gap < 1).mean(axis=1, where=gen),
                       js.max(axis=1, where=gen, initial=-np.inf),
                       tv.max(axis=1, where=gen, initial=-np.inf), (tv == 0).mean(axis=1, where=gen),
                       untempered.max(axis=1, where=gen, initial=-np.inf))))

    valid = gen[:, None, :]
    prev_top = np.concatenate((step0['top1_id'][:, None, :], top[:, :-1]), axis=1)
    changed_tokens = top != prev_top
    changed_answer = (changed_tokens & valid).any(axis=-1)
    s = np.arange(1, N + 1)
    since = s - np.maximum.accumulate(np.where(changed_answer, s, 0), axis=1)
    token_changes = changed_tokens.mean(axis=-1, where=valid).cumsum(axis=1)
    codes = np.empty((p, N), dtype=np.int64)
    for i in range(p):
        seen = {}
        for k, tokens in enumerate(top[i][:, gen[i]]):
            codes[i, k] = seen.setdefault(tokens.tobytes(), len(seen))
    distinct, answer_entropy = _window_answers(codes, 8)
    tv_max = metrics['tv_prev'].max(axis=-1, where=valid, initial=-np.inf)
    tv_max[:, 0] = step0['tv_step1'].max(axis=-1, where=gen, initial=-np.inf)
    ent_mean = metrics['entropy'].mean(axis=-1, where=valid, dtype=np.float64)
    names += ['answer_changed', 'ln_passes_since_answer_changed', 'fraction_since_answer_changed',
              'ln_answer_changes', 'token_changes', 'answers_last_8', 'answer_entropy_last_8',
              'max_tv_last_4', 'max_mean_entropy_last_4', 'mean_entropy_slope_last_4']
    history = np.stack((changed_answer, np.log1p(since), since / N,
                        np.log1p(changed_answer.cumsum(axis=1)), token_changes, distinct, answer_entropy,
                        _rolling(tv_max, 4, np.fmax), _rolling(ent_mean, 4, np.fmax),
                        _slope(ent_mean, 4)), axis=-1)
    times = np.broadcast_to(clock(metrics['t'], T, passes), (p, len(passes), len(CLOCK_NAMES)))
    X = np.concatenate((np.stack(pooled, axis=1), history[:, passes - 1], times), axis=-1)
    return np.array(names + list(CLOCK_NAMES)), X.astype(np.float32)


def read_rows(recording):
    """Read the first recording's feature rows and labels. Every problem has total weight one."""
    recording = Path(recording)
    meta = json.loads((recording / 'meta.json').read_text())
    passes = pass_grid(meta['steps'])
    metric_names = ('top1_id', 'top1_logp', 'top2_logp', 'entropy', 'margin', 'js_prev', 'tv_prev',
                    'entropy_untempered', 'gen_mask', 't')
    with np.load(recording / 'metrics.npz') as metrics_file, np.load(recording / 'step0.npz') as step0_file:
        metrics = {key: metrics_file[key] for key in metric_names}
        step0 = {key: step0_file[key] for key in ('top1_id', 'js_step1', 'tv_step1')}
        W, F = labels(metrics_file['correct_argmax'], passes)
    names, X = pooled_signals(metrics, step0, meta['temperature'], passes)
    ids = meta['problem_ids']
    return dict(names=names, X=X, W=W, F=F, passes=passes, ids=np.arange(len(F)) if ids is None else np.array(ids),
                weights=np.full(X.shape[:2], 1 / len(passes)), N=meta['steps'], T=meta['temperature'])


# Part 2 (PLAN_P2.md §3 point 4, §5.4). Part 1's functions above are unchanged.

# The best slot of each per-slot signal, which part 1 did not pool. With part 1's mean and worst slot, every
# signal is pooled by its mean, max and min. token_changed_max equals the history's answer_changed and several of
# these are nearly constant: kept on purpose (Pablo's uniform rule; trees ignore constant columns).
NEW_POOLS_V2 = (('entropy', 'min'), ('log_gap', 'max'), ('surprisal', 'min'), ('margin', 'max'), ('js', 'min'),
                ('tv', 'min'), ('token_changed', 'max'), ('token_changed', 'min'), ('entropy_untempered', 'min'))
NEW_SIGNAL_NAMES_V2 = tuple(f'{name}_{how}' for name, how in NEW_POOLS_V2)
# The per-slot model's input transform (PLAN_P2.md §3 point 1): ln(max(x, 0) + 1e-12), or ln(max(1 - x, 0) + 1e-12)
# for the margin, so that the tails (entropy from 1e-9 to 1.7 nats, JS from 1e-13) are not one value after a z-score.
SLOT_TRANSFORMS = {'entropy': 'log', 'log_gap': 'log', 'surprisal': 'log', 'margin': 'log_one_minus', 'js': 'log',
                   'tv': 'log', 'token_changed': 'identity', 'entropy_untempered': 'log'}
LOG_FLOOR = 1e-12


def transform_slot_signals(x):
    """Part 2's transform of per-slot signals (..., SLOT_NAMES), in float32. The recorder and the per-slot fits both
    call this function, so the per-slot model reads the same values in both."""
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    floor = np.float32(LOG_FLOOR)
    with np.errstate(invalid='ignore'):  # padded slots are NaN and stay NaN
        for k, name in enumerate(SLOT_NAMES):
            kind = SLOT_TRANSFORMS[name]
            v = x[..., k]
            if kind == 'log':
                out[..., k] = np.log(np.maximum(v, np.float32(0)) + floor)
            elif kind == 'log_one_minus':
                out[..., k] = np.log(np.maximum(np.float32(1) - v, np.float32(0)) + floor)
            else:
                out[..., k] = v
    return out


def pooled_signals_v2(metrics, step0, T, passes):
    """Part 2's 42 columns: part 1's 29 pooled and history columns unchanged, the 9 new best-slot pools, then the clock."""
    names, X = pooled_signals(metrics, step0, T, passes)
    gen = metrics['gen_mask']
    extra = np.empty((*X.shape[:2], len(NEW_POOLS_V2)), dtype=np.float32)
    for j, s in enumerate(passes):
        x = slot_signals(metrics, step0, slice(None), s)
        for c, (name, how) in enumerate(NEW_POOLS_V2):
            v = x[..., SLOT_NAMES.index(name)]
            extra[:, j, c] = (v.min(axis=1, where=gen, initial=np.inf) if how == 'min'
                              else v.max(axis=1, where=gen, initial=-np.inf))
    k = len(CLOCK_NAMES)
    names = np.array([*names[:-k], *NEW_SIGNAL_NAMES_V2, *names[-k:]])
    return names, np.concatenate((X[..., :-k], extra, X[..., -k:]), axis=-1)


def read_rows_v2(recording):
    """read_rows with part 2's 42 signals."""
    recording = Path(recording)
    meta = json.loads((recording / 'meta.json').read_text())
    passes = pass_grid(meta['steps'])
    metric_names = ('top1_id', 'top1_logp', 'top2_logp', 'entropy', 'margin', 'js_prev', 'tv_prev',
                    'entropy_untempered', 'gen_mask', 't')
    with np.load(recording / 'metrics.npz') as metrics_file, np.load(recording / 'step0.npz') as step0_file:
        metrics = {key: metrics_file[key] for key in metric_names}
        step0 = {key: step0_file[key] for key in ('top1_id', 'js_step1', 'tv_step1')}
        W, F = labels(metrics_file['correct_argmax'], passes)
    names, X = pooled_signals_v2(metrics, step0, meta['temperature'], passes)
    ids = meta['problem_ids']
    return dict(names=names, X=X, W=W, F=F, passes=passes, ids=np.arange(len(F)) if ids is None else np.array(ids),
                weights=np.full(X.shape[:2], 1 / len(passes)), N=meta['steps'], T=meta['temperature'],
                t=metrics['t'])
