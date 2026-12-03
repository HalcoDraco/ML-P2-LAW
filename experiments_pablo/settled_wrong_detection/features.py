"""Pass grid, labels and signals for the settled and wrong detection study."""

import json
import math
from pathlib import Path

import numpy as np

from experiments_pablo.learned_detection.features import _quantile, _rolling, _slope, _window_answers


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
