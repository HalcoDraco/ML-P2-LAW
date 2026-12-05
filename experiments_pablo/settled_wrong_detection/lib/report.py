"""The tables and figures of report.ipynb, the report of stages 7 and 8.

The notebook calls setup() once, then one public function per table or figure, in the order below.
Every number is recomputed from saved outputs and checked against the files written when they were made:

- held_out_tests(): stage 8's scores of B and C (data/stage8/*.npz) with the thresholds frozen in stage 7,
  checked against data/stage8/results.json. pr_curves_on_tests() adds their precision-recall curves.
- baseline_replay(): the single-threshold baseline's replay of B and C from its cached signals, checked
  against data/baseline/results.json.
- model_scores(): the six models of stage 6 (out of fold on A, data/stage6/*/oof.npz; on B, stage 8's
  archives) and the baseline's reference signal: AUPRC with bootstrap intervals over B's problems, AUROC,
  log-loss and the overfitting on A, the class balance by pass and by the clock t, and both areas at each pass.
- product_rule_tests(): the product rule's cutoffs, chosen on A, and its replay of B and C (lib/product_rule.py),
  recomputed and checked against data/product_rule/. three_cases() then puts every row and every first stop of
  the test sets in one of the three cases (right now; wrong now and ends wrong; wrong now and ends right) for both
  combinations of the heads, and checks the first stops against both replays.

AUPRC is the area under the precision-recall curve with wrong as the positive class, the average precision of
sklearn's average_precision_score (no interpolation); a random ranking scores the share of wrong rows.
A function stops with an error when a check fails. The loaders above, the precision-recall curves, the
reference signal's rows, the recorded clocks and the three cases are cached: each is computed once per kernel.
"""

import json
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from . import baseline_rules as BR
from . import evaluate_stopping as ES
from . import product_rule as PR
from .replay_rules import first_hit, group_runs, record_highs
from .run_recordings import recordings


TASKS = ES.TASK_NAMES  # sudoku, maze, gsm8k
SPLITS = {task: ('B', 'C') if task == 'gsm8k' else ('B',) for task in TASKS}
ROUTES = {'signals': 'Signals', 'route_a_pca': 'Route A with PCA', 'route_a_full': 'Full-vector Route A',
          'route_b': 'Route B', 'combined_a': 'Combined with Route A', 'combined_b': 'Combined with Route B'}
RULES = ('done', 'doomed')
HEAD_TITLES = {'W': 'Wrong now', 'F': 'Ends wrong'}

# Chart style: slots 1-2 of the dataviz reference palette for the two test sets, ink for text,
# a muted reference line and a hairline grid. The six models take slots 3-8.
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
SPLIT_COLORS = {'B': '#2a78d6', 'C': '#eb6834'}
ROUTE_COLORS = dict(zip(ROUTES, ('#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948')))  # slots 3-8
SPLIT_STYLES = {'A': dict(color=INK2, label='A (training)'), 'B': dict(color=SPLIT_COLORS['B'], label='B (test)'),
                'C': dict(color=SPLIT_COLORS['C'], linestyle='--', label='C (extra GSM8K test)')}
MARKERS = {'Done': 'o', 'Doomed': '^'}
CHANCE = dict(color=MUTED, linestyle=':', linewidth=1)  # the score of a random ranking
TITLE_FONT = dict(size=13, weight='bold')  # a figure's title, set as its legend's title so the two never overlap
GROUP_FONT = dict(fontsize=12, fontweight='bold', color=INK)  # the title of each group of panels
PASS_TICKS = 2 ** np.arange(10)
STYLE = {
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'figure.dpi': 110,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'axes.spines.top': False, 'axes.spines.right': False, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.frameon': False, 'legend.fontsize': 9, 'text.color': INK}

# Intervals of the model ranking: 2,000 resamples of B's problems (a problem appears in every setting, so
# problems are resampled, not runs). At each pass, the areas need both classes from at least 5 problems.
REPLICATES, MIN_PROBLEMS, SEED = 2000, 5, 20261205

# The three cases of a run at a pass, and the decisions that fit them: right now (W = 0) -> done; wrong now and ends
# wrong (W = 1, F = 1) -> doomed; wrong now and ends right (W = 1, F = 0) -> continue. Two combinations of the heads
# decide doomed: the current rule, both above 1 - tau_D, and the product p(W) p(F) above theta.
TESTS = tuple((task, split) for task in TASKS for split in SPLITS[task])
CASES = ('Right now', 'Wrong now,\nends wrong', 'Wrong now,\nends right')
DECISIONS = ('Done', 'Doomed', 'Continue')
COMBINATIONS = {'and': 'Current rule (AND)', 'product': 'Product'}
COMBINATION_RULES = {'and': r'doomed when $p(W) > 1-\tau_D$ and $p(F) > 1-\tau_D$',
                     'product': r'doomed when $p(W)\,p(F) > \theta$'}
COMBINATION_STYLES = {'and': dict(color=INK, linewidth=2.4), 'product': dict(color=MUTED, linewidth=1.4)}
FALSE_POSITIVES = ((1, 0), (2, 0), (0, 1), (2, 1))  # (case, decision): done or doomed on a run in another case
CRITICAL, ZERO = '#d03b3b', '#f0efec'  # the critical status color, and the palette's neutral gray for empty cells
SEQUENTIAL = LinearSegmentedColormap.from_list(  # the reference blue ramp, steps 100 to 700
    'blue', ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']).with_extremes(bad=ZERO)
SWEEP_CHUNK = 512  # doomed cutoffs evaluated at once in doomed_sweep


# Saved outputs, recomputed and checked.

def setup():
    """Apply the chart style, then recompute the held-out tests from the saved scores and check them."""
    plt.rcParams.update(STYLE)
    results, _ = held_out_tests()
    print(f'{len(results)} held-out tests recomputed from the saved scores; all match data/stage8/results.json.')


@cache
def stage7_thresholds():
    """Stage 7's data/stage7/thresholds.json: per task, the chosen routes, cutoffs and the replay of A."""
    return json.loads(ES.THRESHOLDS.read_text())


@cache
def held_out_tests():
    """Stage 8's summaries and ROC curves, keyed by (task, split), recomputed from the saved scores with the
    frozen thresholds. Stops if they were scored with other thresholds or differ from results.json."""
    frozen = stage7_thresholds()
    threshold_hash = ES.sha256(ES.THRESHOLDS)
    saved = json.loads((ES.TEST / 'results.json').read_text())
    if saved['stage7_sha256'] != threshold_hash:
        raise ValueError('data/stage8/results.json was not scored with the frozen thresholds')
    results, curves = {}, {}
    for task in TASKS:
        cv = json.loads((ES.REFITS / task / 'cv.json').read_text())
        for split in SPLITS[task]:
            summary, curves[task, split] = ES.summarize_split(ES.TEST / f'{task}_{split}.npz', frozen[task], cv,
                                                              threshold_hash)
            results[task, split] = json.loads(json.dumps(summary))
            if results[task, split] != saved['tasks'][task][split]:
                raise ValueError(f'{task} {split}: recomputed results differ from data/stage8/results.json')
    return results, curves


def pr_curve(y, z, weight):
    """Recall, precision and AUPRC of the scores z, wrong (y) being the positive class. The curve drops the
    points a plot does not show; the area uses every distinct score."""
    precision, recall, _ = precision_recall_curve(y, z, sample_weight=weight, drop_intermediate=True)
    return recall, precision, average_precision_score(y, z, sample_weight=weight)


@cache
def pr_curves_on_tests():
    """The selected heads' precision-recall curves on every test set, keyed by (task, split, head): recall,
    precision, and the AUPRC, chance level and the frozen cutoffs' operating points (recall, precision). Stops if
    a cutoff's recall differs from its true positive rate on the ROC curves."""
    frozen = stage7_thresholds()
    _, roc = held_out_tests()
    curves = {}
    for task, split in roc:
        with np.load(ES.TEST / f'{task}_{split}.npz', allow_pickle=False) as data:
            y, weight = data['y'].astype(bool), data['weight']
            z = ES.selected_logits(data['logits'], data['routes'].tolist(), frozen[task]['selected'])
        cuts = [np.inf if c is None else c for c in frozen[task]['score_cutoffs']]
        for h, head in enumerate(ES.HEADS):
            yh, zh = y[:, h], z[:, h]
            recall, precision, area = pr_curve(yh, zh, weight)
            # As on the ROC curves: wrong is predicted above the doomed cutoff, and above the done cutoff for W.
            flags = {'Doomed': zh > cuts[1]} | ({'Done': zh >= -cuts[0]} if head == 'W' else {})
            points = {}
            for rule, flag in flags.items():
                tpr = np.average(flag[yh], weights=weight[yh])
                if not np.isclose(tpr, roc[task, split][head][2]['operating_points'][rule][1]):
                    raise ValueError(f'{task} {split} {head}: the {rule} cutoff differs from the ROC curves')
                if flag.any():
                    points[rule] = (tpr, np.average(yh[flag], weights=weight[flag]))
            curves[task, split, head] = recall, precision, dict(auprc=area, chance=np.average(yh, weights=weight),
                                                                operating_points=points)
    return curves


@cache
def baseline_replay():
    """The baseline's frozen choices, and its replay of B and C recomputed from the cached signals. Stops if
    data/baseline/results.json was scored with other choices or differs from the replay."""
    base_choices = json.loads(BR.CHOICES.read_text())
    base_saved = json.loads(BR.RESULTS.read_text())
    if base_saved['choices_sha256'] != BR.sha256(BR.CHOICES):
        raise ValueError('data/baseline/results.json was not scored with the frozen choices')
    base = json.loads(json.dumps(BR.test_frozen(recordings(), base_choices)))
    if base != base_saved['tasks']:
        raise ValueError('the recomputed baseline differs from data/baseline/results.json')
    return base_choices, base


@cache
def signal_rows(task, split, head):
    """Scores, labels, run weights, problems and passes of the head's reference signal (the best of 15 on A by
    AUROC, frozen in data/baseline/choices.json) on a split's rows, in the order of the heads' rows."""
    base_choices, _ = baseline_replay()
    k = BR.SPECS.index(base_choices[task]['roc'][head]['signal'])
    parts = []
    for run in (r for r in recordings() if r.task == task and BR.held_out(r) == split):
        signals = BR.recording_signals(run)
        W, G = signals['W'], signals['W'].shape[1]
        parts.append((BR.scores(signals)[k].ravel(), (W if head == 'W' else np.repeat(W[:, -1:], G, axis=1)).ravel(),
                      np.full(W.size, 1 / G), np.repeat(signals['ids'], G), np.tile(signals['passes'], len(W))))
    return [np.concatenate(part) for part in zip(*parts)]


def signal_roc(task, split, head):
    """ROC of the head's reference signal, with the heads' rows and run weights."""
    q, y, weight, _, _ = signal_rows(task, split, head)
    fpr, tpr, _ = roc_curve(y, q, sample_weight=weight)
    return fpr, tpr, auc(fpr, tpr)


@cache
def signal_rocs_on_tests():
    """signal_roc on every test set, for both heads, keyed by (task, split, head)."""
    results, _ = held_out_tests()
    return {(task, split, head): signal_roc(task, split, head) for task, split in results for head in ES.HEADS}


def signal_pr(task, split, head):
    """Precision-recall curve (recall, precision, AUPRC) of the head's reference signal, with the heads' rows and
    run weights."""
    q, y, weight, _, _ = signal_rows(task, split, head)
    return pr_curve(y, q, weight)


@cache
def signal_prs_on_tests():
    """signal_pr on every test set, for both heads, keyed by (task, split, head)."""
    results, _ = held_out_tests()
    return {(task, split, head): signal_pr(task, split, head) for task, split in results for head in ES.HEADS}


def saved_rows(path):
    """Labels (row, head), run weights, logits (row, route, head) and the index of stage 6's or stage 8's rows."""
    with np.load(path, allow_pickle=False) as data:
        y = data['y'] if 'y' in data.files else np.column_stack([data[head] for head in ES.HEADS])
        return dict(y=y.astype(bool), weight=data['weight'], z=data['logits'], s=data['pass_s'],
                    problem=data['problem_id'], recording=data['recording'], names=data['recordings'].tolist(),
                    routes=data['routes'].tolist(), fold=data['fold'] if 'fold' in data.files else None)


@cache
def recorded_clock(task, name):
    """The clock t of every pass of a first recording, as recorded with it and read by the models (t_s)."""
    run = next(r for r in recordings() if r.task == task and r.name == name)
    with np.load(run.first / 'metrics.npz', allow_pickle=False) as data:
        return data['t']


def clock_of_rows(task, rows):
    """The clock t of each row of saved_rows."""
    t = np.full(len(rows['s']), np.nan)
    for k, name in enumerate(rows['names']):
        at = rows['recording'] == k
        t[at] = recorded_clock(task, name)[rows['s'][at] - 1]
    return t


def share_by_clock(y, t, recording, problem, s):
    """The share of wrong runs at each value of the clock, from t = 1 (the first pass) down: every run counts
    once, with its label at its last grid pass at or before that time. Returns the clock values and the shares."""
    order = np.lexsort((s, problem, recording))
    y, t = y[order].astype(float), t[order]
    first = np.r_[True, (np.diff(recording[order]) != 0) | (np.diff(problem[order]) != 0)]
    if not (np.all(t[first] == 1) and np.all(np.diff(t)[~first[1:]] < 0)):
        raise ValueError('every run must start at t = 1, and t must fall from one grid pass to the next')
    change = np.where(first, y, y - np.r_[0.0, y[:-1]])  # a run's label at its first pass, then each change
    clock, at = np.unique(-t, return_inverse=True)
    return -clock, np.cumsum(np.bincount(at, weights=change)) / first.sum()


def losses(selected, fold_weights, saved):
    """A model's log-loss: cross-validated on A (stage 6's criterion) and on B (stage 8), with its training loss
    and its overfitting on A, the held-out minus the training loss of each fold, averaged over the folds like
    the cross-validated loss. Stops if the folds' held-out losses do not average to the saved one."""
    train, held_out = np.array(selected['train']), np.array(selected['held_out'])
    if not np.isclose(np.average(held_out, weights=fold_weights), saved['cv_A']):
        raise ValueError("the folds' held-out losses do not average to the cross-validated loss")
    return dict(cv_A=saved['cv_A'], B=saved['test'], train_A=np.average(train, weights=fold_weights),
                overfit=np.average(held_out - train, weights=fold_weights))


def pair_matrix(y, z, weight, group, problems):
    """C[p, q]: the weight of the pairs (wrong row of problem p, right row of problem q) that z puts in order,
    a tie counting half; and each problem's weight of wrong and of right rows."""
    y = y.astype(bool)
    neg = np.flatnonzero(~y)
    neg = neg[np.lexsort((z[neg], group[neg]))]
    bounds = np.searchsorted(group[neg], np.arange(problems + 1))
    zp, wp, gp = z[y], weight[y], group[y]
    C = np.zeros((problems, problems))
    for q in np.flatnonzero(np.diff(bounds)):
        rows = neg[bounds[q]:bounds[q + 1]]
        cum = np.concatenate(([0.0], np.cumsum(weight[rows])))
        below = 0.5 * (cum[np.searchsorted(z[rows], zp, 'left')] + cum[np.searchsorted(z[rows], zp, 'right')])
        C[:, q] = np.bincount(gp, weights=wp * below, minlength=problems)
    return C, np.bincount(gp, weights=wp, minlength=problems), np.bincount(group[~y], weights=weight[~y],
                                                                             minlength=problems)


def auroc(C, pos, neg, draws=None):
    """The AUROC, or one per resample (draws[r, p]: how often resample r draws problem p).
    A resample without both classes gives NaN."""
    if draws is None:
        return C.sum() / (pos.sum() * neg.sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        return ((draws @ C) * draws).sum(axis=1) / ((draws @ pos) * (draws @ neg))


def precision_sums(y, z, weight, group, problems):
    """wrong[p, k] and every[p, k]: the weight of problem p's wrong rows, and of all its rows, scoring at least
    the k-th highest score held by a wrong row (tied rows together). Any resample of problems sums them into its
    precision-recall curve."""
    order = np.argsort(z, kind='mergesort')[::-1]
    z, y, weight, group = z[order], y[order].astype(bool), weight[order], group[order]
    ends = np.r_[np.flatnonzero(np.diff(z)), len(z) - 1]  # the last row of each block of tied scores
    block = np.searchsorted(ends, np.arange(len(z)))
    hits = np.flatnonzero(np.bincount(block, weights=y, minlength=len(ends)) > 0)  # blocks with a wrong row
    kept = block <= hits[-1]
    column = np.searchsorted(hits, block[kept])  # the first block with a wrong row at or after each row
    wrong, every = np.zeros((problems, len(hits))), np.zeros((problems, len(hits)))
    np.add.at(wrong, (group[kept], column), (weight * y)[kept])
    np.add.at(every, (group[kept], column), weight[kept])
    return np.cumsum(wrong, axis=1), np.cumsum(every, axis=1)


def average_precision(wrong, every):
    """The precision at each wrong row's score, averaged over the wrong rows (along the last axis)."""
    with np.errstate(invalid='ignore', divide='ignore'):
        precision = np.where(every > 0, wrong / every, 0.0)
        return np.sum(np.diff(wrong, prepend=0, axis=-1) * precision, axis=-1) / wrong[..., -1]


def auprc(wrong, every, draws=None, chunk=250):
    """The AUPRC (sklearn's average_precision_score) from precision_sums, or one per resample (draws[r, p]: how
    often resample r draws problem p). A resample without wrong rows gives NaN."""
    if draws is None:
        return average_precision(wrong.sum(axis=0), every.sum(axis=0))
    return np.concatenate([average_precision(d @ wrong, d @ every)
                           for d in np.array_split(draws, -(-len(draws) // chunk))])


@cache
def model_scores():
    """For each (task, head): every model of stage 6 and the reference signal on the same rows of B, with AUPRC,
    its 95% interval and paired difference against the chosen model, and AUROC; both areas on A, out of fold;
    log-loss, the overfitting on A, and the 95% interval of each model's change in log-loss from A to B minus the
    chosen model's; the class balance by pass and by the clock; both areas at each pass.
    Stops if the rows or areas differ from the curves above, or a tree model chose another shape than the
    report says."""
    frozen = stage7_thresholds()
    results, _ = held_out_tests()
    base_choices, _ = baseline_replay()
    signal_rocs, signal_prs, prs = signal_rocs_on_tests(), signal_prs_on_tests(), pr_curves_on_tests()
    rng = np.random.default_rng(SEED)
    models = {}
    for task in TASKS:
        cv = json.loads((ES.REFITS / task / 'cv.json').read_text())
        splits = {'A': saved_rows(ES.REFITS / task / 'oof.npz')}
        splits |= {split: saved_rows(ES.TEST / f'{task}_{split}.npz') for split in SPLITS[task]}
        A, B = splits['A'], splits['B']
        if A['routes'] != list(ROUTES) or B['routes'] != list(ROUTES):
            raise ValueError(f'{task}: the saved routes are not the six of stage 6')
        for rows in splits.values():
            rows['t'] = clock_of_rows(task, rows)
        fold_weights = [A['weight'][A['fold'] == f].sum() for f in np.unique(A['fold'])]
        ids, group = np.unique(B['problem'], return_inverse=True)
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=REPLICATES).astype(float)
        passes = np.unique(B['s'])
        for h, head in enumerate(ES.HEADS):
            y, chosen = B['y'][:, h], frozen[task]['selected'][head]
            q, y_signal, weight_signal, problem_signal, s_signal = signal_rows(task, 'B', head)
            if not (np.array_equal(y_signal, y) and np.array_equal(problem_signal, B['problem'])
                    and np.array_equal(s_signal, B['s']) and np.allclose(weight_signal, B['weight'])):
                raise ValueError(f"{task} {head}: the reference signal's rows differ from the heads' rows")
            q_A, y_A, weight_A, _, _ = signal_rows(task, 'A', head)
            scores = {route: B['z'][:, r, h] for r, route in enumerate(ROUTES)} | {'signal': q}
            sums = {key: precision_sums(y, z, B['weight'], group, len(ids)) for key, z in scores.items()}
            resampled = {key: auprc(*s, draws) for key, s in sums.items()}
            m = dict(chosen=chosen, passes=passes,
                     auprc_B={key: auprc(*s) for key, s in sums.items()},
                     interval={key: np.percentile(r, [2.5, 97.5]) for key, r in resampled.items()},
                     against={key: np.percentile(r - resampled[chosen], [2.5, 97.5]) for key, r in resampled.items()},
                     auprc_A={route: average_precision_score(A['y'][:, h], A['z'][:, r, h], sample_weight=A['weight'])
                              for r, route in enumerate(ROUTES)}
                             | {'signal': average_precision_score(y_A, q_A, sample_weight=weight_A)},
                     auroc_B={key: roc_auc_score(y, z, sample_weight=B['weight']) for key, z in scores.items()},
                     auroc_A={route: roc_auc_score(A['y'][:, h], A['z'][:, r, h], sample_weight=A['weight'])
                              for r, route in enumerate(ROUTES)} | {'signal': base_choices[task]['roc'][head]['auroc_A']},
                     loss={route: losses(cv['routes'][route][head]['selected'], fold_weights,
                                         results[task, 'B']['loss'][head][route]) for route in ROUTES},
                     params={route: cv['routes'][route][head]['selected']['params'] for route in ROUTES})
            if not all(np.isclose(m['auprc_B'][key], average_precision_score(y, z, sample_weight=B['weight']))
                       for key, z in scores.items()):
                raise ValueError(f"{task} {head}: the AUPRCs on B differ from sklearn's")
            # The log-loss on B under the same resamples, A's held fixed: the 95% interval of each model's change
            # from A to B minus the chosen model's.
            runs = draws @ np.bincount(group, weights=B['weight'], minlength=len(ids))
            loss_B = {}
            for route in ROUTES:
                per_problem = np.bincount(group, weights=B['weight'] * np.logaddexp(0, np.where(y, -scores[route],
                                                                                                scores[route])),
                                          minlength=len(ids))
                if not np.isclose(per_problem.sum() / B['weight'].sum(), m['loss'][route]['B']):
                    raise ValueError(f'{task} {head} {route}: the log-loss on B differs from results.json')
                loss_B[route] = draws @ per_problem / runs
            m['change_against'] = {route: np.percentile(loss_B[route] - loss_B[chosen] - m['loss'][route]['cv_A']
                                                        + m['loss'][chosen]['cv_A'], [2.5, 97.5]) for route in ROUTES}
            if not (np.isclose(m['auroc_B'][chosen], results[task, 'B']['heads'][head]['auroc'])
                    and np.isclose(m['auroc_B']['signal'], signal_rocs[task, 'B', head][2])
                    and np.isclose(m['auprc_B'][chosen], prs[task, 'B', head][2]['auprc'])
                    and np.isclose(m['auprc_B']['signal'], signal_prs[task, 'B', head][2])
                    and np.isclose(roc_auc_score(y_A, q_A, sample_weight=weight_A), m['auroc_A']['signal'])):
                raise ValueError(f'{task} {head}: the areas differ from the curves above or from the choice on A')

            # Class balance: at each pass, one row per run, pooling the settings still going at that pass; and along
            # the clock, where every run counts at every time.
            balance = {split: np.array([rows['y'][rows['s'] == s, h].mean() for s in passes])
                       for split, rows in splits.items()}
            by_clock = {split: share_by_clock(rows['y'][:, h], rows['t'], rows['recording'], rows['problem'],
                                              rows['s']) for split, rows in splits.items()}
            # Both areas at each pass, with the same rows; the chosen model's 95% band from the same resamples.
            per_pass = {area: {key: np.full(len(passes), np.nan) for key in scores} for area in ('auprc', 'auroc')}
            band = {area: np.full((len(passes), 2), np.nan) for area in ('auprc', 'auroc')}
            for i, s in enumerate(passes):
                rows = np.flatnonzero(B['s'] == s)
                ys, gs, ones = y[rows], group[rows], np.ones(len(rows))
                if min(len(np.unique(gs[ys])), len(np.unique(gs[~ys]))) < MIN_PROBLEMS:
                    continue
                for key, z in scores.items():
                    per_pass['auprc'][key][i] = average_precision_score(ys, z[rows])
                    per_pass['auroc'][key][i] = roc_auc_score(ys, z[rows])
                z = scores[chosen][rows]  # resamples without both classes give NaN and are skipped
                band['auprc'][i] = np.nanpercentile(auprc(*precision_sums(ys, z, ones, gs, len(ids)), draws), [2.5, 97.5])
                band['auroc'][i] = np.nanpercentile(auroc(*pair_matrix(ys, z, ones, gs, len(ids)), draws), [2.5, 97.5])
            m.update(balance=balance, by_clock=by_clock, per_pass=per_pass, band=band,
                     overall={'A': np.average(A['y'][:, h], weights=A['weight']),
                              'B': np.average(y, weights=B['weight'])})
            models[task, head] = m
        for split in splits:  # at the end of the clock, every run is at its last pass, where W is F
            if not np.isclose(models[task, 'W']['by_clock'][split][1][-1], models[task, 'F']['by_clock'][split][1][-1]):
                raise ValueError(f'{task} {split}: W at the end of the clock differs from F')
    shapes = {(p['max_leaf_nodes'], p['min_samples_leaf'], p['l2_regularization'])
              for m in models.values() for p in m['params'].values() if 'max_iter' in p}
    if shapes != {(4, 400, 1.0)}:
        raise ValueError(f'the tree models chose other shapes than the text above says: {shapes}')
    return models


@cache
def product_rule_tests():
    """The product rule's cutoffs chosen on A, and its replay of B and C, both recomputed. Stops if they differ from
    data/product_rule/, or if that was made from other heads or thresholds than stages 6, 7 and 8's."""
    choice, saved = json.loads(PR.THRESHOLD.read_text()), json.loads(PR.RESULTS.read_text())
    if choice['stage7_sha256'] != ES.sha256(ES.THRESHOLDS) or saved['threshold_sha256'] != ES.sha256(PR.THRESHOLD):
        raise ValueError('data/product_rule/ was not made from the frozen heads and thresholds')
    if json.loads(json.dumps(PR.choice_on_A())) != choice:
        raise ValueError('the product threshold recomputed on A differs from data/product_rule/threshold.json')
    if json.loads(json.dumps(PR.test_on_held_out(choice))) != saved:
        raise ValueError('the replay of B and C differs from data/product_rule/results.json')
    return choice, saved


def case_of(wrong, ends_wrong):
    """The case of a run at a pass: 0 right now, 1 wrong now and ends wrong, 2 wrong now and ends right."""
    return np.where(~wrong, 0, np.where(ends_wrong, 1, 2))


def first_stops(grids, done_cut, doomed_cut):
    """Runs by case at their first stop (rows) and first decision (columns: done, doomed, and never stopped, whose
    case is read at N, where W = F). The first stop follows replay_rules.replay: done wins a simultaneous hit."""
    matrix = np.zeros((3, 3), dtype=int)
    for grid in grids:
        done, doomed = first_hit(grid.done_scores, done_cut), first_hit(grid.doomed_scores, doomed_cut)
        last = len(grid.passes) - 1
        stop = np.minimum(np.minimum(done, doomed), last)
        decision = np.where((done <= doomed) & (done <= last), 0, np.where(doomed < done, 1, 2))
        np.add.at(matrix, (case_of(grid.wrong[np.arange(grid.runs), stop], grid.ends_wrong), decision), 1)
    return matrix


def doomed_sweep(grids, done_cut):
    """Correct and false doomed flags at the first stop, summed over the settings, for every doomed cutoff at which a
    run's first doomed hit can move, from the strictest (none fires) down; the done cutoff is held fixed."""
    cuts = np.unique(np.concatenate([grid.doomed_scores[record_highs(grid.doomed_scores)] for grid in grids]))
    cuts = np.r_[np.inf, np.nextafter(cuts[::-1], -np.inf)]
    correct, false = np.zeros(len(cuts), dtype=int), np.zeros(len(cuts), dtype=int)
    for grid in grids:
        done = first_hit(grid.done_scores, done_cut)[:, None]
        peak = np.maximum.accumulate(grid.doomed_scores, axis=1)[:, :, None]  # the first hit of peak is the first hit
        doomed_case = grid.wrong & grid.ends_wrong[:, None]
        runs = np.arange(grid.runs)[:, None]
        for chunk in range(0, len(cuts), SWEEP_CHUNK):
            hits = peak > cuts[chunk:chunk + SWEEP_CHUNK]
            flag = np.where(hits.any(axis=1), hits.argmax(axis=1), len(grid.passes))  # (run, cutoff)
            fires, right = flag < done, doomed_case[runs, np.minimum(flag, len(grid.passes) - 1)]
            correct[chunk:chunk + SWEEP_CHUNK] += (fires & right).sum(axis=0)
            false[chunk:chunk + SWEEP_CHUNK] += (fires & ~right).sum(axis=0)
    return cuts, correct, false


@cache
def three_cases():
    """For each test set and combination of the heads: the decision at each grid pass by case (run-weighted, in
    runs), the first decision by case (runs), the doomed flags at the first stop as the doomed cutoff varies, and how
    each combination's score ranks the rows that are wrong now and end wrong (AUPRC with a bootstrap over problems,
    AUROC). Stops if the first stops differ from stage 8's replay (current rule) or data/product_rule/ (product)."""
    frozen = stage7_thresholds()
    results, _ = held_out_tests()
    choice, product_saved = product_rule_tests()
    rng = np.random.default_rng(SEED)
    cases = {}
    for task, split in TESTS:
        index, y, z, weight = PR.load(ES.TEST / f'{task}_{split}.npz', frozen[task]['selected'])
        done_cut, and_cut = PR.cutoffs(frozen[task])
        product_cut = PR.cutoffs(choice['tasks'][task])[1]
        combinations = {'and': (z.min(axis=1), and_cut, list(group_runs(index, y, z, weight)),
                                results[task, split]['settings']),
                        'product': (PR.log_product(z), product_cut, list(PR.product_grids(index, y, z, weight)),
                                    product_saved['tasks'][task][split]['settings'])}
        case = case_of(y[:, 0], y[:, 1])
        doomed_rows = case == 1
        ids, group = np.unique(index['problem_id'], return_inverse=True)
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=REPLICATES).astype(float)
        c = dict(runs=sum(s['runs'] for s in results[task, split]['settings']), per_pass={}, first_stop={}, sweep={},
                 point={}, auprc={}, auroc={}, resampled={}, chance=np.average(doomed_rows, weights=weight),
                 shares=np.bincount(case, weights=weight, minlength=3) / weight.sum(),
                 cutoffs={'done': done_cut, 'and': and_cut, 'product': product_cut})
        for key, (score, doomed_cut, grids, settings) in combinations.items():
            decision = np.where(-z[:, 0] > done_cut, 0, np.where(score > doomed_cut, 1, 2))
            c['per_pass'][key] = np.zeros((3, 3))
            np.add.at(c['per_pass'][key], (case, decision), weight)
            first = c['first_stop'][key] = first_stops(grids, done_cut, doomed_cut)
            replayed = {rule: (sum(s[rule]['flags'] for s in settings), sum(s[rule]['false_positives'] for s in settings))
                        for rule in RULES}
            if (replayed != {'done': (first[:, 0].sum(), first[1:, 0].sum()),
                             'doomed': (first[:, 1].sum(), first[0, 1] + first[2, 1])} or first.sum() != c['runs']
                    or first[2, 2] != 0):
                raise ValueError(f'{task} {split} {key}: the first stops differ from the saved replay')
            cuts, correct, false = doomed_sweep(grids, done_cut)
            at = np.flatnonzero(cuts >= doomed_cut)[-1]  # the sweep's cutoff that fires exactly where the frozen one does
            if (correct[at], false[at]) != (first[1, 1], first[0, 1] + first[2, 1]):
                raise ValueError(f'{task} {split} {key}: the sweep differs from the replay at the frozen cutoff')
            c['sweep'][key], c['point'][key] = (false, correct), (false[at], correct[at])
            sums = precision_sums(doomed_rows, score, weight, group, len(ids))
            c['auprc'][key], c['resampled'][key] = auprc(*sums), auprc(*sums, draws)
            c['auroc'][key] = roc_auc_score(doomed_rows, score, sample_weight=weight)
            if not np.isclose(c['auprc'][key], average_precision_score(doomed_rows, score, sample_weight=weight)):
                raise ValueError(f"{task} {split} {key}: the AUPRC differs from sklearn's")
        if not np.allclose(c['per_pass']['and'][:, 0], c['per_pass']['product'][:, 0]):
            raise ValueError(f'{task} {split}: the two combinations should share the done decision at each pass')
        c['ends_wrong'] = sum(grid.ends_wrong.sum() for grid in combinations['and'][2])
        c['difference'] = np.percentile(c['resampled']['product'] - c['resampled']['and'], [2.5, 97.5])
        cases[task, split] = c
    return cases


# Helpers of the tables and figures.

def table(header, rows, align=None):
    """A Markdown table. align has one letter per column, l or r; by default only the first is left-aligned."""
    align = align or 'l' + 'r' * (len(header) - 1)
    lines = [header, ['---' if a == 'l' else '---:' for a in align], *rows]
    return '\n'.join('| ' + ' | '.join(str(cell) for cell in line) + ' |' for line in lines)


def within_limit(setting, rule):
    """At most 1% false positives for the rule in this setting, as in the stage 7 search."""
    return setting[rule]['false_positives'] <= setting['runs'] // 100


def totals(settings):
    """A test set's first-stop counts, summed over its settings."""
    total = {key: sum(s[key] for s in settings)
             for key in ('runs', 'budgeted_passes', 'passes_saved', 'full_correct', 'replay_correct')}
    total.update({f'{rule}_{key}': sum(s[rule][key] for s in settings)
                  for rule in RULES for key in ('flags', 'false_positives')})
    total['meeting'] = sum(all(within_limit(s, rule) for rule in RULES) for s in settings)
    return total


def tuned(route, params):
    """The setting tuned on A, in words."""
    if 'C' in params:
        return f"C = {params['C']:g}" + (' (fixed)' if route in ('route_a_pca', 'route_b') else '')
    return f"{params['max_iter']} trees"


def flags(setting, rule):
    """Flags (false positives), with the false positives in bold above the 1% limit."""
    false = setting[rule]['false_positives']
    return f"{setting[rule]['flags']} ({false if within_limit(setting, rule) else f'**{false}**'})"


def pass_axis(ax):
    """A log2 axis of passes, ticked at powers of 2."""
    ax.set_xscale('log', base=2)
    ax.set_xticks(PASS_TICKS, labels=[str(t) for t in PASS_TICKS])
    ax.minorticks_off()


def clock_axis(ax):
    """A linear axis of the clock, running like the passes: from t = 1 on the left to t = 0 on the right."""
    ax.set_xlim(1.03, -0.03)
    ax.set_xticks([1, 0.75, 0.5, 0.25, 0], labels=['1', '0.75', '0.5', '0.25', '0'])


def two_groups(titles, figsize):
    """A figure of two groups of panels side by side, each with one panel per task (rows) and head (columns),
    titled and separated by a vertical rule. Returns the figure, the two groups and their axes."""
    fig = plt.figure(figsize=figsize, layout='constrained')
    groups = fig.subfigures(1, 2, wspace=0.03)
    axes = []
    for group, title in zip(groups, titles, strict=True):
        group.suptitle(title, **GROUP_FONT)
        axes.append(group.subplots(len(TASKS), len(ES.HEADS), sharex=True, sharey=True))
    groups[1].add_artist(Line2D([0, 0], [0.01, 0.99], transform=groups[1].transSubfigure, color=AXIS, linewidth=1.2))
    return fig, groups, axes


def panel_title(ax, task, head, split=''):
    ax.set_title(f'{TASKS[task]}{" " + split if split else ""} · {HEAD_TITLES[head]} ({head})', loc='left')


def unit_square(ax):
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect='equal')


def cutoff_handles():
    """Legend entries of the rules' cutoffs and of chance."""
    return [Line2D([], [], marker='o', ls='', mfc='white', color=INK2, label='Done cutoff ($W$)'),
            Line2D([], [], marker='^', ls='', mfc='white', color=INK2, label='Doomed cutoff (each head)'),
            Line2D([], [], label='Chance: a random ranking', **CHANCE)]


def percent(value):
    """A share in percent: one decimal from 1%, two significant digits below it; 0 and 100% only when exact."""
    if value in (0, 100):
        return '0' if value == 0 else '100%'
    return '>99.9%' if value >= 99.95 else f'{value:.1f}%' if value >= 1 else f'{value:.2g}%'


def confusion_panel(ax, color, text, norm, case_labels, margin=None):
    """One matrix, cases (rows) by decisions (columns): cells colored by `color` on `norm`, empty cells in gray, the
    labels `text` in the cells, the cells of false positives framed in the critical red, and optionally a muted
    label right of each row (`margin`: a header and three labels)."""
    ax.pcolormesh(np.ma.masked_equal(color, 0), cmap=SEQUENTIAL, norm=norm, edgecolors=SURF, linewidth=3)
    for (i, j), label in np.ndenumerate(np.asarray(text, dtype=object)):
        dark = color[i, j] > 0 and norm(color[i, j]) > 0.5
        ax.text(j + 0.5, i + 0.5, label, ha='center', va='center', fontsize=10, color='white' if dark else INK)
    for i, j in FALSE_POSITIVES:
        ax.add_patch(Rectangle((j + 0.08, i + 0.08), 0.84, 0.84, fill=False, edgecolor=CRITICAL, linewidth=1.5))
    if margin:
        header, labels = margin
        ax.text(3.1, -0.06, header, ha='left', va='bottom', fontsize=8, color=MUTED)
        for i, label in enumerate(labels):
            ax.text(3.1, i + 0.5, label, ha='left', va='center', fontsize=8.5, color=INK2)
    ax.set(xlim=(0, 3), ylim=(3, 0), aspect='equal')
    ax.set_xticks([0.5, 1.5, 2.5], DECISIONS)
    ax.set_yticks([0.5, 1.5, 2.5], CASES if case_labels else [])
    ax.tick_params(length=0, labelsize=9.5)
    ax.grid(False)
    ax.spines[:].set_visible(False)


def confusion_figure(cells, norm, colorbar, title, last_decision=None, margins=None):
    """Both combinations (rows of panels) on every test set (columns) as matrices of confusion_panel, with one
    colorbar. cells(test, combination) gives a matrix's colors and labels, margins(test) its row margin; colorbar is
    (label, ticks, tick labels)."""
    fig = plt.figure(figsize=(14.5, 8.8), layout='constrained')
    left, right = fig.subfigures(1, 2, width_ratios=[1, 0.065], wspace=0)
    for sub, key in zip(left.subfigures(len(COMBINATIONS), 1, hspace=0.03), COMBINATIONS):
        sub.suptitle(f'{COMBINATIONS[key]}: {COMBINATION_RULES[key]}', x=0.01, ha='left', **GROUP_FONT)
        for k, (ax, (task, split)) in enumerate(zip(sub.subplots(1, len(TESTS)), TESTS)):
            confusion_panel(ax, *cells((task, split), key), norm, case_labels=k == 0,
                            margin=margins((task, split)) if margins else None)
            ax.set_title(f'{TASKS[task]} {split}', loc='left')
            if last_decision:
                ax.set_xticks([0.5, 1.5, 2.5], [*DECISIONS[:2], last_decision])
    label, ticks, tick_labels = colorbar
    bar = right.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQUENTIAL), cax=right.add_axes((0.08, 0.3, 0.2, 0.4)))
    bar.set_label(label, color=INK2)
    bar.set_ticks(ticks, labels=tick_labels)
    bar.outline.set_visible(False)
    fig.legend(handles=[Patch(facecolor='none', edgecolor=CRITICAL, linewidth=1.5,
                              label='False positive: done or doomed on a run in another case'),
                        Patch(facecolor=ZERO, edgecolor='none', label='Empty cell')],
               loc='outside upper center', ncols=2, title=title, title_fontproperties=TITLE_FONT)
    plt.show()


# The report's tables and figures, in its order.

def test_results():
    """First stops on each test set: mean passes, passes saved, argmax accuracy and the settings within 1%."""
    results, _ = held_out_tests()
    rows = []
    for (task, split), result in results.items():
        settings = result['settings']
        runs = sum(s['runs'] for s in settings)
        budget = sum(s['budgeted_passes'] for s in settings)
        passes_saved = sum(s['passes_saved'] for s in settings)
        full = sum(s['full_correct'] for s in settings)
        replay = sum(s['replay_correct'] for s in settings)
        meeting = sum(all(within_limit(s, rule) for rule in RULES) for s in settings)
        rows.append([f'{TASKS[task]} {split}', f'{runs:,}', f'{budget / runs:.1f} → {(budget - passes_saved) / runs:.1f}',
                     f'{100 * passes_saved / budget:.1f}%', f'{100 * full / runs:.1f}% → {100 * replay / runs:.1f}%',
                     f'{meeting}/{len(settings)}'])
    display(Markdown(table(['Test', 'Runs', 'Mean passes, full → replay', 'Passes saved',
                            'Argmax accuracy, full → replay', 'Settings meeting both 1% targets'], rows)))


def product_threshold():
    """The cutoffs of both combinations, chosen on A, with what each saves and flags on A."""
    frozen = stage7_thresholds()
    choice, _ = product_rule_tests()
    rows = []
    for task, current in frozen.items():
        both = {'and': current['settings'], 'product': choice['tasks'][task]['settings']}
        saved = {key: 100 * sum(s['passes_saved'] for s in settings) / sum(s['budgeted_passes'] for s in settings)
                 for key, settings in both.items()}
        doomed = {key: (sum(s['doomed']['flags'] for s in settings), sum(s['doomed']['false_positives'] for s in settings))
                  for key, settings in both.items()}
        rows.append([TASKS[task], f"{current['tau_W']:.4f}", f"{1 - current['tau_D']:.4f}",
                     f"{choice['tasks'][task]['theta']:.4f}", f"{saved['and']:.2f}% / {saved['product']:.2f}%",
                     ' / '.join(f'{flags} ({false})' for flags, false in doomed.values())])
    display(Markdown(table(['Task', r'$\tau_W$, both', r'Current rule: $1-\tau_D$', r'Product: $\theta$',
                            'Passes saved on A, current / product', 'Doomed flags on A (false), current / product'],
                           rows, align='lrrrrr')))


def confusion_at_each_pass():
    """The decision at every grid pass of the test sets by case, for both combinations, as a share of the case's
    rows; each run's grid passes weigh one run, as in the curves."""
    cases = three_cases()

    def cells(test, key):
        matrix = cases[test]['per_pass'][key]
        share = 100 * matrix / matrix.sum(axis=1, keepdims=True)
        return share, [[percent(value) for value in row] for row in share]

    confusion_figure(cells, Normalize(0, 100), ("Share of the case's rows", [0, 25, 50, 75, 100],
                                                ['0', '25%', '50%', '75%', '100%']),
                     'Decision at each pass (columns) by the case at that pass (rows), on the test sets',
                     margins=lambda test: ('Of all\nrows', [percent(100 * s) for s in cases[test]['shares']]))


def confusion_at_the_first_stop():
    """Each run of the test sets once, by its first decision and its case at that pass (at N if it never stops), for
    both combinations."""
    cases = three_cases()

    def cells(test, key):
        matrix = cases[test]['first_stop'][key]
        text = [[f'{value:,}' for value in row] for row in matrix]
        text[2][2] = '–'  # at N, W = F: a run never stopped cannot be wrong at N and end right
        return 100 * matrix / matrix.sum(), text

    confusion_figure(cells, LogNorm(0.03, 100), ("Share of the test set's runs (log scale)", [0.1, 1, 10, 100],
                                                 ['0.1%', '1%', '10%', '100%']),
                     'Runs by first decision (columns) and by their case at that pass (rows; at $N$ if never '
                     'stopped), on the test sets', last_decision='Never\nstopped')


def doomed_flags_as_the_cutoff_varies():
    """Correct against false doomed flags at the first stop on the test sets as the doomed cutoff varies, the done
    cutoff held, for both combinations, with the cutoffs frozen on A marked; then how each combination's score ranks
    the rows that are wrong now and end wrong, at every grid pass."""
    cases = three_cases()
    fig, axes = plt.subplots(1, len(TESTS), figsize=(14.5, 4.9), layout='constrained', sharex=True, sharey=True)
    for ax, (task, split) in zip(axes, TESTS):
        c = cases[task, split]
        ax.axvline(1, color=AXIS, linewidth=1.2)
        ax.text(1.08, 50, '1% of runs', color=INK2, fontsize=8.5, rotation=90, va='center')
        for key in COMBINATIONS:
            false, correct = c['sweep'][key]
            ax.plot(100 * false / c['runs'], 100 * correct / c['ends_wrong'], **COMBINATION_STYLES[key])
            false, correct = c['point'][key]
            ax.scatter(100 * false / c['runs'], 100 * correct / c['ends_wrong'], marker='^', s=64, facecolor='white',
                       edgecolor=COMBINATION_STYLES[key]['color'], linewidth=1.6, zorder=3)
        ax.set_title(f'{TASKS[task]} {split}', loc='left')
        ax.text(0.98, 0.04, f"{c['ends_wrong']:,} of {c['runs']:,} runs end wrong", transform=ax.transAxes, ha='right',
                fontsize=8.5, color=INK2)
        ax.set(xlim=(-0.15, 5.15), ylim=(-3, 103))
    fig.supxlabel('False doomed flags: runs flagged while right now, or while wrong now and ending right; % of all runs',
                  color=INK2)
    fig.supylabel('Correct doomed flags, % of the runs\nthat end wrong', color=INK2)
    fig.legend(handles=[*(Line2D([], [], label=f'{COMBINATIONS[key]}: {COMBINATION_RULES[key]}',
                                 **COMBINATION_STYLES[key]) for key in COMBINATIONS),
                        Line2D([], [], marker='^', ls='', mfc='white', color=INK2, markersize=8,
                               label='Cutoff frozen on A')],
               loc='outside upper center', ncols=3, title='Doomed flags at the first stop as the doomed cutoff varies',
               title_fontproperties=TITLE_FONT)
    plt.show()

    rows = []
    for (task, split), c in cases.items():
        digits = 4 if task == 'sudoku' else 3  # as in the ranking: Sudoku's areas differ in the fourth decimal
        low, high = c['difference']
        rows.append([f'{TASKS[task]} {split}', f"{c['chance']:.3f}", f"{c['auprc']['and']:.{digits}f}",
                     f"{c['auprc']['product']:.{digits}f}",
                     f"{c['auprc']['product'] - c['auprc']['and']:+.4f} ({low:+.4f} to {high:+.4f})",
                     'worse' if high < 0 else 'better' if low > 0 else 'not resolved',
                     f"{c['auroc']['and']:.{digits}f}", f"{c['auroc']['product']:.{digits}f}"])
    display(Markdown(table(['Test', 'AUPRC by chance (share of rows wrong now and ending wrong)', 'AUPRC, current rule',
                            'AUPRC, product', 'Product − current (95% interval)', 'Product against the current rule',
                            'AUROC, current rule', 'AUROC, product'], rows, align='lrrrrlrr')))


def pr_and_roc_curves():
    """Precision-recall (left) and ROC (right) curves of W and F on Sudoku, Maze and GSM8K, with test C overlaid
    for GSM8K and the rules' cutoffs marked."""
    _, roc = held_out_tests()
    pr = pr_curves_on_tests()
    fig, groups, (left, right) = two_groups(('Precision–recall curves', 'ROC curves'), (14, 11.4))
    for task, pr_row, roc_row in zip(TASKS, left, right, strict=True):
        for head, ax_pr, ax_roc in zip(ES.HEADS, pr_row, roc_row, strict=True):
            ax_roc.plot([0, 1], [0, 1], **CHANCE)
            for split in SPLITS[task]:
                color, style = SPLIT_COLORS[split], '-' if split == 'B' else '--'
                recall, precision, stats = pr[task, split, head]
                ax_pr.axhline(stats['chance'], **CHANCE)
                ax_pr.plot(recall, precision, color=color, linestyle=style, linewidth=1.6, drawstyle='steps-post',
                           label=f"{split}  AUPRC {stats['auprc']:.3f} (chance {stats['chance']:.2f})")
                fpr, tpr, roc_stats = roc[task, split][head]
                ax_roc.plot(fpr, tpr, color=color, linestyle=style, linewidth=1.6,
                            label=f"{split}  AUROC {roc_stats['auroc']:.3f}")
                for ax, points in ((ax_pr, stats['operating_points']), (ax_roc, roc_stats['operating_points'])):
                    for rule, (x, y) in points.items():
                        ax.scatter(x, y, marker=MARKERS[rule], facecolor='white', edgecolor=color, linewidth=1.5,
                                   s=48, zorder=3)
            for ax in (ax_pr, ax_roc):
                panel_title(ax, task, head)
                unit_square(ax)
            ax_pr.legend(loc='best')
            ax_roc.legend(loc='lower right')
    groups[0].supxlabel('Recall per pass: share of the wrong rows above the cutoff', color=INK2)
    groups[0].supylabel('Precision per pass: share of the rows above the cutoff that are wrong', color=INK2)
    groups[1].supxlabel('False positive rate per pass', color=INK2)
    groups[1].supylabel('True positive rate per pass', color=INK2)
    fig.legend(handles=[Line2D([], [], linewidth=1.6, **SPLIT_STYLES[split]) for split in ('B', 'C')] + cutoff_handles(),
               loc='outside upper center', ncols=5, title='Wrong-answer predictions on held-out runs',
               title_fontproperties=TITLE_FONT)
    plt.show()


def baseline_comparison():
    """The learned rules and the single-threshold baseline side by side on each test set."""
    results, _ = held_out_tests()
    _, base = baseline_replay()
    rows = []
    for (task, split), result in results.items():
        for label, settings in (('Learned heads', result['settings']), ('One signal', base[task][split]['settings'])):
            t = totals(settings)
            rows.append([f'{TASKS[task]} {split}' if label == 'Learned heads' else '', label,
                         f"{100 * t['passes_saved'] / t['budgeted_passes']:.1f}%",
                         f"{100 * t['full_correct'] / t['runs']:.1f}% → {100 * t['replay_correct'] / t['runs']:.1f}%",
                         t['replay_correct'] - t['full_correct'], f"{t['meeting']}/{len(settings)}",
                         f"{t['done_flags']} ({t['done_false_positives']})",
                         f"{t['doomed_flags']} ({t['doomed_false_positives']})"])
    display(Markdown(table(['Test', 'Rules', 'Passes saved', 'Argmax accuracy, full → replay', r'$\Delta$ correct',
                            'Settings meeting both 1% targets', 'Done flags (false)', 'Doomed flags (false)'], rows,
                           align='llrrrrrr')))


def pr_and_roc_curves_against_one_signal():
    """Precision-recall and ROC curves on B of the learned heads and of each head's reference signal; both areas
    of both on every test set."""
    frozen = stage7_thresholds()
    results, curves = held_out_tests()
    base_choices, _ = baseline_replay()
    prs, signal_prs, signal_rocs = pr_curves_on_tests(), signal_prs_on_tests(), signal_rocs_on_tests()
    fig, groups, (left, right) = two_groups(('Precision–recall curves', 'ROC curves'), (14, 11.4))
    for task, pr_row, roc_row in zip(TASKS, left, right, strict=True):
        for head, ax_pr, ax_roc in zip(ES.HEADS, pr_row, roc_row, strict=True):
            route, signal = ROUTES[frozen[task]['selected'][head]], BR.signal_label(base_choices[task]['roc'][head]['signal'])
            recall, precision, stats = prs[task, 'B', head]
            ax_pr.axhline(stats['chance'], **CHANCE)
            ax_pr.plot(recall, precision, color=SPLIT_COLORS['B'], linewidth=1.6, drawstyle='steps-post',
                       label=f"{route}  AUPRC {stats['auprc']:.3f}")
            recall, precision, area = signal_prs[task, 'B', head]
            ax_pr.plot(recall, precision, color=INK2, linestyle='--', linewidth=1.6, drawstyle='steps-post',
                       label=f'{signal}  AUPRC {area:.3f}')
            ax_roc.plot([0, 1], [0, 1], **CHANCE)
            fpr, tpr, roc_stats = curves[task, 'B'][head]
            ax_roc.plot(fpr, tpr, color=SPLIT_COLORS['B'], linewidth=1.6, label=f"{route}  AUROC {roc_stats['auroc']:.3f}")
            fpr, tpr, area = signal_rocs[task, 'B', head]
            ax_roc.plot(fpr, tpr, color=INK2, linestyle='--', linewidth=1.6, label=f'{signal}  AUROC {area:.3f}')
            for ax in (ax_pr, ax_roc):
                panel_title(ax, task, head, 'B')
                unit_square(ax)
            ax_pr.legend(loc='best', fontsize=8)
            ax_roc.legend(loc='lower right', fontsize=8)
    groups[0].supxlabel('Recall per pass', color=INK2)
    groups[0].supylabel('Precision per pass', color=INK2)
    groups[1].supxlabel('False positive rate per pass', color=INK2)
    groups[1].supylabel('True positive rate per pass', color=INK2)
    fig.legend(handles=[Line2D([], [], color=SPLIT_COLORS['B'], linewidth=1.6, label='Learned head'),
                        Line2D([], [], color=INK2, linestyle='--', linewidth=1.6, label='Best single signal on A'),
                        Line2D([], [], label='Chance: a random ranking', **CHANCE)],
               loc='outside upper center', ncols=3, title='Learned heads against one signal on B',
               title_fontproperties=TITLE_FONT)
    plt.show()

    rows = []
    for task, split in results:
        for head in ES.HEADS:
            stats = prs[task, split, head][2]
            rows.append([f'{TASKS[task]} {split}', f'${head}$', f"{stats['chance']:.3f}",
                         ROUTES[frozen[task]['selected'][head]], f"{stats['auprc']:.3f}",
                         f"{curves[task, split][head][2]['auroc']:.3f}",
                         BR.signal_label(base_choices[task]['roc'][head]['signal']),
                         f'{signal_prs[task, split, head][2]:.3f}', f'{signal_rocs[task, split, head][2]:.3f}'])
    display(Markdown(table(['Test', 'Head', 'AUPRC by chance (share wrong)', 'Learned head', 'Its AUPRC', 'Its AUROC',
                            'Best single signal on A (by AUROC)', 'Its AUPRC', 'Its AUROC'], rows,
                           align='llrlrrlrr')))


def model_ranking():
    """Every model of stage 6, and the reference signal of the curves, ranked by AUPRC on B."""
    frozen = stage7_thresholds()
    results, _ = held_out_tests()
    base_choices, _ = baseline_replay()
    models = model_scores()
    blocks, change = [], []
    for (task, head), m in models.items():
        digits = 4 if task == 'sudoku' else 3  # Sudoku's areas differ only in the fourth decimal
        rows, rank = [], 0
        for key in sorted(m['auprc_B'], key=m['auprc_B'].get, reverse=True):
            lo, hi = m['interval'][key]
            low, high = m['against'][key]
            against = 'chosen' if key == m['chosen'] else 'worse' if high < 0 else 'better' if low > 0 else 'not resolved'
            areas = [f"{m['auprc_B'][key]:.{digits}f} ({lo:.{digits}f}–{hi:.{digits}f})", against,
                     f"{m['auprc_A'][key]:.{digits}f}", f"{m['auroc_B'][key]:.{digits}f}", f"{m['auroc_A'][key]:.{digits}f}"]
            if key == 'signal':
                rows.append(['–', f"*One signal: {BR.signal_label(base_choices[task]['roc'][head]['signal'])}*", *areas,
                             '–', '–', 'best of 15 signals'])
                continue
            rank += 1
            loss = m['loss'][key]
            rows.append([rank, f'**{ROUTES[key]}**' if key == m['chosen'] else ROUTES[key], *areas,
                         f"{loss['B'] - loss['cv_A']:+.4f}",
                         f"{loss['overfit']:+.4f} ({100 * loss['overfit'] / loss['train_A']:+.0f}%)",
                         tuned(key, m['params'][key])])
            if key == m['chosen']:
                change.append((loss['B'] - loss['cv_A'], task, head))
        blocks.append(f"**{TASKS[task]} · {HEAD_TITLES[head]} (${head}$)** · AUPRC by chance (share of wrong rows): "
                      f"{m['overall']['B']:.3f} on B, {m['overall']['A']:.3f} on A\n\n" + table(
                          ['Rank', 'Model', 'AUPRC on B (95% interval)', 'Against the chosen model',
                           'AUPRC on A, out of fold', 'AUROC on B', 'AUROC on A, out of fold', 'Log-loss change, A → B',
                           'Overfitting on A', 'Tuned on A'], rows, align='rlrlrrrrrl'))
    most, task_most, head_most = max(change)
    resolved = [low > 0 or high < 0 for m in models.values() for route, (low, high) in m['change_against'].items()
                if route != m['chosen']]
    loss_C = {head: results['gsm8k', 'C']['loss'][head][frozen['gsm8k']['selected'][head]]['test'] for head in ES.HEADS}
    display(Markdown('\n\n'.join(blocks)))
    display(Markdown(
        'Bold: the model chosen on A. *Against the chosen model*: the 95% interval of the paired difference in AUPRC; '
        '*not resolved* when it contains 0. The reference signal was chosen by its AUROC on A, so its values on A are '
        'not out of fold. *Log-loss change, A → B*: the log-loss on B minus the cross-validated log-loss on A (the '
        'criterion of stage 6), in nats per run. *Overfitting on A*: the held-out minus the training log-loss in the '
        'cross-validation of stage 6, averaged over its five folds; in parentheses, relative to the training loss. '
        f"Resampling B's problems as for AUPRC, with A's losses held fixed, a model's change from A to B differs from "
        f"the chosen model's by a resolved margin for {sum(resolved)} of the {len(resolved)} other models. "
        f'Among the six chosen heads, the largest rise from A to B was {most:+.4f} nats ({TASKS[task_most]} '
        f"${head_most}$). On GSM8K C the chosen heads scored {loss_C['W']:.4f} ($W$) and {loss_C['F']:.4f} ($F$) nats."))


def class_balance():
    """The share of wrong runs on A (training), B and C (tests): at each pass (left), and along the clock (right)."""
    models = model_scores()
    fig, groups, (left, right) = two_groups(('By pass', 'By the clock $t$'), (14.5, 8.4))
    for task, pass_row, clock_row in zip(TASKS, left, right, strict=True):
        for head, ax_pass, ax_clock in zip(ES.HEADS, pass_row, clock_row, strict=True):
            m = models[task, head]
            for ax in (ax_pass, ax_clock):
                ax.axhline(50, **CHANCE)
                panel_title(ax, task, head)
                ax.set(ylim=(-3, 103), yticks=[0, 25, 50, 75, 100])
            for split, share in m['balance'].items():
                ax_pass.plot(m['passes'], 100 * share, linewidth=1.6, **SPLIT_STYLES[split])
            for split, (clock, share) in m['by_clock'].items():
                ax_clock.plot(np.r_[clock, 0], 100 * np.r_[share, share[-1]], linewidth=1.6, drawstyle='steps-post',
                              **SPLIT_STYLES[split])
            ax_pass.text(0.98, 0.95, f"Overall: {100 * m['overall']['A']:.0f}% of A, {100 * m['overall']['B']:.0f}% of B",
                         transform=ax_pass.transAxes, ha='right', va='top', fontsize=8.5, color=INK2)
            pass_axis(ax_pass)
            clock_axis(ax_clock)
    groups[0].supxlabel('Pass', color=INK2)
    groups[0].supylabel('Wrong runs, % of the runs at that pass', color=INK2)
    groups[1].supxlabel('Clock $t$: 1 at the first pass, about $1/N$ at the last', color=INK2)
    groups[1].supylabel('Wrong runs, % of all runs', color=INK2)
    fig.legend(handles=[Line2D([], [], linewidth=1.6, **style) for style in SPLIT_STYLES.values()],
               loc='outside upper center', ncols=3, title='Class balance', title_fontproperties=TITLE_FONT)
    plt.show()


def auprc_and_auroc_at_each_pass():
    """AUPRC (left) and AUROC (right) at each pass on B: the six models of stage 6 and the reference signal."""
    models = model_scores()
    fig, groups, (left, right) = two_groups(('AUPRC', 'AUROC'), (14.5, 10.4))
    for task, pr_row, roc_row in zip(TASKS, left, right, strict=True):
        for head, ax_pr, ax_roc in zip(ES.HEADS, pr_row, roc_row, strict=True):
            m = models[task, head]
            ax_pr.plot(m['passes'], m['balance']['B'], **CHANCE)
            ax_roc.axhline(0.5, **CHANCE)
            for ax, area in ((ax_pr, 'auprc'), (ax_roc, 'auroc')):
                ax.fill_between(m['passes'], *m['band'][area].T, color=ROUTE_COLORS[m['chosen']], alpha=0.18, linewidth=0)
                ax.plot(m['passes'], m['per_pass'][area]['signal'], color=INK2, linestyle='--', linewidth=1.3)
                for route, color in ROUTE_COLORS.items():
                    chosen = route == m['chosen']
                    ax.plot(m['passes'], m['per_pass'][area][route], color=color, linewidth=2.4 if chosen else 1.1,
                            zorder=3 if chosen else 2)
                ax.legend(handles=[Line2D([], [], color=ROUTE_COLORS[m['chosen']], linewidth=2.4,
                                          label=f"Chosen on A:\n{ROUTES[m['chosen']]}")], loc='best', fontsize=8.5)
                panel_title(ax, task, head)
                pass_axis(ax)
            ax_pr.set(ylim=(-0.02, 1.02))
            ax_roc.set(ylim=(0.35, 1.01))
    for group in groups:
        group.supxlabel('Pass', color=INK2)
    groups[0].supylabel('AUPRC on B at that pass', color=INK2)
    groups[1].supylabel('AUROC on B at that pass', color=INK2)
    fig.legend(handles=[*(Line2D([], [], color=color, linewidth=1.8, label=ROUTES[route])
                          for route, color in ROUTE_COLORS.items()),
                        Line2D([], [], color=INK2, linewidth=1.3, linestyle='--', label='One signal (best on A)'),
                        Line2D([], [], label='Chance: share of wrong runs (AUPRC), 0.5 (AUROC)', **CHANCE)],
               loc='outside upper center', ncols=4, fontsize=8.5, title='AUPRC and AUROC at each pass on B',
               title_fontproperties=TITLE_FONT)
    plt.show()


def frozen_thresholds():
    """The routes and thresholds frozen on A for each task, and the passes they save on A."""
    rows = []
    for task, choice in stage7_thresholds().items():
        settings = choice['settings']
        passes_saved = sum(s['passes_saved'] for s in settings) / sum(s['budgeted_passes'] for s in settings)
        rows.append([TASKS[task], ROUTES[choice['selected']['W']], ROUTES[choice['selected']['F']],
                     f"{choice['tau_W']:.8f}", f"{choice['tau_D']:.8f}", f'{100 * passes_saved:.1f}%'])
    display(Markdown(table(['Task', '$W$ route', '$F$ route', r'$\tau_W$', r'$\tau_D$', 'Passes saved on A'], rows,
                           align='lllrrr')))


def counts_by_setting():
    """The learned rules' first-stop counts on each test set, by setting, in a collapsed block."""
    results, _ = held_out_tests()
    blocks = []
    for (task, split), result in results.items():
        rows = [[s['N'], f"{s['T']:g}", s['runs'], f"{(s['budgeted_passes'] - s['passes_saved']) / s['runs']:.2f}",
                 flags(s, 'done'), flags(s, 'doomed'), s['replay_correct'] - s['full_correct']]
                for s in result['settings']]
        blocks.append(f'### {TASKS[task]} {split}\n\n' + table(
            ['$N$', '$T$', 'Runs', 'Mean passes at stop', 'Done flags (false)', 'Doomed flags (false)',
             r'$\Delta$ correct'], rows, align='rrrrrrr'))
    display(Markdown('<details>\n<summary>First-stop counts by setting</summary>\n\n'
                     'The counts in parentheses are false positives. Bold counts exceed 1%. $\\Delta$ correct is the '
                     'change in the number of correct argmax answers from the full run to replay.\n\n'
                     + '\n\n'.join(blocks) + '\n\n</details>'))


def baseline_by_setting():
    """The baseline's signals, thresholds and first-stop counts on each test set, by setting, in a collapsed block."""
    results, _ = held_out_tests()
    base_choices, base = baseline_replay()
    blocks = []
    for (task, split), result in results.items():
        frozen_base = {(s['N'], s['T']): s for s in base_choices[task]['settings']}
        rows = []
        for s in base[task][split]['settings']:
            choice = frozen_base[s['N'], s['T']]
            rows.append([s['N'], f"{s['T']:g}", BR.signal_label(choice['done_signal']), choice['done_threshold'],
                         BR.signal_label(choice['doomed_signal']), choice['doomed_threshold'],
                         f"{(s['budgeted_passes'] - s['passes_saved']) / s['runs']:.2f}", flags(s, 'done'),
                         flags(s, 'doomed'), s['replay_correct'] - s['full_correct']])
        blocks.append(f'### {TASKS[task]} {split}\n\n' + table(
            ['$N$', '$T$', 'Done signal', 'Done fires when', 'Doomed signal', 'Doomed fires when',
             'Mean passes at stop', 'Done flags (false)', 'Doomed flags (false)', r'$\Delta$ correct'], rows,
            align='rrllllrrrr'))
    display(Markdown('<details>\n<summary>The baseline by setting</summary>\n\n'
                     'Signals and thresholds were chosen on A for each setting; counts are on the held-out runs. '
                     'The counts in parentheses are false positives, in bold above 1%.\n\n'
                     + '\n\n'.join(blocks) + '\n\n</details>'))
