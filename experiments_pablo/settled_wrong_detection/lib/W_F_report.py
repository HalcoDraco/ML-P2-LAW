"""The tables and figures of W_F_report.ipynb, the report on the heads W (wrong now) and F (ends wrong).

The notebook calls setup() once, then one public function per table or figure, in the order below.
Every number is recomputed from saved outputs and checked against the files written when they were made.
The held-out tests, the baseline's replay, the frozen thresholds, the chart style, the AUPRC (precision_sums, auprc),
the recorded clocks (clock_of_rows, rows_by_clock), the axes of pass and clock, two_groups and table() come from
report.py, the code of report.ipynb (the decisions: done, doomed or continue). This module adds:

- pr_curves_on_tests(): the selected heads' precision-recall curves on B and C, with the frozen cutoffs' operating
  points, checked against stage 8's ROC curves.
- model_scores(): the six models of stage 6 (out of fold on A, data/stage6/*/oof.npz; on B, stage 8's
  archives) and the baseline's reference signal: AUPRC with bootstrap intervals over B's problems, AUROC,
  log-loss and the overfitting on A, and the class balance and both areas by pass and by the clock t.
- scores_by_setting(): both areas of the same models on B at each N and each T (report.setting_axes), over all
  grid passes with run weights, with the chosen model's band over model_scores()'s resamples.

AUPRC is the area under the precision-recall curve with wrong as the positive class, the average precision of
sklearn's average_precision_score (no interpolation); a random ranking scores the share of wrong rows.
A function stops with an error when a check fails. The precision-recall curves, the reference signal's rows and
curves and the model scores are cached: each is computed once per kernel.
"""

import json
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from matplotlib.lines import Line2D
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from . import baseline_rules as BR
from . import evaluate_stopping as ES
from . import report
from .report import (CHANCE, INK2, MIN_PROBLEMS, REPLICATES, ROUTES, SEED, SPLITS, TASKS, TITLE_FONT, auprc,
                     baseline_replay, clock_axis, clock_of_rows, held_out_tests, pass_axis, precision_sums,
                     rows_by_clock, setting_axes, setting_axis, setting_label, stage7_thresholds, table, two_groups)
from .run_recordings import recordings


HEAD_TITLES = {'W': 'Wrong now', 'F': 'Ends wrong'}
PANELS = (len(TASKS), len(ES.HEADS))  # each group of panels in two_groups: tasks (rows) by heads (columns)

# Colors, on report.py's chart style: slots 1-2 of the dataviz reference palette for the two test sets, slots 3-8 for
# the six models.
SPLIT_COLORS = {'B': '#2a78d6', 'C': '#eb6834'}
ROUTE_COLORS = dict(zip(ROUTES, ('#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948')))  # slots 3-8
SPLIT_STYLES = {'A': dict(color=INK2, label='A (training)'), 'B': dict(color=SPLIT_COLORS['B'], label='B (test)'),
                'C': dict(color=SPLIT_COLORS['C'], linestyle='--', label='C (extra GSM8K test)')}
MARKERS = {'Done': 'o', 'Doomed': '^'}

# At each point, the areas need runs from at least MIN_PROBLEMS (report.py: 5) problems per class. The intervals use
# report.py's 2,000 resamples of B's problems (REPLICATES, SEED).


# Saved outputs, recomputed and checked.

def setup():
    """Apply the chart style, then recompute the held-out tests from the saved scores and check them (report.setup)."""
    report.setup()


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
        return dict(y=y.astype(bool), weight=data['weight'], z=data['logits'], s=data['pass_s'], N=data['N'],
                    T=data['T'], problem=data['problem_id'], recording=data['recording'], names=data['recordings'].tolist(),
                    routes=data['routes'].tolist(), fold=data['fold'] if 'fold' in data.files else None)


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


def areas_by_snapshot(y, scores, snapshots, group, draws, chosen, weight=None):
    """Both areas in each snapshot (an array of rows), one unweighted row per run or, given weight, with the rows' run
    weights, with a bootstrap band for the chosen model."""
    areas = {area: {key: np.full(len(snapshots), np.nan) for key in scores} for area in ('auprc', 'auroc')}
    band = {area: np.full((len(snapshots), 2), np.nan) for area in areas}
    for i, rows in enumerate(snapshots):
        ys, gs = y[rows], group[rows]
        ws = np.ones(len(rows)) if weight is None else weight[rows]
        sample_weight = None if weight is None else ws
        if min(len(np.unique(gs[ys])), len(np.unique(gs[~ys]))) < MIN_PROBLEMS:
            continue
        for key, z in scores.items():
            areas['auprc'][key][i] = average_precision_score(ys, z[rows], sample_weight=sample_weight)
            areas['auroc'][key][i] = roc_auc_score(ys, z[rows], sample_weight=sample_weight)
        z = scores[chosen][rows]
        problems = draws.shape[1]
        band['auprc'][i] = np.nanpercentile(auprc(*precision_sums(ys, z, ws, gs, problems), draws), [2.5, 97.5])
        band['auroc'][i] = np.nanpercentile(auroc(*pair_matrix(ys, z, ws, gs, problems), draws), [2.5, 97.5])
    return areas, band


@cache
def model_scores():
    """For each (task, head): every model of stage 6 and the reference signal on the same rows of B, with AUPRC,
    its 95% interval and paired difference against the chosen model, and AUROC; both areas on A, out of fold;
    log-loss, the overfitting on A, and the 95% interval of each model's change in log-loss from A to B minus the
    chosen model's; the class balance and both areas by pass and by the clock.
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
        pass_rows = [np.flatnonzero(B['s'] == s) for s in passes]
        clock, clock_rows = rows_by_clock(B['t'], B['recording'], B['problem'])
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
            if not (np.array_equal(clock, by_clock['B'][0]) and np.allclose(y[clock_rows].mean(axis=1), by_clock['B'][1])):
                raise ValueError(f'{task} {head}: class balance does not match the rows used to score each t')
            per_pass, band = areas_by_snapshot(y, scores, pass_rows, group, draws, chosen)
            per_clock, clock_band = areas_by_snapshot(y, scores, clock_rows, group, draws, chosen)
            m.update(balance=balance, by_clock=by_clock, per_pass=per_pass, band=band,
                     per_clock=per_clock, clock_band=clock_band,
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
def scores_by_setting():
    """For each (task, head): both areas on B of the six models and the reference signal at each N (at the base T)
    and at each T (the swept N pooled), over all grid passes of those settings' runs with run weights; the chosen
    model's 95% interval over the resamples of B's problems of model_scores() (same seed and order); and the share of
    wrong rows. Stops if the reference signal's rows differ from the heads' rows."""
    frozen = stage7_thresholds()
    rng = np.random.default_rng(SEED)
    by_setting = {}
    for task in TASKS:
        B = saved_rows(ES.TEST / f'{task}_B.npz')
        ids, group = np.unique(B['problem'], return_inverse=True)
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=REPLICATES).astype(float)
        axes = setting_axes(B['N'], B['T'])
        for h, head in enumerate(ES.HEADS):
            y, chosen = B['y'][:, h], frozen[task]['selected'][head]
            q, y_signal, weight_signal, problem_signal, s_signal = signal_rows(task, 'B', head)
            if not (np.array_equal(y_signal, y) and np.array_equal(problem_signal, B['problem'])
                    and np.array_equal(s_signal, B['s']) and np.allclose(weight_signal, B['weight'])):
                raise ValueError(f"{task} {head}: the reference signal's rows differ from the heads' rows")
            scores = {route: B['z'][:, r, h] for r, route in enumerate(ROUTES)} | {'signal': q}
            m = dict(chosen=chosen)
            for axis, (values, snapshots, fixed) in axes.items():
                areas, band = areas_by_snapshot(y, scores, snapshots, group, draws, chosen, B['weight'])
                m[axis] = dict(values=values, fixed=fixed, areas=areas, band=band,
                               chance=np.array([np.average(y[rows], weights=B['weight'][rows]) for rows in snapshots]))
            by_setting[task, head] = m
    return by_setting


# Helpers of the tables and figures.

def tuned(route, params):
    """The setting tuned on A, in words."""
    if 'C' in params:
        return f"C = {params['C']:g}" + (' (fixed)' if route in ('route_a_pca', 'route_b') else '')
    return f"{params['max_iter']} trees"


def panel_title(ax, task, head, split=''):
    ax.set_title(f'{TASKS[task]}{" " + split if split else ""} · {HEAD_TITLES[head]} ({head})', loc='left')


def unit_square(ax):
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect='equal')


def cutoff_handles():
    """Legend entries of the rules' cutoffs and of chance."""
    return [Line2D([], [], marker='o', ls='', mfc='white', color=INK2, label='Done cutoff ($W$)'),
            Line2D([], [], marker='^', ls='', mfc='white', color=INK2, label='Doomed cutoff (each head)'),
            Line2D([], [], label='Chance: a random ranking', **CHANCE)]


# The report's tables and figures, in its order.

def pr_and_roc_curves():
    """Precision-recall (left) and ROC (right) curves of W and F on Sudoku, Maze and GSM8K, with test C overlaid
    for GSM8K and the rules' cutoffs marked."""
    _, roc = held_out_tests()
    pr = pr_curves_on_tests()
    fig, groups, (left, right) = two_groups(('Precision–recall curves', 'ROC curves'), (14, 11.4), PANELS)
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


def pr_and_roc_curves_against_one_signal():
    """Precision-recall and ROC curves on B of the learned heads and of each head's reference signal; both areas
    of both on every test set."""
    frozen = stage7_thresholds()
    results, curves = held_out_tests()
    base_choices, _ = baseline_replay()
    prs, signal_prs, signal_rocs = pr_curves_on_tests(), signal_prs_on_tests(), signal_rocs_on_tests()
    fig, groups, (left, right) = two_groups(('Precision–recall curves', 'ROC curves'), (14, 11.4), PANELS)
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
    fig, groups, (left, right) = two_groups(('By pass', 'By the clock $t$'), (14.5, 8.4), PANELS)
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


def area_by_pass_and_clock(area):
    """One metric on B for the six models and the reference signal, by pass (left) and by clock (right)."""
    models = model_scores()
    is_auprc = area == 'auprc'
    metric = area.upper()
    fig, groups, (left, right) = two_groups(('By pass', 'By the clock $t$'), (14.5, 10.4), PANELS)
    for task, pass_row, clock_row in zip(TASKS, left, right, strict=True):
        for head, ax_pass, ax_clock in zip(ES.HEADS, pass_row, clock_row, strict=True):
            m = models[task, head]
            clock, share = m['by_clock']['B']
            through_zero = np.r_[np.arange(len(clock)), -1]  # hold the final scores through t = 0
            clock_scores = {key: curve[through_zero] for key, curve in m['per_clock'][area].items()}
            for ax, x, scores, band, chance, step in (
                    (ax_pass, m['passes'], m['per_pass'][area], m['band'][area], m['balance']['B'], None),
                    (ax_clock, np.r_[clock, 0], clock_scores, m['clock_band'][area][through_zero], share[through_zero],
                     'post')):
                drawstyle = 'steps-post' if step else 'default'
                if is_auprc:
                    ax.plot(x, chance, drawstyle=drawstyle, **CHANCE)
                else:
                    ax.axhline(0.5, **CHANCE)
                ax.fill_between(x, *band.T, step=step, color=ROUTE_COLORS[m['chosen']], alpha=0.18, linewidth=0)
                ax.plot(x, scores['signal'], drawstyle=drawstyle, color=INK2, linestyle='--', linewidth=1.3)
                for route, color in ROUTE_COLORS.items():
                    chosen = route == m['chosen']
                    ax.plot(x, scores[route], drawstyle=drawstyle, color=color, linewidth=2.4 if chosen else 1.1,
                            zorder=3 if chosen else 2)
                ax.legend(handles=[Line2D([], [], color=ROUTE_COLORS[m['chosen']], linewidth=2.4,
                                          label=f"Chosen on A:\n{ROUTES[m['chosen']]}")], loc='best', fontsize=8.5)
                panel_title(ax, task, head)
                ax.set(ylim=(-0.02, 1.02) if is_auprc else (0.35, 1.01))
            pass_axis(ax_pass)
            clock_axis(ax_clock)
    groups[0].supxlabel('Pass', color=INK2)
    groups[1].supxlabel('Clock $t$ (1 at the first pass, about $1/N$ at the last)', color=INK2)
    for group in groups:
        group.supylabel(f'{metric} on B', color=INK2)
    chance_label = 'Share of wrong runs (chance)' if is_auprc else 'Random ranking (0.5)'
    fig.legend(handles=[*(Line2D([], [], color=color, linewidth=1.8, label=ROUTES[route])
                          for route, color in ROUTE_COLORS.items()),
                        Line2D([], [], color=INK2, linewidth=1.3, linestyle='--', label='One signal (best on A)'),
                        Line2D([], [], label=chance_label, **CHANCE)],
               loc='outside upper center', ncols=4, fontsize=8.5, title=f'{metric} by pass and by the clock on B',
               title_fontproperties=TITLE_FONT)
    plt.show()


def area_by_n_and_t(area):
    """One metric on B for the six models and the reference signal, by setting: at each N (left) and each T (right),
    all grid passes of the setting's runs with run weights."""
    by_setting = scores_by_setting()
    is_auprc = area == 'auprc'
    metric = area.upper()
    fig, groups, axes = two_groups(('By $N$', 'By $T$'), (14.5, 10.4), PANELS)
    fixed = {'N': {}, 'T': {}}
    for t_row, task in enumerate(TASKS):
        for h_column, head in enumerate(ES.HEADS):
            m = by_setting[task, head]
            for axis, group_axes in zip(fixed, axes, strict=True):
                ax, s = group_axes[t_row, h_column], m[axis]
                fixed[axis][task] = s['fixed']
                if is_auprc:
                    ax.plot(s['values'], s['chance'], **CHANCE)
                else:
                    ax.axhline(0.5, **CHANCE)
                ax.fill_between(s['values'], *s['band'][area].T, color=ROUTE_COLORS[m['chosen']], alpha=0.18, linewidth=0)
                ax.plot(s['values'], s['areas'][area]['signal'], color=INK2, linestyle='--', linewidth=1.3, marker='o',
                        markersize=3)
                for route, color in ROUTE_COLORS.items():
                    chosen = route == m['chosen']
                    ax.plot(s['values'], s['areas'][area][route], color=color, linewidth=2.4 if chosen else 1.1,
                            marker='o', markersize=5 if chosen else 3, zorder=3 if chosen else 2)
                ax.legend(handles=[Line2D([], [], color=ROUTE_COLORS[m['chosen']], linewidth=2.4, marker='o',
                                          markersize=5, label=f"Chosen on A:\n{ROUTES[m['chosen']]}")],
                          loc='best', fontsize=8.5)
                panel_title(ax, task, head)
                ax.set(ylim=(-0.02, 1.02) if is_auprc else (0.35, 1.01))
    for axis, group, group_axes in zip(fixed, groups, axes, strict=True):
        values = np.unique(np.concatenate([m[axis]['values'] for m in by_setting.values()]))
        setting_axis(group_axes[0, 0], axis, values)
        group.supxlabel(setting_label(axis, fixed[axis]), color=INK2)
        group.supylabel(f'{metric} on B', color=INK2)
    chance_label = 'Share of wrong runs (chance)' if is_auprc else 'Random ranking (0.5)'
    fig.legend(handles=[*(Line2D([], [], color=color, linewidth=1.8, marker='o', markersize=3, label=ROUTES[route])
                          for route, color in ROUTE_COLORS.items()),
                        Line2D([], [], color=INK2, linewidth=1.3, linestyle='--', marker='o', markersize=3,
                               label='One signal (best on A)'),
                        Line2D([], [], label=chance_label, **CHANCE)],
               loc='outside upper center', ncols=4, fontsize=8.5, title=f'{metric} by setting on B',
               title_fontproperties=TITLE_FONT)
    plt.show()
