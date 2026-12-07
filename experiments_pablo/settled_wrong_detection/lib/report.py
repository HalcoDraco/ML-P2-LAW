"""Part 2 decision report, from the saved predictions on A, B and C.

The notebook calls one function per view. The stopping analysis and decision
diagnostics use the two cutoffs calibrated together for run accuracy on A.
Shared plotting and bootstrap helpers also serve the two head reports.
"""

import json
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter
from scipy.special import log_expit
from sklearn.metrics import average_precision_score

from . import baseline_rules as br
from .evaluate_stopping import TASK_NAMES, THRESHOLDS as PART1_THRESHOLDS
from .p2_accuracy import accuracy_policies
from .p2_baselines import ALL, SETTING, baseline_runs
from .p2_cutoffs import CASES as CASE_KEYS
from .p2_cutoffs import FALSE_CASES, expected_accuracy_after_doomed, replay_actions
from .p2_decisions import THRESHOLDS, WAYS, argmax_scores, cutoffs, grids_of, way_scores
from .p2_evaluate import SPLITS, STAGE16, chosen_outputs, new_chunk_rows, read_split
from .p2_rows import sha256
from .replay_rules import sweep_done_tradeoff


TASKS = TASK_NAMES
TESTS = tuple((task, split) for task in TASKS for split in SPLITS[task])
NEW_TESTS = tuple((task, 'B') for task in ('sudoku', 'maze'))
RULES = ('done', 'doomed')
CASES = ('Right now', 'Wrong now,\nends wrong', 'Wrong now,\nends right')
DECISIONS = ('Done', 'Doomed', 'Continue')
METHODS = {
    'and': 'AND', 'product': 'Product', 'chain': 'Chain', 'cases': '3 cases',
    'argmax': '3-case argmax', 'part1_reference': 'Part 1 AND',
    'baseline_setting': 'One signal per setting', 'baseline_all': 'One signal across settings',
}
METHOD_STYLES = {
    'and': {'color': '#256abf'},
    'product': {'color': '#b87911'},
    'chain': {'color': '#008365'},
    'cases': {'color': '#783fb8'},
    'argmax': {'color': '#783fb8', 'linestyle': '--'},
    'part1_reference': {'color': '#55534e', 'linestyle': '--'},
    'baseline_setting': {'color': '#b1436a', 'linestyle': ':'},
    'baseline_all': {'color': '#55534e', 'linestyle': ':'},
}
BASELINES = {'baseline_setting': SETTING, 'baseline_all': ALL}
CRITICAL, ZERO = '#d03b3b', '#f0efec'
SEQUENTIAL = LinearSegmentedColormap.from_list(
    'blue', ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
).with_extremes(bad=ZERO)
MACRO = {'f1': 'Macro F1 at cutoffs selected on A', 'auprc': 'Macro AUPRC of case scores'}

INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
TITLE_FONT = dict(size=13, weight='bold')  # a figure's title, set as its legend's title so the two never overlap
GROUP_FONT = dict(fontsize=12, fontweight='bold', color=INK)  # the title of each group of panels
STYLE = {
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'figure.dpi': 110,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'axes.spines.top': False, 'axes.spines.right': False, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.frameon': False, 'legend.fontsize': 9, 'text.color': INK}
CHANCE = dict(color=MUTED, linestyle=':', linewidth=1)  # the score of a random ranking
PASS_TICKS = 2 ** np.arange(10)

# Intervals: 2,000 resamples of a test set's problems (a problem appears in every setting, so problems are
# resampled, not runs), here for the three cases and in W_F_report.py for the model ranking and each pass.
REPLICATES, SEED = 2000, 20261205
# At each pass and each t, a point needs runs from at least 5 problems in each class (W_F_report.py) or case (here).
MIN_PROBLEMS = 5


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



def rows_by_clock(t, recording, problem):
    """At each recorded t, take each run's latest grid row as the clock falls from 1."""
    clock, counts = np.unique(-t, return_counts=True)
    runs, run_index = np.unique(np.column_stack((recording, problem)), axis=0, return_inverse=True)
    updates = np.split(np.argsort(-t), counts.cumsum()[:-1])
    latest = np.full(len(runs), -1, dtype=np.intp)
    snapshots = np.empty((len(clock), len(runs)), dtype=np.intp)
    for i, rows in enumerate(updates):
        latest[run_index[rows]] = rows
        snapshots[i] = latest
    if clock[0] != -1 or np.any(snapshots[0] < 0):
        raise ValueError('every run must start at t = 1')
    return -clock, snapshots



def f1_by_case(matrix):
    """The F1 of each case from confusion matrices (..., case, decision): 2 TP / (the case's rows + its decision's
    rows), NaN for a case without rows."""
    rows, decided = matrix.sum(axis=-1), matrix.sum(axis=-2)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(rows > 0, 2 * np.diagonal(matrix, axis1=-2, axis2=-1) / (rows + decided), np.nan)



def setting_axes(N, T):
    """The settings on each axis of the figures by N and by T: N at the base T (the T at which most N were run), and T
    at every N run at more than one T, those N pooled. For 'N' and 'T': the values, the rows at each value, and the
    value held fixed (the base T, or the list of pooled N). Stops if a setting is on neither axis, or a pooled N
    misses a T."""
    settings = sorted(set(zip(N.tolist(), T.tolist())))
    temperatures = [t for _, t in settings]
    base_T = max(sorted(set(temperatures)), key=temperatures.count)
    swept_N = sorted({n for n, _ in settings if sum(m == n for m, _ in settings) > 1})
    values_N = sorted(n for n, t in settings if t == base_T)
    values_T = sorted({t for n, t in settings if n in swept_N})
    if (any((n, t) not in settings for n in swept_N for t in values_T)
            or any(t != base_T and n not in swept_N for n, t in settings)):
        raise ValueError(f'the settings {settings} do not form an N axis and a T axis')
    return {'N': (np.array(values_N), [np.flatnonzero((N == n) & (T == base_T)) for n in values_N], base_T),
            'T': (np.array(values_T), [np.flatnonzero(np.isin(N, swept_N) & (T == t)) for t in values_T], swept_N)}



def table(header, rows, align=None):
    """A Markdown table. align has one letter per column, l or r; by default only the first is left-aligned."""
    align = align or 'l' + 'r' * (len(header) - 1)
    lines = [header, ['---' if a == 'l' else '---:' for a in align], *rows]
    return '\n'.join('| ' + ' | '.join(str(cell) for cell in line) + ' |' for line in lines)



def percent(value):
    """A share in percent: one decimal from 1%, two significant digits below it; 0 and 100% only when exact."""
    if value in (0, 100):
        return '0' if value == 0 else '100%'
    return '>99.9%' if value >= 99.95 else f'{value:.1f}%' if value >= 1 else f'{value:.2g}%'



def pass_axis(ax):
    """A log2 axis of passes, ticked at powers of 2."""
    ax.set_xscale('log', base=2)
    ax.set_xticks(PASS_TICKS, labels=[str(t) for t in PASS_TICKS])
    ax.minorticks_off()



def clock_axis(ax):
    """A linear axis of the clock, running like the passes: from t = 1 on the left to t = 0 on the right."""
    ax.set_xlim(1.03, -0.03)
    ax.set_xticks([1, 0.75, 0.5, 0.25, 0], labels=['1', '0.75', '0.5', '0.25', '0'])



def setting_axis(ax, axis, values):
    """A log axis of N (base 2) or T (base 10), ticked at the values shown."""
    ax.set_xscale('log', base=2 if axis == 'N' else 10)
    ax.set_xticks(values, labels=[f'{v:g}' for v in values])
    ax.minorticks_off()



def setting_label(axis, fixed):
    """The x-axis label of the figures by N and by T, with the value held fixed for each task (fixed[task], as in
    setting_axes): e.g. '$T$, at $N$ = 32 and 128 pooled (Sudoku, Maze) or 64 (GSM8K)'."""
    names = {}
    for task, value in fixed.items():
        text = (' and '.join(f'{v:g}' for v in value) + (' pooled' if len(value) > 1 else '')
                if isinstance(value, list) else f'{value:g}')
        names.setdefault(text, []).append(TASKS[task])
    other = 'T' if axis == 'N' else 'N'
    return f'${axis}$, at ${other}$ = ' + ' or '.join(f'{text} ({", ".join(tasks)})' for text, tasks in names.items())



def two_groups(titles, figsize, shape, sharey=True):
    """A figure of two groups of panels side by side, each a grid of shape (rows, columns) panels, titled and
    separated by a vertical rule. Within a group the panels share x, and y as `sharey` says (matplotlib's values:
    True, or 'row' when rows show different measures). Returns the figure, the two groups and their axes."""
    fig = plt.figure(figsize=figsize, layout='constrained')
    groups = fig.subfigures(1, 2, wspace=0.03)
    axes = []
    for group, title in zip(groups, titles, strict=True):
        group.suptitle(title, **GROUP_FONT)
        axes.append(group.subplots(*shape, sharex=True, sharey=sharey))
    groups[1].add_artist(Line2D([0, 0], [0.01, 0.99], transform=groups[1].transSubfigure, color=AXIS, linewidth=1.2))
    return fig, groups, axes



def savings_frontier(preserved, saved):
    """For each distinct accuracy-preservation target, the largest savings at or above that target."""
    order = np.argsort(preserved)[::-1]  # accumulate savings from stricter to looser targets
    targets = preserved[order]
    best = np.maximum.accumulate(saved[order])
    last_at_target = np.r_[targets[:-1] != targets[1:], True]
    return targets[last_at_target][::-1], best[last_at_target][::-1]




def problem_draws(ids, seed=SEED):
    """Use the same problem multiplicities for every model on a split."""
    problems, group = np.unique(ids, return_inverse=True)
    count = len(problems)
    draws = np.random.default_rng(seed).multinomial(count, np.full(count, 1 / count), size=REPLICATES)
    return group, draws


def bootstrap_areas(y, z, weight, group, draws, *, roc=False):
    """Weighted AP and optionally AUROC per draw, sorting once and grouping tied scores."""
    order = np.argsort(z, kind='stable')[::-1]
    z, y, weight, group = z[order], y[order], weight[order], group[order]
    starts = np.r_[0, np.flatnonzero(z[1:] != z[:-1]) + 1]
    tied = len(starts) != len(z)
    ap = np.empty(len(draws))
    auc = np.empty(len(draws)) if roc else None
    batch_size = max(1, min(64, 1_000_000 // len(z)))
    for start in range(0, len(draws), batch_size):
        batch = slice(start, start + batch_size)
        mass = draws[batch, group] * weight
        positive = mass * y
        if tied:
            mass = np.add.reduceat(mass, starts, axis=1)
            positive = np.add.reduceat(positive, starts, axis=1)
        cum_positive = positive.cumsum(axis=1)
        cum_mass = mass.cumsum(axis=1)
        total_positive = cum_positive[:, -1]
        with np.errstate(divide='ignore', invalid='ignore'):
            precision = np.divide(cum_positive, cum_mass, out=np.zeros_like(mass), where=cum_mass > 0)
            ap[batch] = np.sum(positive * precision, axis=1) / total_positive
            if roc:
                negative = mass - positive
                total_negative = cum_mass[:, -1] - total_positive
                below = total_negative[:, None] - (cum_mass - cum_positive)
                auc[batch] = np.sum(positive * (below + 0.5 * negative), axis=1) / (total_positive * total_negative)
    return ap, auc


@cache
def frozen_ways():
    return json.loads(THRESHOLDS.read_text())


def frozen_heads(task):
    return {head: choice for way in frozen_ways()[task]['ways'].values() for head, choice in way['heads'].items()}


@cache
def stage16_results():
    path = STAGE16 / 'results.json'
    result = json.loads(path.read_text())
    if result['stage15_sha256'] != sha256(THRESHOLDS):
        raise ValueError(f'{path}: does not match the frozen stage 15 cutoffs')
    return result['tasks']


@cache
def baseline_results(method):
    folder = BASELINES[method]
    choices_path = folder / 'choices.json'
    path = folder / 'results.json'
    result = json.loads(path.read_text())
    if result['choices_sha256'] != sha256(choices_path):
        raise ValueError(f'{path}: does not match the frozen baseline choices')
    return json.loads(choices_path.read_text()), result


@cache
def evaluated_rows(task, split):
    path = STAGE16 / f'{task}_{split}.npz'
    rows = read_split(path)
    if rows['stage15_sha256'].item() != sha256(THRESHOLDS):
        raise ValueError(f'{path}: does not match the frozen stage 15 cutoffs')
    return rows


@cache
def recording_index():
    return {(r.task, r.name): r for r in baseline_runs()}


@cache
def recorded_clock(task, name):
    path = recording_index()[task, name].first / 'metrics.npz'
    with np.load(path, allow_pickle=False) as data:
        return data['t']


def clock_of_rows(task, rows):
    """Each score row's recorded clock t_s."""
    t = np.empty(len(rows['pass_s']))
    for k, name in enumerate(rows['recordings']):
        at = rows['recording'] == k
        t[at] = recorded_clock(task, name)[rows['pass_s'][at] - 1]
    return t


@cache
def signal_rows(task, split):
    """All 15 reference signals, aligned with the stage 13 or stage 16 score rows."""
    rows = training_rows(task) if split == 'A' else evaluated_rows(task, split)
    q = np.empty((len(br.SPECS), len(rows['W'])))
    for k, name in enumerate(rows['recordings']):
        signals = br.recording_signals(recording_index()[task, name])
        at = rows['recording'] == k
        W = signals['W']
        if (not np.array_equal(rows['problem_id'][at], np.repeat(signals['ids'], W.shape[1]))
                or not np.array_equal(rows['pass_s'][at], np.tile(signals['passes'], len(W)))
                or not np.array_equal(rows['W'][at], W.ravel())):
            raise ValueError(f'{task} {name}: reference signals do not match the score rows')
        q[:, at] = br.scores(signals).reshape(len(br.SPECS), -1)
    return q


@cache
def training_rows(task):
    from .p2_heads import STAGE13

    path = STAGE13 / task / 'oof.npz'
    if sha256(path) != frozen_ways()[task]['stage13_sha256']['oof.npz']:
        raise ValueError(f'{path}: does not match the out-of-fold scores frozen at stage 15')
    return read_split(path)


def setup():
    """Apply the existing report style and verify the evaluation's frozen choices."""
    plt.rcParams.update(STYLE)
    stage16_results()
    accuracy_policies()
    for method in BASELINES:
        baseline_results(method)


def reference_replays(task, split, fresh=False):
    entry = stage16_results()[task][split]
    suffix = '_B1_B3' if fresh else ''
    return {'argmax': entry[f'ways{suffix}']['argmax']['settings'],
            'part1_reference': entry[f'part1_reference{suffix}']['settings']}


def case_scores(outputs, method):
    if method in ('cases', 'argmax'):
        return outputs['cases']
    done, doomed = way_scores(outputs, method)
    u_W = outputs['W'][:, 0]
    if method == 'and':
        continuing = np.minimum(u_W, -outputs['F'][:, 0])
    else:
        final_head = 'F_given_W' if method == 'chain' else 'F'
        continuing = log_expit(u_W) + log_expit(-outputs[final_head][:, 0])
    return np.column_stack((done, doomed, continuing))


def percentile_margin(reference, weight, values, cutoff):
    """An A-weighted empirical percentile relative to the frozen cutoff."""
    if np.isposinf(cutoff):
        return np.full(len(values), -2.0)
    order = np.argsort(reference)
    reference = reference[order]
    mass = np.r_[0.0, weight[order].cumsum()]
    ranks = np.searchsorted(reference, values, side='right')
    cutoff_rank = np.searchsorted(reference, cutoff, side='right')
    return (mass[ranks] - mass[cutoff_rank]) / mass[-1]


def baseline_scores(task, split, method):
    """Raw decision scores and percentile margins for the baseline's case rankings."""
    rows, train = evaluated_rows(task, split), training_rows(task)
    test_q, train_q = signal_rows(task, split), signal_rows(task, 'A')
    scores = np.empty((len(rows['W']), 2))
    margins = np.empty_like(scores)
    thresholds = np.empty_like(scores)
    entries = accuracy_policies()[task]['baselines'][method]
    for entry in entries:
        if method == 'baseline_setting':
            N, T = entry['N'], entry['T']
            test = (rows['N'] == N) & (rows['T'] == T)
            fit = (train['N'] == N) & (train['T'] == T)
        else:
            test = fit = slice(None)
        for k, (rule, sign, cut) in enumerate(zip(RULES, (-1, 1), cutoffs(entry), strict=True)):
            signal = br.SPECS.index(entry[f'{rule}_signal'])
            values = sign * test_q[signal, test]
            scores[test, k] = values
            thresholds[test, k] = cut
            margins[test, k] = percentile_margin(sign * train_q[signal, fit], train['weight'][fit], values, cut)
    return scores, thresholds, np.column_stack((margins, -margins.max(axis=1)))


def grids_from_scores(rows, action_scores, keep=slice(None)):
    index = {key: rows[key][keep] for key in ('problem_id', 'pass_s', 'N', 'T')}
    y = (rows[key][keep] for key in ('W', 'F', 'weight'))
    return grids_of(index, *y, *action_scores[keep].T)


def replays_from_scores(rows, action_scores, action_cutoffs, keep=slice(None)):
    grids = grids_from_scores(rows, action_scores, keep)
    thresholds = action_cutoffs[keep]
    N, T = rows['N'][keep], rows['T'][keep]
    return [replay_actions(grid, *thresholds[np.flatnonzero((N == grid.N) & (T == grid.T))[0]])
            for grid in grids]


@cache
def case_rows(task, split):
    """Scores, frozen decisions and checked replays on the pass grid."""
    rows = evaluated_rows(task, split)
    ways = accuracy_policies()[task]['ways'] | {'argmax': frozen_ways()[task]['ways']['argmax']}
    outputs = chosen_outputs(rows, frozen_heads(task))
    part1 = read_split(STAGE16 / f'{task}_{split}_part1.npz')
    if (part1['stage15_sha256'].item() != rows['stage15_sha256'].item()
            or part1['stage7_sha256'].item() != sha256(PART1_THRESHOLDS)):
        raise ValueError(f'{task} {split}: part 1 scores do not match the frozen thresholds')
    prior = json.loads(PART1_THRESHOLDS.read_text())[task]
    prior_outputs = dict(W=part1['logits'][:, :1], F=part1['logits'][:, 1:])
    raw, cuts, scores, decisions = {}, {}, {}, {}
    expected = reference_replays(task, split)
    fresh = new_chunk_rows(rows) if (task, split) in NEW_TESTS else None
    expected_fresh = reference_replays(task, split, fresh=True) if fresh is not None else None
    for method in METHODS:
        if method in BASELINES:
            raw[method], cuts[method], scores[method] = baseline_scores(task, split, method)
        else:
            source = prior_outputs if method == 'part1_reference' else outputs
            way = 'and' if method == 'part1_reference' else method
            scores[method] = case_scores(source, way)
            raw[method] = np.column_stack(argmax_scores(source)) if method == 'argmax' else scores[method][:, :2]
            entry = prior if method == 'part1_reference' else ways[method]
            cuts[method] = np.broadcast_to(cutoffs(entry), raw[method].shape)
        fired = raw[method] > cuts[method]
        decisions[method] = np.where(fired[:, 0], 0, np.where(fired[:, 1], 1, 2))
        if method in expected:
            if replays_from_scores(rows, raw[method], cuts[method]) != expected[method]:
                raise ValueError(f'{task} {split} {method}: reference replay does not match stage 16')
            if fresh is not None and replays_from_scores(rows, raw[method], cuts[method], fresh) != expected_fresh[method]:
                raise ValueError(f'{task} {method}: B1–B3 reference replay does not match stage 16')
    return rows, raw, cuts, scores, decisions


def net_loss(row):
    return row['full_correct'] - row['replay_correct']


@cache
def first_stop_replays(task, split, fresh=False):
    """Replay the first flag at the cutoffs calibrated for run accuracy."""
    rows, raw, cuts, _, _ = case_rows(task, split)
    keep = new_chunk_rows(rows) if fresh else slice(None)
    return {method: replays_from_scores(rows, raw[method], cuts[method], keep) for method in METHODS}


def totals(settings):
    keys = ('runs', 'budgeted_passes', 'passes_saved', 'full_correct', 'replay_correct', 'correct_gained', 'correct_lost')
    return {key: sum(row[key] for row in settings) for key in keys}


def accuracy_table(tests, fresh=False):
    blocks = []
    for task, split in tests:
        lines = []
        for method, settings in first_stop_replays(task, split, fresh).items():
            t = totals(settings)
            runs = t['runs']
            doomed = sum(row['doomed']['flags'] for row in settings)
            lines.append([METHODS[method], f"{t['passes_saved'] / t['budgeted_passes']:.1%}",
                          f"{t['full_correct'] / runs:.1%} → {t['replay_correct'] / runs:.1%}",
                          f"{-100 * net_loss(t) / runs:+.2f}", f"+{t['correct_gained']:,} / −{t['correct_lost']:,}",
                          f'{doomed:,}'])
        label = 'B1–B3' if fresh else split
        blocks.append(f'**{TASKS[task]} {label} · {runs:,} runs**\n\n' + table(
            ['Rule', 'Passes saved', 'Full → first-stop accuracy', 'Δ accuracy (pp)',
             'Correct gained / lost', 'Doomed stops'], lines))
    display(Markdown('\n\n'.join(blocks)))


def test_results():
    accuracy_table(TESTS)


def gsm8k_shared_baseline():
    """Show where the one cutoff pair saves passes on GSM8K."""
    split_b = first_stop_replays('gsm8k', 'B')['baseline_all']
    split_c = first_stop_replays('gsm8k', 'C')['baseline_all']
    lines = []
    for row_b, row_c in zip(split_b, split_c, strict=True):
        N, T = row_b['N'], row_b['T']
        if (N, T) != (row_c['N'], row_c['T']):
            raise ValueError('GSM8K B and C have different settings')
        rows = (row_b, row_c)
        saved = [f"{row['passes_saved'] / row['budgeted_passes']:.1%}" for row in rows]
        early_done = ' · '.join(f"{row['done']['early']}/{row['runs']}" for row in rows)
        lost = ' / '.join(str(row['correct_lost']) for row in rows)
        lines.append([N, f'{T:g}', *saved, early_done, lost])
    display(Markdown(table(['$N$', '$T$', 'Passes saved B', 'Passes saved C', 'Done before $N$ (B · C)',
                            'Correct lost (B / C)'], lines, align='rrrrrr')))


def fresh_test_results():
    accuracy_table(NEW_TESTS, fresh=True)


def doomed_accuracy_figure(task):
    """Accuracy for each policy as X goes from zero to one, with the table's same first stops."""
    panels = [(split, False) for split in SPLITS[task]]
    if (task, 'B') in NEW_TESTS:
        panels.append(('B', True))
    fig, axes = plt.subplots(1, len(panels), figsize=(12.2, 5.1), sharey=True, layout='constrained', squeeze=False)
    fractions = np.array([0.0, 1.0])
    styles = METHOD_STYLES | {'product': METHOD_STYLES['product'] | {'linestyle': (0, (4, 2))}}
    for ax, (split, fresh) in zip(axes[0], panels, strict=True):
        replays = first_stop_replays(task, split, fresh)
        full = totals(replays['and'])
        runs = full['runs']
        ax.axhline(full['full_correct'] / runs, color=INK, linestyle='-.', linewidth=1.25, label='Full-run accuracy')
        for method, settings in replays.items():
            keep_accuracy = sum(row['replay_correct'] for row in settings) / runs
            ax.axhline(keep_accuracy, color=styles[method]['color'], linestyle='--', linewidth=1, alpha=0.55)
            ax.plot(fractions, expected_accuracy_after_doomed(settings, fractions),
                    label=METHODS[method], linewidth=1.8, **styles[method])
        label = 'B1–B3' if fresh else split
        ax.set_title(f'{label} · {runs:,} runs', loc='left')
        ax.set(xlim=(0, 1), xticks=np.linspace(0, 1, 5))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax = axes[0, 0]
    lower, upper = ax.get_ylim()
    ax.set_ylim(max(0, lower), min(1, upper))
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK2, linestyle='--', linewidth=1, alpha=0.55))
    labels.append('Keep flagged answer (rule colors)')
    fig.legend(handles, labels, loc='outside upper center', ncols=3, title=TASKS[task], title_fontproperties=TITLE_FONT)
    fig.supxlabel('Doomed stops that return a correct answer, $X$', color=INK2)
    fig.supylabel('Expected run accuracy', color=INK2)
    plt.show()


def confusion_matrix(case, decision, weight=None):
    return np.bincount(3 * case + decision, weights=weight, minlength=9).reshape(3, 3)


def first_stop_matrix(settings):
    counts = np.zeros((3, 3), dtype=int)
    for row in settings:
        for k, rule in enumerate(RULES):
            counts[:, k] += [row[rule][case] for case in CASE_KEYS]
        counts[:, 2] += [row['continue']['ends_right'], row['continue']['ends_wrong'], 0]
    return counts


def confusion_figure(first_stop):
    all_counts = {}
    for test in TESTS:
        if first_stop:
            all_counts[test] = {method: first_stop_matrix(settings)
                                for method, settings in first_stop_replays(*test).items()}
        else:
            rows, _, _, _, decisions = case_rows(*test)
            all_counts[test] = {method: confusion_matrix(rows['cases_label'], decisions[method], rows['weight'])
                                for method in METHODS}
    norm = Normalize(0, 1)
    fig, axes = plt.subplots(len(METHODS), len(TESTS), figsize=(13.5, 17), layout='constrained')
    for i, method in enumerate(METHODS):
        axes[i, 0].set_ylabel(METHODS[method], color=INK, fontweight='bold', fontsize=9, labelpad=10)
        for j, test in enumerate(TESTS):
            ax, counts = axes[i, j], all_counts[test][method]
            total = counts.sum(axis=1, keepdims=True)
            shares = np.divide(counts, total, out=np.zeros((3, 3)), where=total > 0)
            mesh = ax.pcolormesh(np.ma.masked_equal(shares, 0), norm=norm, cmap=SEQUENTIAL,
                                 edgecolors=SURF, linewidth=2)
            for (r, c), share in np.ndenumerate(shares):
                label = '–' if total[r].item() == 0 else f'{counts[r, c]:,}' if first_stop else percent(100 * share)
                ax.text(c + 0.5, r + 0.5, label, ha='center', va='center', fontsize=8,
                        color='white' if share > 0.55 else INK)
            for c, rule in enumerate(RULES):
                for r in FALSE_CASES[rule]:
                    ax.add_patch(Rectangle((c + 0.07, r + 0.07), 0.86, 0.86, fill=False,
                                           edgecolor=CRITICAL, linewidth=1.2))
            ax.set(xlim=(0, 3), ylim=(3, 0))
            ax.set_xticks([0.5, 1.5, 2.5], DECISIONS if i == len(METHODS) - 1 else [])
            ax.set_yticks([0.5, 1.5, 2.5], CASES if j == 0 else [])
            ax.tick_params(length=0, labelsize=8)
            ax.grid(False)
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(f'{TASKS[test[0]]} {test[1]}')
    fig.colorbar(mesh, ax=axes, label='Share within each case', shrink=0.36, format='{x:.0%}')
    fig.legend(handles=[Patch(facecolor='none', edgecolor=CRITICAL, label='False action under the Part 2 criterion')],
               loc='outside upper center')
    plt.show()


def confusion_at_each_pass():
    confusion_figure(first_stop=False)


def confusion_at_the_first_stop():
    confusion_figure(first_stop=True)


@cache
def scores_by_snapshot(task, split, axis):
    rows, _, _, scores, decisions = case_rows(task, split)
    if axis == 'pass':
        x = np.unique(rows['pass_s'])
        groups = [np.flatnonzero(rows['pass_s'] == value) for value in x]
    elif axis == 'clock':
        x, groups = rows_by_clock(clock_of_rows(task, rows), rows['recording'], rows['problem_id'])
    else:
        x, groups, _ = setting_axes(rows['N'], rows['T'])[axis]
    by_metric = {metric: {key: np.full(len(x), np.nan) for key in METHODS} for metric in MACRO}
    bands = {metric: np.full((len(x), 2), np.nan) for metric in MACRO}
    problem_group, draws = problem_draws(rows['problem_id'])
    for i, at in enumerate(groups):
        case, problem = rows['cases_label'][at], rows['problem_id'][at]
        if min(len(np.unique(problem[case == k])) for k in range(3)) < MIN_PROBLEMS:
            continue
        weight = rows['weight'][at] if axis in ('N', 'T') else None
        for method in METHODS:
            matrix = confusion_matrix(case, decisions[method][at], weight)
            by_metric['f1'][method][i] = f1_by_case(matrix).mean()
            if method != 'argmax':  # It ranks with the same case scores as the thresholded 3-case head.
                by_metric['auprc'][method][i] = np.mean([
                    average_precision_score(case == k, scores[method][at, k], sample_weight=weight)
                    for k in range(3)
                ])
        w = np.ones(len(at)) if weight is None else weight
        group, and_decisions = problem_group[at], decisions['and'][at]
        counts = np.bincount(9 * group + 3 * case + and_decisions, weights=w, minlength=9 * draws.shape[1])
        resampled_matrix = (draws @ counts.reshape(-1, 9)).reshape(-1, 3, 3)
        f1 = f1_by_case(resampled_matrix).mean(axis=1)
        ap = np.mean([bootstrap_areas(case == k, scores['and'][at, k], w, group, draws)[0] for k in range(3)], axis=0)
        for metric, values in (('f1', f1), ('auprc', ap)):
            bands[metric][i] = np.nanpercentile(values, [2.5, 97.5])
    return x, by_metric, bands


def macro_plot(metric, axes_names):
    groups_titles = {'pass': 'By pass', 'clock': 'Along the recorded clock', 'N': 'By $N$', 'T': 'By $T$'}
    fig, groups, axes = two_groups([groups_titles[axis] for axis in axes_names], (14, 6.8), (2, 2))
    for group, panel, axis in zip(groups, axes, axes_names, strict=True):
        for ax, (task, split) in zip(panel.flat, TESTS, strict=True):
            x, by_metric, bands = scores_by_snapshot(task, split, axis)
            ax.fill_between(x, *bands[metric].T, color=METHOD_STYLES['and']['color'], alpha=0.14, linewidth=0)
            for method, style in METHOD_STYLES.items():
                if method == 'argmax' and metric == 'auprc':
                    continue
                ax.plot(x, by_metric[metric][method], marker='o' if axis in ('N', 'T') else None, markersize=3,
                        linewidth=1.5, label=METHODS[method], **style)
            if metric == 'auprc':
                ax.axhline(1 / 3, **CHANCE)
            if axis == 'pass':
                pass_axis(ax)
            elif axis == 'clock':
                clock_axis(ax)
            else:
                setting_axis(ax, axis, sorted({val for t, s in TESTS for val in scores_by_snapshot(t, s, axis)[0]}))
            ax.set_title(f'{TASKS[task]} {split}', loc='left')
            ax.set_ylim(0, 1.02)
        group.supxlabel({'pass': 'Pass $s$', 'clock': 'Clock $t_s$', 'N': 'Pass budget $N$', 'T': 'Temperature $T$'}[axis],
                        color=INK2)
    fig.legend(*axes[0].flat[0].get_legend_handles_labels(), loc='outside upper center', ncols=4,
               title=MACRO[metric], title_fontproperties=TITLE_FONT)
    plt.show()


def macro_by_pass_and_clock(metric):
    macro_plot(metric, ('pass', 'clock'))


def macro_by_n_and_t(metric):
    macro_plot(metric, ('N', 'T'))


@cache
def done_tradeoff(task, split, method):
    rows, raw, thresholds, _, _ = case_rows(task, split)
    grids = list(grids_from_scores(rows, raw[method]))
    done_cut, doomed_cut = thresholds[method][0]
    cut, saved, lost = sweep_done_tradeoff(grids, doomed_cut)
    at = np.flatnonzero(cut >= done_cut)[-1]
    full = totals(first_stop_replays(task, split)[method])
    if (saved[at], lost[at]) != (full['passes_saved'], net_loss(full)):
        raise ValueError(f'{task} {split} {method}: done sweep differs from the replay at the cutoff chosen on A')
    return 100 * (full['full_correct'] - lost) / full['full_correct'], 100 * saved / full['budgeted_passes'], at


def accuracy_preserved_as_the_done_cutoff_varies():
    fig, axes = plt.subplots(2, len(TESTS), figsize=(14.5, 6.6), layout='constrained', sharex='row', sharey=True)
    for (task, split), (full, detail) in zip(TESTS, axes.T, strict=True):
        means = {}
        for method in WAYS:
            preserved, saved, at = done_tradeoff(task, split, method)
            targets, best = savings_frontier(preserved, saved)
            window = np.r_[95, targets[(targets > 95) & (targets < 100)], 100]
            indices = np.searchsorted(targets, window)
            window_best = np.r_[best, np.nan][indices]
            mean = np.dot(np.diff(window), window_best[1:]) / 5
            means[method] = f'{mean:.1f}%' if np.isfinite(mean) else '—'
            style = METHOD_STYLES[method]
            if method == 'product':
                style = style | {'linestyle': (0, (4, 2))}
            for ax, x, y in ((full, targets, best), (detail, window, window_best)):
                ax.step(x, y, where='pre', linewidth=1.6, label=METHODS[method], **style)
                ax.scatter(preserved[at], saved[at], marker='^', s=34, facecolor=SURF, edgecolor=style['color'], zorder=3)
        full.set_title(f'{TASKS[task]} {split}', loc='left')
        detail.set_title(f"95–100% mean savings\nAND {means['and']} · Product {means['product']}\n"
                         f"Chain {means['chain']} · 3 cases {means['cases']}", loc='left', fontsize=9)
    axes[0, 0].set(ylim=(-3, 103), yticks=[0, 25, 50, 75, 100])
    axes[1, 0].set(xlim=(95, 100), xticks=np.arange(95, 101))
    fig.supxlabel('Run accuracy preserved (% of full-run accuracy)', color=INK2)
    fig.supylabel('Passes saved (% of full pass budget)', color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker='^', color=MUTED, markerfacecolor=SURF, linestyle='none'))
    fig.legend(handles, labels + ['Done cutoff selected on A'], loc='outside upper center', ncols=3,
               title='Passes saved while varying done', title_fontproperties=TITLE_FONT)
    plt.show()


def sweep_at_full_accuracy():
    lines = []
    for task, split in TESTS:
        line = [f'{TASKS[task]} {split}']
        for method in WAYS:
            preserved, saved, _ = done_tradeoff(task, split, method)
            within = saved[preserved >= 100]
            line.append(f'{within.max():.1f}%' if within.size else '—')
        lines.append(line)
    display(Markdown(table(['Split', *[METHODS[method] for method in WAYS]], lines)))


def accuracy_thresholds():
    lines = []
    for task, policy in accuracy_policies().items():
        groups = {method: [entry] for method, entry in policy['ways'].items()} | policy['baselines']
        for method, entries in groups.items():
            settings = [row for entry in entries for row in entry['replay_A']]
            t = totals(settings)
            worst = max(100 * net_loss(row) / row['runs'] for row in settings)
            if method in BASELINES:
                thresholds = ['By signal', 'By signal']
            else:
                entry, = entries
                values = entry['tau_W'], entry.get('tau_D', entry.get('theta'))
                thresholds = ['Off' if value is None else f'{value:.7g}' for value in values]
            lines.append([TASKS[task], METHODS[method], *thresholds, f"{t['passes_saved'] / t['budgeted_passes']:.1%}",
                          f"{-100 * net_loss(t) / t['runs']:+.2f}", f'{worst:.2f}'])
    display(Markdown(table(['Task', 'Rule', '$\\tau_W$', '$\\tau_D$ or $\\theta$', 'Passes saved on A',
                            'Δ accuracy on A (pp)', 'Worst loss on A (pp)'], lines, align='llrrrrr')))


def counts_by_setting():
    blocks = []
    for task, split in TESTS:
        lines = []
        for method, settings in first_stop_replays(task, split).items():
            for entry in settings:
                flags = [f"{entry[rule]['flags']} ({entry[rule]['false_positives']})" for rule in RULES]
                loss = net_loss(entry)
                delta = f'{-loss:+d}'
                if loss > entry['limits']['done']:
                    delta = f'**{delta}**'
                lines.append([METHODS[method], entry['N'], f"{entry['T']:g}", entry['runs'],
                              f"{entry['passes_saved'] / entry['budgeted_passes']:.1%}", *flags, delta])
        blocks.append(f'**{TASKS[task]} {split}**\n\n' + table(
            ['Rule', '$N$', '$T$', 'Runs', 'Passes saved', 'Done flags (false)', 'Doomed flags (false)', 'Δ correct'],
            lines))
    display(Markdown('<details>\n<summary>First-stop counts by setting</summary>\n\n'
                     'Bold accuracy changes exceed the one-percentage-point loss cap used on A.\n\n'
                     + '\n\n'.join(blocks) + '\n\n</details>'))


def baseline_by_setting():
    blocks = []
    for method in BASELINES:
        for task, policy in accuracy_policies().items():
            entries = policy['baselines'][method]
            lines = [
                [entry.get('N', 'All'), f"{entry['T']:g}" if 'T' in entry else 'All',
                 br.signal_label(entry['done_signal']), entry['done_threshold'],
                 br.signal_label(entry['doomed_signal']), entry['doomed_threshold']]
                for entry in entries
            ]
            blocks.append(f'**{TASKS[task]} · {METHODS[method]}**\n\n' + table(
                ['$N$', '$T$', 'Done signal', 'Done cutoff', 'Doomed signal', 'Doomed cutoff'], lines,
                align='rrllll'))
    display(Markdown('<details>\n<summary>Calibrated single-signal choices</summary>\n\n' +
                     '\n\n'.join(blocks) + '\n\n</details>'))
