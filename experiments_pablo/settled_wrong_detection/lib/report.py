"""The tables and figures of report.ipynb, the report of stages 7 and 8 on the decisions: done, doomed or continue.

The notebook calls setup() once, then one public function per table or figure, in the order below.
Every number is recomputed from saved outputs and checked against the files written when they were made:

- held_out_tests(): stage 8's scores of B and C (data/stage8/*.npz) with the thresholds frozen in stage 7,
  checked against data/stage8/results.json.
- baseline_replay(): the single-threshold baseline's replay of B and C from its cached signals, checked
  against data/baseline/results.json.
- product_rule_tests(): the product rule's cutoffs, chosen on A, and its replay of B and C (lib/product_rule.py),
  recomputed and checked against data/product_rule/. three_cases() then puts every row and every first stop of
  the test sets in one of the three cases (right now; wrong now and ends wrong; wrong now and ends right) for both
  combinations of the heads, and checks the first stops against both replays.
- three_cases_over_time(): macro F1 (of the decisions at the frozen cutoffs) and macro AUPRC (of each combination's
  score for each case) over the three cases, at each pass and along the clock t; checked against sklearn and, pooled
  over the passes, against three_cases(). three_cases_by_setting(): the same by setting, at each N and each T
  (setting_axes), over all grid passes with run weights. Both read the rows prepared by case_rows().

W_F_report.py, the code of W_F_report.ipynb (the heads W and F: their curves, all models ranked, the class balance
and both areas at each pass and by setting), imports this module's loaders, chart style, AUPRC (precision_sums, auprc),
recorded clocks (clock_of_rows, rows_by_clock), the settings on the axes of N and T (setting_axes), axes of pass,
clock and setting, two_groups and table().

AUPRC is the area under the precision-recall curve with wrong as the positive class, the average precision of
sklearn's average_precision_score (no interpolation); a random ranking scores the share of wrong rows.
A function stops with an error when a check fails. The loaders above and the three cases are cached: each is
computed once per kernel.
"""

import json
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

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

# Chart style of both reports: ink for text, a muted reference gray, the axes and a hairline grid. W_F_report.py
# gives slots 1-2 of the dataviz reference palette to the two test sets and slots 3-8 to the six models.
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
MACRO = {'f1': 'Macro F1', 'auprc': 'Macro AUPRC'}  # averaged over the three cases, each case counting the same
MACRO_TITLES = {'f1': 'Macro F1 over the three cases: the decisions at the frozen cutoffs, on the test sets',
                'auprc': "Macro AUPRC over the three cases: each combination's score for each case, on the test sets"}
BAND = dict(color=INK, alpha=0.13, linewidth=0)  # the current rule's 95% interval
SETTING_MARKERS = {'and': 6, 'product': 4}  # marker sizes by setting: the product's sits inside the current rule's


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


@cache
def recorded_clock(task, name):
    """The clock t of every pass of a first recording, as recorded with it and read by the models (t_s)."""
    run = next(r for r in recordings() if r.task == task and r.name == name)
    with np.load(run.first / 'metrics.npz', allow_pickle=False) as data:
        return data['t']


def clock_of_rows(task, rows):
    """The clock t of each row of saved rows: rows['s'] the pass, rows['recording'] the index of the recording in
    rows['names']."""
    t = np.full(len(rows['s']), np.nan)
    for k, name in enumerate(rows['names']):
        at = rows['recording'] == k
        t[at] = recorded_clock(task, name)[rows['s'][at] - 1]
    return t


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


def case_scores(z):
    """Each combination's score for each case (columns: right now; wrong now and ends wrong; wrong now and ends right)
    from the heads' logits z (row, head), higher when the case is more likely. Right now: -u_W for both. The current
    rule takes the largest values the joint probabilities can take, min(p(W), p(F)) and min(p(W), 1 - p(F)), as
    logits min(u_W, u_F) and min(u_W, -u_F); the product takes W and F as independent, log p(W) + log p(F) and
    log p(W) + log(1 - p(F)). The second column is each combination's doomed score."""
    u_W, u_F = z[:, 0], z[:, 1]
    log_W = -np.logaddexp(0, -u_W)
    return {'and': np.column_stack([-u_W, np.minimum(u_W, u_F), np.minimum(u_W, -u_F)]),
            'product': np.column_stack([-u_W, log_W - np.logaddexp(0, -u_F), log_W - np.logaddexp(0, u_F)])}


def f1_by_case(matrix):
    """The F1 of each case from confusion matrices (..., case, decision): 2 TP / (the case's rows + its decision's
    rows), NaN for a case without rows."""
    rows, decided = matrix.sum(axis=-1), matrix.sum(axis=-2)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(rows > 0, 2 * np.diagonal(matrix, axis1=-2, axis2=-1) / (rows + decided), np.nan)


def macro_by_snapshot(case, decisions, scores, snapshots, group, draws, weight=None):
    """F1 (of the decisions) and AUPRC (of the scores) of each case in each snapshot (an array of rows), for both
    combinations, one unweighted row per run or, given weight, with the rows' run weights; over the resampled problems,
    the 95% intervals of the current rule's macro averages (band) and of the product's minus the current rule's
    (difference). A snapshot is scored only when every case has runs from at least MIN_PROBLEMS problems; a resample
    missing a case is left out of the intervals."""
    problems = draws.shape[1]
    by_case = {metric: {key: np.full((len(snapshots), 3), np.nan) for key in COMBINATIONS} for metric in MACRO}
    band = {metric: np.full((len(snapshots), 2), np.nan) for metric in MACRO}
    difference = {metric: np.full((len(snapshots), 2), np.nan) for metric in MACRO}
    for i, rows in enumerate(snapshots):
        c, g = case[rows], group[rows]
        if min(len(np.unique(g[c == k])) for k in range(3)) < MIN_PROBLEMS:
            continue
        w = np.ones(len(rows)) if weight is None else weight[rows]
        sample_weight = None if weight is None else w
        resampled = {}
        for key in COMBINATIONS:
            d, s = decisions[key][rows], scores[key][rows]
            counts = np.zeros((problems, 3, 3))
            np.add.at(counts, (g, c, d), w)
            sums = [precision_sums(c == k, s[:, k], w, g, problems) for k in range(3)]
            by_case['f1'][key][i] = f1_by_case(counts.sum(axis=0))
            by_case['auprc'][key][i] = [auprc(*k_sums) for k_sums in sums]
            if not (np.allclose(by_case['f1'][key][i], f1_score(c, d, labels=[0, 1, 2], average=None, zero_division=0,
                                                                sample_weight=sample_weight))
                    and np.allclose(by_case['auprc'][key][i], [average_precision_score(c == k, s[:, k],
                                                                                       sample_weight=sample_weight)
                                                               for k in range(3)])):
                raise ValueError(f"{key}: F1 or AUPRC by case differs from sklearn's")
            resampled[key] = {'f1': f1_by_case((draws @ counts.reshape(problems, 9)).reshape(-1, 3, 3)).mean(axis=1),
                              'auprc': np.mean([auprc(*k_sums, draws) for k_sums in sums], axis=0)}
        for metric in MACRO:
            band[metric][i] = np.nanpercentile(resampled['and'][metric], [2.5, 97.5])
            difference[metric][i] = np.nanpercentile(resampled['product'][metric] - resampled['and'][metric], [2.5, 97.5])
    return by_case, band, difference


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


@cache
def case_rows():
    """For each test set: its rows' index, run weights and clock t, their case, both combinations' scores for each
    case and decisions at the frozen cutoffs, the problem of each row, and 2,000 resamples of the problems (the draws
    of three_cases(): same seed and order). Stops if a combination's doomed score or its decisions differ from
    three_cases()'s."""
    frozen = stage7_thresholds()
    choice, _ = product_rule_tests()
    cases = three_cases()
    rng = np.random.default_rng(SEED)
    prepared = {}
    for task, split in TESTS:
        path = ES.TEST / f'{task}_{split}.npz'
        index, y, z, weight = PR.load(path, frozen[task]['selected'])
        with np.load(path, allow_pickle=False) as data:
            names = data['recordings'].tolist()
        t = clock_of_rows(task, dict(s=index['pass_s'], recording=index['recording'], names=names))
        case = case_of(y[:, 0], y[:, 1])
        scores = case_scores(z)
        if not (np.array_equal(scores['and'][:, 1], z.min(axis=1))
                and np.allclose(scores['product'][:, 1], PR.log_product(z))):
            raise ValueError(f'{task} {split}: the doomed scores differ from the rules')
        done_cut, doomed_cut = PR.cutoffs(frozen[task])
        doomed_cuts = {'and': doomed_cut, 'product': PR.cutoffs(choice['tasks'][task])[1]}
        decisions = {key: np.where(-z[:, 0] > done_cut, 0, np.where(scores[key][:, 1] > cut, 1, 2))
                     for key, cut in doomed_cuts.items()}
        for key, decision in decisions.items():  # pooled over the passes with run weights, as in the matrices
            matrix = np.zeros((3, 3))
            np.add.at(matrix, (case, decision), weight)
            if not np.allclose(matrix, cases[task, split]['per_pass'][key]):
                raise ValueError(f'{task} {split} {key}: the decisions differ from the matrices at each pass')
        ids, group = np.unique(index['problem_id'], return_inverse=True)
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=REPLICATES).astype(float)
        prepared[task, split] = dict(index=index, weight=weight, t=t, case=case, scores=scores, decisions=decisions,
                                     group=group, draws=draws)
    return prepared


@cache
def three_cases_over_time():
    """For each test set: macro F1 and macro AUPRC of both combinations over the three cases, at each pass (the runs
    still going) and along the clock t (every run, with its latest grid row), one unweighted row per run, with each
    case's values, the current rule's 95% interval and that of the product minus the current rule, over the
    resamples of case_rows()."""
    over_time = {}
    for test, r in case_rows().items():
        index = r['index']
        passes = np.unique(index['pass_s'])
        clock, clock_rows = rows_by_clock(r['t'], index['recording'], index['problem_id'])
        o = dict(passes=passes, clock=clock)
        for when, snapshots in (('pass', [np.flatnonzero(index['pass_s'] == s) for s in passes]), ('clock', clock_rows)):
            o[f'per_{when}'], o[f'{when}_band'], o[f'{when}_difference'] = macro_by_snapshot(
                r['case'], r['decisions'], r['scores'], snapshots, r['group'], r['draws'])
        over_time[test] = o
    return over_time


@cache
def three_cases_by_setting():
    """For each test set: macro F1 and macro AUPRC of both combinations over the three cases at each N (at the base T)
    and at each T (the swept N pooled), over all grid passes of those settings' runs with run weights, with each case's
    values and the same intervals as three_cases_over_time()."""
    by_setting = {}
    for test, r in case_rows().items():
        o = {}
        for axis, (values, snapshots, fixed) in setting_axes(r['index']['N'], r['index']['T']).items():
            o[axis], o[f'{axis}_fixed'] = values, fixed
            o[f'per_{axis}'], o[f'{axis}_band'], o[f'{axis}_difference'] = macro_by_snapshot(
                r['case'], r['decisions'], r['scores'], snapshots, r['group'], r['draws'], r['weight'])
        by_setting[test] = o
    return by_setting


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


def flags(setting, rule):
    """Flags (false positives), with the false positives in bold above the 1% limit."""
    false = setting[rule]['false_positives']
    return f"{setting[rule]['flags']} ({false if within_limit(setting, rule) else f'**{false}**'})"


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


def macro_by_pass_and_clock(metric):
    """Macro F1 ('f1': the decisions at the frozen cutoffs) or macro AUPRC ('auprc': each combination's score for
    each case) over the three cases, on every test set, for both combinations: by pass (left) and by the clock t
    (right), with the current rule's 95% interval."""
    over_time = three_cases_over_time()
    fig, groups, (left, right) = two_groups(('By pass', 'By the clock $t$'), (14.5, 9.6), (len(TESTS), 1))
    for test, ax_pass, ax_clock in zip(TESTS, left, right, strict=True):
        o = over_time[test]
        for ax, x, when, step in ((ax_pass, o['passes'], 'pass', None), (ax_clock, o['clock'], 'clock', 'post')):
            if metric == 'auprc':
                ax.axhline(1 / 3, **CHANCE)
            ax.fill_between(x, *o[f'{when}_band'][metric].T, step=step, **BAND)
            for key in COMBINATIONS:
                ax.plot(x, o[f'per_{when}'][metric][key].mean(axis=1), drawstyle='steps-post' if step else 'default',
                        **COMBINATION_STYLES[key])
            ax.set_title(f'{TASKS[test[0]]} {test[1]}', loc='left')
            ax.set(ylim=(-0.02, 1.02), yticks=[0, 0.25, 0.5, 0.75, 1])
        pass_axis(ax_pass)
        clock_axis(ax_clock)
    groups[0].supxlabel('Pass', color=INK2)
    groups[1].supxlabel('Clock $t$ (1 at the first pass, about $1/N$ at the last)', color=INK2)
    for group in groups:
        group.supylabel(MACRO[metric], color=INK2)
    handles = [*(Line2D([], [], label=f'{COMBINATIONS[key]}: {COMBINATION_RULES[key]}', **COMBINATION_STYLES[key])
                 for key in COMBINATIONS),
               Patch(label='Current rule: 95% interval over resampled problems', **BAND)]
    if metric == 'auprc':
        handles.append(Line2D([], [], label='Chance: 1/3, the mean of the three shares', **CHANCE))
    fig.legend(handles=handles, loc='outside upper center', ncols=2, title=MACRO_TITLES[metric],
               title_fontproperties=TITLE_FONT)
    plt.show()


def macro_by_n_and_t(metric):
    """Macro F1 ('f1') or macro AUPRC ('auprc') over the three cases, as in macro_by_pass_and_clock, by setting: at
    each N (left) and each T (right), all grid passes of the setting's runs with run weights."""
    by_setting = three_cases_by_setting()
    fig, groups, axes = two_groups(('By $N$', 'By $T$'), (14.5, 9.6), (len(TESTS), 1))
    fixed = {'N': {}, 'T': {}}
    for test, *row in zip(TESTS, *axes, strict=True):
        o = by_setting[test]
        for axis, ax in zip(fixed, row, strict=True):
            fixed[axis][test[0]] = o[f'{axis}_fixed']
            if metric == 'auprc':
                ax.axhline(1 / 3, **CHANCE)
            ax.fill_between(o[axis], *o[f'{axis}_band'][metric].T, **BAND)
            for key in COMBINATIONS:
                ax.plot(o[axis], o[f'per_{axis}'][metric][key].mean(axis=1), marker='o',
                        markersize=SETTING_MARKERS[key], **COMBINATION_STYLES[key])
            ax.set_title(f'{TASKS[test[0]]} {test[1]}', loc='left')
            ax.set(ylim=(-0.02, 1.02), yticks=[0, 0.25, 0.5, 0.75, 1])
    for axis, group, group_axes in zip(fixed, groups, axes, strict=True):
        setting_axis(group_axes[0], axis, np.unique(np.concatenate([by_setting[test][axis] for test in TESTS])))
        group.supxlabel(setting_label(axis, fixed[axis]), color=INK2)
        group.supylabel(MACRO[metric], color=INK2)
    handles = [*(Line2D([], [], marker='o', markersize=SETTING_MARKERS[key],
                        label=f'{COMBINATIONS[key]}: {COMBINATION_RULES[key]}', **COMBINATION_STYLES[key])
                 for key in COMBINATIONS),
               Patch(label='Current rule: 95% interval over resampled problems', **BAND)]
    if metric == 'auprc':
        handles.append(Line2D([], [], label='Chance: 1/3, the mean of the three shares', **CHANCE))
    fig.legend(handles=handles, loc='outside upper center', ncols=2, title=f'{MACRO_TITLES[metric]}, by setting',
               title_fontproperties=TITLE_FONT)
    plt.show()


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
