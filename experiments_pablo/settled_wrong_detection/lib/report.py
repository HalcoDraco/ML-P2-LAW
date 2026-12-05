"""The tables and figures of report.ipynb, the report of stages 7 and 8.

The notebook calls setup() once, then one public function per table or figure, in the order below.
Every number is recomputed from saved outputs and checked against the files written when they were made:

- held_out_tests(): stage 8's scores of B and C (data/stage8/*.npz) with the thresholds frozen in stage 7,
  checked against data/stage8/results.json.
- baseline_replay(): the single-threshold baseline's replay of B and C from its cached signals, checked
  against data/baseline/results.json.
- model_scores(): the six models of stage 6 (out of fold on A, data/stage6/*/oof.npz; on B, stage 8's
  archives) and the baseline's reference signal, with bootstrap intervals over B's problems.

A function stops with an error when a check fails. These three, and the reference signal's ROC curves,
are cached: each is computed once per kernel.
"""

import json
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from matplotlib.lines import Line2D
from sklearn.metrics import auc, roc_auc_score, roc_curve

from . import baseline_rules as BR
from . import evaluate_stopping as ES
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
TITLE_FONT = dict(size=13, weight='bold')  # a figure's title, set as its legend's title so the two never overlap
PASS_TICKS = 2 ** np.arange(10)
STYLE = {
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'figure.dpi': 110,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.7,
    'axes.spines.top': False, 'axes.spines.right': False, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.frameon': False, 'legend.fontsize': 9, 'text.color': INK}

# Intervals of the model ranking: 2,000 resamples of B's problems (a problem appears in every setting, so
# problems are resampled, not runs). At each pass, AUROC needs both classes from at least 5 problems.
REPLICATES, MIN_PROBLEMS, SEED = 2000, 5, 20261205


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


def signal_roc(task, split, head):
    """ROC of the head's best single signal (chosen on A), with the heads' rows and run weights."""
    base_choices, _ = baseline_replay()
    k = BR.SPECS.index(base_choices[task]['roc'][head]['signal'])
    q, y, weight = [], [], []
    for run in (r for r in recordings() if r.task == task and BR.held_out(r) == split):
        signals = BR.recording_signals(run)
        W = signals['W']
        q.append(BR.scores(signals)[k].ravel())
        y.append((W if head == 'W' else np.repeat(W[:, -1:], W.shape[1], axis=1)).ravel())
        weight.append(np.full(W.size, 1 / W.shape[1]))
    fpr, tpr, _ = roc_curve(np.concatenate(y), np.concatenate(q), sample_weight=np.concatenate(weight))
    return fpr, tpr, auc(fpr, tpr)


@cache
def signal_rocs_on_tests():
    """signal_roc on every test set, for both heads, keyed by (task, split, head)."""
    results, _ = held_out_tests()
    return {(task, split, head): signal_roc(task, split, head) for task, split in results for head in ES.HEADS}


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


def signal_rows(task, split, head):
    """Scores, labels, problems and passes of the head's reference signal (the best on A) on a test set."""
    base_choices, _ = baseline_replay()
    k = BR.SPECS.index(base_choices[task]['roc'][head]['signal'])
    parts = []
    for run in (r for r in recordings() if r.task == task and BR.held_out(r) == split):
        signals = BR.recording_signals(run)
        W, G = signals['W'], signals['W'].shape[1]
        parts.append((BR.scores(signals)[k].ravel(), (W if head == 'W' else np.repeat(W[:, -1:], G, axis=1)).ravel(),
                      np.repeat(signals['ids'], G), np.tile(signals['passes'], len(W))))
    return [np.concatenate(part) for part in zip(*parts)]


@cache
def model_scores():
    """For each (task, head): every model of stage 6 and the reference signal on the same rows of B, with AUROC,
    95% intervals and paired differences against the chosen model; AUROC on A and log-loss; the class balance and
    AUROC at each pass. Stops if the rows or AUROCs differ from the ROC curves, or if a tree model chose another
    shape than the report says."""
    frozen = stage7_thresholds()
    results, _ = held_out_tests()
    base_choices, _ = baseline_replay()
    signal_curves = signal_rocs_on_tests()
    rng = np.random.default_rng(SEED)
    models = {}
    for task in TASKS:
        cv = json.loads((ES.REFITS / task / 'cv.json').read_text())
        with np.load(ES.REFITS / task / 'oof.npz', allow_pickle=False) as data:
            A = dict(y=np.column_stack([data[head] for head in ES.HEADS]).astype(bool), weight=data['weight'],
                     z=data['logits'], s=data['pass_s'], routes=data['routes'].tolist())
        with np.load(ES.TEST / f'{task}_B.npz', allow_pickle=False) as data:
            B = dict(y=data['y'].astype(bool), weight=data['weight'], z=data['logits'], s=data['pass_s'],
                     problem=data['problem_id'], routes=data['routes'].tolist())
        extra = None
        if 'C' in SPLITS[task]:
            with np.load(ES.TEST / f'{task}_C.npz', allow_pickle=False) as data:
                extra = dict(y=data['y'].astype(bool), s=data['pass_s'])
        if A['routes'] != list(ROUTES) or B['routes'] != list(ROUTES):
            raise ValueError(f'{task}: the saved routes are not the six of stage 6')
        ids, group = np.unique(B['problem'], return_inverse=True)
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=REPLICATES).astype(float)
        passes = np.unique(B['s'])
        for h, head in enumerate(ES.HEADS):
            y, chosen = B['y'][:, h], frozen[task]['selected'][head]
            q, y_signal, problem_signal, s_signal = signal_rows(task, 'B', head)
            if not (np.array_equal(y_signal, y) and np.array_equal(problem_signal, B['problem'])
                    and np.array_equal(s_signal, B['s'])):
                raise ValueError(f"{task} {head}: the reference signal's rows differ from the heads' rows")
            scores = {route: B['z'][:, r, h] for r, route in enumerate(ROUTES)} | {'signal': q}
            pairs = {key: pair_matrix(y, z, B['weight'], group, len(ids)) for key, z in scores.items()}
            resampled = {key: auroc(*pair, draws) for key, pair in pairs.items()}
            m = dict(chosen=chosen, passes=passes,
                     auroc_B={key: auroc(*pair) for key, pair in pairs.items()},
                     interval={key: np.percentile(r, [2.5, 97.5]) for key, r in resampled.items()},
                     against={key: np.percentile(r - resampled[chosen], [2.5, 97.5]) for key, r in resampled.items()},
                     auroc_A={route: roc_auc_score(A['y'][:, h], A['z'][:, r, h], sample_weight=A['weight'])
                              for r, route in enumerate(ROUTES)} | {'signal': base_choices[task]['roc'][head]['auroc_A']},
                     loss={route: (results[task, 'B']['loss'][head][route]['cv_A'],
                                   results[task, 'B']['loss'][head][route]['test']) for route in ROUTES},
                     params={route: cv['routes'][route][head]['selected']['params'] for route in ROUTES})
            if not (np.isclose(m['auroc_B'][chosen], results[task, 'B']['heads'][head]['auroc'])
                    and np.isclose(m['auroc_B']['signal'], signal_curves[task, 'B', head][2])):
                raise ValueError(f'{task} {head}: the AUROCs differ from the ROC curves above')

            # Class balance and AUROC at each pass: one row per run, pooling the settings still going at that pass.
            balance = {'A': np.array([A['y'][A['s'] == s, h].mean() for s in passes]),
                       'B': np.array([y[B['s'] == s].mean() for s in passes])}
            if extra is not None:
                balance['C'] = np.array([extra['y'][extra['s'] == s, h].mean() for s in passes])
            per_pass = {key: np.full(len(passes), np.nan) for key in scores}
            band = np.full((len(passes), 2), np.nan)
            for i, s in enumerate(passes):
                rows = np.flatnonzero(B['s'] == s)
                ys, gs = y[rows], group[rows]
                if min(len(np.unique(gs[ys])), len(np.unique(gs[~ys]))) < MIN_PROBLEMS:
                    continue
                for key, z in scores.items():
                    per_pass[key][i] = roc_auc_score(ys, z[rows])
                pair = pair_matrix(ys, scores[chosen][rows], np.ones(len(rows)), gs, len(ids))
                band[i] = np.nanpercentile(auroc(*pair, draws), [2.5, 97.5])  # skips resamples without both classes
            m.update(balance=balance, per_pass=per_pass, band=band,
                     overall={'A': np.average(A['y'][:, h], weights=A['weight']),
                              'B': np.average(y, weights=B['weight'])})
            models[task, head] = m
    shapes = {(p['max_leaf_nodes'], p['min_samples_leaf'], p['l2_regularization'])
              for m in models.values() for p in m['params'].values() if 'max_iter' in p}
    if shapes != {(4, 400, 1.0)}:
        raise ValueError(f'the tree models chose other shapes than the text above says: {shapes}')
    return models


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


def roc_curves():
    """Six ROC panels for W and F on Sudoku, Maze and GSM8K, with test C overlaid for GSM8K."""
    _, curves = held_out_tests()
    fig, axes = plt.subplots(len(TASKS), len(ES.HEADS), figsize=(8.2, 10), layout='constrained',
                             sharex=True, sharey=True)
    for task, row in zip(TASKS, axes, strict=True):
        for ax, head in zip(row, ES.HEADS, strict=True):
            ax.plot([0, 1], [0, 1], color=MUTED, linestyle=':', linewidth=1)
            for split in SPLITS[task]:
                fpr, tpr, stats = curves[task, split][head]
                color = SPLIT_COLORS[split]
                ax.plot(fpr, tpr, color=color, linestyle='-' if split == 'B' else '--', linewidth=1.6,
                        label=f'{split}  AUROC {stats["auroc"]:.3f}')
                for rule, (x, y) in stats['operating_points'].items():
                    ax.scatter(x, y, marker=MARKERS[rule], facecolor='white', edgecolor=color, linewidth=1.5,
                               s=48, zorder=3)
            ax.set_title(f'{TASKS[task]} · {HEAD_TITLES[head]} ({head})', loc='left')
            ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect='equal')
            ax.legend(loc='lower right')
    axes[0, 0].legend(handles=[*axes[0, 0].get_legend_handles_labels()[0],
                              Line2D([], [], marker='o', ls='', mfc='white', color=INK2, label='Done cutoff'),
                              Line2D([], [], marker='^', ls='', mfc='white', color=INK2, label='Doomed cutoff')],
                      loc='lower right')
    fig.supxlabel('False positive rate per pass', color=INK2)
    fig.supylabel('True positive rate per pass', color=INK2)
    fig.suptitle('Wrong-answer predictions on held-out runs', fontsize=13, fontweight='bold')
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


def roc_curves_against_one_signal():
    """ROC curves on B of the learned heads and of each head's best single signal; both AUROCs on every test set."""
    frozen = stage7_thresholds()
    results, curves = held_out_tests()
    base_choices, _ = baseline_replay()
    signal_curves = signal_rocs_on_tests()
    fig, axes = plt.subplots(len(TASKS), len(ES.HEADS), figsize=(8.2, 10), layout='constrained',
                             sharex=True, sharey=True)
    for task, row in zip(TASKS, axes, strict=True):
        for ax, head in zip(row, ES.HEADS, strict=True):
            ax.plot([0, 1], [0, 1], color=MUTED, linestyle=':', linewidth=1)
            fpr, tpr, stats = curves[task, 'B'][head]
            ax.plot(fpr, tpr, color=SPLIT_COLORS['B'], linewidth=1.6,
                    label=f"{ROUTES[frozen[task]['selected'][head]]}  AUROC {stats['auroc']:.3f}")
            fpr, tpr, area = signal_curves[task, 'B', head]
            ax.plot(fpr, tpr, color=INK2, linestyle='--', linewidth=1.6,
                    label=f"{BR.signal_label(base_choices[task]['roc'][head]['signal'])}  AUROC {area:.3f}")
            ax.set_title(f'{TASKS[task]} B · {HEAD_TITLES[head]} ({head})', loc='left')
            ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect='equal')
            ax.legend(loc='lower right', fontsize=8)
    fig.supxlabel('False positive rate per pass', color=INK2)
    fig.supylabel('True positive rate per pass', color=INK2)
    fig.suptitle('Learned heads (solid) against one signal (dashed) on B', fontsize=13, fontweight='bold')
    plt.show()

    rows = []
    for task, split in results:
        for head in ES.HEADS:
            signal = base_choices[task]['roc'][head]
            rows.append([f'{TASKS[task]} {split}', f'${head}$', ROUTES[frozen[task]['selected'][head]],
                         f"{curves[task, split][head][2]['auroc']:.3f}",
                         f"{BR.signal_label(signal['signal'])} ({signal['auroc_A']:.3f} on A)",
                         f'{signal_curves[task, split, head][2]:.3f}'])
    display(Markdown(table(['Test', 'Head', 'Learned head', 'Its AUROC', 'Best single signal, chosen on A',
                            'Its AUROC'], rows, align='lllrlr')))


def model_ranking():
    """Every model of stage 6, and the reference signal of the ROC comparison, ranked by AUROC on B."""
    frozen = stage7_thresholds()
    results, _ = held_out_tests()
    base_choices, _ = baseline_replay()
    models = model_scores()
    blocks, increase = [], []
    for (task, head), m in models.items():
        digits = 4 if task == 'sudoku' else 3  # Sudoku's AUROCs differ only in the fourth decimal
        rows, rank = [], 0
        for key in sorted(m['auroc_B'], key=m['auroc_B'].get, reverse=True):
            lo, hi = m['interval'][key]
            low, high = m['against'][key]
            against = 'chosen' if key == m['chosen'] else 'worse' if high < 0 else 'better' if low > 0 else 'not resolved'
            on_B, on_A = f"{m['auroc_B'][key]:.{digits}f} ({lo:.{digits}f}–{hi:.{digits}f})", f"{m['auroc_A'][key]:.{digits}f}"
            if key == 'signal':
                rows.append(['–', f"*One signal: {BR.signal_label(base_choices[task]['roc'][head]['signal'])}*", on_B,
                             against, on_A, '–', 'best of 15 signals'])
                continue
            rank += 1
            cv_loss, test_loss = m['loss'][key]
            rows.append([rank, f'**{ROUTES[key]}**' if key == m['chosen'] else ROUTES[key], on_B, against, on_A,
                         f'{cv_loss:.4f} → {test_loss:.4f}', tuned(key, m['params'][key])])
            if key == m['chosen']:
                increase.append((test_loss - cv_loss, task, head))
        blocks.append(f'**{TASKS[task]} · {HEAD_TITLES[head]} (${head}$)**\n\n' + table(
            ['Rank', 'Model', 'AUROC on B (95% interval)', 'Against the chosen model', 'AUROC on A, out of fold',
             'Log-loss, A → B', 'Tuned on A'], rows, align='rlrlrrl'))
    most, task_most, head_most = max(increase)
    loss_C = {head: results['gsm8k', 'C']['loss'][head][frozen['gsm8k']['selected'][head]]['test'] for head in ES.HEADS}
    display(Markdown('\n\n'.join(blocks)))
    display(Markdown(
        'Bold: the model chosen on A. *Against the chosen model*: the 95% interval of the paired difference in AUROC; '
        '*not resolved* when it contains 0. The reference signal was chosen by its AUROC on A, so that value is not out '
        'of fold. Log-loss in nats per run, cross-validated on A (the criterion of stage 6), '
        f'then on B. Among the six chosen heads, the largest rise from A to B was {most:.4f} nats ({TASKS[task_most]} '
        f"${head_most}$). On GSM8K C the chosen heads scored {loss_C['W']:.4f} ($W$) and {loss_C['F']:.4f} ($F$) nats."))


def class_balance():
    """The share of wrong runs at each pass, on A (training), B and C (tests)."""
    models = model_scores()
    fig, axes = plt.subplots(len(TASKS), len(ES.HEADS), figsize=(8.2, 7.8), layout='constrained', sharex=True,
                             sharey=True)
    for task, row in zip(TASKS, axes, strict=True):
        for ax, head in zip(row, ES.HEADS, strict=True):
            m = models[task, head]
            ax.axhline(50, color=MUTED, linestyle=':', linewidth=1)
            for split, share in m['balance'].items():
                ax.plot(m['passes'], 100 * share, linewidth=1.6, **SPLIT_STYLES[split])
            ax.text(0.98, 0.95, f"Overall: {100 * m['overall']['A']:.0f}% of A, {100 * m['overall']['B']:.0f}% of B",
                    transform=ax.transAxes, ha='right', va='top', fontsize=8.5, color=INK2)
            ax.set_title(f'{TASKS[task]} · {HEAD_TITLES[head]} ({head})', loc='left')
            ax.set(ylim=(-3, 103), yticks=[0, 25, 50, 75, 100])
            pass_axis(ax)
    fig.legend(handles=[Line2D([], [], linewidth=1.6, **style) for style in SPLIT_STYLES.values()],
               loc='outside upper center', ncols=3, title='Class balance at each pass', title_fontproperties=TITLE_FONT)
    fig.supxlabel('Pass', color=INK2)
    fig.supylabel('Wrong runs, % of the runs at that pass', color=INK2)
    plt.show()


def auroc_at_each_pass():
    """AUROC at each pass on B: the six models of stage 6 and the reference signal."""
    models = model_scores()
    fig, axes = plt.subplots(len(TASKS), len(ES.HEADS), figsize=(8.2, 9.8), layout='constrained', sharex=True,
                             sharey=True)
    for task, row in zip(TASKS, axes, strict=True):
        for ax, head in zip(row, ES.HEADS, strict=True):
            m = models[task, head]
            ax.axhline(0.5, color=MUTED, linestyle=':', linewidth=1)
            ax.fill_between(m['passes'], *m['band'].T, color=ROUTE_COLORS[m['chosen']], alpha=0.18, linewidth=0)
            ax.plot(m['passes'], m['per_pass']['signal'], color=INK2, linestyle='--', linewidth=1.3)
            for route, color in ROUTE_COLORS.items():
                chosen = route == m['chosen']
                ax.plot(m['passes'], m['per_pass'][route], color=color, linewidth=2.4 if chosen else 1.1,
                        zorder=3 if chosen else 2)
            ax.text(0.02, 0.04, f"Chosen on A: {ROUTES[m['chosen']]}", transform=ax.transAxes, fontsize=8.5, color=INK2)
            ax.set_title(f'{TASKS[task]} · {HEAD_TITLES[head]} ({head})', loc='left')
            ax.set(ylim=(0.35, 1.01))
            pass_axis(ax)
    fig.legend(handles=[*(Line2D([], [], color=color, linewidth=1.8, label=ROUTES[route])
                          for route, color in ROUTE_COLORS.items()),
                        Line2D([], [], color=INK2, linewidth=1.3, linestyle='--', label='One signal (best on A)')],
               loc='outside upper center', ncols=4, fontsize=8.5, title='AUROC at each pass on B',
               title_fontproperties=TITLE_FONT)
    fig.supxlabel('Pass', color=INK2)
    fig.supylabel('AUROC on B at that pass', color=INK2)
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
