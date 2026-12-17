"""Part 2 head report, from stages 13, 14 and 16. Its notebook is not delivered; models_report and the pipeline's
summaries import its names.

Plots and rankings read saved scores. Configurations and operating points come from A. B provides the held-out
metrics and problem resamples (with C, the original study's extra GSM8K test, where it was recorded).
"""

import json
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve, roc_curve

from . import baseline_rules as br
from . import report
from .p2_accuracy import accuracy_policies
from .p2_decisions import cutoffs
from .p2_evaluate import areas, labels_of, mask_of, outputs_of
from .p2_heads import COMBINED, OPTIONS, RECURRENT, ROUTES, STAGE13, STAGE14
from .p2_rows import BINARY_HEADS, HEADS, sha256
from .report import (CHANCE, INK2, MIN_PROBLEMS, MUTED, SPLITS, TASKS, TESTS, TITLE_FONT, baseline_results,
                     bootstrap_areas, clock_axis, clock_of_rows, evaluated_rows, frozen_ways, pass_axis, problem_draws,
                     rows_by_clock, setting_axes, setting_axis, signal_rows, stage16_results, table, training_rows,
                     two_groups)


HEAD_NAMES = {'W': '$W$', 'F': '$F$', 'F_given_W': '$F\\mid W$', 'cases': '3 cases'}
HEAD_TITLES = {'W': '$W$ · Wrong now', 'F': '$F$ · Ends wrong', 'F_given_W': '$F\\mid W$ · Ends wrong'}
BASE_NAMES = {'signals': 'Signals', 'route_a_pca': 'Route A with PCA', 'route_a_full': 'Full-vector Route A',
              'route_b_plus': 'Route B+s'}
NAMES = BASE_NAMES | {'combined_a': 'Combined A', 'combined_b_plus': 'Combined B+s'} | {
    route: f'Recurrent · {BASE_NAMES[base]}' for route, base in RECURRENT.items()
}
BASE_COLORS = dict(zip(BASE_NAMES, ('#257b64', '#b47b11', '#285eb0', '#a54471'), strict=True))
ROUTE_STYLES = {route: dict(color=color) for route, color in BASE_COLORS.items()} | {
    route: dict(color=BASE_COLORS[base], linestyle='-.') for route, base in COMBINED.items()
} | {route: dict(color=BASE_COLORS[base], linestyle='--') for route, base in RECURRENT.items()}
SPLIT_STYLES = {'A': dict(color=INK2, label='A'), 'B': dict(color='#2a78d6', label='B'),
                'C': dict(color='#c95e27', linestyle='--', label='C')}
LOSS_NAMES = {'off': 'Log-loss', 'on': 'Focal'}
METRICS = {'auprc': 'AUPRC', 'auroc': 'AUROC'}
CASE_TITLES = ('Right now', 'Wrong now, ends wrong', 'Wrong now, ends right')


def setup():
    report.setup()


@cache
def configurations(task):
    path = STAGE14 / task / 'selected.json'
    if sha256(path) != frozen_ways()[task]['stage14_sha256']['selected.json']:
        raise ValueError(f'{path}: does not match the configurations frozen on A')
    selected = json.loads(path.read_text())['heads']
    cv_path = STAGE13 / task / 'cv.json'
    if sha256(cv_path) != frozen_ways()[task]['stage13_sha256']['cv.json']:
        raise ValueError(f'{cv_path}: does not match the complexity choices frozen on A')
    return selected, json.loads(cv_path.read_text())['configs']


def chosen_config(task, head):
    selected = configurations(task)[0][head]
    return selected['route'], selected['option']


def route_options(task, head):
    """One loss option per route in the diagnostic plots, chosen by A's CV log-loss."""
    _, cv = configurations(task)
    return {route: min(OPTIONS, key=lambda option: cv[route][option][head]['selected']['mean']) for route in ROUTES}


def reference_signal(task, head):
    # The unconditional F signal was frozen before the test sets were read. Apply it to the W = 1 rows for F given W.
    choices, _ = baseline_results('baseline_setting')
    return choices[task]['roc']['W' if head == 'W' else 'F']['signal']


def chosen_scores(task, rows, head):
    return outputs_of(rows, *chosen_config(task, head), head)


def curves(y, scores, weight):
    precision, recall, _ = precision_recall_curve(y, scores, sample_weight=weight, drop_intermediate=True)
    fpr, tpr, _ = roc_curve(y, scores, sample_weight=weight)
    metric = areas(y, scores[:, None], weight)
    return (recall, precision, metric['auprc']), (fpr, tpr, metric['auroc'])


def draw_curves(axes, y, z, weight, label, style):
    data = curves(y, z, weight)
    for ax, (x, values, area) in zip(axes, data, strict=True):
        ax.plot(x, values, linewidth=1.7, label=f'{label} · {area:.3f}', **style)
    return {metric: area for metric, (_, _, area) in zip(METRICS, data, strict=True)}


def curve_panels(heads, tests):
    fig, _, axes = two_groups(('Precision–recall · AUPRC', 'ROC · AUROC'),
                              (17, 3 * len(tests)), (len(tests), len(heads)))
    for grid, x_label, y_label in zip(axes, ('Recall', 'False positive rate'),
                                     ('Precision', 'True positive rate'), strict=True):
        for ax in grid.flat:
            ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        for ax in grid[-1]:
            ax.set_xlabel(x_label)
        for ax in grid[:, 0]:
            ax.set_ylabel(y_label)
    for ax in axes[1].flat:
        ax.plot([0, 1], [0, 1], **CHANCE)
    return fig, axes


def mark_operating_point(axes, y, positive, weight, color, marker):
    tp = weight[positive & y].sum()
    pred = weight[positive].sum()
    recall = tp / weight[y].sum()
    axes[1].scatter((pred - tp) / weight[~y].sum(), recall, s=26, marker=marker, color=color, zorder=4)
    if pred:
        axes[0].scatter(recall, tp / pred, s=26, marker=marker, color=color, zorder=4)


def operating_points(axes, task, head, y, scores, weight, color):
    """Mark the calibrated AND cutoffs on each marginal head curve."""
    if head not in ('W', 'F'):
        return
    done, doomed = cutoffs(accuracy_policies()[task]['ways']['and'])
    points = [(scores > doomed, '^')] if np.isfinite(doomed) else []
    if head == 'W' and np.isfinite(done):
        points.append((scores >= -done, 'o'))  # complement of the strict done decision
    for positive, marker in points:
        mark_operating_point(axes, y, positive, weight, color, marker)


def plot_binary_curves(with_signal):
    tests = TESTS if with_signal else tuple((task, 'B') for task in TASKS)
    fig, axes = curve_panels(BINARY_HEADS, tests)
    for i, (task, split) in enumerate(tests):
        splits = (split,) if with_signal else SPLITS[task]
        for j, head in enumerate(BINARY_HEADS):
            panels = (axes[0][i, j], axes[1][i, j])
            for test in splits:
                rows = evaluated_rows(task, test)
                keep = mask_of(rows, head)
                y = labels_of(rows, head)[keep]
                z, weight = chosen_scores(task, rows, head)[keep, 0], rows['weight'][keep]
                style = SPLIT_STYLES[test].copy()
                label = style.pop('label')
                metrics = draw_curves(panels, y, z, weight, 'Model' if with_signal else label, style)
                panels[0].axhline(np.average(y, weights=weight), color=style['color'], linestyle=':', linewidth=0.8)
                saved = stage16_results()[task][test]['heads'][head]
                route, option = chosen_config(task, head)
                if not all(np.isclose(value, saved[route][option][key]) for key, value in metrics.items()):
                    raise ValueError(f'{task} {test} {head}: curves differ from stage 16 metrics')
                if with_signal:
                    signal = reference_signal(task, head)
                    q = signal_rows(task, test)[br.SPECS.index(signal), keep]
                    draw_curves(panels, y, q, weight, br.signal_label(signal), dict(color=MUTED, linestyle='--'))
                else:
                    operating_points(panels, task, head, y, z, weight, style['color'])
            for ax in panels:
                title = f'{TASKS[task]} {split}' if with_signal else TASKS[task]
                ax.set_title(f'{title} · {HEAD_TITLES[head]}', loc='left', fontsize=9.5)
                ax.legend(loc='best', fontsize=7.5)
    if not with_signal:
        fig.legend(handles=[Line2D([], [], marker='o', color=INK2, linestyle='none', label='Done boundary on $W$'),
                            Line2D([], [], marker='^', color=INK2, linestyle='none', label='AND doomed boundary')],
                   loc='outside upper center', ncols=2, title='First-stop cutoffs selected on A')
    plt.show()


def pr_and_roc_curves():
    plot_binary_curves(with_signal=False)


def pr_and_roc_curves_against_one_signal():
    plot_binary_curves(with_signal=True)


def three_case_curves():
    fig, axes = curve_panels(CASE_TITLES, tuple(TASKS))
    for i, task in enumerate(TASKS):
        cuts = cutoffs(accuracy_policies()[task]['ways']['cases'])
        for split in SPLITS[task]:
            rows = evaluated_rows(task, split)
            scores = chosen_scores(task, rows, 'cases')
            for k, title in enumerate(CASE_TITLES):
                panels = [grid[i, k] for grid in axes]
                label = rows['cases_label'] == k
                style = {key: value for key, value in SPLIT_STYLES[split].items() if key != 'label'}
                draw_curves(panels, label, scores[:, k], rows['weight'], split, style)
                panels[0].axhline(np.average(label, weights=rows['weight']), linestyle=':', linewidth=0.8,
                                  color=style['color'])
                if k < len(cuts) and np.isfinite(cuts[k]):
                    marker = ('o', '^')[k]
                    mark_operating_point(panels, label, scores[:, k] > cuts[k], rows['weight'], style['color'], marker)
                for ax in panels:
                    ax.set_title(f'{TASKS[task]} · {title}', loc='left', fontsize=9.5)
                    ax.legend(loc='best', fontsize=8)
    fig.legend(handles=[Line2D([], [], marker='o', color=INK2, linestyle='none', label='Done boundary'),
                        Line2D([], [], marker='^', color=INK2, linestyle='none', label='Doomed boundary')],
               loc='outside upper center', ncols=2, title='3-case cutoffs selected on A')
    plt.show()


def head_data(rows, head):
    """Labels and weights on the correct evaluation population for a head."""
    mask = mask_of(rows, head)
    return mask, labels_of(rows, head)[mask], rows['weight'][mask]


def rank_interval(draws):
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return f'[{lo:.3f}, {hi:.3f}]'


def boot_head(head, y, z, w, group, draws, *, roc=False):
    if head != 'cases':
        return bootstrap_areas(y, z[:, 0], w, group, draws, roc=roc)
    values = [bootstrap_areas(y == k, z[:, k], w, group, draws, roc=roc) for k in range(3)]
    return np.mean([v[0] for v in values], axis=0), np.mean([v[1] for v in values], axis=0) if roc else None


@cache
def ranking(task, head):
    """A out-of-fold areas, test metrics, and paired B bootstrap samples per configuration."""
    data = stage16_results()[task]
    train, test = training_rows(task), evaluated_rows(task, 'B')
    on_A, y_A, w_A = head_data(train, head)
    on_B, y_B, w_B = head_data(test, head)
    group, draws = problem_draws(test['problem_id'][on_B])
    _, cv = configurations(task)
    models = {}
    for route in ROUTES:
        for option in OPTIONS:
            z_A = outputs_of(train, route, option, head)[on_A]
            z_B = outputs_of(test, route, option, head)[on_B]
            a, b = areas(y_A, z_A, w_A), data['B']['heads'][head][route][option]
            if any(not np.isclose(value, b[key]) for key, value in areas(y_B, z_B, w_B).items()):
                raise ValueError(f'{task} {head} {route} {option}: ranked areas differ from stage 16')
            sampled = boot_head(head, y_B, z_B, w_B, group, draws)[0]
            fresh = data['B'].get('heads_B1_B3', {}).get(head, {}).get(route, {}).get(option)
            extra = data['C']['heads'][head][route][option] if 'C' in data else fresh
            models[route, option] = dict(A=a, B=b, extra=extra, draws=sampled, params=cv[route][option][head]['selected']['params'])
    return models


def config_summary(params):
    keys = {'leaves': 'leaves', 'min_leaf': 'min leaf', 'l2': 'L2', 'trees': 'trees', 'components': 'PCs',
            'C': 'C', 'hidden': 'units', 'weight_decay': 'decay'}
    return ', '.join(f'{keys.get(key, key)} {value:g}' for key, value in params.items())


def selected_heads():
    lines = []
    for task in TASKS:
        data = stage16_results()[task]
        for head in HEADS:
            route, option = chosen_config(task, head)
            b = data['B']['heads'][head][route][option]
            extra = (data['C']['heads'] if task == 'gsm8k' else data['B']['heads_B1_B3'])[head][route][option]
            lines.append([TASKS[task], HEAD_NAMES[head], NAMES[route], LOSS_NAMES[option],
                          f"{b['cv_A']:.4f}", f"{b['auprc']:.3f}", f"{b['auroc']:.3f}",
                          f"{extra['auprc']:.3f} / {extra['auroc']:.3f}"])
    display(Markdown(table(['Task', 'Head', 'Route chosen on A', 'Loss', 'CV log-loss on A', 'AUPRC B', 'AUROC B',
                            'AUPRC / AUROC on B1–B3 or C'], lines, align='llllrrrr')))


def model_ranking():
    for task in TASKS:
        blocks = []
        for head in HEADS:
            models = ranking(task, head)
            chosen = chosen_config(task, head)
            lines = []
            for config, m in sorted(models.items(), key=lambda item: -item[1]['B']['auprc']):
                route, option = config
                name = f'{NAMES[route]} · {LOSS_NAMES[option]}'
                b, extra = m['B'], m['extra']
                lines.append([f'**{name}**' if config == chosen else name, config_summary(m['params']),
                              f"{m['A']['auprc']:.3f}", f"{b['auprc']:.3f} {rank_interval(m['draws'])}",
                              '—' if config == chosen else rank_interval(m['draws'] - models[chosen]['draws']),
                              f"{b['auroc']:.3f}", f"{extra['auprc']:.3f} / {extra['auroc']:.3f}",
                              f"{b['cv_A']:.4f}", f"{b['overfitting_A']:+.4f}",
                              f"{b['log_loss']:.4f}", f"{b['log_loss'] - b['cv_A']:+.4f}"])
            extra_label = 'C' if task == 'gsm8k' else 'B1–B3'
            blocks.append(f'**{HEAD_NAMES[head]}**\n\n' + table(
                ['Configuration', 'Complexity', 'AUPRC A', 'AUPRC B [95% CI]', 'Δ vs A choice [95% CI]', 'AUROC B',
                 f'AUPRC / AUROC {extra_label}', 'CV loss A', 'CV − train A', 'Loss B', 'B − CV A'],
                lines, align='llrrrrrrrrr'))
        display(Markdown(f'<details>\n<summary>{TASKS[task]} · all configurations ranked on B</summary>\n\n' +
                         '\n\n'.join(blocks) + '\n\n</details>'))


def factor_pairs():
    for route in ROUTES:
        yield 'Focal − log-loss', (route, 'on'), (route, 'off')
    for family, routes in (('Recurrent − base', RECURRENT), ('Combined − base', COMBINED)):
        for route, base in routes.items():
            for option in OPTIONS:
                yield family, (route, option), (base, option)


def factor_summaries():
    for task in TASKS:
        blocks, total = [], {}
        for head in HEADS:
            models = ranking(task, head)
            lines = []
            for family, above, below in factor_pairs():
                a, b = models[above], models[below]
                delta = a['B']['auprc'] - b['B']['auprc']
                paired = a['draws'] - b['draws']
                lo, hi = np.nanpercentile(paired, [2.5, 97.5])
                counts = total.setdefault(family, [0, 0, 0])
                counts[0 if lo > 0 else 1 if hi < 0 else 2] += 1
                name = f'{NAMES[above[0]]} · {LOSS_NAMES[above[1]]}'
                reference = f'{NAMES[below[0]]} · {LOSS_NAMES[below[1]]}'
                lines.append([family, name, reference, f'{delta:+.4f}', f'[{lo:+.4f}, {hi:+.4f}]'])
            blocks.append(f'**{HEAD_NAMES[head]}**\n\n' + table(
                ['Comparison', 'Model', 'Reference', 'Δ AUPRC B', 'Paired 95% interval'], lines, align='lllrr'))
        display(Markdown(f'**{TASKS[task]}**\n\n' + table(
            ['Comparison', 'Intervals above 0', 'Below 0', 'Crossing 0'],
            [[key, *counts] for key, counts in total.items()]) +
            f'\n\n<details>\n<summary>{TASKS[task]} · paired AUPRC differences by head and route</summary>\n\n' +
            '\n\n'.join(blocks) + '\n\n</details>'))


@cache
def snapshots(task, split, axis):
    rows = training_rows(task) if split == 'A' else evaluated_rows(task, split)
    if axis == 'pass':
        x = np.unique(rows['pass_s'])
        return x, [np.flatnonzero(rows['pass_s'] == s) for s in x]
    if axis == 'clock':
        return rows_by_clock(clock_of_rows(task, rows), rows['recording'], rows['problem_id'])
    x, groups, _ = setting_axes(rows['N'], rows['T'])[axis]
    return x, groups


def share_at_snapshots(rows, head, groups):
    keep, y = mask_of(rows, head), labels_of(rows, head)
    shares = []
    for group in groups:
        labels = y[group[keep[group]]]
        if head == 'cases':
            shares.append(np.bincount(labels, minlength=3) / len(labels))
        else:
            shares.append(labels.mean() if len(labels) else np.nan)
    return np.asarray(shares)


def class_balance():
    fig, groups, axes = two_groups(('By pass', 'Along the clock'), (17, 8.6), (len(TASKS), len(HEADS)))
    for group, grid, axis in zip(groups, axes, ('pass', 'clock'), strict=True):
        for i, task in enumerate(TASKS):
            for j, head in enumerate(HEADS):
                ax = grid[i, j]
                for split in ('A', *SPLITS[task]):
                    rows = training_rows(task) if split == 'A' else evaluated_rows(task, split)
                    x, points = snapshots(task, split, axis)
                    share = share_at_snapshots(rows, head, points)
                    if head == 'cases':
                        share = share[:, 1:]  # The right-now share is the complement of the two wrong-now shares.
                    ax.plot(x, share, linewidth=1.45, **SPLIT_STYLES[split])
                    if head == 'cases':
                        ax.lines[-1].set_linestyle(':')
                (pass_axis if axis == 'pass' else clock_axis)(ax)
                ax.set_title(f'{TASKS[task]} · {HEAD_NAMES[head]}', loc='left', fontsize=9.5)
                ax.set(ylim=(-0.02, 1.02), yticks=[0, 0.5, 1])
        group.supxlabel('Pass $s$' if axis == 'pass' else 'Clock $t_s$', color=INK2)
    handles = [Line2D([], [], **style) for style in SPLIT_STYLES.values()]
    fig.legend(handles=handles, loc='outside upper center', ncols=3, title='Positive class share',
               title_fontproperties=TITLE_FONT)
    plt.show()


@cache
def snapshot_areas(task, head, axis):
    rows = evaluated_rows(task, 'B')
    y, eligible = labels_of(rows, head), mask_of(rows, head)
    x, groups = snapshots(task, 'B', axis)
    options = route_options(task, head)
    model_scores = {route: outputs_of(rows, route, option, head) for route, option in options.items()}
    if head != 'cases':
        signal = reference_signal(task, head)
        model_scores['signal'] = signal_rows(task, 'B')[br.SPECS.index(signal), :, None]
    values = {metric: {key: np.full(len(x), np.nan) for key in model_scores} for metric in METRICS}
    bands = {metric: np.full((len(x), 2), np.nan) for metric in METRICS}
    chance = np.full(len(x), np.nan)
    drawn_group, draws = problem_draws(rows['problem_id'])
    chosen = chosen_config(task, head)[0]
    for i, at in enumerate(groups):
        at = at[eligible[at]]
        labels, group = y[at], drawn_group[at]
        subsets = (labels, ~labels) if head != 'cases' else tuple(labels == k for k in range(3))
        if min(len(np.unique(group[b])) for b in subsets) < MIN_PROBLEMS:
            continue
        weight = rows['weight'][at] if axis in ('N', 'T') else np.ones(len(at))
        chance[i] = 1 / 3 if head == 'cases' else np.average(labels, weights=weight)
        for route, outputs in model_scores.items():
            for metric, value in areas(labels, outputs[at], weight).items():
                values[metric][route][i] = value
        for metric, boot in zip(METRICS, boot_head(head, labels, model_scores[chosen][at], weight, group, draws, roc=True),
                                strict=True):
            bands[metric][i] = np.nanpercentile(boot, [2.5, 97.5])
    return x, values, bands, chance


def plot_areas(area, axes_names):
    titles = {'pass': 'By pass', 'clock': 'Along the clock', 'N': 'By $N$', 'T': 'By $T$'}
    fig, groups, axes = two_groups([titles[axis] for axis in axes_names], (19, 9), (len(TASKS), len(HEADS)))
    for group, grid, axis in zip(groups, axes, axes_names, strict=True):
        for i, task in enumerate(TASKS):
            for j, head in enumerate(HEADS):
                ax = grid[i, j]
                x, values, band, chance = snapshot_areas(task, head, axis)
                chosen = chosen_config(task, head)[0]
                for route in ROUTES:
                    ax.plot(x, values[area][route], linewidth=1.7 if route == chosen else 0.9,
                            alpha=1 if route == chosen else 0.6, zorder=3 if route == chosen else 2,
                            marker='.' if axis in ('N', 'T') else None, **ROUTE_STYLES[route])
                ax.fill_between(x, *band[area].T, color=ROUTE_STYLES[chosen]['color'], alpha=0.13, linewidth=0)
                if head != 'cases':
                    ax.plot(x, values[area]['signal'], color=MUTED, linestyle='--', linewidth=1.1)
                if area == 'auprc':
                    ax.plot(x, chance, **CHANCE)
                else:
                    ax.axhline(0.5, **CHANCE)
                if axis == 'pass':
                    pass_axis(ax)
                elif axis == 'clock':
                    clock_axis(ax)
                else:
                    setting_axis(ax, axis, sorted({val for t in TASKS for val in snapshots(t, 'B', axis)[0]}))
                ax.set_title(f'{TASKS[task]} · {HEAD_NAMES[head]}', loc='left', fontsize=9.5)
                ax.set(ylim=(-0.02, 1.02), yticks=[0, 0.5, 1])
        group.supxlabel({'pass': 'Pass $s$', 'clock': 'Clock $t_s$', 'N': 'Pass budget $N$', 'T': 'Temperature $T$'}[axis],
                        color=INK2)
    handles = [Line2D([], [], label=NAMES[key], **ROUTE_STYLES[key]) for key in ROUTES]
    handles += [Line2D([], [], color=MUTED, linestyle='--', label='Reference signal'),
                Line2D([], [], **CHANCE, label='Chance')]
    fig.legend(handles=handles, loc='outside upper center', ncols=4, title=f'{METRICS[area]} on B',
               title_fontproperties=TITLE_FONT)
    plt.show()


def area_by_pass_and_clock(area):
    plot_areas(area, ('pass', 'clock'))


def area_by_n_and_t(area):
    plot_areas(area, ('N', 'T'))
