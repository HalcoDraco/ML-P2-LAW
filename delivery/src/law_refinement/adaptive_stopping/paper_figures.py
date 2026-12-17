"""The report's three vector figures of adaptive stopping, settled_detection.pdf, reset_frontier.pdf and
reset_accuracy_and_passes.pdf, and its raster figure reset_by_ending.png, in results/adaptive_stopping/figures/.

Two steps, so that the figures can be drawn again without the study's outputs:
- export() runs where the study's outputs are (`output_dir` of configs/adaptive_stopping.toml; CPU, about 75 s) and
  writes results/adaptive_stopping/figure_data.json: the curves and points the figures draw, from the notebooks' own
  functions (settled_detection.summary(), reset_frontier.curve(), settled_points(), full_run_accuracy(),
  reset_best_accuracy.best_results(), reset_policies.share_ending_right()), rounded to 4 decimals of a percent, the
  curves thinned to within 0.01 of a percent (thinned()).
- draw() runs anywhere, from figure_data.json alone, with matplotlib and a LaTeX installation that has the newtx fonts
  (text.usetex). draw_reset_by_ending() needs matplotlib only: it uses matplotlib's default style and fonts.
Both run through pipeline/figures.py:
    python -m law_refinement.adaptive_stopping.pipeline.figures [--export]
"""

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from law_refinement import paths

STUDY = paths.ROOT
FIGURES = paths.RESULTS / 'adaptive_stopping' / 'figures'
DATA = paths.RESULTS / 'adaptive_stopping' / 'figure_data.json'  # exported once where the study's data is
TASKS = ('sudoku', 'maze', 'gsm8k')
# reset_best_accuracy's results kept for the figure: each policy's or reference's value and 95% interval.
BEST_KEYS = ('accuracy', 'accuracy_95', 'accuracy_minus_full', 'accuracy_minus_full_95', 'passes', 'passes_95',
             'runs', 'runs_reset', 'resets')


# --- export (where the study's outputs are) ---------------------------------------------------------------------

TOLERANCE = 0.01  # points of a percent: how far a thinned curve may pass from a dropped point (under 0.15 pt drawn)


def rounded(values, digits=4):
    return [None if not np.isfinite(v) else round(float(v), digits) for v in np.asarray(values, dtype=float).ravel()]


def thinned(x, y, tolerance=TOLERANCE):
    """The points kept from the curve (x, y) by Ramer-Douglas-Peucker: every dropped point lies within tolerance (in
    the axes' units, points of a percent) of the segment joining the kept points around it. A settled detection curve
    has up to 10,000 points, one per choice made on A, mostly along 100%; thinning keeps data.json small and changes
    nothing that the figures can show."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.zeros(len(x), dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, len(x) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        px, py = x[i + 1:j] - x[i], y[i + 1:j] - y[i]
        dx, dy = x[j] - x[i], y[j] - y[i]
        length = dx * dx + dy * dy
        along = np.clip((px * dx + py * dy) / length, 0, 1) if length > 0 else np.zeros(len(px))
        distance = np.hypot(px - along * dx, py - along * dy)
        k = int(np.argmax(distance))
        if distance[k] > tolerance:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return np.flatnonzero(keep)


def thin(data):
    """Thin every curve of the exported data in place (thinned()); the areas and points were read before."""
    for task in TASKS:
        for curve in data['settled'][task]['rules'].values():
            keep = thinned(curve['x'], curve['y'])
            curve['x'], curve['y'] = [curve['x'][i] for i in keep], [curve['y'][i] for i in keep]
        for policies in data['frontier'][task]['curves'].values():
            for curve in policies.values():
                keep = thinned(curve['accuracy'], curve['passes'])
                curve['accuracy'], curve['passes'] = ([curve['accuracy'][i] for i in keep],
                                                      [curve['passes'][i] for i in keep])
    return data


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_name(path):
    """How figure_data.json names an input file: from the repository root when it is inside it."""
    path = Path(path).resolve()
    return str(path.relative_to(STUDY)) if path.is_relative_to(STUDY) else str(path)


def export(out=DATA):
    """The figures' data, from the study's outputs. Settled detection on B: every rule's curve, its area above 95%
    with its interval and its values at the targets. The frontier on the reset part's test set B: every rule's curve
    under policies 1 to 5, the full runs' accuracy and settled detection's Chain at 100, 99 and 95%. The most accurate
    cutoffs: every policy's and reference's values. One reset of every run of A: reset_by_ending_data()."""
    from law_refinement.adaptive_stopping import reset_best_accuracy as rba
    from law_refinement.adaptive_stopping import reset_frontier as rf
    from law_refinement.adaptive_stopping import settled_detection as sd
    from law_refinement.adaptive_stopping.p2_decisions import WAYS
    from law_refinement.adaptive_stopping.reset_runs_a import RUNS

    start = time.time()
    sd.setup()  # checks the saved choices against their replay of A
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    data = {'made': time.strftime('%Y-%m-%d %H:%M'), 'commit': commit,
            'sources': {source_name(p): sha256(p) for p in (sd.CHOICES, rf.RESULTS, rba.RESULTS, RUNS)},
            'settled': {}, 'frontier': {}, 'best': {}, 'reset_by_ending': reset_by_ending_data(RUNS)}
    for task in TASKS:
        rules = {}
        for rule in ('oracle', *sd.RULES):
            s = sd.summary(task, 'B', rule)
            rules[rule] = dict(x=rounded(s['x']), y=rounded(s['y']), area=round(s['area'], 4),
                               area_95=rounded(s['area_interval']), saved=rounded(s['saved']), kept=rounded(s['kept']))
            print(f'{task} {rule}: {len(s["x"])} points, area {s["area"]:.2f} ({time.time() - start:.0f} s)', flush=True)
        data['settled'][task] = dict(test='B', targets=list(sd.TARGETS), floor=sd.FLOOR, rules=rules)

        test = rf.TESTS_SHOWN[task]
        accuracy, passes = rf.settled_points(task)
        curves = {}
        for way in WAYS:
            curves[way] = {}
            for policy, k in rf.UP_TO.items():
                x, y, _, _ = rf.curve(task, way, policy, test)
                curves[way][str(k)] = dict(accuracy=rounded(x), passes=rounded(100 * y))
        data['frontier'][task] = dict(test=test, full_run_accuracy=round(rf.full_run_accuracy(task, test), 6),
                                      settled=dict(targets=list(rf.SETTLED_TARGETS), accuracy=rounded(accuracy, 6),
                                                   passes=rounded(100 * passes, 6)),
                                      curves=curves)

        entry = rba.best_results()['tasks'][task]
        data['best'][task] = dict(test=entry['test'], full_run_accuracy=entry['full_run_accuracy'],
                                  ways={way: {policy: {key: entry['ways'][way][policy][key] for key in BEST_KEYS
                                                       if key in entry['ways'][way][policy]}
                                              for policy in ('full', *rba.SHOWN)} for way in WAYS})
    Path(out).write_text(json.dumps(thin(data), separators=(',', ':')) + '\n')
    print(f'Wrote {out} ({Path(out).stat().st_size / 1e6:.2f} MB) in {time.time() - start:.0f} s', flush=True)


def reset_by_ending_data(runs_path):
    """One reset of every run of A, its fresh run made to its end with no flag (reset_runs_a.py --check), per task
    and by how the original run ends (index 0: wrong, 1: right): the runs, the share of them whose fresh run ends
    right and that share's 95% interval over problem resamples, as reset_policies.reset_by_ending() computes them."""
    from law_refinement.adaptive_stopping import reset_policies as rp

    runs = rp.runs_of_a(runs_path)
    tasks = {}
    for task in TASKS:
        at = runs['task'] == task
        count, share, low, high = rp.share_ending_right(runs['fresh_ends_right'][at],
                                                        runs['ends_right'][at].astype(int), runs['problem'][at], 2)
        tasks[task] = dict(runs=[int(n) for n in count], share=rounded(share, 6),
                           share_95=[rounded(bounds, 6) for bounds in zip(low, high)])
    return dict(source=source_name(runs_path), tasks=tasks)


# --- drawing (anywhere) ----------------------------------------------------------------------------------------------

WIDTH = 6.772  # in: the figures' width, a text width of 210 mm - 2 x 19 mm
INK, INK2, MUTED, HAIRLINE = '#111111', '#4d4d4d', '#8c8c8c', '#e8e8e8'
# The reset part's four rules, one color each in every figure. The reports' colors (#256abf, #b87911, #008365,
# #783fb8) fail the dataviz skill's checks for marks that can sit side by side: AND and 3 cases differ by an OKLab
# deltaE x100 of 2.5 under deuteranopia (floor 6, target 8) and 13.6 in normal vision (floor 15). These are the
# nearest colors that pass with margin, in the same hues: worst pair 11.5 under protanopia or deuteranopia and 18.1
# in normal vision, contrast on white at least 3:1 (Product's orange, 3.09:1).
COLORS = {'and': '#3067c9', 'product': '#d47e09', 'chain': '#147854', 'cases': '#6d278b'}
WAYS = ('and', 'product', 'chain', 'cases')
WAY_NAMES = {'and': 'AND', 'product': 'Product', 'chain': 'Chain', 'cases': '3 cases'}
MARKERS = {'and': 'o', 'product': 's', 'chain': 'D', 'cases': '^'}  # the second channel where marks sit apart
TEST_NAMES = {'sudoku': 'Sudoku', 'maze': 'Maze', 'gsm8k': 'GSM8K'}
SPLIT_NAMES = {'B': 'B', 'BC': 'B and C'}
# Settled detection: Chain, the rule ranked first on A for every task (tables/settled_main.tex), against the strongest
# baseline, the rule without a signal and the oracle. The other two learned rules and one signal per setting are in
# tables/settled_targets.tex only (one signal per setting is never ahead of one signal across settings on B, and the
# curves overlapped).
SETTLED_SHOWN = ('chain_risk', 'baseline_all', 'truncation', 'oracle')
SETTLED_NAMES = {'chain_risk': 'Chain', 'baseline_all': 'One signal across settings', 'truncation': 'Fixed truncation',
                 'oracle': 'Oracle', 'cases_risk': '3 cases', 'or_rule': 'OR rule',
                 'baseline_setting': 'One signal per setting'}
SETTLED_STYLES = {'chain_risk': dict(color=COLORS['chain'], linewidth=1.3, zorder=4),
                  'baseline_all': dict(color=INK2, linewidth=1.0, linestyle=(0, (4.5, 1.2, 1.2, 1.2)), zorder=3),
                  'truncation': dict(color=MUTED, linewidth=1.0, linestyle=(0, (3, 1.6)), zorder=2),
                  'oracle': dict(color=INK, linewidth=0.75, zorder=1)}
FRONTIER_POLICY = '5'  # the frontier shown: policy 5
FRONTIER_ZOOM = 3      # points of accuracy below the full run's where the insets start, as the notebook's zoom
TOP = 110              # passes taken (%): the top of every axis of passes, above GSM8K's 104% (3 cases, policy 5)
# The most accurate cutoffs: the references, then policies 1 to 5 (reset_best_accuracy.SHOWN), and their ticks.
BEST_SHOWN = ('done_only', 'stop', 'reset_to_end', 'reset_done', 'resets_up_to_2', 'resets_up_to_3',
              'resets_up_to_4', 'resets_up_to_5')
BEST_TICKS = ('Done\nalone', 'Stop at\neither\nflag', 'Policy 1\n(full\nrun)', '1', '2', '3', '4', '5')


def style():
    import matplotlib as mpl

    mpl.rcParams.update({
        'text.usetex': True,
        'text.latex.preamble': r'\usepackage[T1]{fontenc}\usepackage{newtxtext,newtxmath}',
        'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7.5,
        'axes.linewidth': 0.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'text.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True,
        'axes.grid': True, 'grid.color': HAIRLINE, 'grid.linewidth': 0.4,
        'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
        'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2.5, 'axes.titlepad': 3,
        'legend.frameon': False, 'legend.handlelength': 2.4, 'legend.columnspacing': 1.6,
        'lines.solid_capstyle': 'round', 'lines.dash_capstyle': 'butt', 'lines.solid_joinstyle': 'round',
        'figure.dpi': 200, 'savefig.dpi': 600, 'pdf.fonttype': 42,
        'figure.constrained_layout.h_pad': 0.02, 'figure.constrained_layout.w_pad': 0.03,
    })


def zoomed(ax, bounds, xlim, ylim):
    """An inset of ax at bounds (axes fraction), showing xlim x ylim, with the zoomed region framed in ax and joined
    to the inset by two thin lines."""
    inset = ax.inset_axes(bounds, xlim=xlim, ylim=ylim)
    inset.tick_params(labelsize=6, length=1.8, pad=1.5)
    inset.grid(True, linewidth=0.35)
    for side in ('top', 'right'):
        inset.spines[side].set_visible(True)
    for spine in inset.spines.values():
        spine.set_linewidth(0.5)
        spine.set_edgecolor(INK2)
    inset.set_facecolor('white')
    inset.set_zorder(5)
    indicator = ax.indicate_inset_zoom(inset, edgecolor=INK2, linewidth=0.5, alpha=1)
    for connector in getattr(indicator, 'connectors', ()):
        connector.set(linewidth=0.4, color=MUTED)
    return inset


def settled_figure(data):
    """settled_detection.pdf: settled detection on B, accuracy preserved against passes saved, each panel with its zoom."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), layout='constrained', sharey=True)
    for ax, task in zip(axes, TASKS, strict=True):
        rules = data['settled'][task]['rules']
        curves = {rule: (np.array(rules[rule]['x']), np.array(rules[rule]['y'])) for rule in SETTLED_SHOWN}
        # The zoom: from 10 points of passes saved before Chain or one signal falls under 99% of the accuracy
        # (rounded down to 5), and accuracy preserved from 90%.
        first = min(curves[rule][0][np.argmax(curves[rule][1] < 99)] for rule in ('chain_risk', 'baseline_all'))
        left = 5 * np.floor((first - 10) / 5)
        top = max(y[x >= left].max() for x, y in curves.values())
        inset = zoomed(ax, (0.165, 0.15, 0.5, 0.56), (left, 100), (90, max(100.6, top + 0.5)))
        for target in (ax, inset):
            target.axhline(100, color=MUTED, linewidth=0.5, zorder=1)
            for rule, (x, y) in curves.items():
                target.plot(x, y, **SETTLED_STYLES[rule])
        inset.set_yticks([90, 95, 100])
        inset.xaxis.set_major_locator(plt.MultipleLocator(5 if 100 - left <= 25 else 10 if 100 - left <= 50 else 20))
        ax.set(xlim=(0, 100), ylim=(0, 104), xticks=np.arange(0, 101, 20), yticks=np.arange(0, 101, 20))
        ax.set_title(f"{TEST_NAMES[task]} ({data['settled'][task]['test']})", loc='left')
        ax.set_xlabel(r'Passes saved (\%)')
    axes[0].set_ylabel(r'Accuracy preserved (\%)')
    handles = [Line2D([], [], **{k: v for k, v in SETTLED_STYLES[r].items() if k != 'zorder'}) for r in SETTLED_SHOWN]
    fig.legend(handles, [SETTLED_NAMES[r] for r in SETTLED_SHOWN], loc='outside upper center', ncols=len(handles))
    return fig


def frontier_figure(data, policy=FRONTIER_POLICY):
    """The frontier of policy 5 on the reset part's test sets: passes taken against accuracy, each rule's cutoffs
    with the fewest passes on A for every accuracy on A, with settled detection's Chain and a zoom near the full
    run's accuracy."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    settled_style = dict(color=INK, linewidth=0.7, marker='o', markersize=3.2, markeredgecolor='white',
                         markeredgewidth=0.5, zorder=6)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), layout='constrained', sharey=True)
    for ax, task in zip(axes, TASKS, strict=True):
        entry = data['frontier'][task]
        full = entry['full_run_accuracy']
        curves = {way: (np.array(entry['curves'][way][policy]['accuracy']),
                        np.array(entry['curves'][way][policy]['passes'])) for way in WAYS}
        settled = np.array(entry['settled']['accuracy']), np.array(entry['settled']['passes'])
        lowest = min(x.min() for x, _ in curves.values())
        highest = max(x.max() for x, _ in curves.values())
        left, right = full - FRONTIER_ZOOM, highest + 0.25
        inside = [y[(x >= left) & (x <= right)] for x, y in (*curves.values(), settled)]
        low, high = min(v.min() for v in inside if len(v)), max(v.max() for v in inside if len(v))
        pad = 0.06 * (high - low)
        inset = zoomed(ax, (0.16, 0.42, 0.5, 0.52), (left, right), (max(0, low - pad), min(TOP, high + pad)))
        for target in (ax, inset):
            target.axhline(100, color=MUTED, linewidth=0.5, zorder=1)
            target.axvline(full, color=INK2, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
            for way, (x, y) in curves.items():
                target.plot(x, y, color=COLORS[way], linewidth=1.0, zorder=3)
            target.plot(*settled, **settled_style)
        inset.xaxis.set_major_locator(plt.MultipleLocator(1))
        inset.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set(xlim=(10 * np.floor(lowest / 10), 10 * np.ceil(highest / 10)), ylim=(0, TOP),
               yticks=np.arange(0, 101, 25))
        ax.set_title(f"{TEST_NAMES[task]} ({SPLIT_NAMES[entry['test']]})", loc='left')
        ax.set_xlabel(r'Accuracy (\%)')
    axes[0].set_ylabel(r"Passes taken (\% of the full runs')")
    handles = [Line2D([], [], color=COLORS[w], linewidth=1.0) for w in WAYS]
    handles += [Line2D([], [], **{k: v for k, v in settled_style.items() if k != 'zorder'}),
                Line2D([], [], color=INK2, linewidth=0.6, linestyle=(0, (3, 2)))]
    names = [WAY_NAMES[w] for w in WAYS] + ['Settled detection, Chain', 'Full run']
    fig.legend(handles, names, loc='outside upper center', ncols=len(handles))
    return fig


def best_figure(data, pass_limit=TOP):
    """The most accurate cutoffs on A: accuracy minus the full run's (top) and passes taken (bottom) on the reset
    part's test sets, for the references and policies 1 to 5, one mark per rule with its 95% interval."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    x = np.array([0, 1.3, 2.75, 4.05, 4.9, 5.75, 6.6, 7.45])  # the references apart, for their labels; the policies
    offsets = dict(zip(WAYS, (np.arange(len(WAYS)) - 1.5) * 0.16))
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 2.75), layout='constrained', sharex=True,
                             gridspec_kw=dict(height_ratios=(1.55, 1)))
    for ax in axes[1, 1:]:
        ax.sharey(axes[1, 0])
    for col, task in enumerate(TASKS):
        entry = data['best'][task]
        top, bottom = axes[:, col]
        for row, (ax, key, scale) in enumerate(((top, 'accuracy_minus_full', 100), (bottom, 'passes', 100))):
            ax.axhline(0 if row == 0 else 100, color=MUTED, linewidth=0.5, zorder=1)
            for way in WAYS:
                values = [entry['ways'][way][p] for p in BEST_SHOWN]
                y = np.array([scale * v[key] for v in values])
                low, high = (scale * np.array([v[f'{key}_95'] for v in values])).T
                at = x + offsets[way]
                ax.plot(at[3:], y[3:], color=COLORS[way], linewidth=0.6, alpha=0.55, zorder=2)
                ax.errorbar(at, y, yerr=(y - low, high - y), fmt='none', ecolor=COLORS[way], elinewidth=0.6, zorder=3)
                ax.plot(at, y, linestyle='', marker=MARKERS[way], markersize=3.0, color=COLORS[way],
                        markeredgecolor='white', markeredgewidth=0.4, zorder=4)
            ax.axvline((x[2] + x[3]) / 2, color=HAIRLINE, linewidth=0.8, zorder=0.4)
            ax.grid(False, axis='x')
        bottom.set(ylim=(0, pass_limit), yticks=(0, 50, 100))
        if col:
            bottom.tick_params(axis='y', labelleft=False)
        top.set_title(f"{TEST_NAMES[task]} ({SPLIT_NAMES[entry['test']]}), full run "
                      f"{100 * entry['full_run_accuracy']:.1f}\\%", loc='left')
        bottom.set_xticks(x, BEST_TICKS, fontsize=6.3, linespacing=0.92)
        bottom.tick_params(axis='x', length=0)
        bottom.set_xlim(x[0] - 0.55, x[-1] + 0.55)
        bottom.annotate('Policy $k$: at most $k$ resets', xy=((x[3] + x[-1]) / 2, 0),
                        xycoords=('data', 'axes fraction'), xytext=(0, -11.5), textcoords='offset points',
                        ha='center', va='top', fontsize=6.3)
    axes[0, 0].set_ylabel('Accuracy $-$ full run\n(points)')
    axes[1, 0].set_ylabel("Passes taken\n(\\% of full runs')")
    handles = [Line2D([], [], linestyle='', marker=MARKERS[w], markersize=3.6, color=COLORS[w],
                      markeredgecolor='white', markeredgewidth=0.4) for w in WAYS]
    fig.legend(handles, [WAY_NAMES[w] for w in WAYS], loc='outside upper center', ncols=len(WAYS),
               handlelength=1.2)
    return fig


FIGURE_MAKERS = {'settled_detection': settled_figure, 'reset_accuracy_and_passes': best_figure,
                 'reset_frontier': frontier_figure}


def draw(path=DATA, folder=FIGURES, names=tuple(FIGURE_MAKERS), *, reset_pass_limit=TOP):
    import matplotlib

    matplotlib.use('pdf')
    import matplotlib.pyplot as plt

    style()
    data = json.loads(Path(path).read_text())
    for name in names:
        options = {'pass_limit': reset_pass_limit} if name == 'reset_accuracy_and_passes' else {}
        fig = FIGURE_MAKERS[name](data, **options)
        out = Path(folder) / f'{name}.pdf'
        fig.savefig(out, metadata={'CreationDate': None, 'ModDate': None, 'Creator': None, 'Producer': None})
        plt.close(fig)
        print(f'{out.relative_to(STUDY) if out.is_relative_to(STUDY) else out}  <-  {Path(path).name}')


# --- reset_by_ending.png: matplotlib's default style, a raster figure ------------------------------------------------

# Index 0: the original run ended wrong, 1: it ended right (reset_by_ending_data()).
ENDING_LABELS = ('Original run ended wrong', 'Original run ended right')
ENDING_COLORS = ('#ae6937', '#356991')
ENDING_INK, ENDING_AXIS, ENDING_GRID = '#23313e', '#667481', '#e0e5ea'  # interval bars; the two axis lines; grid lines
ENDING_SIZE, ENDING_DPI = (6.2, 3.05), 245  # inches, dots per inch: 1519 x 747 pixels
ENDING_OFFSET, ENDING_WIDTH = 0.19, 0.34    # each bar's offset from its task's position, and its width
# Font sizes (pt), in matplotlib's default font: y tick labels, runs under the bars, task names, y label, legend.
ENDING_FONTS = dict(ticks=9, runs=9, tasks=11, label=10, legend=9.7)


def reset_by_ending_figure(data):
    """One reset of every run of A, its fresh run made to its end with no flag: per task, the share of fresh runs that
    end right when the original run ended wrong (left bar) and right (right bar), with its 95% interval over problem
    resamples, and the runs of each group under its bar. Call it in matplotlib's default style
    (draw_reset_by_ending())."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    entry = data['reset_by_ending']['tasks']
    fig, ax = plt.subplots(figsize=ENDING_SIZE, dpi=ENDING_DPI)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.22, top=0.84)
    ticks, labels = [], []
    for i, task in enumerate(TASKS):
        values = entry[task]
        for ends, (offset, color, label) in enumerate(zip((-ENDING_OFFSET, ENDING_OFFSET), ENDING_COLORS,
                                                          ENDING_LABELS)):
            share = 100 * values['share'][ends]
            low, high = (100 * bound for bound in values['share_95'][ends])
            ax.bar(i + offset, share, width=ENDING_WIDTH, color=color, zorder=3, label=None if i else label)
            ax.errorbar(i + offset, share, yerr=[[share - low], [high - share]], color=ENDING_INK, elinewidth=1,
                        capsize=2.5, capthick=1, zorder=4)
            ticks.append(i + offset)
            labels.append(f"{values['runs'][ends]:,}")
        ax.text(i, -0.125, TEST_NAMES[task], transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=ENDING_FONTS['tasks'])
    ax.set_xticks(ticks, labels, fontsize=ENDING_FONTS['runs'])
    for label, color in zip(ax.get_xticklabels(), ENDING_COLORS * len(TASKS)):
        label.set_color(color)
    ax.tick_params(axis='x', length=0, pad=4.6)
    ax.set_xlim(-0.55, len(TASKS) - 0.45)
    ax.set_ylim(0, 103)
    ax.set_yticks(range(0, 101, 10))
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.tick_params(axis='y', labelsize=ENDING_FONTS['ticks'])
    ax.set_ylabel('Fresh run correct (%)', fontsize=ENDING_FONTS['label'])
    ax.grid(axis='y', color=ENDING_GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(ENDING_AXIS)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.025), ncol=2, frameon=False, fontsize=ENDING_FONTS['legend'])
    return fig


def draw_reset_by_ending(path=DATA, folder=FIGURES):
    """reset_by_ending.png from figure_data.json, in matplotlib's default style whatever style() has set."""
    import matplotlib.pyplot as plt

    data = json.loads(Path(path).read_text())
    out = Path(folder) / 'reset_by_ending.png'
    with plt.style.context('default'):
        fig = reset_by_ending_figure(data)
        fig.savefig(out, dpi=ENDING_DPI)
    plt.close(fig)
    print(f'{out.relative_to(STUDY) if out.is_relative_to(STUDY) else out}  <-  {Path(path).name}')
