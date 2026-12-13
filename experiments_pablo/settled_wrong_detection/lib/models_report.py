"""The decisions report, models_report.ipynb: the four learned rules' decisions (done, doomed or continue) at the reset
report's most accurate cutoffs on A (Pablo's request of 2026-12-13).

Until 2026-12-13 this report was report.ipynb. It used the keep-answer cutoffs of p2_accuracy (AND with three cutoffs,
and_three_cutoffs) and showed argmax, part 1's AND and both one-signal baselines beside the four rules. Those views stay
in report.py, outside every notebook. Pablo asked to "update report.ipynb to make it use the cutoffs chosen for the best
accuracy possible obtained in reset_policies.ipynb", to rename it and to re-format it (AGENTS.md, "The decisions report
at the most accurate cutoffs").

- Rules: AND, Product, Chain and 3 cases with stage 14's heads refit on all of A (reset_policies.frozen_heads), scored
  as in the reset report (p2_decisions.way_scores): AND's doomed flag has one cutoff for both heads.
- Test sets: the reset report's, Sudoku B, Maze B, and GSM8K B and C pooled (a problem of B and one of C are different
  problems), from stage 16's archive.
- Cutoffs (CUTSETS): per task and rule, the reset report's most accurate pair on A (reset_best_accuracy, its
  results.json) for three uses of the flags: stopping at either flag ('stop'), policy 1 ('reset_done') and policy 5
  ('resets_up_to_5').
- First flag: as in the reset report and stage 16 (p2_cutoffs.replay_actions). The first flag on the pass grid decides
  and done wins a tie. A run with no flag counts at N, as continue. Only the recorded run's first flag is counted, never
  the fresh runs'. A flag outside its own case (FALSE_FLAGS: done while wrong now, doomed while right now or ending
  right) is framed in red.
- By pass, along the clock and by N and T: each row's decision at each set of cutoffs (done if its score passes the
  done cutoff, else doomed if its score passes, else continue). Rows after a run's first flag count too, so the views
  measure the heads, not the runs' paths. Macro F1 against the cases at each set of cutoffs; macro AUPRC of the three
  case scores, which need no cutoff.

setup() applies the style and stops unless the replays reproduce the reset report's results.json. Under stopping at
either flag it checks the runs, accuracy, passes and doomed flags; under policies 1 and 5, the runs reset, case by case.
It also stops unless each row's decision gives the same first flags. The notebook calls, in order: chosen_heads();
confusion_at_the_first_flag() for each set of cutoffs; macro_by_pass_and_clock('f1') and ('auprc');
macro_by_n_and_t('f1') and ('auprc'); cutoffs(); flags_by_setting().
"""

from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, Markdown, display
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.special import expit
from sklearn.metrics import average_precision_score

from . import report as rp
from .p2_cutoffs import CASES as CASE_KEYS, replay_actions
from .p2_decisions import WAY_HEADS, WAYS
from .p2_evaluate import chosen_outputs
from .reset_best_accuracy import RESULTS, best_results
from .reset_frontier import TEST_NAMES
from .reset_policies import frozen_heads


CUTSETS = {'stop': 'Stop at either flag', 'reset_done': 'Policy 1', 'resets_up_to_5': 'Policy 5'}
USES = {'stop': 'done or doomed stops the run and keeps its answer',
        'reset_done': 'done stops the run, doomed resets it, at most 1 reset',
        'resets_up_to_5': 'done stops the run, doomed resets it, at most 5 resets'}
FLAGS = ('done', 'doomed')
FALSE_FLAGS = dict(done=(1, 2), doomed=(0, 2))  # each flag's cases other than its own (rows of report.CASES)
FALSE_LABEL = 'Flag outside its own case: done while wrong now, doomed while right now or ending right'
HEADS = ('W', 'F', 'F_given_W', 'cases')
HEAD_TEXT = {'W': '$W$: wrong now', 'F': '$F$: ends wrong', 'F_given_W': '$F \\mid W$: ends wrong, if wrong now',
             'cases': '3 cases: right now; wrong now, ends wrong; wrong now, ends right'}
MACRO = {'f1': 'Macro F1 at the most accurate cutoffs on A, one row per use of the flags',
         'auprc': 'Macro AUPRC of the case scores, no cutoff'}
AXIS_TITLES = {'pass': 'By pass', 'clock': 'Along the recorded clock', 'N': 'By $N$', 'T': 'By $T$'}
AXIS_LABELS = {'pass': 'Pass $s$', 'clock': 'Clock $t_s$', 'N': 'Pass budget $N$', 'T': 'Temperature $T$'}
PASS_TICKS = 4 ** np.arange(5)  # sparser than report.PASS_TICKS: three panels per group


# --- the rules' scores, cutoffs and decisions --------------------------------------------------------------------------

def tasks():
    return tuple(best_results()['tasks'])


def test_label(task):
    return f"{rp.TASKS[task]} {TEST_NAMES[best_results()['tasks'][task]['test']]}"


def splits_of(task):
    test = best_results()['tasks'][task]['test']
    return ('B', 'C') if test == 'BC' else (test,)


def rule_cutoffs(task, way, cutset):
    """A rule's done and doomed cutoffs at one use of the flags, on its scores (p2_decisions.way_scores); +inf (null in
    results.json) never fires."""
    entry = best_results()['tasks'][task]['ways'][way][cutset]
    return np.array([np.inf if c is None else c for c in (entry['done_cut'], entry['doomed_cut'])])


def cutoff_probabilities(way, done_cut, doomed_cut):
    """A rule's cutoffs as the notebook's table of rules writes them: tau_W (done: p(W) < tau_W, or for 3 cases
    p(right now) > 1 - tau_W), and doomed's tau_D (AND: p(W) > tau_D and p(F) > tau_D) or theta (a product of
    probabilities, or p(wrong now, ends wrong), above theta). None for a cutoff that never fires."""
    done = None if done_cut is None else float(-np.expm1(done_cut) if way == 'cases' else expit(-done_cut))
    doomed = None if doomed_cut is None else float(expit(doomed_cut) if way == 'and' else np.exp(doomed_cut))
    return done, doomed


def decide(raw, cuts):
    """Each row's decision at a pair of cutoffs: 0 done (its done score passes; done wins a tie), 1 doomed, 2 continue."""
    fired = raw > cuts
    return np.where(fired[:, 0], 0, np.where(fired[:, 1], 1, 2))


@cache
def split_scores(task, split):
    """Stage 16's rows of one test split and each rule's three case scores: done, doomed and continue
    (report.case_scores). The first two are the rule's done and doomed scores, p2_decisions.way_scores; for AND,
    min(logit p(W), logit p(F)) is its doomed score."""
    rows = rp.evaluated_rows(task, split)
    outputs = chosen_outputs(rows, frozen_heads(task))
    return rows, {way: rp.case_scores(outputs, way) for way in WAYS}


@cache
def test_rows(task):
    """The rows of the test set shown, its splits pooled: case, pass, clock, N, T, run weight, problem (a key unique
    across the splits) and recording (unique across the splits); each rule's three case scores, and at each set of
    cutoffs each row's decision (0 done, 1 doomed, 2 continue)."""
    parts, recordings = [], 0
    for i, split in enumerate(splits_of(task)):
        rows, scores = split_scores(task, split)
        parts.append(dict(case=rows['cases_label'], pass_s=rows['pass_s'], t=rp.clock_of_rows(task, rows), N=rows['N'],
                          T=rows['T'], weight=rows['weight'], recording=rows['recording'] + recordings,
                          key=np.column_stack((np.full(len(rows['pass_s']), i), rows['problem_id'])), scores=scores))
        recordings += len(rows['recordings'])
    out = {k: np.concatenate([p[k] for p in parts]) for k in ('case', 'pass_s', 't', 'N', 'T', 'weight', 'recording')}
    out['problem'] = np.unique(np.concatenate([p['key'] for p in parts]), axis=0, return_inverse=True)[1].ravel()
    out['scores'] = {way: np.concatenate([p['scores'][way] for p in parts]) for way in WAYS}
    out['decisions'] = {cutset: {way: decide(out['scores'][way][:, :2], rule_cutoffs(task, way, cutset)) for way in WAYS}
                        for cutset in CUTSETS}
    return out


@cache
def first_flags(task, way, cutset):
    """One rule's first flags at one use of the flags: p2_cutoffs.replay_actions of every setting of every split of the
    test set, [dict], with each flag's runs by their case at it and the runs with no flag by how they end."""
    cuts = rule_cutoffs(task, way, cutset)
    out = []
    for split in splits_of(task):
        rows, scores = split_scores(task, split)
        out += [replay_actions(grid, *cuts) for grid in rp.grids_from_scores(rows, scores[way][:, :2])]
    return out


def first_flag_matrix(case, decision):
    """The runs by their first flag (columns: done, doomed, continue) and their case at it (rows), from the case and the
    decision of each run's rows (runs, grid passes): the first row with a flag, or the last if none."""
    flagged = decision < 2
    first = np.where(flagged.any(axis=1), flagged.argmax(axis=1), decision.shape[1] - 1)
    runs = np.arange(len(case))
    return rp.confusion_matrix(case[runs, first], decision[runs, first]).astype(int)


def check():
    """Stop unless the first flags reproduce the reset report's results.json (reset_best_accuracy) and agree with each
    row's decision. Under stopping at either flag: the runs, accuracy, passes and doomed flags; under policies 1 and 5:
    the runs and, case by case, the runs reset. Each row's decision, read up to each run's first flag, must give the
    same runs by flag and case. The pooled rows must hold the test set's problems and runs."""
    for task, entry in best_results()['tasks'].items():
        rows = test_rows(task)
        runs_shown = len(np.unique(np.column_stack((rows['recording'], rows['problem'])), axis=0))
        if len(np.unique(rows['problem'])) != entry['problems'] or runs_shown != entry['runs']:
            raise ValueError(f'{task}: the pooled rows do not hold the test set shown in {RESULTS}')
        for way in WAYS:
            for cutset in CUTSETS:
                saved = entry['ways'][way][cutset]
                replays = first_flags(task, way, cutset)
                runs = sum(r['runs'] for r in replays)
                doomed = [sum(r['doomed'][c] for r in replays) for c in CASE_KEYS]
                same = runs == saved['runs'] == entry['runs']
                if cutset == 'stop':
                    budget = sum(r['budgeted_passes'] for r in replays)
                    made = budget - sum(r['passes_saved'] for r in replays)
                    correct = sum(r['replay_correct'] for r in replays)
                    same &= (abs(correct / runs - saved['accuracy']) < 1e-12 and abs(made / budget - saved['passes']) < 1e-12
                             and sum(doomed) == saved['runs_reset'])
                else:
                    same &= doomed == [saved['reset_runs'][c]['runs'] for c in CASE_KEYS]
                if not same:
                    raise ValueError(f'{task} {way} {cutset}: the first flags differ from {RESULTS}')
                matrices = []
                for split in splits_of(task):
                    split_rows, scores = split_scores(task, split)
                    decision = decide(scores[way][:, :2], rule_cutoffs(task, way, cutset))
                    for N, T in sorted(set(zip(split_rows['N'].tolist(), split_rows['T'].tolist()))):
                        at = (split_rows['N'] == N) & (split_rows['T'] == T)
                        K = len(np.unique(split_rows['pass_s'][at]))
                        matrices.append(first_flag_matrix(split_rows['cases_label'][at].reshape(-1, K),
                                                          decision[at].reshape(-1, K)))
                if not np.array_equal(sum(matrices), rp.first_stop_matrix(replays)):
                    raise ValueError(f'{task} {way} {cutset}: the rows\' decisions give other first flags')


def setup():
    """The reports' style, and the checks of check()."""
    plt.rcParams.update(rp.STYLE)
    check()


# --- the notebook's views -----------------------------------------------------------------------------------------------

def chosen_heads():
    """A table: each head the rules read, the rules that read it, and its configuration per task (route and loss):
    stage 14's choice on A, refit on all of A, as in the reset report."""
    from .W_F_report import LOSS_NAMES, NAMES

    lines = []
    for head in HEADS:
        configs = [frozen_heads(task)[head] for task in tasks()]
        lines.append([HEAD_TEXT[head], ', '.join(rp.METHODS[way] for way in WAYS if head in WAY_HEADS[way]),
                      *[f"{NAMES[c['route']]}, {LOSS_NAMES[c['option']].lower()}" for c in configs]])
    display(Markdown(rp.table(['Head', 'Read by', *[rp.TASKS[task] for task in tasks()]], lines,
                              align='l' * (2 + len(tasks())))))


def confusion_at_the_first_flag(cutset):
    """One figure: per rule (rows) and test set (columns), the runs by their first flag (each matrix's columns: done,
    doomed, continue) and their case at it (rows), at the cutoffs of one use of the flags. The color is the share
    within the case; the flags outside their own case are framed in red."""
    norm = Normalize(0, 1)
    fig, axes = plt.subplots(len(WAYS), len(tasks()), figsize=(10.8, 10.4), layout='constrained')
    for j, task in enumerate(tasks()):
        for i, way in enumerate(WAYS):
            ax, counts = axes[i, j], rp.first_stop_matrix(first_flags(task, way, cutset))
            total = counts.sum(axis=1, keepdims=True)
            shares = np.divide(counts, total, out=np.zeros((3, 3)), where=total > 0)
            mesh = ax.pcolormesh(np.ma.masked_equal(shares, 0), norm=norm, cmap=rp.SEQUENTIAL, edgecolors=rp.SURF,
                                 linewidth=2)
            for (r, c), share in np.ndenumerate(shares):
                ax.text(c + 0.5, r + 0.5, '–' if total[r].item() == 0 else f'{counts[r, c]:,}', ha='center',
                        va='center', fontsize=8.5, color='white' if share > 0.55 else rp.INK)
            for c, flag in enumerate(FLAGS):
                for r in FALSE_FLAGS[flag]:
                    ax.add_patch(Rectangle((c + 0.07, r + 0.07), 0.86, 0.86, fill=False, edgecolor=rp.CRITICAL,
                                           linewidth=1.2))
            ax.set(xlim=(0, 3), ylim=(3, 0))
            ax.set_xticks([0.5, 1.5, 2.5], rp.DECISIONS if i == len(WAYS) - 1 else [])
            ax.set_yticks([0.5, 1.5, 2.5], rp.CASES if j == 0 else [])
            ax.tick_params(length=0, labelsize=8.5)
            ax.grid(False)
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(test_label(task))
            if j == 0:
                ax.set_ylabel(rp.METHODS[way], color=rp.INK, fontweight='bold', fontsize=10, labelpad=10)
    fig.colorbar(mesh, ax=axes, label='Share within each case', shrink=0.45, format='{x:.0%}')
    fig.legend(handles=[Patch(facecolor='none', edgecolor=rp.CRITICAL, label=FALSE_LABEL)], loc='outside upper center',
               title=f'Cases at the first flag · {CUTSETS[cutset]}: {USES[cutset]}', title_fontproperties=rp.TITLE_FONT)
    plt.show()


@cache
def snapshot_scores(task, axis):
    """At each pass, clock value or setting of a test set: each rule's macro F1 at each use of the flags and its macro
    AUPRC, with the 95% bands of AND's over the problem resamples ('auprc', or a use of the flags for F1); NaN where a
    case has runs of fewer than report.MIN_PROBLEMS problems."""
    rows = test_rows(task)
    if axis == 'pass':
        x = np.unique(rows['pass_s'])
        groups = [np.flatnonzero(rows['pass_s'] == value) for value in x]
    elif axis == 'clock':
        x, groups = rp.rows_by_clock(rows['t'], rows['recording'], rows['problem'])
    else:
        x, groups, _ = rp.setting_axes(rows['N'], rows['T'])[axis]
    f1 = {cutset: {way: np.full(len(x), np.nan) for way in WAYS} for cutset in CUTSETS}
    ap = {way: np.full(len(x), np.nan) for way in WAYS}
    bands = {key: np.full((len(x), 2), np.nan) for key in (*CUTSETS, 'auprc')}
    problem_group, draws = rp.problem_draws(rows['problem'])
    for i, at in enumerate(groups):
        case, problem = rows['case'][at], rows['problem'][at]
        if min(len(np.unique(problem[case == k])) for k in range(3)) < rp.MIN_PROBLEMS:
            continue
        weight = rows['weight'][at] if axis in ('N', 'T') else None
        for way in WAYS:
            for cutset in CUTSETS:
                matrix = rp.confusion_matrix(case, rows['decisions'][cutset][way][at], weight)
                f1[cutset][way][i] = rp.f1_by_case(matrix).mean()
            ap[way][i] = np.mean([average_precision_score(case == k, rows['scores'][way][at, k], sample_weight=weight)
                                  for k in range(3)])
        w = np.ones(len(at)) if weight is None else weight
        group = problem_group[at]
        for cutset in CUTSETS:
            counts = np.bincount(9 * group + 3 * case + rows['decisions'][cutset]['and'][at], weights=w,
                                 minlength=9 * draws.shape[1])
            resampled = (draws @ counts.reshape(-1, 9)).reshape(-1, 3, 3)
            bands[cutset][i] = np.nanpercentile(rp.f1_by_case(resampled).mean(axis=1), [2.5, 97.5])
        resampled = np.mean([rp.bootstrap_areas(case == k, rows['scores']['and'][at, k], w, group, draws)[0]
                             for k in range(3)], axis=0)
        bands['auprc'][i] = np.nanpercentile(resampled, [2.5, 97.5])
    return x, f1, ap, bands


def macro_plot(metric, axis_names):
    """One figure, two groups of panels (axis_names) side by side; in each, one column per test set and, for F1, one
    row per use of the flags."""
    cutsets = tuple(CUTSETS) if metric == 'f1' else (None,)
    fig, groups, axes = rp.two_groups([AXIS_TITLES[axis] for axis in axis_names], (15, 2.75 * len(cutsets) + 1.7),
                                      (len(cutsets), len(tasks())))
    and_color = rp.METHOD_STYLES['and']['color']
    for group, panels, axis in zip(groups, axes, axis_names, strict=True):
        panels = np.atleast_2d(panels)
        values = sorted({v for task in tasks() for v in snapshot_scores(task, axis)[0]})
        for r, cutset in enumerate(cutsets):
            for c, task in enumerate(tasks()):
                ax = panels[r, c]
                x, f1, ap, bands = snapshot_scores(task, axis)
                ax.fill_between(x, *bands[cutset or 'auprc'].T, color=and_color, alpha=0.14, linewidth=0)
                for way in WAYS:
                    ax.plot(x, f1[cutset][way] if metric == 'f1' else ap[way], marker='o' if axis in ('N', 'T') else None,
                            markersize=3, linewidth=1.5, label=rp.METHODS[way], **rp.METHOD_STYLES[way])
                if metric == 'auprc':
                    ax.axhline(1 / 3, **rp.CHANCE)
                if axis == 'pass':
                    rp.pass_axis(ax)
                    ax.set_xticks(PASS_TICKS, labels=[str(t) for t in PASS_TICKS])
                elif axis == 'clock':
                    rp.clock_axis(ax)
                else:
                    rp.setting_axis(ax, axis, values)
                if r == 0:
                    ax.set_title(test_label(task), loc='left')
                if c == 0 and cutset is not None:
                    ax.set_ylabel(CUTSETS[cutset], color=rp.INK, fontweight='bold')
                ax.set_ylim(0, 1.02)
        group.supxlabel(AXIS_LABELS[axis], color=rp.INK2)
    handles, labels = np.atleast_2d(axes[0])[0, 0].get_legend_handles_labels()
    handles.append(Patch(facecolor=and_color, alpha=0.14))
    labels.append("AND's 95% interval")
    if metric == 'auprc':
        handles.append(Line2D([], [], **rp.CHANCE))
        labels.append('Chance, 1/3')
    fig.legend(handles, labels, loc='outside upper center', ncols=len(handles), title=MACRO[metric],
               title_fontproperties=rp.TITLE_FONT)
    plt.show()


def macro_by_pass_and_clock(metric):
    macro_plot(metric, ('pass', 'clock'))


def macro_by_n_and_t(metric):
    macro_plot(metric, ('N', 'T'))


def probability(value):
    return 'never' if value is None else f'{value:.4g}'


def cutoffs():
    """A table: per task and rule, the done and doomed cutoffs of each use of the flags, as probabilities."""
    import pandas as pd

    table = {}
    for task, entry in best_results()['tasks'].items():
        for way in WAYS:
            row = {}
            for cutset, name in CUTSETS.items():
                chosen = entry['ways'][way][cutset]
                done, doomed = cutoff_probabilities(way, chosen['done_cut'], chosen['doomed_cut'])
                row[name, 'Done: τ_W'] = probability(done)
                row[name, 'Doomed: τ_D or θ'] = probability(doomed)
            table[rp.TASKS[task], rp.METHODS[way]] = row
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Task', 'Rule'])
    return frame.style.set_caption("Cutoffs chosen on A, as probabilities (the rules' table at the top): each use of "
                                   "the flags' most accurate pair on A in the reset report; 'never': the flag is off")


def flags_by_setting():
    """A table, folded: per test set, rule and setting, the runs and, at each use of the flags, the first flags of done
    and of doomed, with those outside their own case in brackets (GSM8K's B and C summed per setting)."""
    import pandas as pd

    table = {}
    for task in tasks():
        for way in WAYS:
            for cutset, name in CUTSETS.items():
                settings = {}
                for r in first_flags(task, way, cutset):
                    s = settings.setdefault((r['N'], r['T']), dict(runs=0, done=np.zeros(3, int), doomed=np.zeros(3, int)))
                    s['runs'] += r['runs']
                    for flag in FLAGS:
                        s[flag] += [r[flag][c] for c in CASE_KEYS]
                for (N, T), s in sorted(settings.items()):
                    row = table.setdefault((test_label(task), rp.METHODS[way], N, f'{T:g}'),
                                           {('Runs', ''): f"{s['runs']:,}"})
                    for flag in FLAGS:
                        row[name, flag.capitalize()] = f"{s[flag].sum():,} ({s[flag][list(FALSE_FLAGS[flag])].sum():,})"
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Test set', 'Rule', 'N', 'T'])
    styled = frame.style.set_caption('First flags of done and doomed by setting, at each use of the flags; in brackets, '
                                     'the flags outside their own case (the red frames)')
    display(HTML('<details>\n<summary>First flags by setting</summary>\n\n' + styled.to_html() + '\n</details>'))
