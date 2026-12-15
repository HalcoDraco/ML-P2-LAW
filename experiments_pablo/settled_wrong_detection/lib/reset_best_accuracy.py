"""The reset report at the most accurate cutoffs on A (Pablo's request of 2026-12-13).

"I want to update reset_policies.ipynb using the model cutoffs with the best accuracy ... Make sure all the numbers and
the figure at reset_policies.accuracy_and_passes() use the best-accuracy cutoffs." Until then that figure and its
tables (reset_policies.py, data/p2/resets/) used stage 15's per-action cutoffs, one pair per rule for every policy.

Here each policy and reference has its own pair of cutoffs per task and rule, the most accurate on A, on the frontier's
grids (reset_frontier.py). Ties go to the fewest passes on A, then to the strictest pair, done then doomed: the first
corner of reset_frontier.corners.
- Policies 1 to 5: the frontier's most accurate pair, the first corner in its results.json (the right end of each
  curve of reset_frontier.passes_against_accuracy()).
- Policy 1 (full run) and stopping at either flag: the same criterion on A's tables of every pair, computed here
  (reference_tables(): the replay of reset_policies.outcomes for all pairs at once).
- Done alone: the most accurate done cutoff on A, doomed ignored.
- The full run has no cutoff.
A's scores are out of fold, as in the frontier: the recorded runs' from stage 13, the fresh runs' from the fold refits.

Each choice is replayed run by run on the frontier's test sets (Sudoku B, Maze B, GSM8K B and C pooled) with
reset_policies.outcomes. Every run has its 5 fresh runs (reset_frontier.runs_of), and a reset's outcome is averaged
over the 5 starts. For each policy and reference: accuracy, passes taken (share of the full runs' passes) and resets.
For each policy: the runs it resets, by their case at the doomed flag, with the answers they end with after its resets
and had they continued (done alone) or stopped, at its own cutoffs. Intervals: 95% over the frontier's 2,000 resamples
of the test set's problems, also for the differences against the full run, done alone and stopping at either flag,
each at its own cutoffs, paired by problem.

Checks (main() stops unless each passes):
- this replay path (reset_policies Settings built from the frontier's aligned runs) reproduces the reset report's
  results.json at stage 15's per-action cutoffs on B and C, every policy and reference;
- A's tables here equal the frontier's tables at doomed = never (no reset: done alone), and the run-by-run replay on A
  at every pair chosen;
- policies 1 to 5 reproduce the frontier's 'top' points: the same cutoffs, accuracy, passes and intervals.

Output: data/p2/reset_best_accuracy/results.json. Run from the repo root (login CPU, about 2 min):
    .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_best_accuracy
The report, reset_policies.ipynb, calls accuracy_and_passes(), accuracy_table(), passes_table() and
reset_runs_by_case().
"""

import json
import time
from functools import cache

import numpy as np

from . import reset_frontier as rf
from .p2_cutoffs import CASES
from .p2_decisions import WAYS
from .p2_evaluate import SPLITS, read_split
from .p2_rows import P2, sha256, write_json
from .reset_policies import (DRAW_SEED, DRAWS, POLICIES, RESET_POLICIES, RESULTS as RESET_RESULTS, SHORT, TICKS,
                             UP_TO, Setting, outcomes, results as reset_results, way_cutoffs)


BEST = P2 / 'reset_best_accuracy'
RESULTS = BEST / 'results.json'
REFERENCES = ('full', 'done_only', 'stop')            # the differences' references, each at its own cutoffs
CHOSEN_HERE = ('done_only', 'stop', 'reset_to_end')    # chosen on A's tables of this module; policies 1-5 by the frontier
CRITERION = ("Per task, rule and policy (or reference), the pair of cutoffs with the highest accuracy on A (pooled over "
             "its settings) on the frontier's grids; ties to the fewest passes on A, then to the strictest pair, done "
             "then doomed (the first corner of reset_frontier.corners). Policies 1 to 5: the frontier's first corner. "
             "Done alone: doomed ignored.")


# --- A's tables of the references, every pair at once ----------------------------------------------------------------

def reference_tables(passes, wrong, done_hit, doomed_hit, f_wrong):
    """Correct answers and passes made, summed over one setting's runs, for every pair of cutoffs:
    'done_only' (G1, 1), doomed ignored; 'stop' (G1, G2), either flag stops the run and keeps its answer;
    'reset_to_end' (G1, G2), policy 1 (full run): a doomed flag first resets the run once and the fresh run makes all N
    passes, averaged over the M fresh runs. done_hit (R, G1) and doomed_hit (R, G2) are the recorded runs' first hits,
    f_wrong (R, M, K) the fresh runs' correctness. The same replay as reset_policies.outcomes, for all pairs at once."""
    K = len(passes)
    R = len(wrong)
    G1, G2 = done_hit.shape[1], doomed_hit.shape[1]
    passes = passes.astype(np.float64)
    right = ~wrong
    runs = np.arange(R)
    doomed = doomed_hit.astype(np.int64)
    fresh_right = (~f_wrong[:, :, -1]).mean(axis=1)                 # (R,): the fresh runs' answers at N, averaged
    reset_made = passes[np.minimum(doomed, K - 1)] + passes[-1]      # (R, G2): up to the flag, then N
    out = {'done_only': (np.zeros((G1, 1)), np.zeros((G1, 1))),
           'stop': (np.zeros((G1, G2)), np.zeros((G1, G2))),
           'reset_to_end': (np.zeros((G1, G2)), np.zeros((G1, G2)))}
    for a in range(G1):
        done = done_hit[:, a].astype(np.int64)
        at = np.minimum(done, K - 1)
        kept_c = right[runs, at].astype(np.float64)                  # no reset: the done stop or N
        kept_m = passes[at]
        out['done_only'][0][a, 0] = kept_c.sum()
        out['done_only'][1][a, 0] = kept_m.sum()
        stop_at = np.minimum(np.minimum(doomed, done[:, None]), K - 1)
        out['stop'][0][a] = right[runs[:, None], stop_at].sum(axis=0)
        out['stop'][1][a] = passes[stop_at].sum(axis=0)
        reset = doomed < done[:, None]                               # doomed first; done wins a tie
        out['reset_to_end'][0][a] = kept_c.sum() + (fresh_right - kept_c) @ reset
        out['reset_to_end'][1][a] = kept_m.sum() + ((reset_made - kept_m[:, None]) * reset).sum(axis=0)
    return out


def most_accurate(correct, made):
    """The most accurate pair (a, b) of a table: the first corner of its staircase (ties: the fewest passes, then the
    strictest pair, done then doomed)."""
    return rf.corners(correct, made)[0]


@cache
def frontier_tables(task):
    return read_split(rf.TABLES / f'{task}.npz')


def a_tables(task, way):
    """A's tables of done alone, stopping at either flag and policy 1 (full run) on the frontier's grids, summed over
    A's settings, checked against the frontier's tables at doomed = never (no reset: every policy is done alone)."""
    data = frontier_tables(task)
    done_cuts, doomed_cuts = data[f'{way}_done_cuts'], data[f'{way}_doomed_cuts']
    total = None
    for r in rf.runs_of(task, 'A'):
        tables = reference_tables(r.passes, r.wrong, rf.hits(r.scores[way][0], done_cuts),
                                  rf.hits(r.scores[way][1], doomed_cuts), r.fresh_wrong)
        total = tables if total is None else {p: tuple(t + u for t, u in zip(total[p], tables[p])) for p in tables}
    alone = total['done_only']
    checks = [total[p][i][:, -1] for p in ('stop', 'reset_to_end') for i in range(2)]
    checks += [data[f'{way}_A_{kind}'][k, :, -1] for k in range(len(rf.POLICIES)) for kind in ('correct', 'made')]
    for i, values in enumerate(checks):
        if not np.allclose(values, alone[i % 2][:, 0], rtol=1e-12, atol=1e-6):
            raise ValueError(f'{task} {way}: a table at doomed = never differs from done alone')
    return total, done_cuts, doomed_cuts


def choices(task, way):
    """{policy: dict(cuts=(done, doomed), sums=(correct, passes) on A, A=dict(accuracy, passes))}, every policy and
    reference at its most accurate pair on A; policies 1 to 5 checked against the frontier's first corners."""
    tables, done_cuts, doomed_cuts = a_tables(task, way)
    data = frontier_tables(task)
    count, budget, full = (float(v) for v in data[f'{way}_A_size'])

    def chosen(correct, made, cuts, a, b):
        return dict(cuts=cuts, sums=(float(correct[a, b]), float(made[a, b])),
                    A=dict(accuracy=float(correct[a, b] / count), passes=float(made[a, b] / budget)))

    out = {'full': dict(cuts=(np.inf, np.inf), sums=(full, budget), A=dict(accuracy=full / count, passes=1.0))}
    for policy in CHOSEN_HERE:
        a, b = most_accurate(*tables[policy])
        out[policy] = chosen(*tables[policy], (done_cuts[a], np.inf if policy == 'done_only' else doomed_cuts[b]), a, b)
    saved = rf.frontier_results()['tasks'][task]['ways'][way]
    for k, policy in enumerate(rf.POLICIES):
        correct, made = data[f'{way}_A_correct'][k], data[f'{way}_A_made'][k]
        a, b = most_accurate(correct, made)
        out[policy] = chosen(correct, made, (done_cuts[a], doomed_cuts[b]), a, b)
        top = saved[policy]['corners'][0]
        if (saved[policy]['points']['top']['corner'] != 0
                or [to_json(c) for c in out[policy]['cuts']] != [top['done_cut'], top['doomed_cut']]
                or abs(out[policy]['A']['accuracy'] - top['A']['accuracy']) > 1e-12
                or abs(out[policy]['A']['passes'] - top['A']['passes']) > 1e-12):
            raise ValueError(f"{task} {way} {policy}: not the frontier's most accurate pair")
    return out


def to_json(cut):
    """A cutoff for results.json: None (null) for +inf, never, as in stage 15's files and the frontier's."""
    return float(cut) if np.isfinite(cut) else None


# --- run-by-run replays ------------------------------------------------------------------------------------------------

def as_settings(runs):
    """[(recorded, fresh)] reset_policies Settings of the frontier's aligned runs, the fresh runs in problem order as
    reset_policies.outcomes looks them up."""
    out = []
    for r in runs:
        order = np.argsort(r.ids, kind='stable')
        if np.any(np.diff(r.ids[order]) == 0):
            raise ValueError(f'N={r.N}, T={r.T:g}: a problem twice in one setting')
        out.append((Setting(r.N, r.T, r.passes, r.ids, r.wrong, r.scores),
                    Setting(r.N, r.T, r.passes, r.ids[order], r.fresh_wrong[order],
                            {way: tuple(s[order] for s in v) for way, v in r.fresh_scores.items()})))
    return out


def replay(pairs, way, cuts, policy):
    """Each run's outcome under a policy at one pair of cutoffs: correct, passes made, resets and its case at the
    doomed flag (-1 if not reset), concatenated over the settings."""
    parts = [outcomes(recorded, fresh, way, cuts, policy) for recorded, fresh in pairs]
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def check_replay_path(task):
    """This replay of the frontier's aligned runs equals the reset report's results.json at stage 15's per-action
    cutoffs on B and C, every policy and reference."""
    for split in SPLITS[task]:
        pairs = as_settings(rf.runs_of(task, split))
        budget = sum(len(s.ids) * s.N for s, _ in pairs)
        for way in WAYS:
            cuts = way_cutoffs(task, 'per_action', way)
            total = reset_results(RESET_RESULTS)['tasks'][task][split]['per_action'][way]['total']
            for policy in POLICIES:
                correct, made, resets, case = replay(pairs, way, cuts, policy)
                saved = total[policy]
                if not (abs(correct.mean() - saved['accuracy']) < 1e-12
                        and abs(made.sum() / budget - saved['passes']) < 1e-12
                        and abs(resets.sum() - saved['resets']) < 1e-9
                        and int((case >= 0).sum()) == saved['runs_reset'] and len(correct) == saved['runs']):
                    raise ValueError(f'{task} {split} {way} {policy}: the replay differs from {RESET_RESULTS}')


def check_on_a(task, way, chosen):
    """The run-by-run replay on A at every pair chosen equals the table it was chosen from."""
    pairs = as_settings(rf.runs_of(task, 'A'))
    for policy, entry in chosen.items():
        correct, made, _, _ = replay(pairs, way, entry['cuts'], policy)
        c, m = entry['sums']
        if abs(correct.sum() - c) > 1e-6 or abs(made.sum() - m) > 1e-9 * max(1.0, m):
            raise ValueError(f'{task} {way} {policy}: the replay on A differs from the table')


def summarize(out, kept, budget, problem, draws):
    """Per policy: accuracy, passes taken and resets on the test set, with 95% intervals over the problem resamples;
    differences against the references (each at its own cutoffs), paired by problem; and, for the reset policies, the
    runs reset by their case at the doomed flag. out[policy] = (correct, made, resets, case); kept[policy] = the same
    runs' correct answers at the policy's cutoffs had they continued (done alone) and had they stopped."""
    size = draws.shape[1]

    def sums(values):
        return draws @ np.bincount(problem, weights=values, minlength=size)

    def interval(x):
        return [float(v) for v in np.percentile(x, [2.5, 97.5])]

    runs, total = sums(np.ones(len(problem))), sums(budget)
    entries = {}
    for policy, (correct, made, resets, case) in out.items():
        entry = dict(accuracy=float(correct.mean()), accuracy_95=interval(sums(correct) / runs),
                     passes=float(made.sum() / budget.sum()), passes_95=interval(sums(made) / total),
                     runs=len(correct), runs_reset=int((case >= 0).sum()), resets=float(resets.sum()))
        for reference in REFERENCES:
            if reference != policy:
                other_c, other_m = out[reference][:2]
                entry[f'accuracy_minus_{reference}'] = float((correct - other_c).mean())
                entry[f'accuracy_minus_{reference}_95'] = interval(sums(correct - other_c) / runs)
                entry[f'passes_minus_{reference}'] = float((made.sum() - other_m.sum()) / budget.sum())
                entry[f'passes_minus_{reference}_95'] = interval(sums(made - other_m) / total)
        if policy in RESET_POLICIES:
            continued, stopped = kept[policy]
            entry['reset_runs'] = {name: dict(runs=int((case == k).sum()), correct_after=float(correct[case == k].sum()),
                                              correct_if_continued=float(continued[case == k].sum()),
                                              correct_if_stopped=float(stopped[case == k].sum()))
                                   for k, name in enumerate(CASES)}
        entries[policy] = entry
    return entries


def check_frontier_points(task, way, entries):
    """Policies 1 to 5 reproduce the frontier's 'top' points on the test set shown: values and intervals."""
    for policy in rf.POLICIES:
        top = rf.operating_points(task, way, policy)['top']
        mine = entries[policy]
        values = [(mine[key], top[key]) for key in ('accuracy', 'accuracy_minus_full', 'passes')]
        values += [pair for key in ('accuracy_minus_full_95', 'passes_95') for pair in zip(mine[key], top[key])]
        if mine['runs'] != top['runs'] or max(abs(x - y) for x, y in values) > 1e-12:
            raise ValueError(f"{task} {way} {policy}: differs from the frontier's most accurate point")


def evaluate(task):
    """One task's entry of results.json: the test set shown, its full runs, and per rule and policy the cutoffs chosen
    on A, A's accuracy and passes there, and the replay on the test set."""
    _, runs, problem = rf.shown_runs(task)
    pairs = as_settings(runs)
    size = int(problem.max()) + 1
    draws = np.random.default_rng(DRAW_SEED).multinomial(size, np.full(size, 1 / size), size=DRAWS)
    budget = np.concatenate([np.full(len(s.ids), float(s.N)) for s, _ in pairs])
    entry = dict(test=rf.TESTS_SHOWN[task], runs=len(problem), problems=size, budget=float(budget.sum()), ways={})
    for way in WAYS:
        started = time.time()
        chosen = choices(task, way)
        check_on_a(task, way, chosen)
        out, kept = {}, {}
        for policy in POLICIES:
            cuts = chosen[policy]['cuts']
            out[policy] = replay(pairs, way, cuts, policy)
            if policy in RESET_POLICIES:
                kept[policy] = (replay(pairs, way, cuts, 'done_only')[0], replay(pairs, way, cuts, 'stop')[0])
        entries = summarize(out, kept, budget, problem, draws)
        check_frontier_points(task, way, entries)
        entry['ways'][way] = {policy: dict(done_cut=to_json(chosen[policy]['cuts'][0]),
                                           doomed_cut=to_json(chosen[policy]['cuts'][1]), A=chosen[policy]['A'],
                                           **entries[policy])
                              for policy in POLICIES}
        entry['full_run_accuracy'] = entries['full']['accuracy']
        e = entry['ways'][way]
        print(f'{task} {way}: ' + ', '.join(f"{p} {100 * e[p]['accuracy_minus_full']:+.2f} at {e[p]['passes']:.3f}"
                                            for p in POLICIES if p != 'full') + f' ({time.time() - started:.0f} s)',
              flush=True)
    return entry


def inputs():
    return dict(frontier_results=sha256(rf.RESULTS),
                frontier_tables={task: sha256(rf.TABLES / f'{task}.npz') for task in SPLITS},
                frontier_inputs={task: rf.inputs_of(task) for task in SPLITS},
                reset_results=sha256(RESET_RESULTS))


def main():
    started = time.time()
    tasks = {}
    for task in SPLITS:
        check_replay_path(task)
        print(f"{task}: the replay path reproduces the reset report's per-action results on "
              f"{' and '.join(SPLITS[task])} ({time.time() - started:.0f} s)", flush=True)
        tasks[task] = evaluate(task)
    write_json(RESULTS, dict(request="Pablo, 2026-12-13: the reset report at the most accurate cutoffs on A",
                             criterion=CRITERION, policies=POLICIES, ways=WAYS, draws=DRAWS, draw_seed=DRAW_SEED,
                             inputs=inputs(), tasks=tasks))
    print(f'Wrote {RESULTS} ({time.time() - started:.0f} s)', flush=True)


if __name__ == '__main__':
    main()


# --- report: reset_policies.ipynb -------------------------------------------------------------------------------------

SHOWN = ('done_only', 'stop', 'reset_to_end', *UP_TO)  # the figure's columns
FIGURE_TICKS = {**TICKS, 'stop': 'Stop at\neither flag'}


@cache
def best_results():
    """results.json, checked against today's inputs."""
    data = json.loads(RESULTS.read_text())
    if data['inputs'] != inputs():
        raise ValueError(f"{RESULTS}: made from other inputs than today's")
    return data


def test_label(task, entry):
    from . import report as rpt

    return f"{rpt.TASKS[task]} {rf.TEST_NAMES[entry['test']]} (full run {100 * entry['full_run_accuracy']:.2f}%)"


def accuracy_and_passes():
    """One figure: per test set, done alone's, stopping at either flag's and each policy's accuracy minus the full
    run's (points) above and passes taken (share of the full runs') below, each at its most accurate cutoffs on A; one
    mark per rule with its 95% interval over problem resamples; a thin line per rule joins policies 1 to 5."""
    import matplotlib.pyplot as plt

    from . import report as rpt
    from .reset_policies import full_run_line, rule_legend, rule_marks

    tasks = best_results()['tasks']
    fig, axes = plt.subplots(2, len(tasks), figsize=(16, 6.8), layout='constrained', sharex=True)
    x = np.arange(len(SHOWN))
    joined = np.isin(SHOWN, list(UP_TO))
    for (task, entry), (top, bottom) in zip(tasks.items(), axes.T, strict=True):
        per = {way: [entry['ways'][way][p] for p in SHOWN] for way in WAYS}
        rule_marks(top, x, per, 'accuracy_minus_full', joined)
        rule_marks(bottom, x, per, 'passes', joined, scale=1)
        full_run_line(top, 0)
        if max(e['passes_95'][1] for v in per.values() for e in v) > 1:
            full_run_line(bottom, 1, "full runs' passes")
        top.set_title(test_label(task, entry), loc='left')
        bottom.set_xticks(x, [FIGURE_TICKS[p] for p in SHOWN], fontsize=8.5)
        bottom.set_xlim(-0.5, len(SHOWN) - 0.5)
        bottom.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Accuracy minus the full run's\n(points)")
    axes[1, 0].set_ylabel("Passes taken\n(share of the full runs')")
    fig.supxlabel('Each policy and reference at its most accurate cutoffs on A, per rule; policy $k$ makes at most $k$ '
                  'resets', color=rpt.INK2, fontsize=9.5)
    rule_legend(fig, f'Accuracy and passes at the most accurate cutoffs on A, replayed on {rf.TEST_TEXT}')
    plt.show()


def accuracy_table():
    """A table: per test set and rule, the accuracy of the full run, the references and every policy, each at its
    most accurate cutoffs on A."""
    import pandas as pd

    from . import report as rpt

    table = {}
    for task, entry in best_results()['tasks'].items():
        for way in WAYS:
            table[test_label(task, entry), rpt.METHODS[way]] = {
                SHORT[p]: f"{100 * entry['ways'][way][p]['accuracy']:.2f}" for p in POLICIES}
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Test set', 'Rule'])
    return frame.style.set_caption('Accuracy (%) on the test set of the full run, the references and each policy, each '
                                   'at its most accurate cutoffs on A')


def passes_table():
    """A table: per test set and rule, the passes taken by the references and every policy, each at its most accurate
    cutoffs on A, and policies 2 to 5's mean number of resets per run reset."""
    import pandas as pd

    from . import report as rpt

    table = {}
    for task, entry in best_results()['tasks'].items():
        for way in WAYS:
            e = entry['ways'][way]
            row = {("Passes taken (share of the full runs')", SHORT[p]): f"{e[p]['passes']:.3f}"
                   for p in POLICIES if p != 'full'}
            for key, k in UP_TO.items():
                if k > 1:
                    reset = e[key]['runs_reset']
                    row['Resets per run reset', SHORT[key]] = f"{e[key]['resets'] / reset:.2f}" if reset else '–'
            table[test_label(task, entry), rpt.METHODS[way]] = row
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Test set', 'Rule'])
    return frame.style.set_caption("Passes taken (share of the full runs') by the references and each policy, each at "
                                   "its most accurate cutoffs on A, and the mean number of resets per run reset; the "
                                   "full run takes 1, policy 1 and policy 1 (full run) make one reset per run reset")


def reset_runs_by_case():
    """A table: per test set, rule and case at the doomed flag (and all cases), the runs each policy resets at its
    most accurate cutoffs on A, and the share that ends right had they continued (done alone, the same cutoffs) and
    after the policy's resets."""
    import pandas as pd

    from . import report as rpt

    names = [rpt.CASES[k].replace('\n', ' ') for k in range(len(CASES))] + ['All runs reset']
    table = {}
    for task, entry in best_results()['tasks'].items():
        for way in WAYS:
            e = entry['ways'][way]
            for k, name in enumerate(names):
                row = {}
                for p in RESET_POLICIES:
                    cases = e[p]['reset_runs']
                    parts = [cases[c] for c in (CASES if k == len(CASES) else (CASES[k],))]
                    runs = sum(c['runs'] for c in parts)
                    continued = sum(c['correct_if_continued'] for c in parts)
                    after = sum(c['correct_after'] for c in parts)
                    row[SHORT[p], 'Runs'] = f'{runs:,}'
                    row[SHORT[p], 'If continued'] = f'{100 * continued / runs:.0f}' if runs else '–'
                    row[SHORT[p], 'After'] = f'{100 * after / runs:.0f}' if runs else '–'
                table[test_label(task, entry), rpt.METHODS[way], name] = row
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Test set', 'Rule', 'Case at the doomed flag'])
    return frame.style.set_caption("The runs each policy resets at its most accurate cutoffs on A, by their case at the "
                                   "doomed flag: how many, and the share (%) that ends right had they continued (doomed "
                                   "ignored, the same done cutoff) and after the policy's resets")
