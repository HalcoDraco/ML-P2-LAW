"""Cutoffs for resetting doomed runs with policy 2, chosen on A for accuracy.

An earlier step of the original study, kept because reset_policies imports it (its report of these cutoffs); the
delivered pipeline does not run it. Policy 2 here is reset_policies.py's policy 1 (a policy's number there is the
most resets it makes). Its statistics come from an earlier results file of the reset experiment,
reset_policies.RESULTS_2026_12_11 in <output>/p2/resets/ (<output>: the output folder, config.DATA), whose hash
thresholds.json records; reset_policies' results.json holds the same numbers under the same keys.

Policy 2 (reset_policies.py): a doomed flag resets the run (new initial noise z, t = 1, passes from 0, same problem, N
and T), and done may stop the fresh run and keep its answer; doomed is ignored after the reset. Before it, done stops
the run and keeps its answer and a run with no flag keeps its answer at N; done wins a tie, and a doomed flag at the
last pass resets the run.

A has no fresh runs, so a reset there is counted with the statistics gathered by the reset experiment
(<output>/p2/resets/): a run reset while right now, wrong now and ending wrong, or wrong now and ending right (its case
at the doomed flag) ends right with probability RATE[case], the share of such runs that ended right under policy 2 at
stage 15's per-action cutoffs, pooled over the four ways and the test sets, per task. A reset costs the passes up to
the flag plus the mean share of N that those fresh runs made in that case. These rates come from the test sets: three
numbers per task.

Criterion, per way and task, one pair of cutoffs for all settings as at stage 15: the most expected correct answers on
A (a done stop counts its answer, an unflagged run its answer at N, a reset RATE[case at the flag]), then the fewest
expected passes; then both cutoffs are tightened to the strictest values with the same first flags on A.

The search is exact. Every doomed record high is a candidate, all at once by prefix sums over the runs' record highs
(as p2_cutoffs.sweep_doomed). Done is swept from strict to loose one record high at a time, keeping each run's changes
along the doomed axis up to date, and read before every done record high whose new stop is wrong now, and at the
loosest cutoff: a done record high whose new stop is right now, at any doomed cutoff, either changes nothing or
replaces a later stop or reset of the run by a right answer with fewer passes, so a done cutoff just past it is never
worse.

The models are the four ways of the decisions report (models_report.ipynb), with stage 14's heads and their
out-of-fold outputs on A (as stage 15). The one-signal baselines (no scores of the fresh runs), part 1's AND (frozen
part 1 cutoffs) and the 3-case argmax (no cutoff) are not chosen again.

On the test sets (evaluate) each way replays its recorded runs with the new cutoffs; a reset takes the fresh runs
of <output>/p2/resets/ under policy 2 with the new done cutoff, averaged over the 5 fresh runs. A reset run with no
fresh run (the fresh runs were recorded for the runs that the earlier cutoffs flagged) counts RATE[case] and the
expected passes instead, and the results count those runs.

Outputs in <output>/p2/reset_cutoffs/: thresholds.json (the statistics used, the cutoffs and the expected replay of A
by setting; never overwritten) and results.json (the test sets: the full run, done alone, stopping at either flag and
policy 2 at the new cutoffs, with 95% intervals and paired differences over 2,000 problem resamples, in total and by
setting).

Run from the repo root (about two minutes on one CPU):
    python -m law_refinement.adaptive_stopping.reset_cutoffs
"""

import json
from functools import cache
from types import SimpleNamespace

import numpy as np

from . import reset_policies as rp
from .p2_cutoffs import CASES, _events
from .p2_decisions import THRESHOLDS, WAYS, describe, finite, grids_of, selected_outputs, way_scores
from .p2_heads import STAGE13, read_stage13
from .p2_rows import P2, sha256, write_json
from .replay_rules import first_hit


RESET_CUTOFFS = P2 / 'reset_cutoffs'
CHOICE = RESET_CUTOFFS / 'thresholds.json'
RESULTS = RESET_CUTOFFS / 'results.json'
POLICY = 'reset_done'          # policy 2, named policy 1 in reset_policies.py
GATHERED_FROM = 'per_action'   # the cutoff set whose resets give the statistics
TESTED = ('full', 'done_only', 'stop', POLICY)
TIE = 1e-9                     # expected answers closer than this are equal
CRITERION = dict(
    action='done stops the run and keeps its answer; doomed resets it with policy 2 (done may stop the fresh run, '
           'doomed is ignored after the reset); done wins a tie; an unflagged run keeps its answer at N',
    reset_on_A='a reset ends right with probability RATE[case at the doomed flag] and costs the passes up to the flag '
               'plus the mean share of N of the fresh runs of that case (policy 2 at the per-action cutoffs on B and '
               'C, pooled over the four ways and both GSM8K test sets, per task)',
    choice='the most expected correct answers on A over all settings, then the fewest expected passes; then each '
           'cutoff tightened to the strictest value with the same first flags on A',
)


# The statistics gathered by the reset experiment -------------------------------------------------------------------

@cache
def gathered():
    """Per task: the runs reset at the per-action cutoffs by their case at the flag (the four ways, the test sets),
    how many ended right under policy 2, the share (RATE) and the mean share of N that their fresh runs made."""
    saved = rp.results(rp.RESULTS_2026_12_11)['tasks']
    out = {}
    for task, splits in rp.SPLITS.items():
        runs, right, fresh, budget = (np.zeros(3) for _ in range(4))
        for split in splits:
            for way in WAYS:
                per, _, N, _, case = rp.per_run(task, split, GATHERED_FROM, way)
                correct, made, _ = per[POLICY]
                before = per['stop'][1]  # the passes up to the doomed flag
                total = saved[task][split][GATHERED_FROM][way]['total'][POLICY]['reset_runs']
                for k, name in enumerate(CASES):
                    at = case == k
                    if (at.sum() != total[name]['runs']
                            or abs(correct[at].sum() - total[name]['correct_after']) > 1e-9):
                        raise ValueError(f'{task} {split} {way} {name}: differs from {rp.RESULTS_2026_12_11}')
                    runs[k] += at.sum()
                    right[k] += correct[at].sum()
                    fresh[k] += (made[at] - before[at]).sum()
                    budget[k] += N[at].sum()
        if not runs.all():
            raise ValueError(f'{task}: a case has no run reset')
        out[task] = dict(cases=list(CASES), runs=runs.astype(int).tolist(), ended_right=right.tolist(),
                         rate=(right / runs).tolist(), fresh_share=(fresh / budget).tolist())
    return out


# The expected replay and the search on A ---------------------------------------------------------------------------

def expected_replay(grid, cuts, rate, share):
    """One setting at the cutoffs, with each reset counted by RATE[case] and its expected passes: the totals, and the
    runs of each action by their case at the stop."""
    rate, share = np.asarray(rate), np.asarray(share)
    done = first_hit(grid.done_scores, cuts[0])
    doomed = first_hit(grid.doomed_scores, cuts[1])
    K = len(grid.passes)
    rows = np.arange(grid.runs)
    reset = doomed < done
    stop = (done <= doomed) & (done < K)
    at = np.minimum(np.minimum(done, doomed), K - 1)
    wrong = grid.wrong[rows, at]
    case = np.where(wrong, np.where(grid.ends_wrong, 1, 2), 0)
    value = np.where(reset, rate[case], 1.0 - wrong)
    passes = grid.passes[at] + np.where(reset, share[case] * grid.N, 0.0)
    going = ~stop & ~reset

    def by_case(hit):
        return dict(flags=int(hit.sum()), **{c: int(n) for c, n in zip(CASES, np.bincount(case[hit], minlength=3))})

    return dict(N=grid.N, T=grid.T, runs=grid.runs, budgeted_passes=grid.runs * grid.N,
                full_correct=int((~grid.ends_wrong).sum()), expected_correct=float(value.sum()),
                expected_passes=float(passes.sum()), done=by_case(stop), reset=by_case(reset),
                **{'continue': dict(runs=int(going.sum()), ends_right=int((going & ~grid.ends_wrong).sum()))})


def frame(grids):
    """Every run of the settings in one frame, the grids padded to the longest, with the runs' record highs."""
    width = max(len(g.passes) for g in grids)
    offsets = np.cumsum([0] + [g.runs for g in grids])[:-1]

    def pad(arrays, fill):
        return np.concatenate([np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=fill) for a in arrays])

    def events(attr):
        parts = [_events(getattr(g, attr)) for g in grids]
        return tuple(np.concatenate([p[k] + (o if k == 0 else 0) for p, o in zip(parts, offsets, strict=True)])
                     for k in range(4))

    return SimpleNamespace(
        K=np.concatenate([np.full(g.runs, len(g.passes)) for g in grids]),
        N=np.concatenate([np.full(g.runs, g.N) for g in grids]).astype(float),
        wrong=pad([g.wrong for g in grids], True), ends_wrong=np.concatenate([g.ends_wrong for g in grids]),
        passes=pad([np.broadcast_to(g.passes, g.wrong.shape) for g in grids], 0).astype(float),
        done=events('done_scores'), doomed=events('doomed_scores'))


def search(grids, rate, share):
    """The exact search: ((done cut, doomed cut), expected correct answers, expected passes, done cutoffs read)."""
    rate, share = np.asarray(rate, dtype=float), np.asarray(share, dtype=float)
    fr = frame(list(grids))
    R = len(fr.K)
    last = fr.K - 1
    d = fr.K.copy()  # each run's first done hit, K: none

    def outcome(run, at):
        """Expected answer and passes of runs whose doomed first hit is at grid index `at` (K: none)."""
        x = np.minimum(at, last[run])
        wrong = fr.wrong[run, x]
        case = np.where(wrong, np.where(fr.ends_wrong[run], 1, 2), 0)
        reset = at < d[run]
        stop = np.minimum(d[run], last[run])
        return (np.where(reset, rate[case], 1.0 - fr.wrong[run, stop]),
                np.where(reset, fr.passes[run, x] + share[case] * fr.N[run], fr.passes[run, stop]))

    run, new, old, value = fr.doomed
    values = np.unique(value)
    doomed_cuts = np.r_[np.inf, np.nextafter(values[::-1], -np.inf)]
    rank = len(values) - np.searchsorted(values, value)
    size = len(doomed_cuts)
    order = np.argsort(run, kind='stable')
    bounds = np.searchsorted(run[order], np.arange(R + 1))

    def steps(events):
        a1, p1 = outcome(run[events], new[events])
        a0, p0 = outcome(run[events], old[events])
        return a1 - a0, p1 - p0

    da, dp = steps(np.arange(len(run)))
    answer_steps = np.bincount(rank, weights=da, minlength=size)
    pass_steps = np.bincount(rank, weights=dp, minlength=size)
    rows = np.arange(R)
    base = np.array([(1.0 - fr.wrong[rows, last]).sum(), fr.passes[rows, last].sum()])

    best = dict(key=None)

    def read(done_cut):
        answers = base[0] + np.cumsum(answer_steps)
        passes = base[1] + np.cumsum(pass_steps)
        tied = np.flatnonzero(answers >= answers.max() - TIE)
        j = tied[np.argmin(passes[tied])]  # the first of equal passes: the stricter doomed cutoff
        if (best['key'] is None or answers[j] > best['key'][0] + TIE
                or (answers[j] >= best['key'][0] - TIE and passes[j] < best['key'][1] - TIE)):
            best.update(key=(answers[j], passes[j]), cuts=(done_cut, float(doomed_cuts[j])))

    d_run, d_new, d_old, d_value = fr.done
    by_value = np.argsort(-d_value, kind='stable')
    group_values, starts = np.unique(-d_value[by_value], return_index=True)
    ends = np.r_[starts[1:], len(by_value)]
    harmful = fr.wrong[d_run, d_new]  # the new stop is wrong now
    read_count = 0
    for g in range(len(starts) + 1):
        if g == len(starts) or harmful[by_value[starts[g]:ends[g]]].any():
            read(np.inf if g == 0 else float(np.nextafter(-group_values[g - 1], -np.inf)))
            read_count += 1
        if g == len(starts):
            break
        for e in by_value[starts[g]:ends[g]]:
            i = d_run[e]
            if d[i] != d_old[e]:
                raise AssertionError('the done record highs are out of order')
            mine = order[bounds[i]:bounds[i + 1]]
            a0, p0 = steps(mine)
            stop = min(d[i], last[i])
            b0 = np.array([1.0 - fr.wrong[i, stop], fr.passes[i, stop]])
            d[i] = d_new[e]
            a1, p1 = steps(mine)
            stop = min(d[i], last[i])
            base += np.array([1.0 - fr.wrong[i, stop], fr.passes[i, stop]]) - b0
            np.add.at(answer_steps, rank[mine], a1 - a0)
            np.add.at(pass_steps, rank[mine], p1 - p0)
    answers, passes = best['key']
    return best['cuts'], float(answers), float(passes), read_count


def first_flags(grid, cuts):
    """Each run's first flag: whether doomed fires first (a reset), and its grid index (K if no flag)."""
    done = first_hit(grid.done_scores, cuts[0])
    doomed = first_hit(grid.doomed_scores, cuts[1])
    reset = doomed < done
    return reset, np.where(reset, doomed, done)


def tighten(grids, cuts):
    """The strictest cutoffs with the same first flags: each just below the lowest score at which its rule acts."""
    lowest = [np.inf, np.inf]
    for g in grids:
        reset, at = first_flags(g, cuts)
        rows = np.arange(g.runs)
        stop = ~reset & (at < len(g.passes))
        lowest[0] = min(lowest[0], g.done_scores[rows[stop], at[stop]].min(initial=np.inf))
        lowest[1] = min(lowest[1], g.doomed_scores[rows[reset], at[reset]].min(initial=np.inf))
    tight = tuple(float(np.nextafter(v, -np.inf)) if np.isfinite(v) else np.inf for v in lowest)
    for g in grids:
        if any(not np.array_equal(a, b) for a, b in zip(first_flags(g, cuts), first_flags(g, tight), strict=True)):
            raise AssertionError('the tightened cutoffs change a first flag')
    return tight


def choose():
    """Every way's cutoffs on A, written once to <output>/p2/reset_cutoffs/thresholds.json."""
    if CHOICE.exists():
        raise SystemExit(f'{CHOICE} exists: the cutoffs were chosen already')
    stage15 = json.loads(THRESHOLDS.read_text())
    stats = gathered()
    tasks = {}
    for task, frozen in stage15.items():
        if sha256(STAGE13 / task / 'oof.npz') != frozen['stage13_sha256']['oof.npz']:
            raise ValueError(f'{task}: out-of-fold outputs differ from stage 15')
        _, oof = read_stage13(task)
        heads = {head: choice for way in frozen['ways'].values() for head, choice in way['heads'].items()}
        outputs = selected_outputs(oof, heads)
        index = {key: oof[key] for key in ('problem_id', 'pass_s', 'N', 'T')}
        rate, share = stats[task]['rate'], stats[task]['fresh_share']
        ways = {}
        for way in WAYS:
            grids = list(grids_of(index, oof['W'], oof['F'], oof['weight'], *way_scores(outputs, way)))
            cuts, answers, passes, read_count = search(grids, rate, share)
            tight = tighten(grids, cuts)
            replay = [expected_replay(g, tight, rate, share) for g in grids]
            if (abs(sum(r['expected_correct'] for r in replay) - answers) > 1e-6
                    or abs(sum(r['expected_passes'] for r in replay) - passes) > 1e-3):
                raise RuntimeError(f'{task} {way}: the search disagrees with the expected replay')
            ways[way] = dict(heads=frozen['ways'][way]['heads'], score_cutoffs=[finite(c) for c in tight],
                             **describe(way, tight), done_cutoffs_read=read_count, replay_A=replay)
            runs = sum(r['runs'] for r in replay)
            full = sum(r['full_correct'] for r in replay) / runs
            budget = sum(r['budgeted_passes'] for r in replay)
            print(f'{task} {way}: expected accuracy {answers / runs:.2%} on A (full run {full:.2%}), passes '
                  f'{passes / budget:.1%}; {sum(r["done"]["flags"] for r in replay):,} done stops, '
                  f'{sum(r["reset"]["flags"] for r in replay):,} resets; '
                  + ', '.join(f'{k} {v:.4g}' for k, v in describe(way, tight).items() if v is not None), flush=True)
        tasks[task] = dict(ways=ways)
    write_json(CHOICE, dict(
        request='cutoffs for the models of report.ipynb that maximize accuracy when doomed runs '
                'are reset with policy 2',
        criterion=CRITERION, gathered=stats,
        inputs=dict(stage15=sha256(THRESHOLDS), resets_results=sha256(rp.RESULTS_2026_12_11),
                    stage13={task: stage15[task]['stage13_sha256']['oof.npz'] for task in stage15}),
        tasks=tasks))
    print(f'Wrote {CHOICE}', flush=True)


# The test sets -----------------------------------------------------------------------------------------------------

@cache
def choice():
    data = json.loads(CHOICE.read_text())
    if (data['inputs']['stage15'] != sha256(THRESHOLDS)
            or data['inputs']['resets_results'] != sha256(rp.RESULTS_2026_12_11)):
        raise ValueError(f'{CHOICE}: chosen from other inputs')
    return data


def new_cutoffs(task, way):
    return [np.inf if c is None else c for c in choice()['tasks'][task]['ways'][way]['score_cutoffs']]


def policy_2(setting, fresh, way, cuts, rate, share):
    """Policy 2 for every recorded run of a setting: correct (R,), passes (R,), resets (R,), the case at the doomed
    flag (-1 if none) and whether the run reset has fresh runs. A reset run without fresh runs counts RATE[case] and
    the expected passes."""
    rate, share = np.asarray(rate), np.asarray(share)
    correct, made, resets, case = rp.outcomes(setting, None, way, cuts, 'stop')  # the first flag, done or doomed
    reset = case >= 0
    covered = np.zeros(len(case), dtype=bool)
    resets[reset] = 1.0
    at = np.flatnonzero(reset)
    if fresh is not None and len(at):
        position = np.searchsorted(fresh.ids, setting.ids[at])
        found = position < len(fresh.ids)
        found[found] = fresh.ids[position[found]] == setting.ids[at[found]]
        at, position = at[found], position[found]
        covered[at] = True
        f_done, f_doomed = fresh.scores[way]
        M, K = f_done.shape[1:]
        hits = [first_hit(s[position].reshape(-1, K), c).reshape(len(position), M)
                for s, c in ((f_done, cuts[0]), (f_doomed, cuts[1]))]
        chains = [rp.chain(*hits, fresh.wrong[position], fresh.passes, start, True, 1) for start in range(M)]
        correct[at] = np.mean([c[0] for c in chains], axis=0)
        made[at] += np.mean([c[1] for c in chains], axis=0)
    missing = reset & ~covered
    correct[missing] = rate[case[missing]]
    made[missing] += share[case[missing]] * setting.N
    return correct, made, resets, case, covered


def per_run(task, split, way):
    """The tested policies' per-run outcomes at the new cutoffs, in setting order, with the runs' problems, budgets,
    settings, cases at the doomed flag and whether each reset has fresh runs."""
    stats = gathered()[task]
    settings = rp.recorded(task, split)
    fresh_settings = rp.fresh(task, split)
    cuts = new_cutoffs(task, way)
    out = {policy: [rp.outcomes(s, None, way, cuts, policy)[:3] for s in settings.values()]
           for policy in TESTED if policy != POLICY}
    parts = [policy_2(s, fresh_settings.get(key), way, cuts, stats['rate'], stats['fresh_share'])
             for key, s in settings.items()]
    out[POLICY] = [p[:3] for p in parts]
    out = {policy: tuple(np.concatenate([p[k] for p in parts_]) for k in range(3)) for policy, parts_ in out.items()}
    case = np.concatenate([p[3] for p in parts])
    covered = np.concatenate([p[4] for p in parts])
    ids = np.concatenate([s.ids for s in settings.values()])
    budget = np.concatenate([np.full(len(s.ids), s.N) for s in settings.values()])
    setting = np.concatenate([np.full(len(s.ids), k) for k, s in enumerate(settings.values())])
    return out, ids, budget, setting, case, covered


def coverage(case, covered, rate, correct):
    """The runs reset without fresh runs, by case, and the accuracy if every reset counted RATE[case]."""
    reset = case >= 0
    missing = reset & ~covered
    modelled = correct.copy()
    modelled[reset] = np.asarray(rate)[case[reset]]
    return dict(runs_reset_without_fresh_runs={c: int((missing & (case == k)).sum()) for k, c in enumerate(CASES)},
                accuracy_every_reset_at_its_rate=float(modelled.mean()))


def evaluate():
    tasks = {}
    for task, split in rp.TESTS:
        rate = gathered()[task]['rate']
        settings = list(rp.recorded(task, split).values())
        for way in WAYS:
            results, ids, budget, setting, case, covered = per_run(task, split, way)
            entry = dict(total=rp.summarize(results, ids, budget, case)
                         | coverage(case, covered, rate, results[POLICY][0]), settings=[])
            for k, s in enumerate(settings):
                at = setting == k
                entry['settings'].append(dict(N=s.N, T=s.T, **rp.summarize(
                    {p: tuple(v[at] for v in r) for p, r in results.items()}, ids[at], budget[at], case[at]),
                    **coverage(case[at], covered[at], rate, results[POLICY][0][at])))
            tasks.setdefault(task, {}).setdefault(split, {})[way] = entry
            total = entry['total']
            missing = sum(total['runs_reset_without_fresh_runs'].values())
            print(f'{task} {split} {way}: ' + ', '.join(f"{p} {total[p]['accuracy']:.2%} at {total[p]['passes']:.1%}"
                                                       for p in TESTED)
                  + f"; {total[POLICY]['runs_reset']} reset, {missing} without fresh runs", flush=True)
    write_json(RESULTS, dict(choice_sha256=sha256(CHOICE), selection_sha256=sha256(rp.SELECTION),
                             policies={p: rp.POLICIES[p] for p in TESTED}, tasks=tasks))
    print(f'Wrote {RESULTS}', flush=True)


@cache
def results():
    data = json.loads(RESULTS.read_text())
    if data['choice_sha256'] != sha256(CHOICE) or data['selection_sha256'] != sha256(rp.SELECTION):
        raise ValueError(f'{RESULTS}: computed from other cutoffs or fresh runs')
    return data


def main():
    if not CHOICE.exists():
        choose()
    evaluate()


if __name__ == '__main__':
    main()
