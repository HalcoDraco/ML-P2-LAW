"""Acting on doomed runs: reset them, on the test sets B and C (Pablo's request of 2026-12-10).

A reset starts a run again: new initial noise z, t = 1 and the pass count back to 0, at the same N and T. Pablo's
policies for a run flagged doomed, numbered since 2026-12-12 by the most resets they make (his renaming):
- Policy 1 (full run), 'reset_to_end': one reset; the fresh run makes all N passes with no flag; its answer at N is
  kept.
- Policy k, k = 1..5 ('reset_done' for k = 1, 'resets_up_to_<k>' for k = 2..5): done stops a fresh run and keeps its
  answer, doomed resets it again while fewer than k resets were made; after the k-th reset doomed is ignored and done
  may still stop the fresh run. Policy 1 makes one reset.
Until 2026-12-12 there were three, policies 1, 2 and 3: now policy 1 (full run), policy 1 and policy 5. Policies 2, 3
and 4 are new. The keys are unchanged, so the results of 2026-12-11 (RESULTS_2026_12_11, under the old names) hold the
same numbers under the same keys.
Before the first reset every policy runs the recorded run of B or C with the way's two flags on the pass grid, as
stage 16 did: the first flag decides, done winning a tie; done stops the run and keeps its answer, doomed resets it,
and a run with no flag keeps its answer at N. A flag at the last pass counts (a doomed flag there resets the run).
Every pass made is counted: the recorded run's up to its flag, then the fresh runs'. References: the full run
('full', N passes), done alone ('done_only', doomed ignored) and stopping at either flag with the answer kept
('stop', stage 16's replay).

The fresh runs (reset_runs.py) depend only on the problem, the setting and their noise, not on the way that flagged
the run, so one set serves every way and policy. Every run that a way flags doomed first, with stage 15's per-action
cutoffs (data/p2/stage15/thresholds.json, chosen for acting on doomed runs) or the decisions report's keep-answer
cutoffs (data/p2/stage15_accuracy/thresholds.json), is recorded REPLICAS = 5 times with new noise. The selection is
frozen in data/p2/resets/selection.json before the GPU job. The fresh runs' flags come from stage 14's refits of the
way's heads and its frozen cutoffs, exactly as on B. A reset draws the fresh runs in turn, from fresh run j on; every
outcome is averaged over j = 1..5 (the 5 rotations), so that every fresh run is the first reset once.

Outputs in data/p2/resets/: selection.json (--select, on the login CPU before the GPU job); scores/<task>_<split>.npz,
the fresh runs' outputs of every head the ways use, after a check that this scoring path reproduces stage 16's archive
on recorded runs (check_scoring); results.json, per task, test set, cutoff set, way and policy: accuracy, passes,
resets and the runs reset by their case at the flag, in total and by setting, with 95% intervals and paired
differences over 2,000 resamples of the problems. results_2026-12-11.json is the results.json of 2026-12-11 (the three
policies, under their old names), kept byte for byte: the cutoffs chosen for policy 1 (reset_cutoffs.py, which called
it policy 2) were chosen from it and check its hash.

The report, reset_policies.ipynb, calls setup() (the style, and results.json checked against a new replay of the saved
scores). Until 2026-12-13 it also called one function per table or figure: accuracy_and_passes(), accuracy_table(),
passes_table(), reset_runs_by_case(), at stage 15's per-action cutoffs. Since then (Pablo's request) it shows the same
views at each policy's most accurate cutoffs on A (reset_best_accuracy.py, which reuses rule_marks(), full_run_line()
and rule_legend()); these four stay here. Not in the report since 2026-12-12 (Pablo's request), but kept:
policy_by_setting() (until the
renaming policy_3_by_setting()), the tables with 'keep_answer', and for the cutoffs chosen for policy 1
(reset_cutoffs.py, 2026-12-11, whose results.json setup() still checks): policy_1_statistics(), policy_1_cutoffs(),
policy_1_accuracy_and_passes(), policy_1_table(), policy_1_by_setting() (until the renaming policy_2_*()). Since
2026-12-12 the report opens with one reset of every run of A (reset_runs_a.py, data/p2/resets_a/runs.npz):
reset_by_ending() and reset_by_first_right().

Run from the repo root (sciCORE, after `source scripts/scicore/env.sh`):
    .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.reset_policies --select   # before the GPU job
    .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_policies           # after it
"""

import argparse
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .features import pass_grid
from .p2_accuracy import ACCURACY_THRESHOLDS, accuracy_policies
from .p2_cutoffs import CASES, replay_actions
from .p2_decisions import THRESHOLDS, WAYS, cutoffs, grids_of, way_scores
from .p2_evaluate import SPLITS, STAGE16, chosen_outputs, read_split
from .p2_rows import HEADS, P2, sha256, write_json
from .replay_rules import first_hit
from .reset_runs import REPLICAS, RESETS, SEED_BASE, SELECTION, reset_recordings


SCORES = RESETS / 'scores'
RESULTS = RESETS / 'results.json'
RESULTS_2026_12_11 = RESETS / 'results_2026-12-11.json'  # the three policies, old names; reset_cutoffs.py's input
CUTSETS = {
    'per_action': "stage 15's per-action cutoffs (data/p2/stage15/thresholds.json): done stops at most 1% of each "
                  "setting's runs while wrong now and ending right; doomed flags at most 10% while right now or wrong "
                  "now and ending right",
    'keep_answer': "the decisions report's cutoffs (data/p2/stage15_accuracy/thresholds.json): chosen together for the "
                   "fewest net answers lost when either flag stops the run and keeps its answer",
}
MAX_RESETS = 5
UP_TO = {'reset_done': 1, **{f'resets_up_to_{k}': k for k in range(2, MAX_RESETS + 1)}}  # policy k: at most k resets
POLICIES = {
    'full': 'Full run',
    'done_only': 'Done alone',
    'stop': 'Stop at either flag',
    'reset_to_end': 'Policy 1 (full run): one reset, the fresh run runs to the end',
    'reset_done': 'Policy 1: one reset, done allowed',
    **{key: f'Policy {k}: up to {k} resets' for key, k in UP_TO.items() if k > 1},
}
RESET_POLICIES = ('reset_to_end', *UP_TO)
CHAIN = {'reset_to_end': (False, 1), **{key: (True, k) for key, k in UP_TO.items()}}  # done allowed, most resets
TESTS = tuple((task, split) for task in SPLITS for split in SPLITS[task])
DRAWS, DRAW_SEED = 2000, 20261210
TOLERANCE = 1e-5  # the largest difference allowed between this scoring path and stage 16's archive


@dataclass
class Setting:
    """The runs of one setting on the pass grid: ids (R,), wrong (R, K) or, for fresh runs, (R, M, K), and each
    way's done and doomed scores of the same shape."""
    N: int
    T: float
    passes: np.ndarray
    ids: np.ndarray
    wrong: np.ndarray
    scores: dict


@cache
def frozen_ways():
    return json.loads(THRESHOLDS.read_text())


def frozen_heads(task):
    """Every head the four ways use, at stage 14's choice (the two cutoff sets share them)."""
    heads = {}
    for way in WAYS:
        for head, choice in frozen_ways()[task]['ways'][way]['heads'].items():
            if heads.setdefault(head, choice) != choice:
                raise ValueError(f'{task}: two ways use other configurations of {head}')
    return heads


def way_cutoffs(task, cutset, way):
    if cutset == 'per_action':
        return cutoffs(frozen_ways()[task]['ways'][way])
    if cutset == 'keep_answer':
        return cutoffs(accuracy_policies()[task]['ways'][way])
    raise ValueError(cutset)


def settings_of(index, W, scores, replica=None):
    """{(N, T): Setting} from rows in setting, run and grid pass order; with replica, the fresh runs of each setting
    stacked as (run, replica, grid pass), every replica holding the same problems in the same order."""
    out = {}
    for N, T in sorted(set(zip(index['N'].tolist(), index['T'].tolist()))):
        at = (index['N'] == N) & (index['T'] == T)
        passes = pass_grid(N)
        groups = [at] if replica is None else [at & (replica == r) for r in range(1, REPLICAS + 1)]
        parts = []
        for rows in groups:
            shape = (-1, len(passes))
            ids = index['problem_id'][rows].reshape(shape)
            if (rows.sum() == 0 or not np.all(index['pass_s'][rows].reshape(shape) == passes)
                    or not np.all(ids == ids[:, :1])):
                raise ValueError(f'invalid grid rows for N={N}, T={T:g}')
            parts.append((ids[:, 0], W[rows].reshape(shape).astype(bool),
                          {way: (d[rows].reshape(shape), f[rows].reshape(shape)) for way, (d, f) in scores.items()}))
        ids = parts[0][0]
        if any(not np.array_equal(p[0], ids) for p in parts):
            raise ValueError(f'N={N}, T={T:g}: the replicas hold other problems')
        if replica is None:
            out[N, T] = Setting(int(N), float(T), passes, ids, *parts[0][1:])
        else:
            if not np.all(np.diff(ids) > 0):
                raise ValueError(f'N={N}, T={T:g}: the fresh runs are not in increasing problem order')
            out[N, T] = Setting(int(N), float(T), passes, ids, np.stack([p[1] for p in parts], axis=1),
                                {way: tuple(np.stack([p[2][way][k] for p in parts], axis=1) for k in range(2))
                                 for way in scores})
    return out


@cache
def recorded(task, split):
    """The recorded runs of a test set, with every way's scores from stage 16's archive."""
    path = STAGE16 / f'{task}_{split}.npz'
    rows = read_split(path)
    if rows['stage15_sha256'].item() != sha256(THRESHOLDS):
        raise ValueError(f'{path}: does not match the frozen stage 15 cutoffs')
    outputs = chosen_outputs(rows, frozen_heads(task))
    scores = {way: way_scores(outputs, way) for way in WAYS}
    return settings_of(rows, rows['W'], scores)


def first_flags(setting, way, cuts):
    """Each run's first done and first doomed grid index, K (the number of grid passes) if none."""
    done, doomed = setting.scores[way]
    return first_hit(done, cuts[0]), first_hit(doomed, cuts[1])


def chain(done_hit, doomed_hit, wrong, passes, start, use_done, max_resets):
    """The fresh runs of the reset runs, taken in turn from fresh run `start` (the first reset has happened).

    done_hit, doomed_hit: (R, M) first hits of each fresh run; wrong: (R, M, K). In each fresh run done stops it (if
    use_done) and keeps its answer, and doomed resets it again while fewer than max_resets resets were made; a run with
    neither flag keeps its answer at N. Done wins a tie. Returns (correct, passes made, resets), each (R,).
    """
    R, M = done_hit.shape
    K = len(passes)
    if max_resets > M:
        raise ValueError(f'{max_resets} resets need at least as many fresh runs, not {M}')
    correct = np.zeros(R)
    made = np.zeros(R)
    resets = np.ones(R)
    active = np.ones(R, dtype=bool)
    rows = np.arange(R)
    for j in range(max_resets):
        m = (start + j) % M
        done = done_hit[:, m] if use_done else np.full(R, K)
        doomed = doomed_hit[:, m] if j < max_resets - 1 else np.full(R, K)
        again = doomed < done
        at = np.where(again, doomed, np.minimum(done, K - 1))
        made[active] += passes[at[active]]
        final = active & ~again
        correct[final] = ~wrong[rows[final], m, at[final]]
        resets[active & again] += 1
        active &= again
        if not active.any():
            break
    if active.any():
        raise AssertionError('a run is still active after its last reset')
    return correct, made, resets


def outcomes(setting, fresh, way, cuts, policy):
    """Each recorded run's outcome under a policy: correct (R,), passes made (R,), resets (R,) and its case at the
    first flag if doomed fired first (-1 otherwise); reset outcomes are averaged over the M rotations."""
    K = len(setting.passes)
    R = len(setting.ids)
    done, doomed = first_flags(setting, way, cuts)
    reset = doomed < done
    case = np.full(R, -1)
    if reset.any():
        k = doomed[reset]
        wrong_now = setting.wrong[np.flatnonzero(reset), k]
        case[reset] = np.where(wrong_now, np.where(setting.wrong[reset, -1], 1, 2), 0)
    if policy == 'full':
        at = np.full(R, K - 1)
    elif policy == 'done_only':
        at = np.minimum(done, K - 1)
    else:
        at = np.minimum(np.minimum(done, doomed), K - 1)
    correct = (~setting.wrong[np.arange(R), at]).astype(float)
    made = setting.passes[at].astype(float)
    resets = np.zeros(R)
    if policy in RESET_POLICIES and reset.any():
        if fresh is None:
            raise ValueError(f'N={setting.N}, T={setting.T:g}: runs to reset but no fresh runs')
        position = np.searchsorted(fresh.ids, setting.ids[reset])
        if np.any(position >= len(fresh.ids)) or not np.array_equal(fresh.ids[np.minimum(position, len(fresh.ids) - 1)],
                                                                     setting.ids[reset]):
            raise ValueError(f'N={setting.N}, T={setting.T:g}: a run to reset has no fresh runs')
        f_done, f_doomed = fresh.scores[way]
        shape = f_done.shape
        hits = [first_hit(s[position].reshape(-1, shape[-1]), c).reshape(len(position), shape[1])
                for s, c in ((f_done, cuts[0]), (f_doomed, cuts[1]))]
        use_done, max_resets = CHAIN[policy]
        M = shape[1]
        runs = [chain(*hits, fresh.wrong[position], fresh.passes, start, use_done, max_resets) for start in range(M)]
        correct[reset] = np.mean([r[0] for r in runs], axis=0)
        made[reset] += np.mean([r[1] for r in runs], axis=0)
        resets[reset] = np.mean([r[2] for r in runs], axis=0)
    return correct, made, resets, case


# Selection (before the GPU job) ---------------------------------------------------------------------------------------

def input_hashes():
    hashes = dict(stage15=sha256(THRESHOLDS), stage15_accuracy=sha256(ACCURACY_THRESHOLDS),
                  stage16={f'{task}_{split}': sha256(STAGE16 / f'{task}_{split}.npz') for task, split in TESTS},
                  stage14={task: frozen_ways()[task]['stage14_sha256']['models.joblib'] for task in SPLITS})
    if json.loads(ACCURACY_THRESHOLDS.read_text())['stage15_sha256'] != hashes['stage15']:
        raise ValueError(f'{ACCURACY_THRESHOLDS}: chosen for other stage 15 heads')
    return hashes


def check_recorded_replays(task, split, settings):
    """This replay of the recorded runs equals stage 16's saved per-action replay, way by way and setting by setting,
    and replay_actions on both cutoff sets."""
    saved = json.loads((STAGE16 / 'results.json').read_text())
    if saved['stage15_sha256'] != sha256(THRESHOLDS):
        raise ValueError('stage 16 results do not match the frozen stage 15 cutoffs')
    for way in WAYS:
        for cutset in CUTSETS:
            cuts = way_cutoffs(task, cutset, way)
            mine = []
            for s in settings.values():
                correct, made, _, _ = outcomes(s, None, way, cuts, 'stop')
                index = dict(problem_id=np.repeat(s.ids, len(s.passes)), pass_s=np.tile(s.passes, len(s.ids)),
                             N=np.full(s.wrong.size, s.N), T=np.full(s.wrong.size, s.T))
                done, doomed = s.scores[way]
                (grid,) = grids_of(index, s.wrong.ravel(), np.repeat(s.wrong[:, -1], len(s.passes)),
                                   np.full(s.wrong.size, 1 / len(s.passes)), done.ravel(), doomed.ravel())
                replay = replay_actions(grid, *cuts)
                if (replay['passes_saved'] != round(len(s.ids) * s.N - made.sum())
                        or replay['replay_correct'] != round(correct.sum())):
                    raise ValueError(f'{task} {split} {way} {cutset}: the replay differs from replay_actions')
                mine.append(replay)
            if cutset == 'per_action' and mine != saved['tasks'][task][split]['ways'][way]['settings']:
                raise ValueError(f'{task} {split} {way}: the replay differs from stage 16')


def select():
    """The runs to record again: every run that a way flags doomed first, with either cutoff set."""
    if SELECTION.exists():
        raise SystemExit(f'{SELECTION} exists: the selection is frozen')
    tasks = {}
    for task, split in TESTS:
        settings = recorded(task, split)
        check_recorded_replays(task, split, settings)
        flagged, union = {}, {key: set() for key in settings}
        for cutset in CUTSETS:
            for way in WAYS:
                rows = []
                for key, s in settings.items():
                    done, doomed = first_flags(s, way, way_cutoffs(task, cutset, way))
                    for i in np.flatnonzero(doomed < done):
                        rows.append([s.N, s.T, int(s.ids[i]), int(s.passes[doomed[i]])])
                        union[key].add(int(s.ids[i]))
                flagged.setdefault(cutset, {})[way] = rows
        tasks.setdefault(task, {})[split] = dict(
            flagged=flagged,
            settings=[dict(N=s.N, T=s.T, runs=len(s.ids), ids=sorted(union[key])) for key, s in settings.items()])
        print(f'{task} {split}: ' + ', '.join(f'{cutset} {way} {len(flagged[cutset][way])}'
                                              for cutset in CUTSETS for way in WAYS)
              + f'; {sum(len(v) for v in union.values())} runs to record again', flush=True)
    write_json(SELECTION, dict(request='Pablo, 2026-12-10: reset the runs flagged doomed (three policies)',
                               cutsets=CUTSETS, replicas=REPLICAS, seed_base=SEED_BASE, max_resets=MAX_RESETS,
                               inputs=input_hashes(), tasks=tasks))
    print(f'Wrote {SELECTION}', flush=True)


# Scoring the fresh runs (after the GPU job) ---------------------------------------------------------------------------

def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)


@cache
def stage14_models(task):
    import joblib

    from .p2_heads import STAGE14

    for name, digest in frozen_ways()[task]['stage14_sha256'].items():
        if sha256(STAGE14 / task / name) != digest:
            raise ValueError(f'{STAGE14 / task / name}: not the refits stage 15 was chosen with')
    return joblib.load(STAGE14 / task / 'models.joblib')['models']


def score_heads(task, rows):
    """{head: outputs} of the ways' heads on rows (Rows2), from stage 14's refits."""
    from .p2_heads import score_configs

    heads = frozen_heads(task)
    configs = sorted({(c['route'], c['option'], head) for head, c in heads.items()})
    outputs = score_configs(rows, stage14_models(task), configs)
    return {head: outputs[c['route'], c['option'], head] for head, c in heads.items()}


def check_scoring(task, split, count=2):
    """This scoring path, on `count` recorded recordings of the test set (the smallest N first), reproduces stage 16's
    archive: every head within TOLERANCE and every way's first flags equal, with both cutoff sets."""
    from .p2_recordings import chosen_loss
    from .p2_rows import load_rows, sources

    srcs = sorted(sources(task, split, chosen_loss()), key=lambda s: (s.N, s.T, s.name))[:count]
    rows = load_rows(task, split, chosen_loss(), srcs=srcs)
    mine = score_heads(task, rows)
    archive = read_split(STAGE16 / f'{task}_{split}.npz')
    keep = np.isin(archive['recordings'][archive['recording']], [s.name for s in srcs])
    for key in ('problem_id', 'pass_s', 'N', 'T'):
        if not np.array_equal(archive[key][keep], rows.index[key]):
            raise ValueError(f'{task} {split}: rows differ from stage 16 ({key})')
    saved = chosen_outputs(archive, frozen_heads(task))
    differences = {head: float(np.abs(mine[head] - saved[head][keep]).max()) for head in mine}
    if max(differences.values()) > TOLERANCE:
        raise ValueError(f'{task} {split}: scores differ from stage 16 by {differences}')
    index = {key: rows.index[key] for key in ('problem_id', 'pass_s', 'N', 'T')}
    ours = settings_of(index, rows.W, {way: way_scores(mine, way) for way in WAYS})
    theirs = settings_of(index, rows.W, {way: way_scores({h: v[keep] for h, v in saved.items()}, way)
                                         for way in WAYS})
    for key in ours:
        for way in WAYS:
            for cutset in CUTSETS:
                cuts = way_cutoffs(task, cutset, way)
                if any(not np.array_equal(a, b) for a, b in zip(first_flags(ours[key], way, cuts),
                                                                 first_flags(theirs[key], way, cuts))):
                    raise ValueError(f'{task} {split} {key} {way} {cutset}: first flags differ from stage 16')
    print(f'{task} {split}: scoring path reproduces stage 16 on {len(srcs)} recordings, {int(keep.sum()):,} rows '
          f'(largest difference {max(differences.values()):.1e})', flush=True)
    return dict(recordings=[s.name for s in srcs], rows=int(keep.sum()), largest_difference=differences)


def fresh_sources(task, split):
    from .p2_rows import Source

    return [Source(r.task, r.split, r.N, r.T, r.ids, r.name, r.out, r.out, r.out / 'route_b_part1.npz', True)
            for r in reset_recordings() if (r.task, r.split) == (task, split)]


def score_fresh(task, split):
    """The fresh runs' rows and head outputs, saved once in scores/<task>_<split>.npz."""
    from .p2_recordings import chosen_loss
    from .p2_rows import load_rows

    path = SCORES / f'{task}_{split}.npz'
    if path.exists():
        return path
    srcs = fresh_sources(task, split)
    rows = load_rows(task, split, chosen_loss(), srcs=srcs)
    outputs = score_heads(task, rows)
    if any(not np.isfinite(v).all() for v in outputs.values()):
        raise RuntimeError(f'{task} {split}: a head has no output')
    replica = np.array([int(name.rsplit('_seed', 1)[1]) - SEED_BASE for name in rows.recordings])[rows.index['recording']]
    save_npz(path, **rows.index, recordings=np.array(rows.recordings), replica=replica, W=rows.W, F=rows.F,
             heads=np.array(HEADS), **{f'head_{h}': outputs[h] for h in HEADS},
             selection_sha256=np.array(sha256(SELECTION)))
    print(f'{task} {split}: scored {len(srcs)} fresh recordings, {len(rows):,} rows', flush=True)
    return path


@cache
def fresh(task, split):
    """The fresh runs of a test set, by setting, (run, replica, grid pass)."""
    path = SCORES / f'{task}_{split}.npz'
    data = read_split(path)
    if data['selection_sha256'].item() != sha256(SELECTION):
        raise ValueError(f'{path}: scored for another selection')
    outputs = {h: data[f'head_{h}'] for h in HEADS}
    return settings_of(data, data['W'], {way: way_scores(outputs, way) for way in WAYS}, replica=data['replica'])


# Results ---------------------------------------------------------------------------------------------------------------

def per_run(task, split, cutset, way):
    """Every policy's per-run outcomes on a test set, in setting order: {policy: (correct, passes, resets)}, with
    the runs' problems, budgets (N), settings and cases at the doomed flag."""
    settings = recorded(task, split)
    fresh_settings = fresh(task, split)
    cuts = way_cutoffs(task, cutset, way)
    out = {}
    for policy in POLICIES:
        parts = [outcomes(s, fresh_settings.get(key), way, cuts, policy) for key, s in settings.items()]
        out[policy] = tuple(np.concatenate([p[k] for p in parts]) for k in range(3))
        case = np.concatenate([p[3] for p in parts])
    ids = np.concatenate([s.ids for s in settings.values()])
    budget = np.concatenate([np.full(len(s.ids), s.N) for s in settings.values()])
    setting = np.concatenate([np.full(len(s.ids), k) for k, s in enumerate(settings.values())])
    return out, ids, budget, setting, case


def problem_sums(values, group, size):
    return np.bincount(group, weights=values, minlength=size)


def summarize(results, ids, budget, case):
    """Totals, 95% intervals over problem resamples, paired differences against the references, and the reset runs
    by their case at the flag."""
    problems, group = np.unique(ids, return_inverse=True)
    draws = np.random.default_rng(DRAW_SEED).multinomial(len(problems), np.full(len(problems), 1 / len(problems)),
                                                         size=DRAWS)
    runs = problem_sums(np.ones(len(ids)), group, len(problems))
    budgets = problem_sums(budget.astype(float), group, len(problems))
    sums = {p: (problem_sums(c, group, len(problems)), problem_sums(m, group, len(problems)))
            for p, (c, m, _) in results.items()}
    draw_runs, draw_budget = draws @ runs, draws @ budgets
    accuracy = {p: draws @ c / draw_runs for p, (c, _) in sums.items()}
    passes = {p: draws @ m / draw_budget for p, (_, m) in sums.items()}

    def interval(x):
        return [float(v) for v in np.percentile(x, [2.5, 97.5])]

    reset = case >= 0
    out = {}
    for policy, (correct, made, resets) in results.items():
        entry = dict(accuracy=float(correct.mean()), accuracy_95=interval(accuracy[policy]),
                     passes=float(made.sum() / budget.sum()), passes_95=interval(passes[policy]),
                     runs=len(ids), runs_reset=int(reset.sum()), resets=float(resets.sum()))
        for reference in ('full', 'done_only', 'stop'):
            if reference != policy:
                entry[f'accuracy_minus_{reference}'] = float(correct.mean() - results[reference][0].mean())
                entry[f'accuracy_minus_{reference}_95'] = interval(accuracy[policy] - accuracy[reference])
                entry[f'passes_minus_{reference}'] = float((made.sum() - results[reference][1].sum()) / budget.sum())
        entry['reset_runs'] = {name: dict(runs=int((case == k).sum()),
                                          correct_after=float(correct[case == k].sum()),
                                          correct_if_stopped=float(results['stop'][0][case == k].sum()),
                                          correct_if_continued=float(results['done_only'][0][case == k].sum()))
                               for k, name in enumerate(CASES)}
        out[policy] = entry
    return out


def evaluate():
    selection = json.loads(SELECTION.read_text())
    if selection['inputs'] != input_hashes():
        raise ValueError(f'{SELECTION}: its inputs changed since the selection')
    checks = {f'{task}_{split}': check_scoring(task, split) for task, split in TESTS}
    for task, split in TESTS:
        score_fresh(task, split)
    tasks = {}
    for task, split in TESTS:
        settings = list(recorded(task, split).values())
        for cutset in CUTSETS:
            for way in WAYS:
                results, ids, budget, setting, case = per_run(task, split, cutset, way)
                flagged = selection['tasks'][task][split]['flagged'][cutset][way]
                if int((case >= 0).sum()) != len(flagged):
                    raise ValueError(f'{task} {split} {cutset} {way}: other runs reset than selected')
                entry = dict(total=summarize(results, ids, budget, case), settings=[])
                for k, s in enumerate(settings):
                    at = setting == k
                    entry['settings'].append(dict(N=s.N, T=s.T, **summarize(
                        {p: tuple(v[at] for v in r) for p, r in results.items()}, ids[at], budget[at], case[at])))
                tasks.setdefault(task, {}).setdefault(split, {}).setdefault(cutset, {})[way] = entry
                total = entry['total']
                print(f'{task} {split} {cutset} {way}: ' + ', '.join(
                    f"{p} {total[p]['accuracy']:.2%} at {total[p]['passes']:.1%}" for p in POLICIES), flush=True)
    write_json(RESULTS, dict(selection_sha256=sha256(SELECTION), max_resets=MAX_RESETS, replicas=REPLICAS,
                             policies=POLICIES, scoring_checks=checks, tasks=tasks))
    print(f'Wrote {RESULTS}', flush=True)


# Report: reset_policies.ipynb ------------------------------------------------------------------------------------------

SHOWN = ('done_only', 'reset_to_end', *UP_TO)  # the first figure's; stop is in the tables
SHORT = {'full': 'Full run', 'done_only': 'Done alone', 'stop': 'Stop at either flag',
         'reset_to_end': 'Policy 1 (full run)', **{key: f'Policy {k}' for key, k in UP_TO.items()}}
TICKS = {'done_only': 'Done\nalone', 'reset_to_end': 'Policy 1\nfull run',
         **{key: f'Policy\n{k}' for key, k in UP_TO.items()}}
CUTSET_NAMES = {'per_action': "stage 15's per-action cutoffs", 'keep_answer': "the decisions report's keep-answer cutoffs"}
MARKS = dict(marker='o', linestyle='', markersize=6.5, markeredgewidth=0.8, elinewidth=1.3, capsize=0)


@cache
def results(path=RESULTS):
    """results.json (or another results file of evaluate(), such as RESULTS_2026_12_11), computed from this
    selection."""
    data = json.loads(Path(path).read_text())
    if data['selection_sha256'] != sha256(SELECTION):
        raise ValueError(f'{path}: computed from another selection')
    return data


def check_results():
    """Replay every policy again from the saved scores; stop unless every total equals results.json's."""
    for task, split in TESTS:
        for cutset in CUTSETS:
            for way in WAYS:
                out, ids, budget, _, case = per_run(task, split, cutset, way)
                total = results()['tasks'][task][split][cutset][way]['total']
                if set(total) != set(out):
                    raise ValueError(f'{task} {split} {cutset} {way}: {RESULTS} holds other policies')
                for policy, (correct, made, resets) in out.items():
                    saved = total[policy]
                    if not (abs(correct.mean() - saved['accuracy']) < 1e-12
                            and abs(made.sum() / budget.sum() - saved['passes']) < 1e-12
                            and abs(resets.sum() - saved['resets']) < 1e-9
                            and int((case >= 0).sum()) == saved['runs_reset'] and len(ids) == saved['runs']):
                        raise ValueError(f'{task} {split} {cutset} {way} {policy}: differs from {RESULTS}')


def setup():
    """The reports' style, and both results files checked against a new replay of the saved scores (about 1 min)."""
    import matplotlib.pyplot as plt

    from . import report

    plt.rcParams.update(report.STYLE)
    check_results()
    check_policy_1_results()


def rule_marks(ax, x, entries, key, joined=None, scale=100):
    """One mark per rule (offset) at each x, with its 95% interval: entries[way] lists results.json summaries, key is
    'accuracy_minus_full' or 'passes', drawn times scale (100: in percent). joined: a mask of the x whose marks a thin
    line joins, one line per rule."""
    from . import report as rpt

    offsets = (np.arange(len(WAYS)) - (len(WAYS) - 1) / 2) * 0.17
    for offset, way in zip(offsets, WAYS, strict=True):
        color = rpt.METHOD_STYLES[way]['color']
        value = np.array([scale * e[key] for e in entries[way]])
        low, high = scale * np.array([e[f'{key}_95'] for e in entries[way]]).T
        if joined is not None:
            ax.plot((x + offset)[joined], value[joined], color=color, linewidth=1, alpha=0.6, zorder=1.5)
        ax.errorbar(x + offset, value, yerr=[value - low, high - value], color=color, markeredgecolor=rpt.SURF,
                    **MARKS)


def full_run_line(ax, value, label=None):
    """The full run's level; labelled only where the axis label does not already say it."""
    from matplotlib.transforms import blended_transform_factory

    from . import report as rpt

    ax.axhline(value, color=rpt.INK2, linewidth=1, zorder=1)
    if label:
        ax.text(0.995, value, label, transform=blended_transform_factory(ax.transAxes, ax.transData), ha='right',
                va='bottom', fontsize=8, color=rpt.INK2)


def rule_legend(fig, title):
    from matplotlib.lines import Line2D

    from . import report as rpt

    handles = [Line2D([], [], marker='o', linestyle='', markersize=6.5, color=rpt.METHOD_STYLES[w]['color'])
               for w in WAYS]
    fig.legend(handles, [rpt.METHODS[w] for w in WAYS], loc='outside upper center', ncols=len(WAYS), title=title,
               title_fontproperties=rpt.TITLE_FONT)


def accuracy_and_passes(cutset='per_action'):
    """One figure: per test set, done alone's and each policy's accuracy minus the full run's (points) above and their
    passes (% of the full runs') below, one mark per rule with its 95% interval over problem resamples; a thin line
    per rule joins policies 1 to 5. Stopping at either flag is left out of it (far lower: its range is printed below
    the panels) and given in the tables."""
    import matplotlib.pyplot as plt

    from . import report as rpt

    fig, axes = plt.subplots(2, len(TESTS), figsize=(16, 6.8), layout='constrained', sharex=True)
    x = np.arange(len(SHOWN))
    joined = np.isin(SHOWN, list(UP_TO))
    stop = []
    for (task, split), (top, bottom) in zip(TESTS, axes.T, strict=True):
        entry = results()['tasks'][task][split][cutset]
        totals = {way: [entry[way]['total'][p] for p in SHOWN] for way in WAYS}
        rule_marks(top, x, totals, 'accuracy_minus_full', joined)
        rule_marks(bottom, x, totals, 'passes', joined)
        stop += [100 * entry[way]['total']['stop']['accuracy_minus_full'] for way in WAYS]
        full_run_line(top, 0)
        if max(100 * e['passes_95'][1] for v in totals.values() for e in v) > 100:
            full_run_line(bottom, 100, "full runs' passes")
        top.set_title(f'{rpt.TASKS[task]} {split}', loc='left')
        bottom.set_xticks(x, [TICKS[p] for p in SHOWN], fontsize=8.5)
        bottom.set_xlim(-0.5, len(SHOWN) - 0.5)
    axes[0, 0].set_ylabel("Accuracy minus the full run's\n(points)")
    axes[1, 0].set_ylabel("Passes\n(% of the full runs')")
    fig.supxlabel(f'Policy $k$ makes at most $k$ resets. Stopping at either flag and keeping the answer, not shown, is '
                  f'{-max(stop):.1f} to {-min(stop):.1f} points below the full run (tables below)', color=rpt.INK2,
                  fontsize=9)
    rule_legend(fig, f'Accuracy and passes of each policy on B and C, {CUTSET_NAMES[cutset]}')
    plt.show()


def policy_by_setting(policy='resets_up_to_5', cutset='per_action'):
    """One figure: a policy at each setting of each test set, its accuracy minus the full run's (points) above and
    its passes (% of the full runs') below, one mark per rule with its 95% interval (policy_3_by_setting() until the
    renaming of 2026-12-12, which drew policy 5)."""
    by_setting({test: results()['tasks'][test[0]][test[1]][cutset] for test in TESTS}, policy,
               f'{POLICIES[policy]}, at each setting, {CUTSET_NAMES[cutset]}')


def by_setting(entries, policy, title):
    """A policy at each setting of each test set: entries[(task, split)][way] holds a results summary by setting."""
    import matplotlib.pyplot as plt

    from . import report as rpt

    widths = [len(entry['and']['settings']) + 1 for entry in entries.values()]
    fig, axes = plt.subplots(2, len(TESTS), figsize=(15, 6.6), layout='constrained', sharex='col',
                             gridspec_kw=dict(width_ratios=widths))
    for (task, split), (top, bottom) in zip(TESTS, axes.T, strict=True):
        entry = entries[task, split]
        settings = entry['and']['settings']
        x = np.arange(len(settings))
        per = {way: [s[policy] for s in entry[way]['settings']] for way in WAYS}
        if any([s['N'], s['T']] != [t['N'], t['T']] for way in WAYS for s, t in zip(entry[way]['settings'], settings)):
            raise ValueError(f'{task} {split}: the rules list other settings')
        rule_marks(top, x, per, 'accuracy_minus_full')
        rule_marks(bottom, x, per, 'passes')
        full_run_line(top, 0)
        if max(100 * e['passes_95'][1] for v in per.values() for e in v) > 100:
            full_run_line(bottom, 100, "full runs' passes")
        top.set_title(f'{rpt.TASKS[task]} {split}', loc='left')
        bottom.set_xticks(x, [f"{s['N']}\n{s['T']:g}" for s in settings])
        bottom.set_xlim(-0.6, len(settings) - 0.4)
    axes[0, 0].set_ylabel("Accuracy minus the full run's\n(points)")
    axes[1, 0].set_ylabel("Passes\n(% of the full runs')")
    fig.supxlabel('Setting: $N$ above, $T$ below', color=rpt.INK2, fontsize=9)
    rule_legend(fig, title)
    plt.show()


def accuracy_table(cutset='per_action'):
    """A table: per test set and rule, the runs reset and the accuracy of the references and of every policy."""
    import pandas as pd

    from . import report as rpt

    table = {}
    for task, split in TESTS:
        for way in WAYS:
            total = results()['tasks'][task][split][cutset][way]['total']
            row = {'Runs reset': f"{total['full']['runs_reset']:,} of {total['full']['runs']:,}"}
            row.update({SHORT[p]: f"{100 * total[p]['accuracy']:.2f}" for p in POLICIES})
            table[f'{rpt.TASKS[task]} {split}', rpt.METHODS[way]] = row
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Test set', 'Rule'])
    return frame.style.set_caption(f'The runs reset, and the accuracy (%) of the references and of each policy, '
                                   f'{CUTSET_NAMES[cutset]}')


def passes_table(cutset='per_action'):
    """A table: per test set and rule, the passes of the references and of every policy, and policies 2 to 5's mean
    number of resets per run reset."""
    import pandas as pd

    from . import report as rpt

    table = {}
    for task, split in TESTS:
        for way in WAYS:
            total = results()['tasks'][task][split][cutset][way]['total']
            reset = total['full']['runs_reset']
            row = {("Passes (% of the full runs')", SHORT[p]): f"{100 * total[p]['passes']:.1f}"
                   for p in POLICIES if p != 'full'}
            for key, k in UP_TO.items():
                if k > 1:
                    row['Resets per run reset', SHORT[key]] = f"{total[key]['resets'] / reset:.2f}" if reset else '–'
            table[f'{rpt.TASKS[task]} {split}', rpt.METHODS[way]] = row
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Test set', 'Rule'])
    return frame.style.set_caption(f"Passes (% of the full runs') of the references and of each policy, and the mean "
                                   f"number of resets per run reset, {CUTSET_NAMES[cutset]}; the full run makes 100% "
                                   f"of the passes, policy 1 and policy 1 (full run) one reset per run reset")


def reset_runs_by_case(cutset='per_action'):
    """A table: the runs reset, by their case at the doomed flag: how many, and the share that ends right if the run
    continues (done alone) and after each policy's resets; one row per test set, rule and case."""
    import pandas as pd

    from . import report as rpt

    table = {}
    for task, split in TESTS:
        for way in WAYS:
            total = results()['tasks'][task][split][cutset][way]['total']
            for k, case in enumerate(CASES):
                runs = total['full']['reset_runs'][case]['runs']
                right = {'Done alone': total['full']['reset_runs'][case]['correct_if_continued'],
                         **{SHORT[p]: total[p]['reset_runs'][case]['correct_after'] for p in RESET_POLICIES}}
                row = {'Runs reset': f'{runs:,}'}
                row.update({label: f'{100 * value / runs:.0f}' if runs else '–' for label, value in right.items()})
                table[f'{rpt.TASKS[task]} {split}', rpt.METHODS[way], rpt.CASES[k].replace('\n', ' ')] = row
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Test set', 'Rule', 'Case at the doomed flag'])
    return frame.style.set_caption(f'The runs reset, by their case at the doomed flag: how many, and the share (%) that '
                                   f'ends right if the run continues (done alone) and after each policy, '
                                   f'{CUTSET_NAMES[cutset]}')


# Report: the cutoffs chosen for policy 1 (reset_cutoffs.py, 2026-12-11, which calls it policy 2) ----------------

POLICY_1_SETS = {'per_action': "Stage 15's\nper-action", 'keep_answer': 'Keep-answer',
                 'new': 'New, chosen\nfor policy 1'}


def check_policy_1_results():
    """Replay the new cutoffs' policies on B and C again, and the statistics they were chosen with; stop unless every
    total equals data/p2/reset_cutoffs/'s."""
    from . import reset_cutoffs as rc

    saved = rc.choice()['gathered']
    for task, stats in rc.gathered().items():
        if any(not np.allclose(stats[k], saved[task][k], rtol=0, atol=1e-12) for k in ('runs', 'rate', 'fresh_share')):
            raise ValueError(f'{task}: the statistics differ from {rc.CHOICE}')
    for task, split in TESTS:
        for way in WAYS:
            out, ids, budget, _, case, covered = rc.per_run(task, split, way)
            total = rc.results()['tasks'][task][split][way]['total']
            for policy, (correct, made, resets) in out.items():
                entry = total[policy]
                if not (abs(correct.mean() - entry['accuracy']) < 1e-12
                        and abs(made.sum() / budget.sum() - entry['passes']) < 1e-12
                        and abs(resets.sum() - entry['resets']) < 1e-9
                        and int((case >= 0).sum()) == entry['runs_reset'] and len(ids) == entry['runs']):
                    raise ValueError(f'{task} {split} {way} {policy}: differs from {rc.RESULTS}')
            if int(((case >= 0) & ~covered).sum()) != sum(total['runs_reset_without_fresh_runs'].values()):
                raise ValueError(f'{task} {split} {way}: other runs without fresh runs than {rc.RESULTS}')


def policy_1_statistics():
    """A table: the statistics the new cutoffs count a reset with on A, by the case at the doomed flag."""
    import pandas as pd

    from . import report as rpt
    from . import reset_cutoffs as rc

    table = {}
    for task, stats in rc.choice()['gathered'].items():
        row = {}
        for k in range(len(CASES)):
            name = rpt.CASES[k].replace('\n', ' ')
            row[name, 'Runs reset'] = f"{stats['runs'][k]:,}"
            row[name, 'Ends right (%)'] = f"{100 * stats['rate'][k]:.1f}"
            row[name, 'Fresh passes (% of N)'] = f"{100 * stats['fresh_share'][k]:.0f}"
        table[rpt.TASKS[task]] = row
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=['Case at the doomed flag', ''])
    frame.index.name = 'Task'
    return frame.style.set_caption("A reset on A, as measured on B and C: the runs reset at stage 15's per-action cutoffs "
                                   "(the four rules, GSM8K's B and C together), the share that ended right under policy "
                                   "1 and the passes of their fresh runs")


def policy_1_cutoffs():
    """A table: each rule's new cutoffs next to stage 15's, and the expected replay of A at the new ones."""
    import pandas as pd

    from . import report as rpt
    from . import reset_cutoffs as rc

    def units(entry):
        doomed = entry.get('tau_D', entry.get('theta'))
        return ['off' if v is None else f'{v:.4g}' for v in (entry['tau_W'], doomed)]

    table = {}
    for task, chosen in rc.choice()['tasks'].items():
        for way, entry in chosen['ways'].items():
            replay = entry['replay_A']
            runs = sum(r['runs'] for r in replay)
            new, old = units(entry), units(frozen_ways()[task]['ways'][way])
            table[rpt.TASKS[task], rpt.METHODS[way]] = {
                ('New', '$\\tau_W$'): new[0], ('New', '$\\tau_D$ or $\\theta$'): new[1],
                ("Stage 15's", '$\\tau_W$'): old[0], ("Stage 15's", '$\\tau_D$ or $\\theta$'): old[1],
                ('On A, new cutoffs', 'Full run (%)'): f"{100 * sum(r['full_correct'] for r in replay) / runs:.2f}",
                ('On A, new cutoffs', 'Expected accuracy (%)'):
                    f"{100 * sum(r['expected_correct'] for r in replay) / runs:.2f}",
                ('On A, new cutoffs', 'Expected passes (%)'):
                    f"{100 * sum(r['expected_passes'] for r in replay) / sum(r['budgeted_passes'] for r in replay):.1f}",
                ('On A, new cutoffs', 'Done stops'): f"{sum(r['done']['flags'] for r in replay):,}",
                ('On A, new cutoffs', 'Resets'): f"{sum(r['reset']['flags'] for r in replay):,}",
            }
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Task', 'Rule'])
    return frame.style.set_caption('Cutoffs chosen on A for the highest accuracy under policy 1, beside stage 15\'s '
                                   'per-action cutoffs; on A a reset counts its case\'s share above')


def policy_1_accuracy_and_passes():
    """One figure: per test set, policy 1's accuracy minus the full run's (points) above and its passes (% of the full
    runs') below with stage 15's per-action, the keep-answer and the new cutoffs, one mark per rule with its 95%
    interval over problem resamples."""
    import matplotlib.pyplot as plt

    from . import report as rpt
    from . import reset_cutoffs as rc

    fig, axes = plt.subplots(2, len(TESTS), figsize=(15, 6.6), layout='constrained', sharex=True)
    x = np.arange(len(POLICY_1_SETS))
    for (task, split), (top, bottom) in zip(TESTS, axes.T, strict=True):
        old = results()['tasks'][task][split]
        new = rc.results()['tasks'][task][split]
        totals = {way: [old['per_action'][way]['total']['reset_done'], old['keep_answer'][way]['total']['reset_done'],
                        new[way]['total']['reset_done']] for way in WAYS}
        rule_marks(top, x, totals, 'accuracy_minus_full')
        rule_marks(bottom, x, totals, 'passes')
        full_run_line(top, 0)
        top.set_title(f'{rpt.TASKS[task]} {split}', loc='left')
        bottom.set_xticks(x, list(POLICY_1_SETS.values()))
        bottom.set_xlim(-0.5, len(POLICY_1_SETS) - 0.5)
    axes[0, 0].set_ylabel("Accuracy minus the full run's\n(points)")
    axes[1, 0].set_ylabel("Passes\n(% of the full runs')")
    fig.supxlabel('Cutoffs', color=rpt.INK2, fontsize=9)
    rule_legend(fig, 'Policy 1 (one reset, done allowed) on B and C with each set of cutoffs')
    plt.show()


def policy_1_table():
    """A table: per test set and rule, the runs reset at the new cutoffs (and those without fresh runs), the accuracy
    and passes of the full run, done alone, stopping at either flag and policy 1, and policy 1 minus the full run."""
    import pandas as pd

    from . import report as rpt
    from . import reset_cutoffs as rc

    table = {}
    for task, split in TESTS:
        for way in WAYS:
            total = rc.results()['tasks'][task][split][way]['total']
            p2 = total['reset_done']
            low, high = (100 * v for v in p2['accuracy_minus_full_95'])
            row = {('Runs reset', ''): f"{p2['runs_reset']:,} of {p2['runs']:,}",
                   ('Without fresh runs', ''): f"{sum(total['runs_reset_without_fresh_runs'].values()):,}"}
            for policy in rc.TESTED:
                row[SHORT[policy], 'Accuracy'] = f"{100 * total[policy]['accuracy']:.2f}"
                if policy != 'full':
                    row[SHORT[policy], 'Passes'] = f"{100 * total[policy]['passes']:.1f}"
            row['Policy 1 minus the full run', 'Points'] = f"{100 * p2['accuracy_minus_full']:+.2f}"
            row['Policy 1 minus the full run', '95% interval'] = f'[{low:+.2f}, {high:+.2f}]'
            table[f'{rpt.TASKS[task]} {split}', rpt.METHODS[way]] = row
    frame = pd.DataFrame.from_dict(table, orient='index')
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=['Test set', 'Rule'])
    return frame.style.set_caption("Accuracy (%) and passes (% of the full runs') at the new cutoffs; a run reset "
                                   "without fresh runs counts its case's share and expected passes")


def policy_1_by_setting():
    """One figure: policy 1 at the new cutoffs at each setting, as policy_by_setting()."""
    from . import reset_cutoffs as rc

    by_setting({test: rc.results()['tasks'][test[0]][test[1]] for test in TESTS}, 'reset_done',
               'Policy 1 at each setting, with the cutoffs chosen for it')


# Report: one reset of every run of A (reset_runs_a.py, Pablo's request of 2026-12-12) -------------------------------

FIRST_RIGHT_EDGES = 2.0 ** np.arange(-9, 1)  # bins of the first right pass over N: (0, 1/512], (1/512, 1/256], ..., (1/2, 1]
MIN_BIN_RUNS = 20                            # a bin with fewer runs joins its sparser neighbour
ENDS_WRONG_X = 2.0                           # where the runs that end wrong sit on the log axis, right of the bins
ENDING = {False: ('Runs of A that end wrong', '#b1436a'), True: ('Runs of A that end right', '#55534e')}


@cache
def runs_of_a(path=None):
    """Every run of A with its fresh run (reset_runs_a.py --check): {column: array}, one row per run."""
    from .reset_runs_a import RUNS

    path = Path(path) if path else RUNS
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing: record the fresh runs of A, then run reset_runs_a.py --check')
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def share_ending_right(fresh_right, group, problems, groups):
    """Per group 0..groups-1: its runs, the share of them whose fresh run ends right, and that share's 95% interval
    over DRAWS resamples of whole problems (a problem appears at every setting)."""
    unique, index = np.unique(problems, return_inverse=True)
    draws = np.random.default_rng(DRAW_SEED).multinomial(len(unique), np.full(len(unique), 1 / len(unique)),
                                                         size=DRAWS)
    runs, right = np.zeros((len(unique), groups)), np.zeros((len(unique), groups))
    np.add.at(runs, (index, group), 1)
    np.add.at(right, (index, group), fresh_right)
    with np.errstate(invalid='ignore', divide='ignore'):
        drawn = (draws @ right) / (draws @ runs)
        low, high = np.nanpercentile(drawn, [2.5, 97.5], axis=0)
    return runs.sum(axis=0), right.sum(axis=0) / runs.sum(axis=0), low, high


def first_right_bins(share, edges=FIRST_RIGHT_EDGES, min_runs=MIN_BIN_RUNS):
    """Each run's bin of `share` (its first right pass over N, in (0, 1]) among (0, edges[0]], (edges[0], edges[1]],
    ..., after merging every bin of fewer than min_runs runs into its sparser neighbour, the sparsest bin first:
    the bin of each run (0..B-1, in increasing share) and each bin's bounds (low, high]."""
    share = np.asarray(share, dtype=float)
    if np.any(share <= 0) or np.any(share > edges[-1]):
        raise ValueError(f'a share is outside (0, {edges[-1]:g}]')
    fine = np.searchsorted(edges, share)  # share in (edges[j - 1], edges[j]] -> j
    counts = np.bincount(fine, minlength=len(edges))
    groups = [[j] for j in np.flatnonzero(counts)]
    sizes = [int(counts[g[0]]) for g in groups]
    while len(groups) > 1 and min(sizes) < min_runs:
        k = int(np.argmin(sizes))
        if k == 0 or (k < len(groups) - 1 and sizes[k + 1] < sizes[k - 1]):
            m = k + 1
        else:
            m = k - 1
        a, b = min(k, m), max(k, m)
        groups[a:b + 1] = [groups[a] + groups[b]]
        sizes[a:b + 1] = [sizes[a] + sizes[b]]
    lookup = np.zeros(len(edges), dtype=int)
    for g, members in enumerate(groups):
        lookup[members[0]:members[-1] + 1] = g
    bounds = [(0.0 if g[0] == 0 else float(edges[g[0] - 1]), float(edges[g[-1]])) for g in groups]
    return lookup[fine], bounds


def ending_marks(ax, x, value, low, high, color):
    from . import report as rpt

    ax.errorbar(x, 100 * value, yerr=[100 * (value - low), 100 * (high - value)], color=color,
                markeredgecolor=rpt.SURF, zorder=3, **MARKS)


def reset_by_ending():
    """One figure: of the runs of A that end wrong (left) and that end right (right), the share whose fresh run ends
    right, per task, with its 95% interval over problem resamples."""
    import matplotlib.pyplot as plt

    from . import report as rpt

    data = runs_of_a()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True, layout='constrained')
    stats = {}
    for task in rpt.TASKS:
        at = data['task'] == task
        stats[task] = share_ending_right(data['fresh_ends_right'][at], data['ends_right'][at].astype(int),
                                         data['problem'][at], 2)
    for ax, ends in zip(axes, (False, True)):
        title, color = ENDING[ends]
        labels = []
        for j, task in enumerate(rpt.TASKS):
            runs, value, low, high = (v[int(ends)] for v in stats[task])
            ax.bar(j, 100 * value, width=0.56, color=color, zorder=2)
            ax.errorbar(j, 100 * value, yerr=[[100 * (value - low)], [100 * (high - value)]], color=rpt.INK,
                        elinewidth=1.2, capsize=0, zorder=3)
            ax.text(j, 100 * high + 1.5, f'{100 * value:.0f}%', ha='center', va='bottom', fontsize=10, color=rpt.INK)
            labels.append(f'{rpt.TASKS[task]}\n{int(runs):,} runs')
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_title(title, loc='left')
        ax.grid(axis='x', visible=False)
    axes[0].set_ylim(0, 108)
    axes[0].set_yticks(range(0, 101, 20))
    axes[0].set_ylabel('Fresh run ends right (%)')
    fig.suptitle('One reset of every run of A: how often the fresh run ends right', fontsize=13, fontweight='bold')
    plt.show()


def reset_by_first_right():
    """One figure: the share of the runs of A whose fresh run ends right, by when the recorded run is first right
    (its first right pass over N, in log2 bins of at least MIN_BIN_RUNS runs, each drawn at its runs' median), and
    for the runs that end wrong (right of the bins); one panel per task, 95% intervals over problem resamples."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    from . import report as rpt

    data = runs_of_a()
    fig, axes = plt.subplots(1, len(rpt.TASKS), figsize=(13.5, 4.1), sharey=True, sharex=True, layout='constrained')
    for ax, task in zip(axes, rpt.TASKS):
        at = data['task'] == task
        ends = data['ends_right'][at].astype(bool)
        share = data['first_right'][at] / data['N'][at]
        bins, bounds = first_right_bins(share[ends])
        group = np.full(int(at.sum()), len(bounds))  # the runs that end wrong: the last group
        group[ends] = bins
        runs, value, low, high = share_ending_right(data['fresh_ends_right'][at], group, data['problem'][at],
                                                    len(bounds) + 1)
        x = np.array([np.median(share[ends][bins == b]) for b in range(len(bounds))])
        ax.plot(x, 100 * value[:-1], color=ENDING[True][1], linewidth=2, zorder=2)
        ending_marks(ax, x, value[:-1], low[:-1], high[:-1], ENDING[True][1])
        ending_marks(ax, [ENDS_WRONG_X], value[-1:], low[-1:], high[-1:], ENDING[False][1])
        ax.axvline(np.sqrt(ENDS_WRONG_X), color=rpt.AXIS, linewidth=1, linestyle=':', zorder=1)
        ax.set_title(f'{rpt.TASKS[task]} · {int(at.sum()):,} runs', loc='left')
    ax.set_xscale('log', base=2)
    ax.set_xticks([2.0 ** -8, 2.0 ** -6, 2.0 ** -4, 2.0 ** -2, 1.0, ENDS_WRONG_X],
                  ['1/256', '1/64', '1/16', '1/4', '1', 'Ends\nwrong'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(2.0 ** -9.3, ENDS_WRONG_X * 1.45)
    axes[0].set_ylim(0, 105)
    axes[0].set_yticks(range(0, 101, 20))
    axes[0].set_ylabel('Fresh run ends right (%)')
    fig.supxlabel('When the recorded run is first right: its first right pass over $N$ (log scale)', color=rpt.INK2,
                  fontsize=10)
    fig.suptitle('Fresh runs that end right, by when the recorded run is first right', fontsize=13,
                 fontweight='bold')
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--select', action='store_true', help='freeze the runs to record again (before the GPU job)')
    parser.add_argument('--check-scoring', action='store_true',
                        help='only check the scoring path against stage 16 on recorded runs')
    args = parser.parse_args()
    if args.select:
        select()
    elif args.check_scoring:
        for task, split in TESTS:
            check_scoring(task, split)
    else:
        evaluate()


if __name__ == '__main__':
    main()
