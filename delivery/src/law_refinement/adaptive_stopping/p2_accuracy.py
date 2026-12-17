"""Choose Part 2's done and doomed cutoffs on A when either flag keeps the current answer.

Run from the repo root: python -m law_refinement.adaptive_stopping.p2_accuracy. Both reports read the resulting
cutoffs and A replays.
"""

import json
from functools import cache

from . import baseline_rules as br
from .p2_baselines import baseline_runs, check_labels_A, grids_for
from .p2_cutoffs import accuracy_candidates, best_accuracy_pair, replay_actions, tighten_accuracy_pair
from .p2_decisions import THRESHOLDS, WAYS, describe, grids_of, selected_outputs, way_scores
from .p2_heads import STAGE13, read_stage13
from .p2_rows import P2, sha256, write_json


ACCURACY_THRESHOLDS = P2 / 'stage15_accuracy' / 'thresholds.json'
CRITERION = ('Keep the answer at the first done or doomed flag. Minimize net correct answers lost on A '
             'with at most one percentage point of net loss per setting, then maximize passes saved.')


def calibrated_entry(grids, best):
    cuts, saved, lost = best
    cuts = tighten_accuracy_pair(grids, cuts)
    replay = [replay_actions(grid, *cuts) for grid in grids]
    net = [row['full_correct'] - row['replay_correct'] for row in replay]
    if (sum(r['passes_saved'] for r in replay), sum(net)) != (saved, lost):
        raise ValueError('accuracy search disagrees with the first-stop replay')
    if any(n > r['limits']['done'] for n, r in zip(net, replay, strict=True)):
        raise ValueError('accuracy cutoff exceeds the cap on A')
    return cuts, dict(score_cutoffs=[None if cut == float('inf') else cut for cut in cuts], replay_A=replay)


def choose_models(oof, heads):
    outputs = selected_outputs(oof, heads)
    index = {key: oof[key] for key in ('problem_id', 'pass_s', 'N', 'T')}
    ways = {}
    for method in WAYS:
        grids = list(grids_of(index, oof['W'], oof['F'], oof['weight'], *way_scores(outputs, method)))
        done = accuracy_candidates(grids, 'done_scores')
        doomed = accuracy_candidates(grids, 'doomed_scores')
        cuts, entry = calibrated_entry(grids, best_accuracy_pair(grids, done, doomed))
        ways[method] = entry | describe(method, cuts)
    return ways


def choose_signals(groups, settled):
    """Try every ordered pair of the existing signals in this calibration scope."""
    grids = grids_for(groups)
    labels = grids(None, None)
    done = [accuracy_candidates(grids(k, None), 'done_scores') for k in range(len(br.SPECS))]
    doomed = [accuracy_candidates(grids(None, k), 'doomed_scores') for k in range(len(br.SPECS))]
    candidates = []
    for i, done_axis in enumerate(done):
        for j, doomed_axis in enumerate(doomed):
            best = best_accuracy_pair(labels, done_axis, doomed_axis)
            _, saved, lost = best
            candidates.append((lost, -saved, i, j, best))
    _, _, i, j, best = min(candidates)
    cuts, entry = calibrated_entry(grids(i, j), best)
    return entry | dict(done_signal=br.SPECS[i], doomed_signal=br.SPECS[j],
                        done_threshold=br.threshold_text(br.SPECS[i], settled[i], cuts[0], 'done'),
                        doomed_threshold=br.threshold_text(br.SPECS[j], settled[j], cuts[1], 'doomed'))


@cache
def accuracy_policies():
    data = json.loads(ACCURACY_THRESHOLDS.read_text())
    if data['stage15_sha256'] != sha256(THRESHOLDS) or data['criterion'] != CRITERION:
        raise ValueError(f'{ACCURACY_THRESHOLDS}: cutoffs do not match the chosen heads or replay criterion')
    return data['tasks']


def main():
    original = json.loads(THRESHOLDS.read_text())
    recordings = {(r.task, r.name): r for r in baseline_runs()}
    tasks = {}
    for task, frozen in original.items():
        if sha256(STAGE13 / task / 'oof.npz') != frozen['stage13_sha256']['oof.npz']:
            raise ValueError(f'{task}: out-of-fold scores differ from Stage 15')
        _, oof = read_stage13(task)
        heads = {head: choice for way in frozen['ways'].values() for head, choice in way['heads'].items()}
        ways = choose_models(oof, heads)
        runs = [recordings[task, name] for name in oof['recordings']]
        check_labels_A(runs, task)
        groups = br.setting_groups(runs)
        settled = br.recording_signals(runs[0])['settled']
        baselines = dict(
            baseline_all=[choose_signals(groups, settled)],
            baseline_setting=[dict(N=N, T=T, **choose_signals({(N, T): group}, settled))
                              for (N, T), group in groups.items()],
        )
        tasks[task] = dict(ways=ways, baselines=baselines)
        for method, entries in ([(way, [entry]) for way, entry in ways.items()] + list(baselines.items())):
            replay = [row for entry in entries for row in entry['replay_A']]
            loss = sum(row['full_correct'] - row['replay_correct'] for row in replay)
            savings = sum(r['passes_saved'] for r in replay) / sum(r['budgeted_passes'] for r in replay)
            print(f'{task} {method}: {loss:+d} net correct answers lost, {savings:.2%} passes saved on A', flush=True)
    write_json(ACCURACY_THRESHOLDS, dict(stage15_sha256=sha256(THRESHOLDS), criterion=CRITERION, tasks=tasks))
    print(f'Wrote {ACCURACY_THRESHOLDS}', flush=True)


if __name__ == '__main__':
    main()
