"""Stages 15 and 16 (part 2): the two one-signal baselines, chosen on the larger A and tested once on B and C.

PLAN_P2.md §3 point 3, §5.12. Both read part 1's 15 signals over all generated slots at the pass grid
(baseline_rules.recording_signals, whose cache in data/baseline/signals/ now also covers the new recordings) and
score them as part 1 did, q = +-log10 x, high when unsettled.
- Per setting (data/p2/baseline_setting/): part 1's form and search (baseline_rules.choose_on_A), refitted on the
  larger A: one done signal, one doomed signal and one pair of cutoffs per setting.
- For all settings (data/p2/baseline_all/): one done signal and one doomed signal per task with constant
  cutoffs. For each rule, the signal whose rule alone saves the most passes with at most 1% false positives in every
  setting of A (ties: fewer false positives, then the order of baseline_rules.SPECS); then
  replay_rules.choose_thresholds sets both cutoffs jointly over all settings, like the heads' cutoffs.
Each choices.json is written before B and C are read; results.json holds the replay of B and C by setting, with the
hash of its choices.json. Labels are checked against stage 13's rows (A).

Run from the repo root (a few minutes on one login CPU, more the first time, which fills the signal cache):
    .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_baselines            # choose on A
    .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_baselines --test     # stage 16: B and C
"""

import argparse
import json

import numpy as np

from . import baseline_rules as br
from .p2_heads import STAGE13
from .p2_recordings import chosen_loss, recordings_p2
from .p2_rows import P2, sha256, split_of, write_json
from .replay_rules import choose_thresholds, replay
from .run_recordings import recordings


SETTING = P2 / 'baseline_setting'
ALL = P2 / 'baseline_all'


def baseline_runs():
    """Every first recording of part 2's rows, as baseline_rules reads them: part 1's 69 and the 132 new ones."""
    new = [r for r in recordings_p2((chosen_loss() or 'focal',)) if r.mode == 'first_v2']
    return recordings() + new


def check_labels_A(runs, task):
    """The baseline's W rows of A equal stage 13's."""
    with np.load(STAGE13 / task / 'oof.npz', allow_pickle=False) as data:
        names = data['recordings'].tolist()
        index = {key: data[key] for key in ('recording', 'problem_id', 'pass_s')}
        W = data['W']
    if sorted(names) != sorted(r.name for r in runs):
        raise ValueError(f'{task}: stage 13 has other recordings of A than the baseline')
    for run in runs:
        signals = br.recording_signals(run)
        rows = index['recording'] == names.index(run.name)
        if (not np.array_equal(index['problem_id'][rows], np.repeat(signals['ids'], signals['W'].shape[1]))
                or not np.array_equal(index['pass_s'][rows], np.tile(signals['passes'], len(signals['W'])))
                or not np.array_equal(W[rows], signals['W'].ravel())):
            raise ValueError(f'{run.name}: labels differ from stage 13')


def best_signal_all(groups, rule):
    """The signal whose rule alone saves the most passes over all settings within 1% false positives in each."""
    ranked = []
    for k in range(len(br.SPECS)):
        grids = [br.grid(N, T, W, q[k], None) if rule == 'done' else br.grid(N, T, W, None, q[k])
                 for (N, T), (q, W, _) in groups.items()]
        _, results = choose_thresholds(grids)
        ranked.append((-sum(r['passes_saved'] for r in results), sum(r[rule]['false_positives'] for r in results), k))
    return min(ranked)[2]


def choose_all_settings(runs):
    choices = {}
    for task in dict.fromkeys(r.task for r in runs):
        task_runs = [r for r in runs if r.task == task]
        groups = br.setting_groups(task_runs)
        k_done, k_doomed = best_signal_all(groups, 'done'), best_signal_all(groups, 'doomed')
        grids = [br.grid(N, T, W, q[k_done], q[k_doomed]) for (N, T), (q, W, _) in groups.items()]
        cuts, results = choose_thresholds(grids)
        settled = br.recording_signals(task_runs[0])['settled']
        choices[task] = dict(
            done_signal=br.SPECS[k_done], doomed_signal=br.SPECS[k_doomed],
            score_cutoffs=[c if np.isfinite(c) else None for c in cuts],
            done_threshold=br.threshold_text(br.SPECS[k_done], settled[k_done], cuts[0], 'done'),
            doomed_threshold=br.threshold_text(br.SPECS[k_doomed], settled[k_doomed], cuts[1], 'doomed'),
            settings=results,
            signals_sha256={r.name: sha256(br.SIGNALS / r.spec['model'] / f'{r.name}.npz') for r in task_runs})
        saved = sum(r['passes_saved'] for r in results) / sum(r['budgeted_passes'] for r in results)
        print(f'{task}, all settings: done {br.SPECS[k_done]} {choices[task]["done_threshold"]}, doomed '
              f'{br.SPECS[k_doomed]} {choices[task]["doomed_threshold"]}, {saved:.1%} of passes saved on A', flush=True)
    return choices


def test_runs(runs, task, split):
    return [r for r in runs if r.task == task and split_of(r.chunk) == split]


def test_setting(runs, choices):
    results = {}
    for task, choice in choices.items():
        frozen = {(s['N'], s['T']): s for s in choice['settings']}
        results[task] = {}
        for split in ('B', 'C') if task == 'gsm8k' else ('B',):
            settings = []
            for (N, T), (q, W, _) in br.setting_groups(test_runs(runs, task, split)).items():
                s = frozen[N, T]
                cuts = [np.inf if c is None else c for c in s['score_cutoffs']]
                g = br.grid(N, T, W, q[br.SPECS.index(s['done_signal'])], q[br.SPECS.index(s['doomed_signal'])])
                settings.append(replay(g, *cuts))
            results[task][split] = dict(settings=settings)
    return results


def test_all(runs, choices):
    results = {}
    for task, choice in choices.items():
        cuts = [np.inf if c is None else c for c in choice['score_cutoffs']]
        k_done, k_doomed = br.SPECS.index(choice['done_signal']), br.SPECS.index(choice['doomed_signal'])
        results[task] = {}
        for split in ('B', 'C') if task == 'gsm8k' else ('B',):
            groups = br.setting_groups(test_runs(runs, task, split))
            results[task][split] = dict(settings=[replay(br.grid(N, T, W, q[k_done], q[k_doomed]), *cuts)
                                                  for (N, T), (q, W, _) in groups.items()])
    return results


def check_frozen(choices, runs):
    for task, choice in choices.items():
        entries = choice['signals_sha256'] if 'signals_sha256' in choice else {}
        for name, digest in entries.items():
            model = next(r.spec['model'] for r in runs if r.task == task)
            if sha256(br.SIGNALS / model / f'{name}.npz') != digest:
                raise ValueError(f'{name}: signals of A changed after the choices were frozen')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--test', action='store_true', help='stage 16: replay B and C with the frozen choices')
    args = parser.parse_args()
    runs = baseline_runs()
    train = [r for r in runs if split_of(r.chunk) == 'A']
    if not args.test:
        for folder in (SETTING, ALL):
            if (folder / 'choices.json').exists():
                raise SystemExit(f'{folder / "choices.json"} exists: the baselines were chosen already')
        for task in dict.fromkeys(r.task for r in train):
            check_labels_A([r for r in train if r.task == task], task)
        write_json(SETTING / 'choices.json', br.choose_on_A(train))
        write_json(ALL / 'choices.json', choose_all_settings(train))
        print(f'Frozen: {SETTING / "choices.json"} and {ALL / "choices.json"}')
        return
    setting = json.loads((SETTING / 'choices.json').read_text())
    every = json.loads((ALL / 'choices.json').read_text())
    check_frozen(setting, runs)
    check_frozen(every, runs)
    write_json(SETTING / 'results.json', dict(choices_sha256=sha256(SETTING / 'choices.json'),
                                              tasks=test_setting(runs, setting)))
    write_json(ALL / 'results.json', dict(choices_sha256=sha256(ALL / 'choices.json'), tasks=test_all(runs, every)))
    print(f'Test results: {SETTING / "results.json"} and {ALL / "results.json"}')


if __name__ == '__main__':
    main()
