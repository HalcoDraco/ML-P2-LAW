"""Stages 15 and 16 (part 2): the two one-signal baselines, chosen on the larger A and tested once on B and C.

PLAN_P2.md §3 point 3, §5.12. Both read part 1's 15 signals over all generated slots at the pass grid
(baseline_rules.recording_signals, whose cache in data/baseline/signals/ now also covers the new recordings) and
score them as part 1 did, q = +-log10 x, high when unsettled. Done fires on the settled side of its cutoff, doomed on
the unsettled side of its own (baseline_rules.grid). Both are chosen one action at a time, like the heads' cutoffs
(Pablo's criterion of 2026-12-07, p2_cutoffs):
- Done: the signal whose done rule alone, doomed a no-op, saves the most passes with at most 1% of each setting's runs
  stopped while wrong now and ending right; ties to fewer such stops, then the order of baseline_rules.SPECS. Its
  cutoff is that rule's.
- Doomed: with that done rule fixed, the signal and cutoff that save the most passes with at most 10% of each
  setting's runs flagged while right now or wrong now and ending right; ties to fewer false decisions of both rules,
  then the order of SPECS.
- Per setting (data/p2/baseline_setting/): part 1's form, one done signal, one doomed signal and one pair of cutoffs
  per setting, with each head's reference signal for the curves as in baseline_rules.choose_on_A.
- For all settings (data/p2/baseline_all/): one done signal and one doomed signal per task, with constant cutoffs, the
  limits holding in every setting.
Each choices.json is written before B and C are read; results.json holds the replay of B and C by setting, with the
hash of its choices.json. Labels are checked against stage 13's rows (A). The first stage 15 (2026-12-06, part 1's
search) is kept in data/p2/stage15_joint/.

Run from the repo root (minutes on one login CPU, more the first time, which fills the signal cache):
    .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_baselines            # choose on A
    .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_baselines --test     # stage 16: B and C
"""

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from . import baseline_rules as br
from .features import pass_grid
from .p2_cutoffs import CRITERION, best_done, best_doomed, choose_per_action, replay_actions
from .p2_heads import STAGE13
from .p2_recordings import chosen_loss, recordings_p2
from .p2_rows import P2, sha256, split_of, write_json
from .run_recordings import recordings


SETTING = P2 / 'baseline_setting'
ALL = P2 / 'baseline_all'


def baseline_runs():
    """Every first recording of part 2's rows, as baseline_rules reads them: part 1's 69 and the 132 new ones."""
    new = [r for r in recordings_p2((chosen_loss() or 'focal',)) if r.mode == 'first_v2']
    new_keys = {(r.task, r.name) for r in new}
    return [r for r in recordings() if (r.task, r.name) not in new_keys] + new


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


def grids_for(groups):
    """grids(k_done, k_doomed): the RunGrids of every setting in groups with those signals (None: the rule off)."""
    def grids(k_done, k_doomed):
        return [br.grid(N, T, W, None if k_done is None else q[k_done], None if k_doomed is None else q[k_doomed])
                for (N, T), (q, W, _) in groups.items()]
    return grids


def per_action_signals(grids):
    """(k_done, k_doomed): the done signal whose rule alone saves the most passes within its limit, then the doomed
    signal that saves the most with that done rule fixed; ties to fewer false decisions, then the order of SPECS."""
    ranked = []
    for k in range(len(br.SPECS)):
        _, saved, false = best_done(grids(k, None))
        ranked.append((-saved, false, k))
    k_done = min(ranked)[2]
    done_cut = best_done(grids(k_done, None))[0]
    ranked = []
    for k in range(len(br.SPECS)):
        _, saved, false = best_doomed(grids(k_done, k), done_cut)
        ranked.append((-saved, false, k))
    return k_done, min(ranked)[2]


def choice_entry(grids, settled):
    """The per-action signals and cutoffs on grids, and the replays of A at them (both rules, and done alone)."""
    k_done, k_doomed = per_action_signals(grids)
    cuts, results, alone = choose_per_action(grids(k_done, k_doomed))
    entry = dict(done_signal=br.SPECS[k_done], doomed_signal=br.SPECS[k_doomed],
                 score_cutoffs=[c if np.isfinite(c) else None for c in cuts],
                 done_threshold=br.threshold_text(br.SPECS[k_done], settled[k_done], cuts[0], 'done'),
                 doomed_threshold=br.threshold_text(br.SPECS[k_doomed], settled[k_doomed], cuts[1], 'doomed'))
    return entry, results, alone


def setting_choices(groups, settled, task=''):
    """Per setting: part 1's form, one pair of signals and cutoffs per setting."""
    settings = []
    for (N, T), (q, W, ids) in groups.items():
        entry, (result,), (alone,) = choice_entry(grids_for({(N, T): (q, W, ids)}), settled)
        settings.append(dict(N=N, T=T, runs=len(ids), **entry, replay_A=result, done_alone_A=alone))
        print(f'{task} N={N} T={T:g}: done {entry["done_signal"]} {entry["done_threshold"]}, doomed '
              f'{entry["doomed_signal"]} {entry["doomed_threshold"]}, {result["passes_saved"]:,} of '
              f'{result["budgeted_passes"]:,} passes saved on A', flush=True)
    return settings


def roc_signals(groups):
    """Each head's reference signal for the curves, as baseline_rules.choose_on_A: the highest run-weighted AUROC on A,
    pooled over the settings, with unsettled as the prediction of wrong. It does not depend on the cutoffs."""
    pooled = [(q, W, len(pass_grid(N))) for (N, _), (q, W, _) in groups.items()]
    q = np.concatenate([p[0].reshape(len(br.SPECS), -1) for p in pooled], axis=1)
    weight = np.concatenate([np.full(p[1].size, 1 / p[2]) for p in pooled])
    roc = {}
    for head in br.HEADS:
        y = np.concatenate([(p[1] if head == 'W' else np.repeat(p[1][:, -1:], p[2], axis=1)).ravel() for p in pooled])
        auc = [roc_auc_score(y, q[k], sample_weight=weight) for k in range(len(br.SPECS))]
        k = int(np.argmax(auc))
        roc[head] = dict(signal=br.SPECS[k], auroc_A=float(auc[k]))
    return roc


def signal_hashes(task_runs):
    return {r.name: sha256(br.SIGNALS / r.spec['model'] / f'{r.name}.npz') for r in task_runs}


def choose_setting(runs):
    choices = {}
    for task in dict.fromkeys(r.task for r in runs):
        task_runs = [r for r in runs if r.task == task]
        groups = br.setting_groups(task_runs)
        settled = br.recording_signals(task_runs[0])['settled']
        choices[task] = dict(criterion=CRITERION, settings=setting_choices(groups, settled, task),
                             roc=roc_signals(groups), signals_sha256=signal_hashes(task_runs))
    return choices


def choose_all_settings(runs):
    choices = {}
    for task in dict.fromkeys(r.task for r in runs):
        task_runs = [r for r in runs if r.task == task]
        groups = br.setting_groups(task_runs)
        entry, results, alone = choice_entry(grids_for(groups), br.recording_signals(task_runs[0])['settled'])
        choices[task] = dict(criterion=CRITERION, **entry, settings=results, done_alone=alone,
                             signals_sha256=signal_hashes(task_runs))
        saved = sum(r['passes_saved'] for r in results) / sum(r['budgeted_passes'] for r in results)
        print(f'{task}, all settings: done {entry["done_signal"]} {entry["done_threshold"]}, doomed '
              f'{entry["doomed_signal"]} {entry["doomed_threshold"]}, {saved:.1%} of passes saved on A', flush=True)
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
                settings.append(replay_actions(g, *cuts))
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
            results[task][split] = dict(settings=[replay_actions(br.grid(N, T, W, q[k_done], q[k_doomed]), *cuts)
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
        write_json(SETTING / 'choices.json', choose_setting(train))
        write_json(ALL / 'choices.json', choose_all_settings(train))
        print(f'Frozen: {SETTING / "choices.json"} and {ALL / "choices.json"}')
        return
    setting = json.loads((SETTING / 'choices.json').read_text())
    every = json.loads((ALL / 'choices.json').read_text())
    check_frozen(setting, runs)
    check_frozen(every, runs)
    new_runs = [r for r in runs if r.task in ('sudoku', 'maze') and r.chunk in ('B1', 'B2', 'B3')]
    for folder, choices, test in ((SETTING, setting, test_setting), (ALL, every, test_all)):
        result_path = folder / 'results.json'
        digest = sha256(folder / 'choices.json')
        if result_path.exists():
            if json.loads(result_path.read_text())['choices_sha256'] != digest:
                raise ValueError(f'{result_path}: does not match the frozen choices')
            continue
        new_choices = {task: choices[task] for task in ('sudoku', 'maze')}
        write_json(result_path, dict(choices_sha256=digest, tasks=test(runs, choices),
                                     tasks_B1_B3=test(new_runs, new_choices)))
    print(f'Test results: {SETTING / "results.json"} and {ALL / "results.json"}')


if __name__ == '__main__':
    main()
