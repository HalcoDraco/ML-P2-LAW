"""The product rule: doomed when p(W) p(F) exceeds a threshold theta (Pablo's request, 2026-12-05).

Stage 7's doomed rule fires when both heads exceed 1 - tau_D, that is when min(p(W), p(F)) > 1 - tau_D, the
largest value the joint probability p(W=1, F=1 | x) can take. The product p(W) p(F) is that joint probability if W
and F were independent given x. Here it replaces the minimum, and nothing else changes:

- The heads are stage 6's selected heads: their out-of-fold logits on A, and stage 8's logits on B and C.
- Both cutoffs are chosen on A by stage 7's search (replay_rules.choose_thresholds): the most passes saved with at
  most 1% false positives of each kind in every setting. On every task it keeps stage 7's done cutoff; the module
  stops if it does not, so that the two rules differ only in the doomed rule.
- data/product_rule/threshold.json is written before B and C are read. B and C are then replayed once, as in
  stage 8, into data/product_rule/results.json.

The chosen theta is a cutoff on the log of the product, score_cutoffs[1]; theta = exp(score_cutoffs[1]).
Run from the repo root (a few seconds on one login CPU):
    .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.product_rule
Deleting threshold.json chooses again; deleting only results.json tests the frozen threshold again.
"""

import fcntl
import json
from dataclasses import replace

import numpy as np

from .evaluate_stopping import INDEX, REFITS, TEST, THRESHOLDS, selected_logits, sha256, write_json
from .replay_rules import choose_thresholds, group_runs, replay
from .run_recordings import DATA
from .train_heads import HEADS


OUT = DATA / 'product_rule'
THRESHOLD = OUT / 'threshold.json'
RESULTS = OUT / 'results.json'
SPLITS = {'sudoku': ('B',), 'maze': ('B',), 'gsm8k': ('B', 'C')}


def log_product(z):
    """log p(W) + log p(F) of each row, from the heads' logits z (row, head)."""
    return -np.logaddexp(0, -z).sum(axis=1)


def product_grids(index, y, z, weight):
    """The runs of group_runs, setting by setting, with the product's score in place of the doomed score."""
    score = log_product(z)
    for grid in group_runs(index, y, z, weight):
        rows = (index['N'] == grid.N) & (index['T'] == grid.T)
        yield replace(grid, doomed_scores=score[rows].reshape(grid.wrong.shape))


def load(path, selected):
    """Index, labels (row, head), the selected heads' logits (row, head) and run weights of a split's rows."""
    with np.load(path, allow_pickle=False) as data:
        if tuple(data['heads']) != HEADS:
            raise ValueError(f'{path}: unexpected heads')
        y = data['y'] if 'y' in data.files else np.column_stack([data[head] for head in HEADS])
        return ({key: data[key] for key in INDEX}, y.astype(bool),
                selected_logits(data['logits'], data['routes'].tolist(), selected), data['weight'])


def json_cutoffs(cuts):
    return [float(c) if np.isfinite(c) else None for c in cuts]


def cutoffs(choice):
    return [np.inf if c is None else c for c in choice['score_cutoffs']]


def choice_on_A():
    """Both cutoffs chosen on A by stage 7's search with the product's score, per task, with A's replay."""
    stage7 = json.loads(THRESHOLDS.read_text())
    tasks = {}
    for task, frozen in stage7.items():
        cuts, settings = choose_thresholds(list(product_grids(*load(REFITS / task / 'oof.npz', frozen['selected']))))
        if cuts[0] != cutoffs(frozen)[0]:
            raise ValueError(f'{task}: the search with the product chose another done cutoff than stage 7')
        tasks[task] = dict(selected=frozen['selected'], score_cutoffs=json_cutoffs(cuts), tau_W=frozen['tau_W'],
                           theta=float(np.exp(cuts[1])) if np.isfinite(cuts[1]) else None, settings=settings)
    return dict(stage7_sha256=sha256(THRESHOLDS),
                stage6_sha256={task: sha256(REFITS / task / 'oof.npz') for task in stage7}, tasks=tasks)


def test_on_held_out(choice):
    """The frozen cutoffs replayed on B and C, setting by setting, as stage 8 replayed stage 7's."""
    results = {}
    for task, frozen in choice['tasks'].items():
        results[task] = {}
        for split in SPLITS[task]:
            path = TEST / f'{task}_{split}.npz'
            with np.load(path, allow_pickle=False) as data:
                if data['stage7_sha256'].item() != choice['stage7_sha256']:
                    raise ValueError(f'{path} was not scored with the frozen heads of stage 7')
            grids = product_grids(*load(path, frozen['selected']))
            results[task][split] = dict(settings=[replay(grid, *cutoffs(frozen)) for grid in grids])
    return dict(threshold_sha256=sha256(THRESHOLD), tasks=results)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'product_rule.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not THRESHOLD.exists():
            write_json(THRESHOLD, choice_on_A())
        choice = json.loads(THRESHOLD.read_text())
        if choice['stage7_sha256'] != sha256(THRESHOLDS):
            raise ValueError('data/stage7/thresholds.json changed after the product threshold was chosen')
        for task, frozen in choice['tasks'].items():
            print(f"{task} A: theta = {frozen['theta']:.8g} (tau_W = {frozen['tau_W']:.8g}), "
                  f"{sum(s['passes_saved'] for s in frozen['settings']):,} passes saved", flush=True)
        write_json(RESULTS, test_on_held_out(choice))
        print(f'Threshold and held-out replay: {OUT}', flush=True)


if __name__ == '__main__':
    main()
