"""Choose on A and replay on B using only inputs of the three current reports (notebooks/adaptive_stopping/).

    python -m law_refinement.adaptive_stopping.pipeline.evaluate freeze          # stage 15's cutoffs, frozen
    python -m law_refinement.adaptive_stopping.pipeline.evaluate score <task>    # stage 16: B with every refit
    python -m law_refinement.adaptive_stopping.pipeline.evaluate tables <task>   # the reset frontier on A and B
    python -m law_refinement.adaptive_stopping.pipeline.evaluate results         # the reset policies' results
    python -m law_refinement.adaptive_stopping.pipeline.evaluate settled         # settled detection's choices on A
`settled` takes its workers from SLURM_CPUS_PER_TASK (a job of scripts/adaptive_stopping/submit.py).
"""
import json
import os
import sys
from ..config import TASKS
from ..p2_recordings import P2
import numpy as np
from law_refinement.adaptive_stopping import (
    p2_decisions as decisions, p2_evaluate as evaluation, reset_policies as resets,
    reset_frontier as frontier, reset_best_accuracy as best, settled_detection as settled)
from law_refinement.adaptive_stopping.p2_rows import sha256, write_json

assert evaluation.STAGE16.parent == P2 and frontier.FRONTIER.parent == P2
assert list(evaluation.SPLITS.values()) == [('B',)] * 3
assert frontier.TEST_TEXT == settled.TEST_TEXT == 'B'


def freeze():
    if not decisions.THRESHOLDS.exists():
        decisions.main(part1_reference=False)
    for task, entry in resets.frozen_ways().items():
        for root, hashes in ((decisions.STAGE13, 'stage13_sha256'), (decisions.STAGE14, 'stage14_sha256')):
            for name, digest in entry[hashes].items():
                assert sha256(root / task / name) == digest
        assert len(resets.frozen_heads(task)) == 4


def score(task):
    digest = sha256(decisions.THRESHOLDS)
    models = resets.stage14_models(task)
    assert len(models) == 80
    path = evaluation.score_split(task, 'B', models, digest, 'logloss')
    data = evaluation.read_split(path)
    assert data['stage15_sha256'].item() == digest
    assert len(data['weight']) == {'sudoku': 240000, 'maze': 120000, 'gsm8k': 14336}[task]
    for key in ('binary', 'cases'):
        assert np.isfinite(data[key]).all()
    assert np.allclose(np.exp(data['cases']).sum(axis=-1), 1)
    assert not set(data['problem_id']) & set(settled.rp.training_rows(task)['problem_id'])
    print('Verified all configurations:', task, path, sha256(path))


def tables(task):
    frontier.score_a(task)
    frontier.score_test(task, 'B')
    frontier.tables(task, workers=4)


def results():
    # The frontier grid includes the per-action cutoffs. Check it against the
    # independent run-by-run implementation using all five fresh starts.
    tasks = {}
    for task in TASKS:
        runs = frontier.runs_of(task, 'B')
        pairs = best.as_settings(runs)
        budget = np.concatenate([np.full(len(r.ids), r.N) for r in runs])
        ids = np.concatenate([r.ids for r in runs])
        ways = {}
        for way in decisions.WAYS:
            cuts = resets.way_cutoffs(task, 'per_action', way)
            values = {}
            for policy in resets.POLICIES:
                correct, made, used, case = best.replay(pairs, way, cuts, policy)
                values[policy] = (correct, made, used)
                if policy in frontier.POLICIES:
                    reference = frontier.per_run(runs, way, cuts, resets.UP_TO[policy])
                    np.testing.assert_allclose(correct, reference[0], atol=1e-12)
                    np.testing.assert_allclose(made, reference[1], atol=1e-12)
            ways[way] = dict(total=resets.summarize(values, ids, budget, case))
        tasks[task] = dict(B=dict(per_action=ways))
    write_json(resets.RESULTS, dict(selection_sha256=sha256(resets.SELECTION), tasks=tasks,
                                    policies=resets.POLICIES, replicas=5))
    frontier.results()
    best.main()


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    if action == 'settled':
        settled.main(workers=int(os.environ['SLURM_CPUS_PER_TASK']), archive_signals=True)
        settled.setup()
    else:
        {'freeze': freeze, 'score': score, 'tables': tables, 'results': results}[action](*args)
