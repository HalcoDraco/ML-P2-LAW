"""Stage 12's recordings of A and B and the fresh runs of the reset policies: the plan and the checks.
No Part 1 baseline and no previously selected resets.

    python -m law_refinement.adaptive_stopping.pipeline.recordings plan        # reset_runs.py's empty selection
    python -m law_refinement.adaptive_stopping.pipeline.recordings originals   # check stage 12's recordings
    python -m law_refinement.adaptive_stopping.pipeline.recordings fresh       # check the frontier's fresh runs
    python -m law_refinement.adaptive_stopping.pipeline.recordings one         # check A's first fresh runs
"""
import json
import multiprocessing
from functools import cache
from law_refinement.common.registry import checkpoint_identity
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from ..config import DATA, MODELS, TASKS
from .. import p2_recordings as rec, recording_queue as queue
from law_refinement.adaptive_stopping import reset_runs_a as one, reset_frontier_runs as five
from law_refinement.adaptive_stopping.p2_rows import write_json, fold_manifest
from law_refinement.adaptive_stopping.reset_runs import SELECTION

P2 = rec.P2


def originals():
    runs = rec.recordings_p2(('logloss',))
    assert len(runs) == 196 and sum(len(r.ids) for r in runs) == 34280
    assert sum(r.mode == 'third' for r in runs) == 32
    return runs


def plan_resets():
    # The original study first recorded five replicas of a selected subset. Here the selection is
    # empty, so the frontier queue takes the entire B chunk at each setting.
    tasks = {}
    for t, spec in queue.TASKS.items():
        settings = [dict(N=N, T=T, ids=[]) for N, T in [(spec['N'], spec['T']), *queue.GRID[t]]]
        tasks[t] = dict(B=dict(settings=settings))
    write_json(SELECTION, dict(tasks=tasks, recorded_before_frontier=0, replicas_per_run=5))


def fresh():
    runs = [r for r, _ in one.fresh_recordings('logloss') + five.frontier_recordings(loss='logloss')]
    assert len(runs) == 980 and sum(len(r.ids) for r in runs) == 171400
    return runs


@cache
def compatibility():
    return json.loads((DATA / 'compatibility.json').read_text())


def verify(run):
    from law_refinement.adaptive_stopping import p2_postflight as post
    if run.mode == 'third':
        meta = post.verify_replay(run)
    else:
        meta, _ = post.verify_new(run)
    study = meta['settled_wrong_detection']
    check = compatibility()[run.task]
    assert checkpoint_identity(study['settings']['checkpoint_source']) == checkpoint_identity(check['source'])
    assert meta['model'] == MODELS[run.task] and study['settings']['ema']
    assert study['settings']['gpu'] == post.GPU
    assert one.problem_ids(run.first, run.task) == run.ids
    hashes = [study['trajectory_hashes'][key] for key in ('prompt_ids', 'topk_id0', 'sample_id0')]
    return hashes


def check_originals():
    runs = originals()
    starts = {}
    with ProcessPoolExecutor(max_workers=12, mp_context=multiprocessing.get_context('fork')) as pool:
        for run, hashes in zip(runs, pool.map(verify, runs), strict=True):
            assert starts.setdefault((run.task, run.chunk), hashes) == hashes, run.name
            print('Verified', run.out)
    manifest = fold_manifest()
    for task, n in zip(TASKS, (1000, 500, 128), strict=True):
        assert len(set(manifest[task]['problem_ids'])) == n and set(manifest[task]['fold']) == set(range(5))
    write_json(P2 / 'stage12_verification.json',
               dict(recordings=len(runs), runs=sum(len(r.ids) for r in runs), starts=len(starts),
                    modes=Counter(r.mode for r in runs), tasks=Counter(r.task for r in runs)))


def check_fresh():
    summary = five.check(five.frontier_recordings(), workers=16)
    assert summary['distinct_starts_per_run'] == {'5': 34280}
    write_json(five.VERIFICATION, summary)


if __name__ == '__main__':
    import sys
    {'plan': plan_resets, 'originals': check_originals, 'fresh': check_fresh,
     'one': lambda: write_json(one.VERIFICATION, one.check(one.fresh_recordings()))}[sys.argv[1]]()
