"""A/B recording plan and postflight checks. No Part 1 baseline or previously selected resets."""
import json
import multiprocessing
from functools import cache
from scripts.registry import checkpoint_identity
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from .setup_study import DATA, HERE, MODELS, OLD, P2, TASKS, queue, rec
from experiments_pablo.settled_wrong_detection.lib import reset_runs_a as one, reset_frontier_runs as five
from experiments_pablo.settled_wrong_detection.lib.p2_rows import write_json, fold_manifest
from experiments_pablo.settled_wrong_detection.lib.reset_runs import SELECTION


def originals():
    runs = rec.recordings_p2(('logloss',))
    assert len(runs) == 196 and sum(len(r.ids) for r in runs) == 34280
    assert sum(r.mode == 'third' for r in runs) == 32
    return runs


def plan_resets():
    # The parent study already had five replicas for a selected subset. We start
    # with none, so its frontier queue takes the entire B chunk at each setting.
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


def check_previous(run, study):
    # Only the input and sampling schedule are compared. The old study provides
    # no labels, scores, decisions or models to the new one.
    base = HERE.parent / 'data'
    if run.task != 'gsm8k' and run.chunk not in ('A0', 'B0'):
        base = base / 'p2'
    path = base / 'recordings' / OLD[run.task] / run.name / 'meta.json'
    if not path.exists():
        return False
    previous = json.loads(path.read_text())['settled_wrong_detection']
    for key in ('problem_ids', 'steps', 'temperature', 'seed', 'batch_size', 'metrics', 'ema', 'init', 'state_update'):
        assert previous['settings'][key] == study['settings'][key], (path, key)
    for key in ('prompt_ids', 'prompt_len', 'gen_len', 't', 'topk_id0', 'sample_id0'):
        assert previous['trajectory_hashes'][key] == study['trajectory_hashes'][key], (path, key)
    return True


def verify(run):
    from experiments_pablo.settled_wrong_detection.lib import p2_postflight as post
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
    return hashes, check_previous(run, study)


def check_originals():
    runs = originals()
    starts, matched = {}, 0
    with ProcessPoolExecutor(max_workers=12, mp_context=multiprocessing.get_context('fork')) as pool:
        for run, (hashes, compared) in zip(runs, pool.map(verify, runs), strict=True):
            matched += int(compared)
            assert starts.setdefault((run.task, run.chunk), hashes) == hashes, run.name
            print('Verified', run.out)
    manifest = fold_manifest()
    for task, n in zip(TASKS, (1000, 500, 128), strict=True):
        assert len(set(manifest[task]['problem_ids'])) == n and set(manifest[task]['fold']) == set(range(5))
    write_json(P2 / 'stage12_verification.json',
               dict(recordings=len(runs), runs=sum(len(r.ids) for r in runs), starts=len(starts), previous_inputs_matched=matched,
                    modes=Counter(r.mode for r in runs), tasks=Counter(r.task for r in runs)))


def check_fresh():
    summary = five.check(five.frontier_recordings(), workers=16)
    assert summary['distinct_starts_per_run'] == {'5': 34280}
    write_json(five.VERIFICATION, summary)


if __name__ == '__main__':
    import sys
    {'plan': plan_resets, 'originals': check_originals, 'fresh': check_fresh,
     'one': lambda: write_json(one.VERIFICATION, one.check(one.fresh_recordings()))}[sys.argv[1]]()
