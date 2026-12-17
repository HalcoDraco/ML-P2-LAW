"""Stage 11, the final B+s log-loss protocol. Rebuild the initial folds from the new runs (the first recordings of
A), fit Route B+s's per-slot models with log-loss (p2_route_b), record that loss as the chosen one and write the
empty reset selection (pipeline.recordings plan).

    python -m law_refinement.adaptive_stopping.pipeline.slots      # on one GPU
"""
import json
import sys
from law_refinement.common.registry import checkpoint_identity
from ..config import DATA, GPU, MODELS
from .. import recording_queue as queue
from .sample import runs_for
from law_refinement.adaptive_stopping import p2_route_b as route, train_route_b as initial
from law_refinement.adaptive_stopping.p2_rows import write_json, sha256


def main():
    runs = runs_for('first')
    assert len(runs) == 32 and all(r.status() == 'done' for r in runs)
    verified = json.loads((DATA / 'compatibility.json').read_text())
    manifest = {}
    for task in MODELS:
        rs = [r for r in runs if r.task == task]
        for r in rs:
            settings = r.first_metadata()['settings']
            assert checkpoint_identity(settings['checkpoint_source']) == checkpoint_identity(verified[task]['source'])
            assert settings['gpu'] == GPU and settings['ema']
        ids, wrong, folds = initial.make_folds([initial.read_sample(r) for r in rs])
        print(task, 'wrong at base:', wrong.sum(), 'of', len(ids))
        spec = queue.TASKS[task]
        manifest[task] = dict(base=dict(N=spec['N'], T=spec['T']), problem_ids=ids.tolist(),
                              fold=folds.tolist(), seed=initial.SEED)
    write_json(route.PART1_FOLDS, manifest)
    if not (route.OUT / 'training.json').is_file():
        sys.argv = ['p2_route_b', '--versions', 'plus', '--losses', 'logloss',
                    '--weight-decays', '1e-4', '0.1', '1', '10', '--max-epochs', '48']
        route.main()
    sys.argv = ['p2_route_b', '--choose', 'logloss']
    route.main()
    from .recordings import plan_resets
    plan_resets()
    for task, versions in json.loads((route.OUT / 'training.json').read_text())['tasks'].items():
        entry = versions['plus_logloss']
        assert entry['sha256'] == sha256(route.OUT / entry['bundle'])
        assert len(entry['fits']) == 6


if __name__ == '__main__':
    main()
