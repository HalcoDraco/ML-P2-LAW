"""Stage 11, the final B+s log-loss protocol. Rebuild the initial folds from the new runs.

Only Sudoku is trained. Maze and GSM8K keep the first replication's bundles (reuse.py), so
their reused recordings, which record each bundle's SHA-256, stay complete.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path
from scripts.registry import checkpoint_identity
from .setup_study import DATA, MODELS, P2, REUSED, first, queue
from .sample import runs_for
from .reuse import MANIFEST, STAGING
from experiments_pablo.settled_wrong_detection.lib import p2_route_b as route, train_route_b as initial
from experiments_pablo.settled_wrong_detection.lib.p2_rows import write_json, sha256

TRAINED = tuple(t for t in MODELS if t not in REUSED)
NEW = P2 / 'route_b_models_trained'


def train():
    if (NEW / 'training.json').is_file():
        return
    chunks = route.CHUNKS
    try:
        route.CHUNKS = {t: chunks[t] for t in TRAINED}
        sys.argv = ['p2_route_b', '--versions', 'plus', '--losses', 'logloss', '--weight-decays', '1e-4', '0.1',
                    '1', '10', '--max-epochs', '48', '--output', str(NEW)]
        route.main()
    finally:
        route.CHUNKS = chunks


def merge():
    new, reused = (json.loads((d / 'training.json').read_text()) for d in (NEW, STAGING))
    assert new['settings'] == reused['settings']
    assert set(new['tasks']) == set(TRAINED) and set(reused['tasks']) == set(REUSED)
    tasks = {t: (new if t in TRAINED else reused)['tasks'][t] for t in MODELS}
    with tempfile.TemporaryDirectory(prefix='.route_b_', dir=P2) as tmp:
        out = Path(tmp) / 'models'
        out.mkdir()
        for task, versions in tasks.items():
            entry = versions['plus_logloss']
            shutil.copy2((NEW if task in TRAINED else STAGING) / entry['bundle'], out / entry['bundle'])
            assert sha256(out / entry['bundle']) == entry['sha256']
        (out / 'training.json').write_text(json.dumps(dict(settings=new['settings'], tasks=tasks), indent=2,
                                                      allow_nan=False) + '\n')
        (out / 'choice.md').write_text(route.table(tasks) + '\n')
        out.rename(route.OUT)


def main():
    runs = runs_for('first')
    assert len(runs) == 32 and all(r.status() == 'done' for r in runs)
    verified = json.loads((DATA / 'compatibility.json').read_text())
    reused = json.loads(MANIFEST.read_text())
    manifest = {}
    for task in MODELS:
        rs = [r for r in runs if r.task == task]
        for r in rs:
            settings = r.first_metadata()['settings']
            assert checkpoint_identity(settings['checkpoint_source']) == checkpoint_identity(verified[task]['source'])
            assert settings['gpu'] == 'NVIDIA A100-SXM4-40GB' and settings['ema']
        ids, wrong, folds = initial.make_folds([initial.read_sample(r) for r in rs])
        print(task, 'wrong at base:', wrong.sum(), 'of', len(ids))
        spec = queue.TASKS[task]
        manifest[task] = dict(base=dict(N=spec['N'], T=spec['T']), problem_ids=ids.tolist(),
                              fold=folds.tolist(), seed=initial.SEED)
        if task in REUSED:
            assert manifest[task] == reused['folds'][task], task
    write_json(route.PART1_FOLDS, manifest)
    if not (route.OUT / 'training.json').is_file():
        assert not route.OUT.exists(), f'{route.OUT} exists without training.json'
        train()
        merge()
    sys.argv = ['p2_route_b', '--choose', 'logloss']
    route.main()
    from .replication import plan_resets
    plan_resets()
    for task, versions in json.loads((route.OUT / 'training.json').read_text())['tasks'].items():
        entry = versions['plus_logloss']
        assert entry['sha256'] == sha256(route.OUT / entry['bundle'])
        assert len(entry['fits']) == 6
        if task in REUSED:
            assert entry['sha256'] == reused['tasks'][task]['bundle_sha256']


if __name__ == '__main__':
    main()
