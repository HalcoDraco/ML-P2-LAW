"""Hard-link the first replication's Maze and GSM8K recordings, and copy their per-slot bundles.

Maze and GSM8K use the same checkpoints as adaptive_stopping_replication/, so their recordings
are reused instead of recorded again on the A100s. Run once on the login node, before any job.
The links share inodes with the first replication: no step of the pipeline rewrites a finished
recording (workers skip recordings whose status is done, and every later stage writes its own
outputs atomically elsewhere). The per-slot bundles are copied, so the slots job owns its folder.
"""
import json
import os
import shutil
from pathlib import Path
from .setup_study import DATA, MODELS, P2, REUSE, REUSED
from experiments_pablo.settled_wrong_detection.lib.p2_rows import sha256, write_json

# Folders holding one subfolder per model, relative to the data root.
TREES = ('recordings', 'p2/recordings', 'p2/replays', 'p2/resets_a/recordings', 'p2/reset_frontier/recordings')
STAGING = P2 / 'route_b_models_reused'
MANIFEST = DATA / 'reused.json'


def link_tree(source, dest):
    files = 0
    for root, dirs, names in os.walk(source):
        assert not any((Path(root) / d).is_symlink() for d in dirs), root
        target = dest / Path(root).relative_to(source)
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            src = Path(root) / name
            assert not src.is_symlink(), src
            out = target / name
            if out.exists():
                assert os.path.samefile(src, out), out
            else:
                os.link(src, out)
            files += 1
    return files


def main():
    verified = json.loads((REUSE / 'verified.json').read_text())
    training = json.loads((REUSE / 'p2' / 'route_b_models' / 'training.json').read_text())
    entries = {}
    for task in REUSED:
        model = MODELS[task]
        assert verified['models'][task]['model'] == model
        trees = {}
        for tree in TREES:
            source = REUSE / tree / model
            trees[tree] = dict(folders=len([p for p in source.iterdir() if p.is_dir()]),
                               files=link_tree(source, DATA / tree / model))
        entry = training['tasks'][task]['plus_logloss']
        bundle = REUSE / 'p2' / 'route_b_models' / entry['bundle']
        assert sha256(bundle) == entry['sha256']
        STAGING.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle, STAGING / entry['bundle'])
        assert sha256(STAGING / entry['bundle']) == entry['sha256']
        entries[task] = dict(model=model, checkpoint=verified['models'][task], trees=trees,
                             bundle=entry['bundle'], bundle_sha256=entry['sha256'])
        print(task, trees, entry['bundle'], flush=True)
    folds = json.loads((REUSE / 'route_b_models' / 'folds.json').read_text())
    write_json(STAGING / 'training.json', dict(settings=training['settings'],
                                               tasks={t: training['tasks'][t] for t in REUSED}))
    write_json(MANIFEST, dict(source=os.path.relpath(REUSE, DATA), tasks=entries,
                              verified_sha256=sha256(REUSE / 'verified.json'),
                              folds={t: folds[t] for t in REUSED}))


if __name__ == '__main__':
    main()
