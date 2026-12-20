"""Bind the existing study to a fresh data tree before importing any analysis modules."""
import json
from pathlib import Path
from experiments_pablo.settled_wrong_detection.lib import recording_queue as queue, run_recordings as first

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
P2 = DATA / 'p2'
MODELS = dict(sudoku='sudoku-persistent-8-without-injection', maze='maze-persistent-8', gsm8k='gsm8k-correction')
OLD = dict(sudoku='sudoku-hard', maze='maze-hard', gsm8k='gsm8k-ft50k')
TASKS = tuple(MODELS)
LIB = 'experiments_pablo.settled_wrong_detection.lib'
# Maze and GSM8K use the same checkpoints as the first replication. Their recordings and
# per-slot bundles are hard-linked from it (reuse.py), so only Sudoku is recorded again.
REUSE = HERE.parent / 'adaptive_stopping_replication' / 'data'
REUSED = ('maze', 'gsm8k')


def splits():
    manifest = json.loads(queue.SPLITS.read_text())
    for task, spec in queue.TASKS.items():
        entry = manifest['tasks'][task]
        assert entry['model'] == OLD[task]
        entry['model'] = spec['model']
        n = spec['chunk'] * (2 if task == 'gsm8k' else 4)
        assert len(set(entry['A'][:n] + entry['B'][:n])) == 2 * n
    return manifest


def configure():
    first.DATA = DATA
    first.CHUNKS['gsm8k'] = ('A0', 'A1', 'B0', 'B1')
    for task, name in MODELS.items():
        queue.TASKS[task]['model'] = name
    queue.load_splits = splits
    from experiments_pablo.settled_wrong_detection.lib import p2_recordings as rec
    assert rec.P2 == P2, 'Import setup_study before the analysis modules'
    rec.PART1_REFERENCE = False
    return rec


rec = configure()
