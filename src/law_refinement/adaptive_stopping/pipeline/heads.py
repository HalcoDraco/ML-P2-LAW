"""Stages 13 and 14 (p2_heads). Distribute the expensive Sudoku full-vector grid without changing the fit.

    python -m law_refinement.adaptive_stopping.pipeline.heads full sudoku    # one fold per Slurm array task
    python -m law_refinement.adaptive_stopping.pipeline.heads base sudoku    # Sudoku's other base routes
    python -m law_refinement.adaptive_stopping.pipeline.heads cv <task>      # stage 13
    python -m law_refinement.adaptive_stopping.pipeline.heads refit <task>   # stage 14
    python -m law_refinement.adaptive_stopping.pipeline.heads folds <task>   # out-of-fold heads (reset_frontier_heads)
Workers: SLURM_CPUS_PER_TASK (jobs of scripts/adaptive_stopping/submit.py).
"""
import os
import sys
from ..config import TASKS
from ..p2_recordings import P2
import numpy as np
from law_refinement.adaptive_stopping import p2_heads as h, p2_models as models
from law_refinement.adaptive_stopping import reset_frontier_heads as folds
from law_refinement.adaptive_stopping.p2_rows import HEADS, inputs_digest, load_rows

FULL = 'route_a_full'


class PackedDesign(models.Design):
    """Reuse exactly the training chunks made by Design. Packing is local to a worker."""
    def standardizer(self, rows, weight):
        if self.n_columns >= 2000:
            self.packed_rows = rows
            self.packed = list(super().chunks(rows))
        return super().standardizer(rows, weight)

    def chunks(self, rows):
        if rows is getattr(self, 'packed_rows', None):
            yield from self.packed
        else:
            yield from super().chunks(rows)


def candidate(head, fold, index):
    # One process does both losses for the same C, preserving the warm start.
    rows = h._STATE['rows']
    train, held = rows.partitions()[fold]
    design = h.linear_design(rows, FULL)
    grid = h.GRIDS['full_C']
    try:
        h.GRIDS['full_C'] = [grid[index]]
        return h.logistic_cv(rows, FULL, head, train, held, lambda _: design)
    finally:
        h.GRIDS['full_C'] = grid


def combine(parts):
    return dict(pred=np.concatenate([p['pred'] for p in parts], axis=1),
                losses=np.concatenate([p['losses'] for p in parts], axis=0),
                fits=[fit for p in parts for fit in p['fits']])


def precompute(fold, workers):
    task = 'sudoku'
    rows = load_rows(task, 'A', route_b=fold is None)
    signature = h.signature_of(task, inputs_digest(task, 'A', 'logloss'), 'logloss')
    h._STATE.update(rows=rows, sequences=h.run_sequences(rows))
    root = h.STAGE13 / task / 'parts'
    if fold is None:
        keys = [u for u in h.base_units() if u[0] != FULL]
        h.run_units(keys, h.base_cv_unit, root / 'base', workers, signature)
        return
    grid = range(len(h.GRIDS['full_C']))
    keys = [(head, fold, k) for head in reversed(HEADS) for k in reversed(grid)]
    units = h.run_units(keys, candidate, root / 'candidates', workers, signature)
    # Use the study's normal atomic intermediate format and input signature.
    def assemble(route, head, f):
        return {head: combine([units[head, f, k] for k in grid])}
    h.run_units([(FULL, head, fold) for head in HEADS], assemble, root / 'base', 1, signature)


def main():
    stage, task = sys.argv[1:]
    assert task in TASKS and h.STAGE13.parent == P2
    workers = int(os.environ['SLURM_CPUS_PER_TASK'])
    models.Design = PackedDesign
    if stage in ('full', 'base'):
        precompute(int(os.environ['SLURM_ARRAY_TASK_ID']) if stage == 'full' else None, workers)
    elif stage == 'folds':
        folds.fit(task, workers=5)
    else:
        assert stage in ('cv', 'refit')
        sys.argv = ['p2_heads', '--task', task, '--workers', str(workers)]
        if stage == 'refit':
            sys.argv.append('--refit')
        h.main()


if __name__ == '__main__':
    main()
