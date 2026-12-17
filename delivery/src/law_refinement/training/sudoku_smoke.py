"""Measure steady-state Lightning optimizer steps and project the training budget.

SudokuTiming is the callback of the smoke recipes (their Hydra target `sudoku_smoke.SudokuTiming`); it writes
timing.json in the run folder. Run alone, `python -m law_refinement.training.sudoku_smoke <folder> [updates]`
reads <folder>/{control,multinomial}/timing.json and writes the projected budget to <folder>/budget.json.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback


class SudokuTiming(Callback):
    def __init__(self, warmup=16):
        self.warmup = warmup
        self.times = []
        self.start = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if trainer.global_step >= self.warmup:
            torch.cuda.synchronize()
            self.start = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not torch.isfinite(outputs['loss']).item():
            raise RuntimeError(f'Non-finite loss at step {trainer.global_step}')
        if self.start is not None:
            torch.cuda.synchronize()
            self.times.append(time.perf_counter() - self.start)

    def on_train_end(self, trainer, pl_module):
        if not self.times:
            raise RuntimeError('No optimizer steps measured after warmup')
        report = dict(steps_measured=len(self.times), warmup=self.warmup,
                      mean_seconds=statistics.mean(self.times),
                      median_seconds=statistics.median(self.times),
                      gpu=torch.cuda.get_device_name())
        Path('timing.json').write_text(json.dumps(report, indent=2) + '\n')
        trainer.logger.experiment.summary.update(report)


def costs(reference_steps, control, rollout):
    seconds = control['mean_seconds'] * reference_steps
    matched_steps = round(seconds / rollout['mean_seconds'])

    def estimate(step_time, steps):
        hours = step_time * steps / 3600
        return dict(steps=steps, gpu_hours=hours, chf=hours * 0.2)

    return dict(control=control, rollout=rollout,
                official_budget=estimate(control['mean_seconds'], reference_steps),
                matched_gpu_time=estimate(rollout['mean_seconds'], matched_steps),
                same_step_count=estimate(rollout['mean_seconds'], reference_steps))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    reference_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 15385
    report = costs(reference_steps, *(json.loads((root / arm / 'timing.json').read_text())
                     for arm in ('control', 'multinomial')))
    (root / 'budget.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
