"""Check persistent-state invariants and measure steady-state pilot batches.

PersistentTiming is the callback of the Persistent States pilot recipes (Hydra target
`persistent_timing.PersistentTiming`: law-maze-persistent/35297622, law-sudoku-persistent/35154443, 35154445,
35154447). After every update it checks the trajectory pool of `persistent.PersistentLAW`: the carried state is
detached and finite, every trajectory's age lies in [1, lifetime], and the loss is finite. From update 32 on it
times each batch; at the end it projects the GPU hours of 20,000 updates and writes timing.json in the run folder.
"""

import json
from pathlib import Path
import statistics
import time

import torch
from lightning.pytorch.callbacks import Callback


class PersistentTiming(Callback):
    def __init__(self):
        self.times = []
        self.started = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if trainer.global_step >= 32:
            torch.cuda.synchronize()
            self.started = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        pool = pl_module.pool
        carry = pool["carry"]
        assert carry.grad_fn is None and not carry.requires_grad
        assert torch.isfinite(carry).all()
        assert (pool["age"] >= 1).all()
        assert (pool["age"] <= pool["lifetime"]).all()
        assert torch.isfinite(outputs["loss"])
        if self.started is not None:
            torch.cuda.synchronize()
            self.times.append(time.perf_counter() - self.started)

    def on_train_end(self, trainer, pl_module):
        mean = statistics.mean(self.times)
        hours = mean * 20_000 / 3600
        report = {
            "refinements": pl_module.refinements,
            "measured_steps": len(self.times),
            "mean_seconds": mean,
            "projected_gpu_hours": hours,
            "projected_chf": hours * 0.20,
            "trajectories_started": int(pl_module.pool["trajectories_started"]),
        }
        assert report["trajectories_started"] > 256
        Path("timing.json").write_text(json.dumps(report, indent=2) + "\n")
        trainer.logger.experiment.summary.update(report)
        print(json.dumps(report, indent=2), flush=True)
