#!/usr/bin/env python
"""Config sweep, E3: the matched clock (PLAN.md §5), written as a --time @file grid. No GPU.

  eff   from E1's effective time (PLAN.md §3.4): the sampler's output of pass k is as clean as
        training's first pass at tau'(tau_{k-1}), and training hands such an output to its looped
        pass delta later, so pass k + 1 (k >= 1) runs at tau'(tau_{k-1}) - delta and pass 1 at
        t = 1. tau' comes from the N = 128 runs of the same task and T (all slots, argmax), with
        training's curve pooled over the N of each seed (analyze.effective_time), averaged over
        the two seeds, made non-increasing (a running minimum: where training's curve is flat its
        inverse jumps with the noise) and clipped to [sampling_eps, 1] = [0.001, 1].
The other two clocks of E3 are --time const1 and lab1-const0.001, which need no file.
Writes data/clocks/<task>_T<T>_eff.json (a JSON list of the 128 times) and prints a summary.

Usage (from the repo root, after analyze.py derive):
  .venv/bin/python other_experiments/config_sweep/clocks.py
"""
import json
from pathlib import Path

import numpy as np

import analyze as A

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLOCKS = HERE / 'data' / 'clocks'
N = 128
DELTA = {'sudoku': 1 / 180, 'maze': 1 / 800}     # algo.dt of the checkpoints (training_settings)
SAMPLING_EPS = 1e-3


def effective_time_n(runs, task, T, seed, region='all'):
  """tau'(tau_k), k = 0..N-1, of the N = 128 run of (task, T, seed)."""
  keys = sorted(k for k in runs if k[:3] == (task, T, seed))
  curves = A.effective_time([runs[k] for k in keys], region)
  return dict(zip(keys, curves))[(task, T, seed, N)]


def eff_clock(runs, task, T):
  tau_eff = np.mean([effective_time_n(runs, task, T, s) for s in A.SEEDS], 0)
  t = np.concatenate([[1.0], tau_eff[:-1] - DELTA[task]])
  # Never backwards: where training's curve is flat (Maze near t = 1, 98.3-98.5% correct) its
  # inverse turns tiny fluctuations of the sampler's share into jumps of t, so the clock is the
  # running minimum.
  return np.clip(np.minimum.accumulate(t), SAMPLING_EPS, 1.0)


def main():
  runs = A.load_derived()
  lab = np.linspace(1, 1e-5, N + 1)[:N]
  CLOCKS.mkdir(parents=True, exist_ok=True)
  for task in A.TASKS:
    for T in A.TEMPERATURES:
      t = eff_clock(runs, task, T)
      path = CLOCKS / f'{task}_T{T:g}_eff.json'
      path.write_text(json.dumps([round(float(v), 8) for v in t]))
      print(f'{task:6s} T = {T:<4g} eff: passes 1-5 at {", ".join(f"{v:.3f}" for v in t[:5])}; pass 64 at '
            f'{t[63]:.3f} (lab {lab[63]:.3f}), pass 128 at {t[127]:.3f} (lab {lab[127]:.4f}) -> '
            f'{path.relative_to(ROOT)}')


if __name__ == '__main__':
  main()
