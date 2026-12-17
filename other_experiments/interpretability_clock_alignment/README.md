# Clock alignment across budgets, temperatures and seeds

Roger Baiges Trilla's exploratory extension of the [TinyGSM clock comparison](../../src/law_refinement/interpretability/README.md).

**Question.** When LAW runs the same input with different pass budgets (32, 64, 128), temperatures (0.1 to 2) or initial seeds, which passes of the runs correspond? It compares the hidden states at the same clock value $t$ (equal-clock alignment), at the same pass index, and after a fitted clock shift or power warp. Shifts and warps are selected on discovery inputs and evaluated unchanged on confirmation inputs; 256 inputs per task (TinyGSM, Sudoku, Maze).

**Outcome.** Equal-clock alignment is hard to beat: the fitted shift and power warp select the identity (shift 0, power 1) in the median comparison, with a median gain of 0% (at most 26% and 33%). Aligning by pass index instead is worse (in a quarter of the comparisons its cost is at least 2.9 times the equal-clock cost).

| File | What |
|---|---|
| `clock/collect.py` | Native collector: runs one task's input cohort at every budget, temperature and seed, records the readouts and reduces them (GPU) |
| `clock/metrics.py`, `clock/summarize.py`, `clock/cross_models.py` | Distances, fitted shifts and warps, summaries, transfer of the fitted costs across tasks |
| `configs/clock.json` | The frozen protocol (budgets, temperatures, readouts, grids, seeds) |
| `data/clock/*.csv` | Compact evidence for alternate alignment rules, intervention controls, near-minimum spans and robustness. The reported row of `focused_alignment.csv` is in the main evidence bundle |
| `data/clock_inputs/*.jsonl` | Sudoku and Maze cohorts. The shared TinyGSM cohort is `data/interpretability/clock_report/math.jsonl` |
| `manifest.json` | sha256 of the evidence |

## Rerun

From the repository root, use the environment and collection dependencies from the interpretability README. To collect the TinyGSM cases on a GPU, supply a compatible checkpoint.

```bash
PYTHONPATH=src:other_experiments/interpretability_clock_alignment \
  python -m clock.collect --task math --checkpoint <ckpt> \
  --cases data/interpretability/clock_report/math.jsonl \
  --output outputs/interpretability_clock_alignment/math \
  --scratch outputs/interpretability_clock_alignment/scratch/math \
  --protocol other_experiments/interpretability_clock_alignment/configs/clock.json
```

For Sudoku or Maze, use `other_experiments/interpretability_clock_alignment/data/clock_inputs/<task>.jsonl` and replace `math` in the task and output paths. After collecting all three tasks, run `python -m clock.cross_models outputs/interpretability_clock_alignment` with the same `PYTHONPATH`.
