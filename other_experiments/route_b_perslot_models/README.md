# Route B's per-slot model

Part of the adaptive-stopping study ([its README](../../src/law_refinement/adaptive_stopping/README.md)), run on the lab's released checkpoints (`sudoku-hard`, `maze-hard`, `gsm8k-ft50k`). The report does not use it.

**Question.** Which per-slot model should Route B use? It compares B+s and B−s (with or without the 8 per-slot signals), log-loss and focal loss, and the stage 4 model of the study's first design.

**Outcome.** B+s with log-loss was kept: mean AUPRC 0.574 on Sudoku, 0.277 on Maze and 0.626 on GSM8K. Without the per-slot signals AUPRC drops by 0.07 to 0.27. Focal loss is no better.

| File | What |
|---|---|
| `route_b_perslot_models_report.ipynb` | The report, with its outputs kept |
| `route_b_perslot_models_report.py` | The functions its cells call |

**Rerun.** The run's outputs (stage 4's fits and stage 11's comparison) are not shipped, and the delivered pipeline does not produce them.
1. Set `ADAPTIVE_STOPPING_CONFIG` to a copy of `configs/adaptive_stopping.toml` with the lab's checkpoints (its `[reference_models]`) in `[models]` and an `output_dir` holding that run's outputs.
2. Execute the notebook in this folder: about 7 min on one CPU.
