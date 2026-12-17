# Other experiments

Experiments we ran that the report does not use. The report's results do not depend on them.

| Folder | Question | Outcome | How to run |
|---|---|---|---|
| [`route_b_perslot_models/`](route_b_perslot_models/route_b_perslot_models_report.ipynb) | Adaptive stopping, on the lab's released checkpoints: which per-slot model should Route B use? B+s or B−s (with or without the 8 per-slot signals), log-loss or focal loss, and the stage 4 model of the study's first design | B+s with log-loss was kept (mean AUPRC 0.574 Sudoku, 0.277 Maze, 0.626 GSM8K). Without the per-slot signals AUPRC drops by 0.07 to 0.27, and focal loss is no better | The notebook keeps its outputs; the run's outputs are not shipped. To rerun it, set `ADAPTIVE_STOPPING_CONFIG` to a config with the lab's checkpoints (its `[reference_models]`) in `[models]` and an `output_dir` holding that run's outputs, then execute the notebook in its folder (about 7 min on one CPU) |
<!-- To fill: one row per experiment. -->
