# Other experiments

Each folder documents an exploratory experiment or an additional view, with its question, outcome and reproduction commands.

| Folder | Part | Question |
|---|---|---|
| [`route_b_perslot_models/`](route_b_perslot_models/README.md) | Adaptive stopping | Which per-slot model Route B should use, on the lab's released checkpoints |
| [`interpretability_clock_alignment/`](interpretability_clock_alignment/README.md) | Interpretability | Equal-clock, equal-pass and fitted clock alignment across additional budgets, temperatures and seeds |
| [`interpretability_views/`](interpretability_views/README.md) | Interpretability | Math accuracy at every extra-pass budget, a standalone effective-dimension plot and an offline explorer of all revision results |
| [`interpretability_controls/`](interpretability_controls/README.md) | Interpretability | Whether the structure results hold under layer, centering and unit-norm controls; clock vs. pass alignment on the older cohort |
| [`interpretability_trajectory_geometry/`](interpretability_trajectory_geometry/README.md) | Interpretability | How hidden states move across passes on the older 128-problem cohort (temporal dimension, PCA, CKA, embedding mixtures, stability) |
| [`gsm8k_teacher_pilots/`](gsm8k_teacher_pilots/README.md) | Training (GSM8K program correction) | Which editor prompt, reasoning effort and cost the OpenAI teacher should use to repair wrong drafts (no model is trained) |
| [`clock_alignment/`](clock_alignment/README.md) | Interpretability (Pablo) | Whether matched-clock interventions on Maze-Hard and Sudoku-Hard change accuracy when the time input follows the saved clock values |
| [`clock_calibration/`](clock_calibration/README.md) | Inference (Pablo) | How the Sudoku model's loss mixture (noisy-input vs. carried-input passes) changes one update, and a clock schedule designed from it |
| [`config_sweep/`](config_sweep/README.md) | Inference (Pablo) | Whether the sampler's inputs stay in the training distribution, and what the time input tells the model, on Sudoku and Maze |
| [`long_refinement/`](long_refinement/README.md) | Inference (Pablo) | Whether correctness still changes over 2048 passes under three time schedules |
| [`threshold_stopping_dashboard/`](threshold_stopping_dashboard/README.md) | Adaptive stopping (Pablo) | How well single-signal threshold rules (margin, entropy, change between passes) detect settled correctness, with a dashboard of every recording |

Pablo's five exploratory folders above are kept as they ran on the original repository layout: they import the recorder from `scripts/` (now `src/law_refinement/common/`) and read recordings from `raw_data/`, which are not shipped. Their plans (`PLAN.md`) are not included.
