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
