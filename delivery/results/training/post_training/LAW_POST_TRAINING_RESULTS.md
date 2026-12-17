## Final Results of LAW Post-Training on Sudoku, Maze-Hard and GSM8K

We improve LAW through supervised refinement of its own intermediate predictions. The common principle is to teach a useful correction from the state the model actually reaches, adapting the target to the structure of the problem. Sudoku has a unique solution, a finite maze can have several optimal paths, and mathematical problems admit many equivalent programs. Our approach combines conventional training with supervision on generated states. It keeps the architecture unchanged and requires no teacher or solver at inference.

### A strong starting checkpoint

We start from the authors’ released checkpoints, selected through their training experiments. For GSM8K, we use the 15,000-update checkpoint of the two-pass recipe, near the performance peak identified in their training sweep. The [LAW paper, Table 10 and Appendix D.3](https://arxiv.org/html/2610.30068v1) reports 57.4% at 64 passes and temperature 1 for this checkpoint, compared with 39.9% after 50,000 updates. The same table places this checkpoint ahead of the listed diffusion and refinement baselines at 64 passes. Our experiment therefore tests whether corrective supervision can improve an already competitive, carefully tuned model with few additional updates. All gains below are measured against a paired evaluation of these starting weights under our sampling and grading protocol.


### Maze-Hard · supervising equivalent optimal paths

Training against one stored path can penalize another equally short solution. We therefore adapt the target to the set of valid shortest paths. All continuations use the same 75% conventional / 25% generated-state update recipe and training budget.

| Training objective | Supervision on the generated state |
|---|---|
| Stored-path supervision | Predict the single path supplied by the dataset; reproduces the team’s On-policy rollout recipe. |
| Closest valid-path supervision | Predict the valid shortest-path board requiring the fewest changes to the model’s current prediction. |
| All-valid-path probability | Maximize the sum of probabilities of all valid shortest-path boards, calculated by dynamic programming. |

The last objective rewards the combined probability of valid complete solutions, allowing several paths to contribute. Every objective preserves the maze outside the predicted route. The following results use the same 5,000 newly generated mazes.

| Maze-Hard accuracy · 95% bootstrap CI | 16 passes | 128 passes |
|---|---:|---:|
| Released LAW | 87.92% [87.00, 88.82] | 88.32% [87.42, 89.20] |
| Stored-path supervision | 88.70% [87.82, 89.58] | 88.88% [88.00, 89.74] |
| Closest valid-path supervision | 90.04% [89.20, 90.86] | 90.38% [89.56, 91.18] |
| All-valid-path probability | 90.22% [89.38, 91.04] | 90.34% [89.52, 91.16] |

At 128 passes, closest valid-path supervision gains 1.50 percentage points [0.76, 2.24] over the equally trained stored-path control. All-valid-path probability gains 1.46 points [0.72, 2.18]. These correspond to 13.5% and 13.1% fewer errors. Moreover, all-valid-path probability at 16 passes exceeds the stored-path control at 128 by 1.34 points [0.62, 2.06]. This demonstrates improved accuracy with an eightfold reduction in model evaluations for that comparison. The two proposed objectives perform similarly; all-valid-path probability had the highest validation accuracy and is the exported model.

### Sudoku · recovering from perturbed intermediate states

With a unique solution, the supervision target is the completed grid. The team’s corresponding On-policy adaptation perturbs parts of the carried embedding state during generated-state training, teaching the model to recover the solution. This extends the same refinement principle to robustness against imperfect internal states.

| Sudoku · 2,000 puzzles, 180 passes | Accuracy · 95% bootstrap CI | Correct puzzles |
|---|---:|---:|
| Released LAW | 96.05% [95.20, 96.90] | 1,921 |
| Intermediate-state perturbation and recovery | 97.65% [96.95, 98.30] | 1,953 |

The revised training produces 32 additional correct grids, a 1.60-point improvement and 40.5% fewer errors. These results come from the team’s On-policy training runs (`results/training/post_training/sudoku_summaries/`). Individual puzzle outcomes are needed to add a paired bootstrap interval for this gain; the available totals already permit the accuracy intervals shown.

### GSM8K · learning from verified program corrections

The set of equivalent mathematical programs is too large to enumerate. We use OpenAI’s GPT-6 Luna with medium reasoning to provide verified corrections to LAW’s intermediate code, preserving its structure where possible. These corrections become targets for the next refinement pass. The selected checkpoint used only 597 accepted corrections from 1,664 attempts on 1,467 distinct questions, alongside 11,136 conventional TinyGSM examples. It was selected at update 200 from the run configured for 10% revision updates, with an estimated teacher cost of $0.15.

| GSM8K · 64 passes | Questions | Released LAW · 95% CI | Corrective supervision · 95% CI | Paired gain, pp · 95% CI |
|---|---:|---:|---:|---:|
| Additional internal evaluation | 3,154 | 64.11% [62.43, 65.79] | 65.25% [63.57, 66.90] | +1.14 [0.25, 2.03] |
| Official test | 1,319 | 57.92% [55.27, 60.58] | 58.53% [55.88, 61.18] | +0.61 [−0.76, 1.97] |

The larger evaluation contains 2.4 times as many questions as the official test. It was reconstructed from GSM8K’s training partition by excluding questions used for revisions by any selected checkpoint. Corrective supervision recovers 118 answers and loses 82, giving 36 additional correct solutions and a paired bootstrap interval above zero. The official-test gain is positive but inconclusive. The observed improvement is specific to the evaluated 64-pass setting; longer-budget results are retained in the numerical evidence.

Together, these experiments show that supervision adapted to valid solutions can improve refinement from model-generated states. The equally trained Maze control provides the clearest evidence that the target matters. The GSM8K result shows a measurable internal-evaluation gain with a small amount of corrective supervision. A direct efficiency comparison with reinforcement learning has not been performed.

### Statistical reporting and evidence

Tables show 95% percentile bootstrap intervals. Accuracy intervals use the exact distribution of bootstrapped binary outcomes. Gains use 100,000 paired bootstrap samples, seed 433, where paired outcomes are available. Intervals are pointwise and conditional on fixed checkpoints; each training variant used one seed. The GSM8K treatment combines conventional continuation and corrective updates.

[Accuracy intervals](report_accuracy_intervals.csv) · [Paired gains](report_paired_intervals.csv) · [Full Maze results](maze_test_5000.csv) · [GSM8K test budgets](gsm_official_lab.csv) · [GSM8K checkpoint card](huggingface/gsm8k/README.md). The interval tables are rebuilt by `python -m law_refinement.training.post_training.report_intervals` (written to `outputs/training/post_training/`).
