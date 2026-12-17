Accuracy of the eight pass-curriculum checkpoints (variants 1–4, training seed 1, trained from scratch) and of the team checkpoints `sudoku-persistent-8-injection` and `maze-persistent-8`, each against the lab's released seed-1 checkpoint, on the whole validation sets at temperature 1: Hard Sudoku exact match on 2,000 puzzles at 180 NFE, Maze-Hard valid shortest path on 1,000 mazes at 800 NFE (the settings of `law_refinement.training.pass_curriculum.evaluate`). Intervals are two-sided 95% percentile bootstrap CIs from 200,000 paired resamples of the validation problems per task (seed 20261216); the last two columns apply a Bonferroni correction over the 10 differences.

| Task and accuracy metric | Checkpoint | Accuracy [95% bootstrap CI] | Change vs. original (pp) | Paired 95% bootstrap CI (pp) | Paired CI includes 0? | Significant change at 5% | Bonferroni-adjusted bootstrap CI (pp, 95% across 10 comparisons) | Significant after correction? |
|---|---|---:|---:|---:|:---:|---|---:|---|
| Hard Sudoku exact match (2,000 puzzles, 180 NFE) | Original released checkpoint (training seed 1) | 95.80% [94.90%, 96.65%] | — | — | — | — | — | — |
| Hard Sudoku | V1 · Linear to the end | 96.60% [95.80%, 97.35%] | +0.80 | [−0.10, +1.70] | Yes | No | [−0.50, +2.10] | No |
| Hard Sudoku | V2 · Exponential segments | 94.35% [93.30%, 95.35%] | −1.45 | [−2.45, −0.45] | No | Decrease | [−2.85, −0.05] | Decrease |
| Hard Sudoku | V3 · Linear to halfway | 94.95% [93.95%, 95.90%] | −0.85 | [−1.90, +0.20] | Yes | No | [−2.35, +0.65] | No |
| Hard Sudoku | V4 · Linear to halfway with longer chains | 92.95% [91.80%, 94.05%] | −2.85 | [−4.00, −1.70] | No | Decrease | [−4.55, −1.25] | Decrease |
| Hard Sudoku | Replication · `sudoku-persistent-8-injection` | 96.30% [95.45%, 97.10%] | +0.50 | [−0.40, +1.40] | Yes | No | [−0.80, +1.80] | No |
| Maze-Hard valid shortest path (1,000 mazes, 800 NFE) | Original released checkpoint (training seed 1) | 86.80% [84.70%, 88.90%] | — | — | — | — | — | — |
| Maze-Hard | V1 · Linear to the end | 89.60% [87.70%, 91.50%] | +2.80 | [+0.70, +4.90] | No | Gain | [−0.20, +5.80] | No |
| Maze-Hard | V2 · Exponential segments | 91.20% [89.40%, 92.90%] | +4.40 | [+2.40, +6.40] | No | Gain | [+1.50, +7.30] | Gain |
| Maze-Hard | V3 · Linear to halfway | 82.60% [80.20%, 84.90%] | −4.20 | [−6.70, −1.80] | No | Decrease | [−7.70, −0.70] | Decrease |
| Maze-Hard | V4 · Linear to halfway with longer chains | 87.10% [85.00%, 89.10%] | +0.30 | [−2.00, +2.60] | Yes | No | [−3.00, +3.60] | No |
| Maze-Hard | Replication · `maze-persistent-8` | 89.70% [87.80%, 91.50%] | +2.90 | [+0.70, +5.10] | No | Gain | [−0.20, +6.10] | No |

Recompute the intervals with `python -m law_refinement.training.paired_accuracy curriculum .cache/pass_curriculum` from the repository root on a checkout with the per-problem evaluation files. See the [required inputs and directory layout](../../src/law_refinement/training/README.md#pass-count-curriculum-pass_curriculum).
