# Adaptive stopping: Sudoku checkpoint without carry injection

All numbers are on B. Accuracy is the full run's at $N$. The best accuracy is the highest over the four learned rules and reset policies 1–5, each at its most accurate cutoffs on A. The Chain columns give the passes saved on B at the cutoffs chosen on A for 100, 99, 98 and 95% of A's correct answers. Maze and GSM8K use the same checkpoints and recordings in both replications, and every saved score matches, so only Sudoku changes. The original rows are those of the [first replication's summary](../adaptive_stopping_replication/COMPARISON_SUMMARY.md).

| Task (original checkpoints, B) | Full-run accuracy | Best accuracy (reset policies 1–5) | Chain passes saved (100% target on A) | Chain passes saved (99% target on A) | Chain passes saved (98% target on A) | Chain passes saved (95% target on A) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sudoku | 94.45% | 97.03% | 92.9% | 97.3% | 97.5% | 97.8% |
| Maze | 86.56% | 86.93% | 91.1% | 93.6% | 97.0% | 97.9% |
| GSM8K | 56.72% | 58.16% | 72.4% | 77.8% | 80.0% | 82.0% |

| Task (team checkpoints, Sudoku with carry injection, B) | Full-run accuracy | Best accuracy (reset policies 1–5) | Chain passes saved (100% target on A) | Chain passes saved (99% target on A) | Chain passes saved (98% target on A) | Chain passes saved (95% target on A) | Chain accuracy kept (100% target) | Chain area above 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sudoku | 95.75% | 96.29% | 94.0% | 97.6% | 97.8% | 98.0% | 100.00% | 97.64 |
| Maze | 89.84% | 89.93% | 94.0% | 96.2% | 97.1% | 98.1% | 99.88% | 95.74 |
| GSM8K | 57.97% | 58.81% | 64.5% | 81.4% | 83.3% | 88.9% | 100.54% | 86.37 |

| Task (team checkpoints, Sudoku without carry injection, B) | Full-run accuracy | Best accuracy (reset policies 1–5) | Chain passes saved (100% target on A) | Chain passes saved (99% target on A) | Chain passes saved (98% target on A) | Chain passes saved (95% target on A) | Chain accuracy kept (100% target) | Chain area above 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sudoku | 93.59% | 94.38% | 91.5% | 97.1% | 97.5% | 97.7% | 100.00% | 97.28 |
| Maze | 89.84% | 89.93% | 94.0% | 96.2% | 97.1% | 98.1% | 99.88% | 95.74 |
| GSM8K | 57.97% | 58.81% | 64.5% | 81.4% | 83.3% | 88.9% | 100.54% | 86.37 |

| Task (without − with carry injection) | Full-run accuracy | Best accuracy (reset policies 1–5) | Chain passes saved (100% target on A) | Chain passes saved (99% target on A) | Chain passes saved (98% target on A) | Chain passes saved (95% target on A) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sudoku | -2.16 pp | -1.91 pp | -2.5 pp | -0.5 pp | -0.3 pp | -0.3 pp |
| Maze | +0.00 pp | +0.00 pp | +0.0 pp | +0.0 pp | +0.0 pp | +0.0 pp |
| GSM8K | +0.00 pp | +0.00 pp | +0.0 pp | +0.0 pp | +0.0 pp | +0.0 pp |

**Sudoku's full-run accuracy, paired by puzzle.** Without minus with carry injection: -2.16 pp, 95% interval [-3.26, -1.02] over 2,000 resamples of B's 1,000 puzzles (each in all 11 settings; seed 20261220), so the drop is resolved. Lower at every one of the 11 settings (accuracy %, with → without): N=128, T=0.1: 91.0 → 88.7 · N=128, T=0.5: 95.8 → 91.8 · N=128, T=1: 97.0 → 95.4 · N=128, T=2: 97.4 → 96.6 · N=256, T=1: 97.1 → 95.5 · N=32, T=0.1: 91.0 → 88.3 · N=32, T=0.5: 95.5 → 91.8 · N=32, T=1: 97.0 → 95.0 · N=32, T=2: 97.4 → 95.9 · N=512, T=1: 96.9 → 95.1 · N=64, T=1: 97.2 → 95.4.

| Task (without carry injection − original) | Full-run accuracy | Best accuracy (reset policies 1–5) | Chain passes saved (100% target on A) | Chain passes saved (99% target on A) | Chain passes saved (98% target on A) | Chain passes saved (95% target on A) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sudoku | -0.86 pp | -2.65 pp | -1.4 pp | -0.2 pp | -0.0 pp | -0.1 pp |
| Maze | +3.28 pp | +3.00 pp | +2.9 pp | +2.6 pp | +0.1 pp | +0.2 pp |
| GSM8K | +1.25 pp | +0.65 pp | -7.9 pp | +3.6 pp | +3.3 pp | +6.9 pp |

Most accurate rule and policy on B, without carry injection: Sudoku and, resets_up_to_5; Maze product, resets_up_to_3; GSM8K chain, resets_up_to_5.
