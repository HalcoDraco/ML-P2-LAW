# Adaptive stopping on the lab's and the team's checkpoints

The numbers in the report's table comparing the checkpoints, on test split B.

- **Team rows:** this study as delivered (`configs/adaptive_stopping.toml`), taken from the executed notebooks in `notebooks/adaptive_stopping/`.
  - Full-run accuracy and best restart accuracy come from `reset_policies.ipynb`. Best restart accuracy is the best over the rules and reset policies 1–5.
  - Chain's share of passes saved at each target share of A's correct answers comes from `settled_detection.ipynb`.
- **Original rows:** an earlier run of the same protocol on the lab's released checkpoints (`sudoku-hard`, `maze-hard`, `gsm8k-ft50k`). Its outputs are not shipped.
- **In parentheses:** Team minus Original, in percentage points.

| Checkpoint | Task | Full-run accuracy | Best restart accuracy | Chain passes saved, 100% target | 99% | 98% | 95% |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Sudoku | 94.45% | 97.03% | 92.9% | 97.3% | 97.5% | 97.8% |
| | Maze | 86.56% | 86.93% | 91.1% | 93.6% | 97.0% | 97.9% |
| | GSM8K | 56.72% | 58.16% | 72.4% | 77.8% | 80.0% | 82.0% |
| Team | Sudoku | 95.75% (+1.30) | 96.29% (−0.74) | 94.0% | 97.6% | 97.8% | 98.0% |
| | Maze | 89.84% (+3.28) | 89.93% (+3.00) | 94.0% | 96.2% | 97.1% | 98.1% |
| | GSM8K | 57.97% (+1.25) | 58.81% (+0.65) | 64.5% | 81.4% | 83.3% | 88.9% |
