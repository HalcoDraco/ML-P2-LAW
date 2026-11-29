# Detecting wrong answers

*An earlier study, kept as it was. Since 2026-11-29 it has been in `experiments_pablo/learned_detection/old/` (it was `experiments_pablo/wrong_detection/`), under the learned-detection study, whose plan is [../../PLAN.md](../../PLAN.md). That study replaces the single threshold with classifiers on several signals. Only the paths changed in the move.*

Can a threshold on one per-pass signal tell which problems LAW gets wrong? This is Pablo's question of 2026-11-20. It is answered on the recordings of the settle-detection study ([../settle_detection/](../settle_detection/); the held-out stopping study until 2026-11-24, when it was renamed), with no new runs. Every detector is fitted on that study's half A and tested on its half B, at every pass. The thresholds are a constant one, a free one per pass and a 2-parameter schedule. The report, with its conclusions, is [wrong_detection.ipynb](wrong_detection.ipynb).

The short answer is yes on Sudoku from about pass 10, partly on GSM8K and only with a threshold per pass, and no on Maze.

| File | What |
|---|---|
| [wrong_detection.ipynb](wrong_detection.ipynb) | The report. First the findings, with their results table, and three figures: the accuracy on B pass by pass, the per-problem signals with the thresholds drawn in, and separability (AUROC). Then the experiment details: data, detectors and their fit, tables, what the flags are made of, signals, the balanced-accuracy variant, notes, limits, next steps |
| [detect.py](detect.py) | The analysis: exact threshold fits (constant, per pass, schedule), the choice of signal on A, the test on B, the references (never flag, the decode's own check, the best threshold of B itself) |
| `dev/` | Git-ignored: the notebook's builder `make_notebook.py` and its text `conclusions.md` (sections `findings` and `notes`). Run the builder with `conclusions.md` as its argument, then execute the notebook |

It reads the settle-detection study's `data/` through that study's `settle.py`: the recordings (`meta.json`, `problems.jsonl`) and the signal cache `data/cache/`. That folder is not in git. Without the cache, the first run computes the signals again from the recordings, about 1 min per recording.

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  experiments_pablo/learned_detection/old/wrong_detection/wrong_detection.ipynb     # rerun the report (about 2 min)
.venv/bin/python experiments_pablo/learned_detection/old/wrong_detection/dev/make_notebook.py \
  experiments_pablo/learned_detection/old/wrong_detection/dev/conclusions.md        # rebuild its cells first, if the text changed
```
