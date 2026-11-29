# Settle detection

*An earlier study, kept as it was. Since 2026-11-29 it has been in `experiments_pablo/learned_detection/old/` (it was `experiments_pablo/settle_detection/`), under the learned-detection study, whose plan is [../../PLAN.md](../../PLAN.md). That study replaces the single threshold with classifiers on several signals, and uses this study's recordings and split. Only the paths changed in the move.*

When has a problem settled, so that LAW's refinement can stop? Problem $i$ settles at pass $s^\star_i$, the first pass from which the correctness of its decode no longer changes up to pass $N$. A stopping rule should stop each problem only once it has settled, and soon after. This study chooses a constant threshold on one per-problem signal on one half of a task's evaluation set (A), as the one with the fewest mean NFE that stops every problem of A settled (or 95% of them), and tests it on the other half (B). It covers GSM8K ($N = 256$), hard Sudoku and Maze-Hard ($N = 512$). Pablo's question of 2026-11-24.

The report, with its conclusions, is [settle_detection.ipynb](settle_detection.ipynb). The thresholds transfer to within a few problems: chosen for 100% on A, they stop 98.0% (GSM8K), 99.9% (Sudoku) and 99.8% (Maze) of B settled. One threshold must wait for the few late settlers, though, so it spends 4–11 times the NFE of stopping each problem exactly when it settles.

Until 2026-11-24 this folder was `heldout_stopping/`, with the same split and recordings and the criterion of 2026-11-19: keep the full run's accuracy at the fewest NFE. That criterion accepts stops before a problem settles whenever they do not change the accuracy, for example two problems whose correctness alternates 0, 1, 0, 1, … and 1, 0, 1, 0, … stopped at pass 1. Its report is in git history (`git show df61175:experiments_pablo/heldout_stopping/heldout_stopping.ipynb`), and `settle.py` still computes it (`criterion='accuracy'`); section 7 of the report compares the two.

| File | What |
|---|---|
| [settle_detection.ipynb](settle_detection.ipynb) | The report. First the findings, with their results table, and three figures: settled stops against cost on A and B, each problem's stop against its settling pass, and random re-splits. Then the experiment details: data, definitions, the full result on B and its early stops, each decoder, the runners-up on A, when problems settle, baselines, the comparison with the accuracy criterion, re-splits in numbers, notes, limits, next steps |
| [settle.py](settle.py) | The analysis the notebook runs: settling passes, signals (those of `scripts/stopping_rules.py`, i.e. the dashboard's), the exact threshold sweep for either criterion, selection on A, test on B, baselines, re-splits. `../wrong_detection/` reads the recordings through it too |
| [run_recordings.py](run_recordings.py) | The split, and the queue of recordings (`scripts/record_trajectories.py --problems`), all done on 2026-11-20 |
| [to_dashboard.py](to_dashboard.py) | Copies the first 32 problems of one recording per task (chunk A0) into `raw_data/` as recordings of their own, which the dashboard shows (2026-11-20, Pablo's request; `--chunk`, `--n`). Every entry is copied unchanged; `meta.json` has a `note` and `sliced_from`. The three copies made that day name the old folder `heldout_stopping/` there, and keep `heldoutA0` in their folder names |
| [splits.json](splits.json) | The split: halves A and B of each evaluation set, from a random permutation with seed 20261119 |
| `data/` | Git-ignored: the 24 recordings, `data/<model>/<half><k>_.../` (11 GB; done 2026-11-20), the signal cache `data/cache/`, `data/queue.log`, and `data/dev/`: the notebook's builder `make_notebook.py` and its text `conclusions.md` (sections `findings` and `notes`; run the builder with `conclusions.md` as its argument, then execute the notebook) and `test_sweep.py`, the check of the sweep against `scripts/stopping_rules.py` and brute force. Not in `raw_data/`, so the dashboard does not show them |

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  experiments_pablo/learned_detection/old/settle_detection/settle_detection.ipynb                     # rerun the report (about 3 min)
.venv/bin/python experiments_pablo/learned_detection/old/settle_detection/data/dev/make_notebook.py \
  experiments_pablo/learned_detection/old/settle_detection/data/dev/conclusions.md                    # rebuild its cells first, if the text changed
.venv/bin/python experiments_pablo/learned_detection/old/settle_detection/data/dev/test_sweep.py      # check the sweep (about 1.5 min)
.venv/bin/python experiments_pablo/learned_detection/old/settle_detection/run_recordings.py           # the recordings' queue and status
```

The first run of the notebook computes the signals of every recording (about 1 min per recording) and caches them in `data/cache/`. The recordings' own `meta.json` files name the old folder in their commands and output paths.
