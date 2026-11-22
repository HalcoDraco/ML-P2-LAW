# Held-out stopping thresholds

Does a constant threshold on one per-problem signal, chosen on one half of a task's evaluation set, keep LAW's accuracy on the other half, and at what NFE? Pablo's protocol of 2026-11-19, for GSM8K ($N = 256$), hard Sudoku and Maze-Hard ($N = 512$). The report, with its conclusions, is [heldout_stopping.ipynb](heldout_stopping.ipynb): the thresholds chosen on one half keep the other half's accuracy within about one problem.

| File | What |
|---|---|
| [heldout_stopping.ipynb](heldout_stopping.ipynb) | The report. First the findings, with their results table, and three figures: accuracy against cost on A and B, where the rule stops, and random re-splits. Then the experiment details: data, rule and selection, the full result on B, the runners-up on A, baselines, re-splits in numbers, notes, limits, next steps |
| [heldout.py](heldout.py) | The analysis the notebook runs: signals (those of `scripts/stopping_rules.py`, i.e. the dashboard's), the exact threshold sweep, selection on A, test on B, baselines, re-splits |
| [run_recordings.py](run_recordings.py) | The split, and the queue of recordings (`scripts/record_trajectories.py --problems`) |
| [to_dashboard.py](to_dashboard.py) | Copies the first 32 problems of one recording per task (chunk A0) into `raw_data/` as recordings of their own, which the dashboard shows (2026-11-20, Pablo's request; `--chunk`, `--n`). Every entry is copied unchanged; `meta.json` has a `note` and `sliced_from` |
| [splits.json](splits.json) | The split: halves A and B of each evaluation set, from a random permutation with seed 20261119 |
| `data/` | Git-ignored: the 24 recordings, `data/<model>/<half><k>_.../` (11 GB; done 2026-11-20), the signal cache `data/cache/`, `data/queue.log`, and `data/dev/`: the notebook's builder `make_notebook.py` and its text `conclusions.md` (sections `findings` and `notes`; run the builder with `conclusions.md` as its argument, then execute the notebook) and `test_sweep.py`, the check of the sweep against `scripts/stopping_rules.py`. Not in `raw_data/`, so the dashboard does not show them |

```bash
.venv/bin/python experiments_pablo/heldout_stopping/run_recordings.py           # queue and status
.venv/bin/python experiments_pablo/heldout_stopping/run_recordings.py --run     # record what is missing (resumes)
touch experiments_pablo/heldout_stopping/data/STOP                              # stop after the current recording
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  experiments_pablo/heldout_stopping/heldout_stopping.ipynb                     # rerun the report (a few min)
```

The first run of the notebook computes the signals of every recording (about 1 min per recording) and caches them in `data/cache/`.
