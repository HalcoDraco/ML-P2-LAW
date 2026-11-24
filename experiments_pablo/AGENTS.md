# experiments_pablo/: Pablo's research notes for the LAW project

Pablo's research plan and notebook for the LAW project (*Loopholing All the Way*, arXiv 2610.30068). The project's main objective is to **find out when to stop reasoning in LAW** ([../AGENTS.md](../AGENTS.md#research-objective)). The repo-wide rules in [../AGENTS.md](../AGENTS.md) still apply; this file adds what is specific to Pablo's notes. `CLAUDE.md` here just imports this file.

The experiment setup Pablo uses is shared with the team and lives at the repo root: the models (`models.toml`), the scripts (`scripts/`), the venv, checkpoints and data cache, the recordings (`raw_data/`), the evaluation runs (`runs/`) and the dashboard (`dashboard/`). It was in this folder until 2026-11-19, when Pablo asked to move it to the root. Its procedures are in [../AGENT_DOCUMENTATION.md](../AGENT_DOCUMENTATION.md), its notation and metric definitions in [../NOTATION.md](../NOTATION.md), and its commands in [../AGENTS.md](../AGENTS.md#commands). Paths in Pablo's notes are relative to the repo root.

## Start here: which file to read, and when

| File | What it holds | Read it when | Update it when |
|---|---|---|---|
| [RESEARCH_PLAN.md](RESEARCH_PLAN.md) | Current state: goal, status, objectives, hypotheses, next steps, reference numbers. Edited in place; it is not a log. | **First thing every session**, at least its index and "Current status". | Status, an objective, a hypothesis or the next steps change. |
| [RESEARCH_NOTEBOOK.md](RESEARCH_NOTEBOOK.md) | Append-only, timestamped log of events: one 1–4 sentence paragraph per event, **newest at the bottom**. | To know what happened recently: `tail -n 30 experiments_pablo/RESEARCH_NOTEBOOK.md`. Search it (`grep`) for the history of a run or decision. | After every relevant event (run started or finished, result, problem found or fixed, decision). Append only, never edit past entries. |
| [../AGENT_DOCUMENTATION.md](../AGENT_DOCUMENTATION.md) | Procedures of the shared setup: environment, downloading checkpoints, running evaluations, recording per-step trajectories, reading results and `raw_data/`, the dashboard, local patches, troubleshooting. | Before you set up, download, run or debug anything. Its index tells you which section you need. | You establish a new procedure, or an existing one changes. |
| [../NOTATION.md](../NOTATION.md) | Pablo's notation ($z$, $E$, $f_\theta$, $h$, $g$, $T$, $\hat p$, $c$) mapped to the paper's and the code's; the LAW sampling procedure; the definitions of the trajectory metrics. | Before writing math about LAW (use this notation, in LaTeX), and before computing or plotting anything from `raw_data/`. | A definition, the notation or the stored quantities change. |

## Folder layout

| Path | What | In git? |
|---|---|---|
| `AGENTS.md`, `CLAUDE.md` | This file; `CLAUDE.md` imports it | yes |
| `README.md` | Short pointer for humans | yes |
| `RESEARCH_PLAN.md`, `RESEARCH_NOTEBOOK.md` | Pablo's plan and notebook | yes |
| `settle_detection/` | Settle detection (2026-11-24, Pablo's request): a constant threshold on one signal, chosen on half A of each task's evaluation set to stop every problem (or 95%) only once its correctness has settled, at the fewest NFE, and tested on half B. Report `settle_detection.ipynb`, analysis `settle.py`, split `splits.json`, queue `run_recordings.py`; its README says how to run it. Until 2026-11-24 it was `heldout_stopping/`, the held-out test of 2026-11-19 with the accuracy criterion (report `heldout_stopping.ipynb`, analysis `heldout.py`; in git history) | yes, except its `data/` (recordings, about 11 GB, and the signal cache; not in `raw_data/`, so not in the dashboard) |
| `long_refinement/` | Does further refinement change the correctness? (2026-11-23, Pablo's request): 16 problems per task at $N = 2048$ with three time schedules, the lab's grid (`--time lab`), a full run of context-length steps then $t = 0$ (`lab<M>-const0`; until 2026-11-24 $t = 1$, deleted), and $t = 1$ throughout (`const1`). Queue `run_recordings.py`; the recordings are in `raw_data/`, so in the dashboard | yes, except `queue.log` |
| `wrong_detection/` | Detecting wrong answers from one per-pass signal (2026-11-20): report `wrong_detection.ipynb`, analysis `detect.py`. Thresholds constant, per pass or a 2-parameter schedule, fitted on half A of `settle_detection/` and tested on half B; it reads that study's `data/` and records nothing. Its README says how to run it | yes, except its `dev/` (the notebook's builder and its text) |

## Rules for Pablo's notes

- **Record every run** in RESEARCH_NOTEBOOK.md: what was started, then the result. Update the plan's status, results table and hypotheses when a result arrives.
- **Notebook entries before 2026-11-19 use the old paths**, inside this folder: `experiments_pablo/scripts/...`, and `raw_data/...`, `runs/...`, `dashboard/...` meaning `experiments_pablo/raw_data/...` and so on. The same files are now at the repo root. Never edit those entries; the entry of 2026-11-19 gives the mapping.
- **Entries before 2026-11-24 name the held-out study `experiments_pablo/heldout_stopping/`**, now `experiments_pablo/settle_detection/`: `heldout.py` is `settle.py`, and `heldout_stopping.ipynb` was replaced by `settle_detection.ipynb` (the old report is in git history). The recordings, the split and the signal cache moved unchanged; the recordings' own `meta.json` files and the three dashboard copies `raw_data/*/..._heldoutA0_...` keep the old path. Until that day the dashboard's stopping rules and `scripts/stopping_rules.py` chose thresholds by the accuracy they kept (the "no-loss" threshold); since then, by settling.
