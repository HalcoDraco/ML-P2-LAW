# experiments_pablo

Pablo's research notes on *when to stop reasoning* in LAW:

- [RESEARCH_PLAN.md](RESEARCH_PLAN.md): where the research stands now: goal, status, objectives, hypotheses, next steps, and the paper's numbers next to ours.
- [RESEARCH_NOTEBOOK.md](RESEARCH_NOTEBOOK.md): an append-only log of every run, result and decision, newest at the bottom.
- [heldout_stopping/](heldout_stopping/): the threshold stopping rule chosen on one half of each task's problems and tested on the other half; the report is [heldout_stopping.ipynb](heldout_stopping/heldout_stopping.ipynb).
- [wrong_detection/](wrong_detection/): whether a threshold on one per-pass signal tells which problems the model gets wrong, constant or time-dependent, fitted on one half and tested on the other; the report is [wrong_detection.ipynb](wrong_detection/wrong_detection.ipynb).

The tools these notes use are shared by the team and live at the repo root: the models, the scripts that run and record them, the recordings and the trajectory dashboard. See the [repo's README](../README.md) to set them up and use them. They were in this folder until 2026-11-19, so older notebook entries name paths inside `experiments_pablo/`.
