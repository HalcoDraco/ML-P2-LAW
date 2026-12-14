# experiments_pablo

Pablo's research notes on *when to stop reasoning* in LAW:

- [RESEARCH_PLAN.md](RESEARCH_PLAN.md): where the research stands now: goal, status, objectives, hypotheses, next steps, and the paper's numbers next to ours.
- [RESEARCH_NOTEBOOK.md](RESEARCH_NOTEBOOK.md): an append-only log of every run, result and decision, newest at the bottom.
- [Adaptive stopping](settled_wrong_detection/AGENTS.md) studies when to stop a run, when it is wrong for good, and when resetting it helps. [Design](settled_wrong_detection/SKETCH.md) · [Report](settled_wrong_detection/paper/main.pdf)
- [config_sweep/](config_sweep/): does LAW's sampling stay in its training distribution? Does the network map its own state and the training noise to the same outputs, and what does the time $t$ tell it for each? A sweep over task (Sudoku, Maze), temperature, number of steps and seed, done on 2026-11-30: on Sudoku the sampler leaves the training distribution in its first passes, ahead of its clock, and $t$ is nearly ignored for its own states. The report is [config_sweep.ipynb](config_sweep/config_sweep.ipynb), the summary [README.md](config_sweep/README.md).

Pablo's accounts on the SCITAS and sciCORE clusters, and the rules for using them, are at the end of [AGENTS.md](AGENTS.md#pablos-compute-clusters). They apply only to Pablo. How to work on sciCORE is in the repo's [AGENT_DOCUMENTATION.md §10](../AGENT_DOCUMENTATION.md#10-scicore-the-a100-cluster-of-the-university-of-basel).

The tools these notes use are shared by the team and live at the repo root: the models, the scripts that run and record them, the recordings and the trajectory dashboard. See the [repo's README](../README.md) to set them up and use them. They were in this folder until 2026-11-19, so older notebook entries name paths inside `experiments_pablo/`.
