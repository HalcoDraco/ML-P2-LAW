# experiments_pablo

Pablo's research notes on *when to stop reasoning* in LAW:

- [RESEARCH_PLAN.md](RESEARCH_PLAN.md): where the research stands now: goal, status, objectives, hypotheses, next steps, and the paper's numbers next to ours.
- [RESEARCH_NOTEBOOK.md](RESEARCH_NOTEBOOK.md): an append-only log of every run, result and decision, newest at the bottom.
- [learned_detection/](learned_detection/): has a problem settled, and is it wrong for good? Small classifiers that read several per-pass signals and the pass; planned on 2026-11-29, **Phase 1 done on 2026-11-30** on sciCORE's A100s (report [learned_detection.ipynb](learned_detection/learned_detection.ipynb): the learned stopping rules beat the one-signal thresholds; "ends wrong" improves only on Maze). Phase 2 is recorded and waits for Pablo. The plan is [PLAN.md](learned_detection/PLAN.md), the files are in [README.md](learned_detection/README.md). Its `old/` holds the two threshold studies it builds on (in this folder until 2026-11-29):
  - [settle_detection/](learned_detection/old/settle_detection/): a threshold that stops each problem only once its correctness has settled, chosen on one half of each task's problems and tested on the other half; the report is [settle_detection.ipynb](learned_detection/old/settle_detection/settle_detection.ipynb). Until 2026-11-24 it was `heldout_stopping/`, with the accuracy criterion.
  - [wrong_detection/](learned_detection/old/wrong_detection/): whether a threshold on one per-pass signal tells which problems the model gets wrong, constant or time-dependent, fitted on one half and tested on the other; the report is [wrong_detection.ipynb](learned_detection/old/wrong_detection/wrong_detection.ipynb).
- [config_sweep/](config_sweep/): does LAW's sampling stay in its training distribution? Does the network map its own state and the training noise to the same outputs, and what does the time $t$ tell it for each? A sweep over task, temperature, number of steps and seed; planned on 2026-11-29, not run yet. The plan is [PLAN.md](config_sweep/PLAN.md).

Pablo's accounts on the SCITAS and sciCORE clusters, and the rules for using them, are at the end of [AGENTS.md](AGENTS.md#pablos-compute-clusters). They apply only to Pablo. How to work on sciCORE is in the repo's [AGENT_DOCUMENTATION.md §10](../AGENT_DOCUMENTATION.md#10-scicore-the-a100-cluster-of-the-university-of-basel).

The tools these notes use are shared by the team and live at the repo root: the models, the scripts that run and record them, the recordings and the trajectory dashboard. See the [repo's README](../README.md) to set them up and use them. They were in this folder until 2026-11-19, so older notebook entries name paths inside `experiments_pablo/`.
