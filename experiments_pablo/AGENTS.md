# experiments_pablo/: Pablo's research notes for the LAW project

Pablo's research plan and notebook for the LAW project (*Loopholing All the Way*, arXiv 2610.30068). The project's main objective is to **find out when to stop reasoning in LAW** ([../AGENTS.md](../AGENTS.md#research-objective)). The repo-wide rules in [../AGENTS.md](../AGENTS.md) still apply; this file adds what is specific to Pablo's notes. `CLAUDE.md` here just imports this file.

The experiment setup Pablo uses is shared with the team and lives at the repo root: the models (`models.toml`), the scripts (`scripts/`), the venv, checkpoints and data cache, the recordings (`raw_data/`), the evaluation runs (`runs/`) and the dashboard (`dashboard/`). It was in this folder until 2026-11-19, when Pablo asked to move it to the root. Its procedures are in [../AGENT_DOCUMENTATION.md](../AGENT_DOCUMENTATION.md), its notation and metric definitions in [../NOTATION.md](../NOTATION.md), and its commands in [../AGENTS.md](../AGENTS.md#commands). Paths in Pablo's notes are relative to the repo root.

Pablo also has accounts on two Slurm clusters (SCITAS at EPFL, sciCORE in Basel). **Never submit a job on them without his direct confirmation.** The accounts, limits and rules are in [Pablo's compute clusters](#pablos-compute-clusters), at the end of this file.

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
| `learned_detection/` | Learned detection (2026-11-29, Pablo's request; **planned, not run**). Small classifiers conditioned on the pass (a logistic regression whose coefficients vary in time, shallow boosted trees) read several per-pass signals and predict whether a problem has settled, whether it ends wrong, and whether it is wrong and will not be corrected. Phase 1 uses the halves of `old/settle_detection/` (Pablo's points 1–2, no GPU); Phase 2 goes across $N$ and $T$ (points 3–5, about 5.5 h of GPU, to approve); Phase 3 looks for wrong tokens. `PLAN.md` is the plan to follow, and the report will be `learned_detection.ipynb`. The two threshold studies below moved into its `old/` the same day | yes, except its `data/` and `dev/` |
| `learned_detection/old/settle_detection/` | Settle detection (2026-11-24, Pablo's request): a constant threshold on one signal, chosen on half A of each task's evaluation set to stop every problem (or 95%) only once its correctness has settled, at the fewest NFE, and tested on half B. Report `settle_detection.ipynb`, analysis `settle.py`, split `splits.json`, queue `run_recordings.py`; its README says how to run it. Until 2026-11-24 it was `heldout_stopping/`, the held-out test of 2026-11-19 with the accuracy criterion (report `heldout_stopping.ipynb`, analysis `heldout.py`; in git history); until 2026-11-29, `experiments_pablo/settle_detection/` | yes, except its `data/` (recordings, about 11 GB, and the signal cache; not in `raw_data/`, so not in the dashboard) |
| `learned_detection/old/wrong_detection/` | Detecting wrong answers from one per-pass signal (2026-11-20): report `wrong_detection.ipynb`, analysis `detect.py`. Thresholds constant, per pass or a 2-parameter schedule, fitted on half A of `../settle_detection/` and tested on half B; it reads that study's `data/` and records nothing. Its README says how to run it. Until 2026-11-29, `experiments_pablo/wrong_detection/` | yes, except its `dev/` (the notebook's builder and its text) |
| `long_refinement/` | Does further refinement change the correctness? (2026-11-23, Pablo's request): 16 problems per task at $N = 2048$ with three time schedules, the lab's grid (`--time lab`), a full run of context-length steps then $t = 0$ (`lab<M>-const0`; until 2026-11-24 $t = 1$, deleted), and $t = 1$ throughout (`const1`). Queue `run_recordings.py`; the recordings are in `raw_data/`, so in the dashboard | yes, except `queue.log` |
| `config_sweep/` | Does LAW's sampling stay in its training distribution? (2026-11-29, Pablo's request; **done 2026-11-30**; Sudoku and Maze only, on this machine). Q1: does $f_\theta$ map the sampler's state and training's corrupted answer to the same distribution at the same $t$? E1 (64 runs) runs training first passes beside the sampler's passes (8 problems × 2 replicas, `sudoku-hard` and `maze-hard` × 4 temperatures × 4 $N$ × 2 seeds) and compares the outputs by distribution and vector distances against within-side baselines. Q2 (H16): what does $t$ tell the model? E2 (8 runs) gives fixed inputs every time $t'$; E3 (24 runs) tries three other clocks. Results: Sudoku leaves the training distribution from pass 2 to about a quarter of the run, ahead of its clock; Maze stays close; $t$ is nearly ignored for the sampler's own states; no clock beats the lab's. Report `config_sweep.ipynb`, `README.md` (commands, results), `PLAN.md` | yes, except its `data/` (recordings, about 2.4 GB, outside `raw_data/`; the report's builder in `data/dev/`) and `figures/` |

## Rules for Pablo's notes

- **Record every run** in RESEARCH_NOTEBOOK.md: what was started, then the result. Update the plan's status, results table and hypotheses when a result arrives.
- **Notebook entries before 2026-11-19 use the old paths**, inside this folder: `experiments_pablo/scripts/...`, and `raw_data/...`, `runs/...`, `dashboard/...` meaning `experiments_pablo/raw_data/...` and so on. The same files are now at the repo root. Never edit those entries; the entry of 2026-11-19 gives the mapping.
- **Entries before 2026-11-24 name the held-out study `experiments_pablo/heldout_stopping/`**, now `experiments_pablo/learned_detection/old/settle_detection/`: `heldout.py` is `settle.py`, and `heldout_stopping.ipynb` was replaced by `settle_detection.ipynb` (the old report is in git history). The recordings, the split and the signal cache moved unchanged; the recordings' own `meta.json` files and the three dashboard copies `raw_data/*/..._heldoutA0_...` keep the old path. Until that day the dashboard's stopping rules and `scripts/stopping_rules.py` chose thresholds by the accuracy they kept (the "no-loss" threshold); since then, by settling.
- **Entries before 2026-11-29 18:15 name the two threshold studies `experiments_pablo/settle_detection/` and `experiments_pablo/wrong_detection/`**, now `experiments_pablo/learned_detection/old/settle_detection/` and `experiments_pablo/learned_detection/old/wrong_detection/`. They moved with their `data/` and `dev/`; only the paths in their code, their builders and their notebooks' setup cells changed (notebook 2026-11-29 18:16). The recordings' `meta.json` files and the three dashboard copies `raw_data/*/..._heldoutA0_...` keep the paths of their day.

## Pablo's compute clusters

Pablo has accounts on two Slurm clusters, noted here on 2026-11-29. **They are his own accounts:** this section applies only when you work for Pablo, not to his teammates. Nothing is set up on them yet, and [../AGENT_DOCUMENTATION.md](../AGENT_DOCUMENTATION.md) has no cluster procedure. When one is written, the steps any teammate could follow go there; the accounts, limits and rules below stay here.

### Rules (Pablo's, 2026-11-29)

- **Never submit a Slurm job without Pablo's direct confirmation**, on either cluster. This covers `sbatch`, `srun`, `salloc`, `Sinteract`, job arrays, and debug or test jobs too. Ask before each job (or each set of jobs shown to him together), saying what it runs, and its cluster, account, partition, QOS, GPUs and wall time, plus its estimated cost on sciCORE. An approval covers only the jobs it was given for. Read-only queries about his own account and jobs (`sinfo`, `squeue -u $USER`, `sacct`, `sacctmgr show assoc where user=$USER`) are not jobs.
- **Work only from the repo's folder**, the clone of `ML-P2-LAW` on that cluster (its path is to be recorded here when it exists). Create, edit or delete nothing outside it: no dotfiles in the home directory (`~/.bashrc`, `~/.condarc`, `~/.config/`), no conda environments or module defaults, no other projects, no shared or group folders.
- **Caches go inside the repo**, as they do locally. Our scripts already set `HF_HOME`, `PYTHONPYCACHEPREFIX`, `CKPT_PATH`, `CACHE_DIR` and `OUTPUT_DIR`. `scripts/setup_env.sh` does not redirect uv, which by default writes to `~/.cache/uv` and keeps its Pythons in `~/.local/share/uv/python`. Point `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR` and `MPLCONFIGDIR` into the repo's `.cache/` first. A tool installed there (uv itself, if no module provides it) also goes inside the repo, and its installer must not edit the shell profile.
- **Touch nothing beyond the project.** Cancel or change only the jobs this project submitted. Never touch other users' jobs, and never use an account or QOS that is not listed below.
- **Record every cluster job** in the notebook like any run: cluster, account, partition, QOS, job ID, GPUs, the wall time used (`sacct -j <id> --format=JobID,Elapsed,AllocTRES`), and on sciCORE its cost.
- **One machine per comparison.** Results from another GPU will not be bit-identical to the RTX 2060's (other kernels, and on the A100 possibly real flash-attn). Recordings that a study pairs or compares should come from one machine. Each recording's `meta.json` names its GPU (`gpu`).

### SCITAS (EPFL): Jed and Izar

User `pgonzale`; login nodes `jed.hpc.epfl.ch` and `izar.hpc.epfl.ch`. Docs: <https://scitas-doc.epfl.ch/supercomputers/jed/>, <https://scitas-doc.epfl.ch/supercomputers/izar/>. The accounts, QOS and limits in the table come from Pablo's `sacctmgr show assoc where user=$USER` on each cluster (2026-11-29).

| | Jed: the CPU cluster | Izar: the GPU cluster |
|---|---|---|
| Account | **`cs-433` only.** Pablo also has `master` on Jed: never use it | `master`, his only one |
| QOS | `academic`, his only one (the default) | `build`, `debug`, `long` and more (default `normal`); `sacctmgr` truncated the list, `sacctmgr show assoc where user=$USER format=account,qos%80` shows it all. **Use `debug` whenever the job fits in it** |
| His limits | 8 nodes per job, 1 day of wall time (with `cs-433`) | 72 nodes per job, 3 days of wall time |
| Hardware | CPUs only | V100 GPUs, below |

**Izar**, according to the SCITAS docs (read through search results on 2026-11-29, since the docs server's certificate chain did not verify here):
- Hardware: partition `gpu` (the default) has nodes `i01`–`i70` with 2 × V100 PCIe 32 GB each, Xeon Gold 6230 CPUs, and 196 or 384 GB of RAM. Partition `gpu-xl` has 2 nodes with 4 × V100 SXM2 32 GB each.
- `debug` QOS: 1 h of wall time, at most 2 GPUs, one debug job at a time, high priority.
- The V100 (Volta, sm_70) has no bf16 tensor cores, and FlashAttention 2 does not support it. The lab's models therefore run there as they do on the RTX 2060, with the pure-PyTorch `flash_attn` stand-in and emulated bf16, but with 32 GB of memory per GPU. The speed has not been measured.
- The SCITAS overview listed Izar's end of life as 2026-07. Pablo's account still worked on 2026-11-29.

### sciCORE (University of Basel)

- **CPUs and the A100 GPUs only.** The allowed GPU partitions are `a100` (4 × A100 40 GB per node), `a100-fast` (one such node, jobs up to 6 h) and `a100-80g` (4 × A100 80 GB per node). **Never `h200`, and never any H100 or H200**, nor the other GPU partitions (`titan`, `rtx4090`, `l40s`). The CPU partitions are `scicore` (the default), `scicore-fast`, `highmem` and `bigmem`.
- **Budget: Pablo's team has a cap of 100 CHF of compute**, shared by the team, so every job uses money the teammates could have spent. sciCORE's batch-computing page gives no price per GPU-hour or CPU-hour. Get the rate from Pablo before the first job, put each job's estimated cost in the request for confirmation, and keep a running total in the notebook.
- **A GPU job names a partition, a GPU QoS and the GPU count**, e.g. `--partition=a100 --qos=a100-6hours --gres=gpu:1`. The A100 QoS are `a100-30min`, `a100-6hours`, `a100-1day` and `a100-1week`; `a100-fast` accepts only the first two. The docs advise against listing `a100-80g` together with `a100` or `a100-fast`. The CPU QoS are `30min`, `6hours`, `1day`, `1week` and `2weeks`, and GPU jobs cannot use them. Source: <https://docs.scicore.unibas.ch/HPC%20Cluster/batchcomputing/> (2026-11-29).
- Account name and login: not recorded yet.
- The A100 (Ampere, sm_80) has bf16 tensor cores and supports FlashAttention 2, so the lab's code could run there the way the lab ran it. That would need flash-attn installed, which `env/requirements.txt` leaves out, and would make the results differ from the stand-in's (see "One machine per comparison").
