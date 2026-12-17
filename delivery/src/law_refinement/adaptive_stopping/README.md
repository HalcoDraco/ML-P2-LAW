# Adaptive stopping: settled detection and restarts of doomed runs

LAW refines its answer for a fixed number of passes $N$. At each pass $s$, this study predicts whether the current answer is **done** (correct: return it now), **doomed** (wrong now and at $N$: restart the run) or **on its way** (wrong now, correct at $N$: continue). The predictors read only the model itself: its prediction $\hat p_s$, the hidden states of $f_\theta$ and the clock, never a verifier or the answer key. Every choice is made on recorded runs of split A, and split B is used once, as the test set.

Report: Methods "Adaptive stopping models"; Results "Settled detection: saving passes", "Stopping done runs and restarting doomed runs" and "Adaptive inference across checkpoints"; the adaptive-stopping appendix (tables of inputs, routes, heads, per-slot models, rules and cutoffs). Vocabulary: a *run* is one problem at one setting $(N, T)$ from one initial noise $z$; a *slot* $\ell$ is one answer position; a *recording* is one chunk of problems at one setting.

## Labels and heads

With the argmax-decoded answer at every pass of a recorded run, $W_s=1$ if it is wrong at pass $s$ and $F=1$ if it is wrong at $N$ ($W$ stands for $W_s=1$):

| | $F=0$: right at $N$ | $F=1$: wrong at $N$ |
|---|---|---|
| $W=0$: right at $s$ | *done*, can stop | *done*, can stop |
| $W=1$: wrong at $s$ | *on its way*, continue | *doomed*, can stop or restart |

| Head | Predicts from the inputs $x_s$ | Name in the code |
|---|---|---|
| $W$ | $p(W)=p(W{=}1\mid x_s)$ | `W` |
| $F$ | $p(F)=p(F{=}1\mid x_s)$ | `F` |
| $F\mid W$ | $p(F\mid W)=p(F{=}1\mid x_s, W{=}1)$, fitted on the rows with $W=1$ only | `F_given_W` |
| 3 cases | $p(\text{done})$, $p(\text{doomed})$, $p(\text{on its way})$, multi-class | `cases`: right now / wrong now and ends wrong / wrong now and ends right |

Rows are each run's **pass grid**: every pass up to 8, then 4 log-spaced passes per doubling, plus $N$ (`features.pass_grid`). Each run weighs 1 in total.

## Inputs and routes

Inputs at pass $s$, computed at every answer slot $\ell$, then pooled over the slots:

| Input | At each slot $\ell$ | Pooled over slots | Size |
|---|---|---|---|
| Signals | 8 signals of $\hat p_s^\ell$: entropy, log-gap and margin of the top two tokens, top-1 surprisal, JS and TV from $\hat p_{s-1}^\ell$, top-1 token changed, entropy before the temperature | mean, max, min, two quantiles, two fractions | 28 |
| Answer history | the argmax answer, pass after pass | changes, passes since the last change, distinct answers and entropy trend over the last passes | 10 |
| Clock | $\ln s$, $t_s$, $\ln N$, $\ln T$ | | 4 |
| Route A: hidden states | $\mathrm{LN}(h^{(k)\ell})$, the output of each block $k$ of $f_\theta$ | mean, max, min per block, then over the blocks | $9\times d$ |
| Route B: per-slot model | 4 logits: will the top-1 token change within 1, 4 or 16 passes, or before $N$? | mean, max, min | 12 |

- Signals, history and clock are the code's "42 signals" ([features.py](features.py)). $d=512, 256, 768$ and $K=8, 8, 12$ blocks for Sudoku, Maze, GSM8K.
- **Per-slot model, Route B+s** ([p2_route_b.py](p2_route_b.py)): one linear layer on a learned softmax mix of the normalized block outputs, the clock and the slot's 8 signals. Log-loss, AdamW, early stopping and a weight decay ($10^{-4}$, 0.1, 1 or 10) chosen on 20% of the training problems. Trained on block outputs sampled at 4 grid passes per run (stage 3). One model per fold of A gives the features of that held-out fold; one model on all of A gives B's.
- Route A's vectors and Route B's features exist only while sampling, so the recorder computes them: [hidden_states.py](hidden_states.py), used by the modes `--route-a`, `--sample-hidden` and `--p2-route-b` of the shared recorder [record_trajectories.py](../common/record_trajectories.py).

**Routes.** Ten, each reading the clock and fitting all four heads ([p2_heads.py](p2_heads.py), [p2_models.py](p2_models.py)):

| Route | Model | Reads | Complexity options |
|---|---|---|---|
| Signals | boosted tree (LightGBM) | the signals | 2 or 4 leaves × ≥ 400 or 1,600 rows per leaf × L2 1 or 10; 25–400 trees |
| Route A with PCA | logistic regression | 3 or 5 principal components of each of the 9 vectors | components × $C=0.01, 0.1, 1$ |
| Full-vector Route A | logistic regression | the 9 vectors ($9d$ inputs) | $C=10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}$ |
| Route B+s | logistic regression | Route B's 12 features | $C=0.01, 0.1, 1$ |
| Combined A, Combined B+s | boosted tree | the signals and the logits for $W$, $F$, $F\mid W$ of Route A with PCA or of Route B+s | as Signals |
| Recurrent · Signals, Route A with PCA, Full-vector Route A, Route B+s | GRU, one layer | that route's logits for $W$, $F$, $F\mid W$, pass after pass | 4 or 8 units × weight decay $10^{-3}$, $10^{-2}$ |

- **Losses:** log-loss, or focal loss ($\gamma=2$) whose outputs are mapped back to probabilities, $q_j\propto 1/|\phi'(p_j)|$ with $\phi(p)=-(1-p)^\gamma\ln p$, so that log-loss compares every configuration.
- **Configurations:** 10 routes × 2 losses = 20 per head and task, so 80 per task and 240 in all.
- **Complexity** (stage 13): each configuration keeps the simplest option within one standard error of the best mean held-out log-loss over A's 5 folds, then is refit on all of A (stage 14).
- **Stacking:** Combined and Recurrent read cross-fitted logits, from route fits that never saw the fold scored.
- **Heads of the restart rules** (stage 14): per task and head, the configuration with the lowest mean cross-validated log-loss among its 20.
- **Heads of settled detection:** per rule, the combination of configurations (400 for Chain and OR, 20 for 3 cases) with the largest *area above 95%* cross-validated over A's 5 folds (cutoffs chosen on 4 folds, replayed on the fifth).

## Rules and cutoffs

### Settled detection: stop once correctness will not change ([settled_detection.py](settled_detection.py))

| Rule | Stops at the first grid pass where | Heads |
|---|---|---|
| Chain | $p(W)\,\bigl(1-p(F\mid W)\bigr)<c$ | $W$, $F\mid W$ |
| 3 cases | $p(\text{on its way})<c$ | 3 cases |
| OR | $p(W)<c_1$, or $p(W)\,p(F)>c_2$ | $W$, $F$ |

- A stop returns the argmax answer of that pass. A run that never stops returns its answer at $N$.
- **Measures:** *passes saved* (share of $\sum N$), *accuracy preserved* (correct answers at the stops over correct answers at $N$), and the *area above 95%*, the passes saved averaged over 95–100% accuracy preserved.
- **Cutoffs:** for each target share of A's correct answers (100, 99, 98 and 95% in the tables, every share in the curves), the cutoffs that save the most passes on A while keeping the target, one set for all settings of a task. The search is exact (every cutoff, every pair for OR).
- **Baselines** ([baseline_rules.py](baseline_rules.py)): *fixed truncation* (every run stops at one grid pass), *one signal across settings* and *one signal per setting* (a cutoff per flag on one of 15 pooled signals), and the *oracle*, which knows every pass's correctness.

### Restarting doomed runs: done, doomed or continue ([reset_policies.py](reset_policies.py))

The code calls a restart a *reset*.

| Rule | Done | Doomed |
|---|---|---|
| AND | $p(W)<\tau_W$ | $p(W)>\tau_D$ and $p(F)>\tau_D$ |
| Product | $p(W)<\tau_W$ | $p(W)\,p(F)>\theta$ |
| Chain | $p(W)<\tau_W$ | $p(W)\,p(F\mid W)>\theta$ |
| 3 cases | $p(\text{done})>1-\tau_W$ | $p(\text{doomed})>\theta$ |

- The first flag on the pass grid decides, and done wins a tie. *Done* returns the current answer. *Doomed* restarts the run as a *fresh run*: new noise $z$, $t=1$, same problem, $N$ and $T$. A run with no flag keeps its answer at $N$, and a doomed flag at pass $N$ also restarts.
- **Policy $k$** ($k=1,\dots,5$): at most $k$ restarts. After the $k$-th, doomed flags are ignored and done may still stop. *Passes taken* counts every pass of every attempt, as a share of the full runs' $\sum N$.
- **References:** the *full run*; *done alone* (doomed ignored); *stop at either flag* (doomed also stops and keeps the answer); *policy 1 (full run)* (one restart, whose fresh run makes its $N$ passes with no flag).
- **Fresh runs:** 5 recorded for each run of A and B. A restart takes them in turn, and every outcome is averaged over the 5 starting fresh runs.
- **Cutoffs**, chosen on A per task, rule and policy, one pair for all settings, on a grid of 256 quantiles of each score's running maximum on A plus never and always. *Most accurate* ([reset_best_accuracy.py](reset_best_accuracy.py)): the highest accuracy on A, ties going to the fewest passes and then the strictest pair (the report's main restart results). *Frontier* ([reset_frontier.py](reset_frontier.py)): for every accuracy on A, the pair with the fewest passes on A. On A, every run (fresh runs included) is scored by heads fitted without its fold.
- **Stage 15's per-action cutoffs** ([p2_cutoffs.py](p2_cutoffs.py)), frozen before B is read: done alone saves the most passes with at most $\lfloor P/100\rfloor$ runs stopped while on its way in every setting of $P$ runs. Then, with done fixed, doomed saves the most passes with at most $\lfloor P/10\rfloor$ runs flagged while done or on its way. They freeze each rule's heads and are the reference point of the replay cross-checks.

Intervals throughout are 95% bootstrap intervals over 2,000 resamples of B's problems, where a problem's runs in every setting move together.

## Data

| Task | Problems per split (A and B each) | Pool | Settings $(N, T)$ | Runs per split |
|---|---|---|---|---|
| Sudoku | 1,000: chunks of 250 (0–3) | the lab's 2,000 hard validation puzzles | $N=32, 64, 128, 256, 512$ at $T=1$; $T=0.1, 0.5, 2$ at $N=32$ and 128 (11) | 11,000 |
| Maze | 500: chunks of 125 (0–3) | the lab's 1,000 Maze-Hard 20×20 evaluation mazes | the same 11 | 5,500 |
| GSM8K | 128: chunks of 64 (0–1) | the GSM8K test set | $N=64, 128, 256$ at $T=0.1$; $T=0.3, 1$ at $N=64$ (5) | 640 |

- 17,140 runs per split and 34,280 in all, each with 5 fresh runs (171,400).
- [splits.json](../../../data/adaptive_stopping/splits.json) fixes the A/B split of each task. **A** is used for training, cross-validation and every choice; **B** only for the final test.
- **Folds:** 5 folds of A's problems, stratified by $F$ at the base setting ($N=512$, $T=1$ for Sudoku and Maze; $N=256$, $T=0.1$ for GSM8K). A problem keeps its fold in every setting and stage.
- **Seeds:** chunk $k$ is recorded with seed $100+k$ in A and $200+k$ in B. Fresh run $r=1,\dots,5$ uses $100(r+4)+k$ in A and $1000+100r+k$ in B.
- **Checkpoints:** the team's `sudoku-persistent-8-injection`, `maze-persistent-8` and `gsm8k-correction` ([configs/models.toml](../../../configs/models.toml)). All recordings come from one GPU model, an NVIDIA A100-SXM4-40GB.

## Stages

Each stage is one or more Slurm jobs running `scripts/adaptive_stopping/job.sh <command>`, that is `python -m law_refinement.adaptive_stopping.pipeline.<command>` from the repository root, in the cluster's environment (some stages read Slurm's variables, such as `SLURM_CPUS_PER_TASK`). Outputs go under `output_dir` of [configs/adaptive_stopping.toml](../../../configs/adaptive_stopping.toml), by default `outputs/adaptive_stopping/team_checkpoints/` (not in git). Stages are numbered as in the original study, so the numbers start at 3 and jump to 11.

| Stage | What it does | Command | Writes | Runs on |
|---|---|---|---|---|
| Check | each checkpoint against its reference model: sha256, state-dict layout, model and algorithm settings, sampling script, EMA weights | `check_models` | `compatibility.json` | CPU |
| 3. First recordings | 32 recordings of A (Sudoku and Maze chunk 0 at 11 settings, GSM8K chunks 0–1 at 5): signals, correctness at every pass, Route A's vectors, block outputs sampled at 4 grid passes per run | `sample first` | `recordings/` | 8 A100 jobs |
| 11. Per-slot models | folds of A; Route B+s models per task (5 fold fits, 1 on all of A); plan of the fresh runs | `slots` | `route_b_models/`, `p2/route_b_models/`, `p2/resets/selection.json` | 1 A100 |
| 12. Recordings | replays the 32 with the per-slot models applied (trajectories must match bit for bit) and records the other 164: 196 recordings, 34,280 runs; then checks them | `sample originals`, then `recordings originals` | `p2/replays/`, `p2/recordings/`, `p2/stage12_verification.json` | 12 A100 jobs, then CPU |
| 12. Fresh runs | 5 fresh runs of every run of A and B (980 recordings, 171,400 runs); then checks them | `sample fresh`, then `recordings fresh` and `recordings one` | `p2/resets_a/`, `p2/reset_frontier/recordings/` | 20 A100 jobs, then CPU |
| 13. Model complexity | 5-fold CV on A of the 80 configurations per task over their options; the one-SE choice; out-of-fold outputs | `heads cv <task>`, after `heads full sudoku` (one job per fold) and `heads base sudoku` for Sudoku | `p2/folds.json`, `p2/stage13/<task>/` | CPU |
| 14. Refits | each configuration refit on all of A; the best configuration per head | `heads refit <task>` | `p2/stage14/<task>/` | CPU |
| 15. Cutoffs on A | the restart rules' heads and per-action cutoffs, frozen before B is read | `evaluate freeze` | `p2/stage15/` | CPU |
| 16. Test scores on B | all 80 configurations per task, scored once on B | `evaluate score <task>` | `p2/stage16/` | CPU |
| Settled detection | heads by cross-validated area on A, cutoffs per target, baselines | `evaluate settled` | `p2/settled_detection/` | CPU |
| Restart policies | fold refits of the chosen heads (A's fresh runs scored out of fold); every cutoff pair replayed on A and B; frontier and most accurate cutoffs, cross-checked at stage 15's cutoffs | `heads folds <task>`, `evaluate tables <task>`, then `evaluate results` | `p2/reset_frontier/`, `p2/resets/`, `p2/reset_best_accuracy/` | CPU |
| Reports | executes a notebook; its result paragraphs come from `summaries.py` | `reports <notebook>` | `notebooks/adaptive_stopping/` | CPU |
| Audit | cross-checks counts, checkpoints, GPU model and notebooks | `audit` | `verified.json` | CPU |
| Figures | exports the figure data (`--export`), draws the report's figures and tables | `figures [--export]` | `results/adaptive_stopping/` | CPU |

## How to run

**Locally** (CPU, no checkpoint, no recordings), after the installation in the repository README:

```bash
.venv/bin/python -m unittest discover -s tests/adaptive_stopping -t .   # this study's 110 tests, about 1.5 min
.venv/bin/python -m law_refinement.adaptive_stopping.pipeline.figures   # results/adaptive_stopping/{figures,tables}, about 20 s
```

- `figures` redraws the report's figures and tables from the shipped `figure_data.json` and executed notebooks, with no GPU and no study outputs. The PDFs need LaTeX with the newtx fonts (matplotlib's `usetex`). With `--export`, it first refreshes `figure_data.json` from the study's outputs (`<output_dir>/p2/stage14/<task>/selected.json` and related files).
- [notebooks/adaptive_stopping/](../../../notebooks/adaptive_stopping/) holds the three executed notebooks, outputs kept: read them on GitHub or in Jupyter. After the setup cell, each code cell calls one function of this package. `python -m law_refinement.adaptive_stopping.pipeline.reports <name>` re-executes one on the study's outputs (under `output_dir`) in a fresh kernel, validates it and writes it back.

| Notebook | Shows | Code |
|---|---|---|
| `settled_detection.ipynb` | passes saved against accuracy preserved on B (Chain, 3 cases, OR, baselines, oracle); chosen heads, cutoffs, areas on A | `settled_detection.py` |
| `reset_policies.ipynb` | passes taken against accuracy under policies 1–5; accuracy and passes at the most accurate cutoffs; one restart of every run of A | `reset_frontier.py`, `reset_best_accuracy.py`, `reset_policies.py` |
| `models_report.ipynb` | the four restart rules' decisions at the most accurate cutoffs: heads, cases at the first flag, macro F1 and AUPRC by pass, $N$ and $T$ | `models_report.py` |

**Shipped results** in [results/adaptive_stopping/](../../../results/adaptive_stopping/): `figure_data.json` (the curves and points of the three main figures, exported from the study's outputs), `figures/` (`settled_detection.pdf`, `reset_frontier.pdf`, `reset_accuracy_and_passes.pdf` and the appendix's three PNGs) and `tables/` (the 11 LaTeX tables of the results and the appendix). The recordings, fits and scores (hundreds of GB) are not shipped. The "Original" rows of the report's checkpoint comparison come from an earlier run of the study on the lab's released checkpoints, whose outputs are not shipped either: [checkpoint_comparison.md](../../../results/adaptive_stopping/checkpoint_comparison.md) gives both sets of rows and where each number comes from.

**Whole study, on a Slurm GPU cluster:**

```bash
SLURM_ACCOUNT=<account> .venv/bin/python scripts/adaptive_stopping/submit.py all   # or one group: initial, recordings, training, evaluation, reporting
```

- [submit.py](../../../scripts/adaptive_stopping/submit.py) submits 33 dependent jobs (the table above, in order). Each runs `scripts/adaptive_stopping/job.sh <pipeline module> <args>` with one numerical thread per process and fixed CPU code paths, so that fits and exact cutoff searches reproduce across nodes. The last jobs run `reports <name>` for the three notebooks, the audit, then `figures --export`.
- Partition and QoS names at the top of `submit.py` are those of sciCORE (University of Basel), where the study ran: change them for another cluster. The manifest `<output_dir>/jobs.jsonl` lets a partial submission resume.
- Resources: A100 40 GB GPUs, one per job (arrays of up to 20 jobs for the fresh runs), and CPU nodes with up to 192 GB of memory. The final version used about 14 A100-hours and 370 allocated CPU core-hours in all, including about 120 core-hours to cross-validate and refit the heads and 11 minutes on one A100 for the per-slot models.

**Other checkpoints.** Register each one in `configs/models.toml`. Then edit `configs/adaptive_stopping.toml`, or point `ADAPTIVE_STOPPING_CONFIG` to an edited copy before starting Python, Jupyter or `submit.py` (the modules read it on import):

- `[models]`: the checkpoint per task. It must have the architecture of the task's reference model in `[reference_models]` (the lab's `sudoku-hard`, `maze-hard`, `gsm8k-ft50k`): `check_models` enforces the same state-dict layout, model configuration, algorithm settings, lab sampling script and environment before any recording, and some code assumes the hidden widths 512, 256 and 768 (`p2_postflight.WIDTHS`). A checkpoint without Lightning metadata (the team's compact GSM8K export) is detected and loaded by [law_compact.py](../../shims/law_compact.py).
- `output_dir`: a new folder for each set of checkpoints, so that outputs never mix.
- `gpu`: the GPU model that every recording of the study must come from.

## Module map

| Group | Modules |
|---|---|
| Settings and splits | `config.py` (reads the config), `recording_queue.py` (splits, settings, seeds, GPU scheduling) |
| Recording | `hidden_states.py` (Route A, block-output sample, Route B during sampling), `features.py` (pass grid, labels, signals), `run_recordings.py` (stage 3), `p2_recordings.py` and `p2_postflight.py` (stage 12 and its checks), `reset_runs_a.py` and `reset_frontier_runs.py` (fresh runs and their checks) |
| Per-slot models | `p2_route_b.py` (stage 11), `train_route_b.py` (folds, reading the block-output sample) |
| Heads | `p2_rows.py` (rows, labels, weights, folds), `p2_models.py` (trees, logistic regression, GRU, focal loss), `p2_heads.py` (stages 13–14, scoring), `reset_frontier_heads.py` (fold refits) |
| Cutoffs and replays | `p2_decisions.py` (stage 15: rules' scores and cutoffs), `p2_cutoffs.py` (per-action criterion, replay by case), `replay_rules.py` (replay on the pass grid), `baseline_rules.py` (the 15 signals, one-signal baselines), `p2_baselines.py` (one-signal baselines per action), `p2_evaluate.py` (stage 16) |
| Settled detection | `settled_detection.py` |
| Restarts | `reset_policies.py` (policies, outcomes), `reset_frontier.py` (frontier), `reset_best_accuracy.py` (most accurate cutoffs) |
| Reports and figures | `models_report.py`, `report.py` (shared plotting and bootstrap), `paper_figures.py` (main figures, figure data), `paper_assets.py` (appendix figures, tables) |
| Shared code only | `train_heads.py`, `evaluate_stopping.py`, `W_F_report.py`, `and_three_cutoffs.py`, `reset_runs.py`, `reset_cutoffs.py`, `p2_accuracy.py`: earlier versions of the study, imported by the modules above but run by no stage |
| Stage drivers | `pipeline/`: `check_models`, `sample`, `slots`, `recordings`, `heads`, `evaluate`, `reports`, `summaries`, `audit`, `figures` |
