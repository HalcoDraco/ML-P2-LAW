# Training

The code that trains LAW checkpoints. Every training keeps the lab's model, data, optimizer and evaluation, and changes what the model is trained on:
- its own intermediate states (On-policy, Persistent States);
- the number of passes per update (pass curriculum);
- programs repaired by a teacher (GSM8K correction).

The Sudoku and Maze trainings are subclasses of the lab's `algo.LAW` (`external/law`), run through the lab's Hydra entry point `main.py`. The GSM8K trainings load the lab's model (`law_refinement.interpretability.native`) and run their own training loop.

| Training | Code | In the report | Produced | Run one variant |
|---|---|---|---|---|
| On-policy and Persistent States: 100% or 75/25 mixtures, from scratch or fine-tuned | `run.py` (launcher), `rollout.py`, `persistent.py`, `hybrid.py`, `evaluate.py`, `paired_accuracy.py`, recipes in `configs/training/` | Tables 1, A22 and A23 | `sudoku-persistent-8-injection`, `maze-persistent-8` (`configs/models.toml`) | `python -m law_refinement.training.run run <recipe> --set <key>=<value>` |
| Pass-count curriculum, variants 1–4 | `pass_curriculum/` | No | 8 checkpoints (not uploaded), [accuracy table](../../../results/training/pass_curriculum_accuracy.md) | `python -m law_refinement.training.pass_curriculum.train <task> <variant>` |
| GSM8K program correction | `post_training/maths.py`, `teacher.py`, `revisions.py`, `heldout.py` | The GSM8K checkpoint of the adaptive-stopping study | `gsm8k-correction` (`configs/models.toml`) | `python -m law_refinement.training.post_training.maths ... --on-policy <share>` |
| Maze on-policy targets | `post_training/maze.py`, `maze_paths.py` | Equivalent paths in Maze | `results/training/post_training/` | `python -m law_refinement.training.post_training.maze --output <dir> --variants <target>` |
| GSM8K 75/25 mixture | `math_training/` | No: no valid full run | `results/training/math_training/` | `python -m law_refinement.training.math_training.pipeline --variant <arm>` |

- **Outputs:** written to `outputs/training/` (not in git). Shipped results are in `results/training/`.
- **Hardware:** training needs one NVIDIA GPU (we used L40S and A100 40 GB on Slurm clusters). Everything below that composes configs, prints plans or runs the tests works on a CPU.
- **Tests.** Run `python -m unittest discover -s tests/training -t .` from the repository root. The CPU checks cover tiny trainings of every method, Hydra composition, the Persistent States timing callbacks, the paired accuracy comparisons, the curriculum budgets and the GSM8K revision filters and teacher.

## Training on model-generated states (On-policy, Persistent States)

The report presents the from-scratch results in Tables 1 and A22, and fine-tuning from the released checkpoints in Table A23.

The lab's LAW training starts every update from a noised clean answer. At inference, LAW instead starts from the uniform prior at $t=1$ and feeds each pass the carried state $c=\hat p\,E$ of the previous one. These strategies train $f_\theta$ on the states it generates itself. They are subclasses of the lab's `algo.LAW` (`external/law`), which the launcher installs before calling the lab's `main.py`. The model, data, optimizer and sampler stay the lab's.

| Module | Strategy | Methods in `catalog.json` |
|---|---|---|
| `rollout.py` | **On-policy**: `FixedGridPriorRolloutLAW` runs $M$ passes from the uniform prior along a fixed time grid (log or linear, `algo.rollout_grid_type`, `rollout_grid_size`; the first time is $t=1$), carrying the state between passes. The loss is the cross-entropy of the last pass only (`pass_objective: last_only`). The lab's pass-count sampler draws $M$ from `algo.pass_count_probabilities`: 10% $M=1$, 50% $M=2$, and the remaining 40% split over $M=3..32$ in proportion to $\log((M+1)/M)$. `FixedGridDiffusionLossLAW` is the same with a NELBO loss | `rollout`, `rollout-nelbo` |
| `persistent.py` | **Persistent States**: `PersistentLAW` keeps one trajectory per batch slot. Each update runs one pass for every slot from its stored state (a new slot starts from the prior), updates the weights with the cross-entropy against the clean answer through that pass only, and stores the detached new state. A slot is replaced by a new puzzle after $K$ passes (`algo.persistent_steps` = 8, 16 or 32), with $t = 1-\text{age}/(K-1)$. The variants draw each slot's lifetime from `persistent_lifetime_probabilities`, and optionally scale $t$ to it. The pool is saved in checkpoints for resuming | `fixed-lifetime`, `sampled-lifetime`, `scaled-lifetime` |
| `rollout.py` (`mixed_model`) | **On-policy 75/25**: a fixed, seeded order of updates. A share `algo.mixed_prior_percent` (25) are prior rollouts (two passes, or $M$ from the distribution above on a linear 32-point grid). The rest are the lab's denoising updates with one or two passes. `training_plan` sets the number of updates to match the released model's compute (Sudoku 15,385 and Maze 80,000 updates of the lab's training, counting a pass as $F$ and a backward as $2F$). Sudoku uses cross-entropy, Maze NELBO on denoising updates and cross-entropy on rollouts. `algo.carry_token_corruption` optionally replaces carried answer cells with the embedding of a wrong or the right token, with a probability that depends on $t$ (`CARRY_CORRUPTION`) | `mixed` |
| `hybrid.py` | **Persistent States 75/25**: `HybridLAW` makes a fixed, seeded 25% of updates Persistent States updates (8-pass linear trajectories, cross-entropy). The other updates are the lab's standard training. With `algo.hybrid_inject`, one random pass of each trajectory has answer cells of the carried state replaced by token embeddings (Sudoku: wrong with probability $0.10+0.10t$, 30% in total; Maze: $0.05+0.05t$, 15%) | `hybrid-scratch`, `hybrid-finetune` |
| `evaluate.py` | Evaluation with the lab's `main.py`, on the lab's time grid (`official`) or on the training grid (`log`, `linear`, from `LAW_TIME_GRID`) | `evaluate` |
| `maze_two_pass.py` | Diagnostic: Maze answers after the first and second passes | `diagnostic` |
| `sudoku_smoke.py` | Timing callback of the smoke runs, and the projected training budget | (callback) |
| `persistent_timing.py` | Checks the persistent-state pools and times batches in one Maze pilot and three Sudoku pilots | (callback) |
| `run.py` | Launcher: `list`, `verify`, `compose`, `run`, `submit` | |

**Recipes** (`configs/training/`): each YAML is the full Hydra configuration that one historical phase ran with: a training, or one evaluation condition (task, checkpoint, NFE, grid, $T$, seed). There are 83 training recipes, every one tried (controls, pilots, smoke and resume tests, cancelled runs), and 171 evaluation recipes. `catalog.json` gives each its method, Slurm job, final state and resources. `planned: true` marks recipes rebuilt from job manifests, not from Hydra's saved config. `law-source.sha256` holds the hashes of the lab files they ran with.

| Folder `configs/training/training/<task>/` | What | Init |
|---|---|---|
| `law-*-smoke` | Lab training and first rollouts, a few hundred updates | scratch |
| `law-*-multinomial`, `law-maze-nelbo-multinomial` | On-policy, 100% rollouts (grids, warmups, update counts) | scratch |
| `law-*-persistent` | Persistent States, 100% (8/16/32 passes, sampled or scaled lifetimes, resume checks) | scratch |
| `table2-from-scratch` | The 75/25 runs of Table 1: {On-policy, Persistent} × {no injection, injection}, plus smoke runs | scratch |
| `sudoku-mixed`, `maze-mixed`, `*-mixed-multinomial` | On-policy 75/25 and 25/75 | released checkpoint |
| `*-mixed-multinomial-carry`, `sudoku-carry-corruption` | The same with carry corruption | released checkpoint |
| `sudoku-hybrid-persistent` | Persistent States 75/25, with and without injection | released checkpoint |
| `maze/planned` | Rebuilt plans of failed, cancelled or never submitted Maze jobs | |

Evaluation recipes are in `configs/training/evaluation/<task>/<family>/<training job>-<grid>-<NFE>.yaml`.

**Report rows.** All evaluations use $T=1$ on 2,000 Sudoku validation puzzles and 1,000 Maze puzzles. For training job $J$, run `submit J`. Score its checkpoint with `submit <evaluation job> --checkpoint <final .ckpt of J>`. Without `--checkpoint`, the evaluation reads the historical path, mapped to `outputs/training/runs/...`.

| Table: row | Task | Training recipe (`training/...`) | Evaluation recipe (`evaluation/...`), job | Accuracy |
|---|---|---|---|---|
| 1: Baseline LAW | Sudoku | released `sudoku-hard` (lab) | `sudoku/law-evaluation-suite/35190435-control-sudoku-official-180`, 35190435_9 | 95.95% |
| 1: Baseline LAW | Maze | released `maze-hard` (lab) | `maze/law-evaluation-suite/35193097-control-maze-official-800`, 35193097_10 | 86.40% |
| 1: On-policy 75/25 | Sudoku | `sudoku/table2-from-scratch/36327394-train` | `sudoku/table2-from-scratch/36327394-official-180`, 36327402 | 94.15% |
| 1: On-policy 75/25 | Maze | `maze/table2-from-scratch/36327398-train` | `maze/table2-from-scratch/36327398-official-800`, 36327406 | 88.60% |
| 1: On-policy 100% | Sudoku | `sudoku/law-sudoku-multinomial/35153951` | `sudoku/law-evaluation-suite/35190435-linear32-official-180`, 35190435_0 | 95.70% |
| 1: On-policy 100% | Maze | `maze/law-maze-multinomial/35140890` (stopped at 48,000 updates) | `maze/law-evaluation-suite/35193097-multinomial-maze-official-800`, 35193097_10 | 70.50% |
| 1: Persistent 75/25 | Sudoku | `sudoku/table2-from-scratch/36327396-train` | `sudoku/table2-from-scratch/36327396-official-180`, 36327404 | 94.40% |
| 1: Persistent 75/25 | Maze | `maze/table2-from-scratch/36327400-train` | `maze/table2-from-scratch/36327400-official-800`, 36327413 | 89.90% |
| 1: Persistent 100% | Sudoku | `sudoku/law-sudoku-persistent/35154444` | `sudoku/law-evaluation-suite/35190435-persistent8-official-180`, 35190435_5 | 95.20% |
| 1: Persistent 100% | Maze | `maze/law-maze-persistent/35297623` | `maze/law-evaluation-suite/35514080-maze-persistent8-official-800`, 35514080_16 | 59.80% |
| A23: Baseline LAW | Sudoku | released `sudoku-hard` | `sudoku/sudoku-75-25-report-eval/published-official-180`, 36288618 | 96.05% |
| A23: Baseline LAW | Maze | released `maze-hard` | as in Table 1 | 86.40% |
| A23: On-policy 75/25 | Sudoku | `sudoku/sudoku-mixed-multinomial/36142574-sudoku-denoise75-prior25-linear32` | `sudoku/sudoku-75-25-report-eval/36142574-official-180`, 36288618 | 94.70% |
| A23: On-policy 75/25 | Maze | `maze/maze-mixed-multinomial/36143016-maze-denoise75-prior25-linear32` | `maze/recent-training-eval-uQ15YI/36143016-official-800`, 36150514 | 88.10% |
| A23: Persistent 75/25 | Sudoku | `sudoku/sudoku-hybrid-persistent/36280759-intact` | `sudoku/sudoku-hybrid-persistent/36280759-official-180`, 36280761 | 96.60% |

The Sudoku control uses released checkpoint `81-15385.ckpt` in both tables. Table 1 used a TITAN in evaluation job `35190435_9` (1,919/2,000). Table A23 used an RTX 4090 in job `36288618` (1,921/2,000).

The training manifests identify the source jobs for the two team checkpoints used in adaptive stopping.

| Registry name | Recipe | Uploaded file | Official evaluation |
|---|---|---|---|
| `sudoku-persistent-8-injection` | Sudoku Persistent 75/25, carry injection, job `36327397` | `86-16327.ckpt` | Job `36327405`, 1,925/2,000 (96.25%) at 180 passes |
| `maze-persistent-8` | Maze Persistent 75/25, no carry injection, job `36327400` | `21052-84211.ckpt` | Job `36327413`, 899/1,000 (89.90%) at 800 passes |

Table 1's Sudoku Persistent 75/25 row is the run without injection, trained by job `36327396` and evaluated by job `36327404` (1,888/2,000, 94.40%). To verify the upload lineage byte for byte, compare the SHA-256 of the original Slurm checkpoint files with the digests pinned in [the model registry](../../../configs/models.toml).

```bash
python -m law_refinement.training.run list table2-from-scratch     # recipes whose ID contains the text, or a job ID
python -m law_refinement.training.run verify                       # lab code and recipes unchanged (hashes)
python -m law_refinement.training.run compose training/sudoku/table2-from-scratch/36327396-train   # what main.py gets
python -m law_refinement.training.run run training/sudoku/table2-from-scratch/36327396-train       # on this machine's GPU
SLURM_ACCOUNT=<account> python -m law_refinement.training.run submit 36327396                     # one Slurm job (scripts/training/batch.sh)
SLURM_ACCOUNT=<account> python -m law_refinement.training.run submit 36327404 \
    --checkpoint <final .ckpt of that training, under outputs/training/replays/>                  # its three evaluations
```

`run` and `submit` take one recipe or one Slurm job ID, which runs all the phases of that job in order. Each run writes to a new folder under `outputs/training/replays/`, with `replay.yaml` (the configuration used), `origin.json` and, for a job with evaluations, `summary.json`. The recipes keep the absolute paths of the cluster where they ran. The launcher maps them into the repository: `checkpoints/`, `data_cache/` and `.cache/` keep their place, and `runs/...` goes to `outputs/training/runs/...`. `submit` uses the Slurm resources of `catalog.json`, and the account in `SLURM_ACCOUNT` if set.

**Variants: change one parameter** with `--set key=value` on `compose`, `run` or `submit` (repeatable, any key of the recipe):

| Change | Example |
|---|---|
| Strategy share | `run training/sudoku/table2-from-scratch/36327394-train --set algo.mixed_prior_percent=75` (`rollout.training_plan` allows 25 or 75) |
| Trajectory length | `run training/sudoku/table2-from-scratch/36327396-train --set algo.persistent_steps=16` |
| Injection on or off | `--set algo.hybrid_inject=true` |
| Task | the same family's Maze recipe, e.g. `training/maze/table2-from-scratch/36327400-train` |
| Seed, updates | `--set seed=2`, `--set trainer.max_steps=...` |
| NFE of an evaluation | `run evaluation/sudoku/table2-from-scratch/36327396-official-180 --set sampler.steps=64` |

**Another checkpoint.** To evaluate one, pass `--checkpoint path.ckpt` to an evaluation recipe or job. To fine-tune one, start from a fine-tuning recipe and change its initial weights, as an absolute path: `run training/sudoku/sudoku-hybrid-persistent/36280759-intact --set training.finetune_path=$PWD/checkpoints/<checkpoint>.ckpt`. The released checkpoints are downloaded with `scripts/download.sh` (`configs/models.toml`).

**Compute.** Each training ran on one NVIDIA L40S (bf16, effective batch 256), and each evaluation on one GPU of the `titan` or `rtx4090` partitions, all on the sciCORE Slurm cluster. Time limits per job are in `catalog.json`: Sudoku 4–8 h, Maze 36–48 h. The update counts match the released models' estimated training compute (Methods).

**Tests.** `python -m unittest discover -s tests/training -t .` (`test_strategies.py`, under a minute on a CPU):
- every training method runs four updates of a one-block LAW (width 32, sequence 16, batch 4) built from a real recipe, with finite losses and changed weights;
- the log grid of the evaluation matches the training grid;
- Hydra composes all 254 recipes with no cluster path left;
- `list`, `verify` and `--set` work.

Before the code moved here, the delivered strategies were compared with the original implementations on all 83 training recipes. Seven seeded CPU updates gave identical losses, weights, RNG state and persistent pools, bit for bit.

### Reproduce the paired from-scratch comparisons

```bash
python -m law_refinement.training.paired_accuracy scratch > /tmp/law-scratch-comparisons.csv
```

The command reads [the shipped correctness vectors](../../../results/training/paired-outcomes.json.gz) in common validation order for each task and evaluation grid. It regenerates [the 54 comparisons](../../../results/training/from_scratch_comparisons.csv) using 200,000 paired bootstrap draws per interval with seed `20261216` and exact two-sided McNemar tests with Holm adjustment across the full 75/25 sweep, including both injection settings. The 100% rollout rows in Tables 1 and A22 report descriptive accuracies.

## Pass-count curriculum (`pass_curriculum/`)

A training we tried, not used in the report. LAW is trained from scratch on Hard Sudoku and Maze-Hard with the lab's released recipe (batch 256, $\rho=2$, last-pass loss, the lab's optimizer, warmup and EMA, training seed 1). Only the pass count $M$ of each optimizer update changes: instead of a fixed share of single-pass updates, $P(M=1)$ follows a schedule over the progress $u=i/(N-1)$. A subclass of the lab's `LAW` model reads $M$ from the schedule; corruption, carries, time and loss stay the lab's.

| Variant | $P(M=1)$ over training | Sudoku start, halfway, end | Maze start, halfway, end | $M$ when $>1$ |
|---|---|---|---|---|
| 1 | linear to the end | 20.01%, 10.00%, 0% | 50%, 25%, 0% | 2 |
| 2 | two exponential segments | 50%, 5%, 0% | 50%, 12.5%, 0% | 2 |
| 3 | linear to halfway | 40.01%, 0%, 0% | 100%, 0%, 0% | 2 |
| 4 | linear to halfway, longer chains | 44.82%, 0%, 0% | 100%, 0%, 0% | 2, 3, 4 |

Every variant keeps the released recipe's number of single-pass updates and its compute (an update of depth $M$ costs $(M+2)F$), so variant 4 runs fewer updates. Seeded sampling with quotas makes the counts exact:

| Task | Variants | Updates | $M=1$ | $M=2$ | $M=3$ | $M=4$ | Compute |
|---|---|---:|---:|---:|---:|---:|---:|
| Hard Sudoku | 1–3 | 15,385 | 1,539 | 13,846 | 0 | 0 | $60{,}001F$ |
| Hard Sudoku | 4 | 13,733 | 1,539 | 7,366 | 3,048 | 1,780 | $60{,}001F$ |
| Maze-Hard | 1–3 | 80,000 | 20,000 | 60,000 | 0 | 0 | $300{,}000F$ |
| Maze-Hard | 4 | 71,860 | 20,000 | 28,207 | 14,746 | 8,907 | $300{,}000F$ |

**Results** ([table with bootstrap CIs](../../../results/training/pass_curriculum_accuracy.md)): against the released seed-1 checkpoints (Sudoku 95.80%, Maze 86.80%), Maze variant 2 gains +4.40 pp (significant after Bonferroni) and variant 1 +2.80 pp (significant only before correction); Sudoku variants 2 and 4 and Maze variant 3 lose 1.45–4.20 pp (significant after correction); the other three changes are not significant.

**Files**: `schedule.py` (the pass count of every update), `train.py` (the run, through `external/law/main.py`), `evaluate.py` (the lab's sampling script on the whole validation set: Sudoku 180 NFE, Maze 800 NFE, $T=1$), recipes in `configs/training/pass_curriculum/`, Slurm job `scripts/training/pass_curriculum.sbatch`.

**Run** (one parameter: task `sudoku`/`maze`, variant `1`–`4`):

```bash
python -m law_refinement.training.pass_curriculum.schedule sudoku 4          # budgets of one schedule (JSON)
python -m law_refinement.training.pass_curriculum.train maze 2 --compose     # resolved Hydra config, CPU only
python -m law_refinement.training.pass_curriculum.train maze 2               # train (one A100) -> outputs/training/pass_curriculum/maze-v2-seed1/
python -m law_refinement.training.pass_curriculum.evaluate maze outputs/training/pass_curriculum/maze-v2-seed1/train/checkpoints/final.ckpt outputs/training/pass_curriculum/maze-v2-seed1/eval
sbatch -A "$SLURM_ACCOUNT" --array=1-4%2 scripts/training/pass_curriculum.sbatch maze   # all four variants (header: pilot, resume)
```

Run the comparison from the repository root using the original per-problem evaluations from sciCORE.

```bash
python -m law_refinement.training.paired_accuracy curriculum .cache/pass_curriculum > /tmp/law-curriculum-comparisons.csv
```

The comparison needs 12 LAW `results.json` files under the supplied directory. It reads the released controls from pilot `36584371`, the four Sudoku runs from array `36588817`, the four Maze runs from array `36588826`, and the two team checkpoint evaluations from job `36920064`. The expected paths are `pilot-36584371/<task>/released-control/results.json`, `<task>-v<variant>-seed1-<array>/eval/results.json` and `replication-controls-36920064/<task>/results.json`. For freshly evaluated checkpoints, use the same directory names to identify the matching results. The script pairs on validation ground truth and uses 200,000 draws with seed `20261216` for the accuracy and difference intervals, including Bonferroni intervals for all ten differences. The shipped table records the historical estimates. The original per-problem files are on sciCORE.

**Tested** (`tests/training/test_pass_curriculum.py`, CPU, about 10 s): exact budgets above for both tasks and all variants, monotone $P(M=1)$ curves, seeded quota sampling, and `--compose` resolving the Hydra config of all 8 runs. Checked once against the code that trained the checkpoints: identical per-update pass counts and schedule hashes for all 8 runs, identical composed training configs, and identical evaluation configs.

## Post-training: GSM8K program correction and Maze targets

Both start from a released LAW checkpoint and continue it with the usual updates plus supervised updates on the model's own intermediate states. No teacher or solver is used at inference. The scripts never submit jobs; each training uses one CUDA GPU.

| Training | Module | What it does | Produced |
|---|---|---|---|
| GSM8K program correction | `post_training.maths` | Continues the released FT15k EMA on TinyGSM (one/two-pass NELBO). A fraction of updates (`--on-policy`) are revision updates: sample a GSM8K training problem, take the program decoded at an intermediate pass, have an OpenAI teacher (`teacher.py`) repair it if wrong, check the repair offline (gold answer, arithmetic only, edit-distance and tokenizer limits; `revisions.py`), and train the next pass on it | Checkpoint `gsm8k-correction` (`configs/models.toml`): 10% revision updates, `--editor all`, selected at update 200 on a held-out confirmation set (`heldout.py`, `paired_gsm.py`) |
| Maze targets | `post_training.maze` | Replays the team's Maze 75/25 On-policy recipe from the released `maze-hard` EMA. On-policy updates target the annotated path (`reference`), the valid shortest path closest to the current argmax (`nearest`), or the total probability of all shortest paths (`semantic`). | Figures A8–A9, Table A24, and the per-maze outcomes in `results/training/post_training/` |
| GSM8K 75/25 mixture | `math_training.train` (+ `pipeline`, `evaluate`, `prepare`) | Fine-tunes FT15k on TinyGSM with 75% usual updates and 25% on-policy rollout updates (arms `mixed`, `injected`) | Not in the report. The completed runs had a padding bug (EOS used as PAD); the fix is in the code, but no corrected full run was made. Its `train`/`objective` modules are reused by `post_training` |

Run (from the repository root, after `pip install -e .`; `--help` lists every option):

```bash
# GSM8K program correction. Change one parameter to change the variant:
#   --on-policy 0 (no teacher, no API calls) | 0.05 | 0.10 | 0.25;  --editor original | minimal | all
python -m law_refinement.training.post_training.maths --data DATA --checkpoint FT15K.ckpt \
  --output outputs/training/gsm8k-correction --on-policy 0.10 --editor all --steps 500 \
  --batch 64 --microbatch 16 --nfe 32 64 --long-rate 0.25 --lr 3e-6 --eval-every 50 --quick-every 25 \
  --model gpt-6-luna --effort medium --max-output-tokens 3072 --max-calls N --max-usd USD
# (the selected run also passed --gsm-train with the training pool that excludes the confirmation questions)

# Maze targets: --variants reference | nearest | semantic (default: all three, one after the other)
python -m law_refinement.training.post_training.maze --output outputs/training/maze-targets --variants semantic --eval-steps 4 16 128
python -m law_refinement.training.post_training.maze_figures

# GSM8K data (TinyGSM cohort + GSM8K train split), then the 75/25 mixture (--variant mixed | injected)
python -m law_refinement.training.math_training.prepare --home HOME --scratch SCRATCH --tokenizer tokenizer.json
python -m law_refinement.training.math_training.pipeline --home HOME --scratch SCRATCH --variant mixed
#   HOME/plan.json (written by hand, not shipped) gives checkpoint, seed, lr, batch, microbatch, steps, warmup

# Held-out selection of the GSM8K checkpoint, then the paired tables
python -m law_refinement.training.post_training.heldout ROOT OUT confirm SHARD 3 base 05 10 25 > confirm-SHARD.log
python -m law_refinement.training.post_training.paired_gsm confirm confirm-{0,1,2}.log
python -m law_refinement.training.post_training.report_intervals   # bootstrap intervals -> outputs/training/post_training/
```

The Maze command trains from the released `maze-hard` checkpoint and evaluates on the original 1,000 validation mazes. All three variants selected update 60,276 by valid-shortest-path accuracy at 16 passes. The independent test used seed `43313` with the lab's Maze-Hard generator (20×20, minimum rating 71). The generator's one training example was discarded. The 5,000 test mazes were distinct and disjoint from both original splits. Inference used seed 1, batch size 32 and $T=1$ at 4, 16 and 128 passes. The original test-generation script and raw predictions are archived in the private RCP folder `holdout-20261213-1733`.

The shipped `maze_test_per_problem_5000.csv` contains the matched outcome flags. The six equal-budget contrasts in Table A24 are in `maze_test_5000.csv`, and the two 16-versus-128 contrasts are in `maze_test_contrasts_5000.csv`. `maze_figures` recreates the shortest-path illustration and uses the archived paired intervals for the gain plot. [Maze evidence and model cards](../../../results/training/post_training/)

External requirements:
- OpenAI API key, only for revision updates (`--on-policy > 0`): set `OPENAI_API_KEY` in the environment, or put it in a `.env` file at the repository root (read with `python-dotenv`; never commit it). `--max-calls` and `--max-usd` cap the requests per run. Packages: `openai>=2,<3`, `python-dotenv`.
- Maze: the lab's training stack (Lightning, Hydra) from `requirements.txt`, and the lab's code in `external/law`.
- A GPU with CUDA for training and evaluation; the checks below run on the CPU.

Tested (CPU, offline, no API calls): `python -m unittest discover -s tests/training -p 'test_post_training*' -t .` (13 tests: path targets, revision schedule and filters, teacher with a mocked client, Maze recipes and resume with a mocked worker); the dry run of `maths` prints the same plan as the original script, and `maze --dry-run` prints the plan of the three variants; the Maze training and evaluation configs equal the original code's (up to the repository root); `report_intervals` rebuilds `report_accuracy_intervals.csv` and `report_paired_intervals.csv` byte for byte; `python -m law_refinement.training.math_training.check_loss_path` passes (the mixture's loss and gradients equal those of the lab's LAW code and of the On-policy rollout model, difference 0).

Teacher pilots (editor prompt, effort and cost, no training) are in `other_experiments/gsm8k_teacher_pilots/`.
