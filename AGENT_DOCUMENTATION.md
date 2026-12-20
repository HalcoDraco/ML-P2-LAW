# Agent documentation: procedures for running LAW experiments

How to run the lab's models locally, record what they predict at every step and read the recordings in the dashboard, with the shared setup at the repo root: `models.toml`, `scripts/`, `shims/`, `env/`, `dashboard/`, and the local `.venv/`, `checkpoints/`, `data_cache/`, `raw_data/`, `runs/`. The setup was built on Pablo's machine (Ryzen 7 5800X, 30 GB RAM, RTX 2060 6 GB), and every time and memory figure below was measured there. Paths are relative to the repo root (`/home/pablo/ML-P2-LAW` on Pablo's machine) unless they start with `/`.

Until 2026-11-19 this setup lived in `experiments_pablo/`. Older notebook entries, `run_info.txt` files and recordings (`meta.json` `command`) name the old paths, such as `experiments_pablo/scripts/record_trajectories.py`; the same files are now at the root, without the `experiments_pablo/` prefix.

## Index

1. [How to use this file](#1-how-to-use-this-file)
2. [Environment setup](#2-environment-setup)
3. [Models and checkpoints](#3-models-and-checkpoints)
   - 3.1 [The model registry (`models.toml`)](#31-the-model-registry)
   - 3.2 [The lab's Hugging Face repos (submodules `hf/<name>`)](#32-the-labs-hugging-face-repos)
   - 3.3 [Downloading, verifying and auditing checkpoints](#33-downloading)
4. [Running a model (evaluation and recording)](#4-running-a-model-evaluation-and-recording)
   - 4.1 [With the wrapper (recommended)](#41-with-the-wrapper-recommended)
   - 4.2 [Fully manual, without the wrapper](#42-fully-manual-without-the-wrapper)
   - 4.3 [Settings: steps, temperature, batch size, subsets, extra overrides](#43-settings)
   - 4.4 [Runtime and memory on the RTX 2060](#44-runtime-and-memory-on-the-rtx-2060)
   - 4.5 [Re-scoring saved samples without the GPU](#45-re-scoring-saved-samples-without-the-gpu)
   - 4.6 [Recording per-step trajectories (raw data for the stopping-time study)](#46-recording-per-step-trajectories)
   - 4.7 [Tasks (GSM8K, Sudoku, Maze), and adding a model or a task](#47-tasks-and-adding-a-model-or-a-task)
5. [Reading results](#5-reading-results)
   - 5.1 [Evaluation runs (`runs/`)](#51-evaluation-runs-runs)
   - 5.2 [Trajectory recordings (`raw_data/`)](#52-trajectory-recordings-raw_data)
   - 5.3 [Trajectory dashboard (`dashboard/`)](#53-trajectory-dashboard-dashboard)
   - 5.4 [Sharing recordings: export and import](#54-sharing-recordings-export-and-import)
   - 5.5 [Settle detection offline, with cross-validation (`scripts/stopping_rules.py`)](#55-settle-detection-offline)
6. [Lab sampling scripts without a model (LDDM, OWT, Maze, ...)](#6-lab-sampling-scripts-without-a-model)
7. [Local patches: what differs from the lab's setup, and why](#7-local-patches)
8. [Troubleshooting](#8-troubleshooting)
9. [Map of the lab code used by GSM8K, Sudoku and Maze evaluation](#9-map-of-the-lab-code-used-by-gsm8k-sudoku-and-maze-evaluation)
10. [sciCORE: the A100 cluster of the University of Basel](#10-scicore-the-a100-cluster-of-the-university-of-basel)
   - 10.1 [Rules in short](#101-rules-in-short) · 10.2 [Setting up a clone](#102-setting-up-a-clone-done-2026-11-29) · 10.3 [What the A100 changes](#103-what-the-a100-changes-and-the-settings-chosen) · 10.4 [Runtime and memory](#104-runtime-and-memory-on-the-a100) · 10.5 [Running jobs](#105-running-jobs) · 10.6 [Checks](#106-checks-on-the-a100-2026-11-29) · 10.7 [Troubleshooting](#107-troubleshooting-on-scicore)
   - 10.8 [From-scratch LAW pass curricula](#108-from-scratch-law-pass-curricula)

## 1. How to use this file

- Each section is a self-contained procedure. Use the index to jump to the one you need.
- Change this file when a procedure changes or a new one is established, and say so in the research notebook of the person you work for (Pablo's: `experiments_pablo/RESEARCH_NOTEBOOK.md`). Keep measured numbers (timings, memory) up to date: future runs are planned from them.
- Results do not go here. They go in that person's notebook (events) and research plan (Pablo's reference table: `experiments_pablo/RESEARCH_PLAN.md` §8).

## 2. Environment setup

```bash
scripts/setup_env.sh
```

- Creates `.venv` with **Python 3.12**, the lab's version, using `uv`. The system Python is 3.14, which is too new for the pinned packages.
- Installs [env/requirements.txt](env/requirements.txt): **torch 2.7.0** (cu126 wheel; the driver supports CUDA 13.2) and **numpy 1.26.4**, as in the lab's README, plus the lab's pinned packages that sampling needs.
- Not installed: flash-attn (no Turing support; replaced by `shims/`, see §7.1), lm-eval-harness, mauve, wandb, jupyter. Add packages to `env/requirements.txt` and re-run the script if a code path needs them.
- Safe to re-run. It ends by printing the torch version and the GPU.
- Check that the flash-attn stand-in still matches the reference math, after any torch or lab-code update:
  `.venv/bin/python scripts/check_shim.py` (prints `shim OK`).

## 3. Models and checkpoints

### 3.1 The model registry

Every run is a **model**: one of the lab's sampling scripts plus a released checkpoint. The models are listed in [`models.toml`](models.toml), and every script takes a model name: `download.sh`, `run_lab_sample.sh` (§4.1) and `record_trajectories.py` (§4.6). `build_dashboard.py` reads the paper's numbers from the same file. List the models and see which are downloaded:

```bash
.venv/bin/python scripts/registry.py
```

| Model | Task | Checkpoint (lab repo: path) | What |
|---|---|---|---|
| `gsm8k-ft50k` | gsm8k | `law:tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/2-50000.ckpt` | LAW fine-tuned from Duo, batch 512, 50k steps: the paper's main fine-tuning result |
| `gsm8k-ft15k` | gsm8k | `law:…_bs_512/0-15000.ckpt` | The same run at 15k steps, better at low NFE in the paper |
| `gsm8k-scratch` | gsm8k | `law:tinygsm/pretrain/law/02_temperature_x_mode_embedding/tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3/9-192000.ckpt` | LAW trained from scratch: the paper's main from-scratch result |
| `sudoku-hard`, `-seed2`, `-seed3` | sudoku | `LAW-cs433:seed{1,2,3}/81-15385.ckpt` | Three training seeds of the main hard-Sudoku run (CE, $M = 2$, $p = 0.9$, $\rho = 2$, 15,385 steps) |
| `maze-hard`, `-seed2`, `-seed3` | maze | `LAW-cs433:maze/rho2-seed{1,2,3}/19999-80000.ckpt` | Three training seeds of the paper's main Maze-Hard run (LAW⋆ of Figure 3: NELBO, $M = 2$, $p = 0.75$, $\rho = 2$, 80,000 steps) |
| `maze-hard-noreg` | maze | `LAW-cs433:maze/noreg-seed1/19999-80000.ckpt` | The same run without temperature regularization, training seed 1 (the dashed LAW of Figure 3) |
| `sudoku-persistent-8-injection` | sudoku | `law-epfl-unibas:sudoku-persistent-8-with-injection/86-16327.ckpt` | Team hard Sudoku, persistent training with injection |
| `sudoku-persistent-8-without-injection` | sudoku | `law-epfl-unibas:sudoku-persistent-8-without-injection/86-16327.ckpt` | The same training without carry injection (`algo.hybrid_inject` False), revision `e71a4c6bd020`; pickle audited 2026-12-20 (16 globals) |
| `maze-persistent-8` | maze | `law-epfl-unibas:maze-persistent-8/21052-84211.ckpt` | Team Maze-Hard, persistent training |
| `gsm8k-correction` | gsm8k | `law-epfl-unibas:gsm8k/model.ckpt` | Team correction run from the FT15k EMA, update 200 (§7.2) |

Each entry gives `lab_script` (under `github/law/scripts/sample/`, without `.sh`; its `mode=` is the task), `checkpoint` (`<lab repo>:<path>`), an optional `env` for the lab script (`DIFFICULTY = "hard"` for Sudoku) and the paper's accuracies (`[<model>.paper]`, by temperature and NFE; for Maze, the valid-solution accuracy at the NFE the paper's text gives, 4 and 800). Adding a model is §4.7.

### 3.2 The lab's Hugging Face repos

The lab repositories in this table use read-only submodules under `hf/`, like the code in `github/law` ([repo rules](AGENTS.md)).

| Submodule | Hugging Face repo | Holds |
|---|---|---|
| `hf/law` | `nadjushenka12/law` | OWT and TinyGSM: LAW, LDDM and baselines (2.6–2.7 GB per `.ckpt`) |
| `hf/LAW-cs433` | `aerdna/LAW-cs433` | Hard Sudoku, 3 training seeds of the main run (457 MB per `.ckpt`), with their Hydra `config.yaml` and `overrides.yaml` as plain files. Added 2026-11-16. Since 2026-11-17 (`acdfd24`), also Maze-Hard 20×20 under `maze/`: 3 training seeds of the main run and one run without regularization (128 MB per `.ckpt`), each with its configs and the lab's `results.json` on the 1,000 validation mazes (800 NFE, T=1). |

The team's `jromerodiaz/law-epfl-unibas` repository is a direct download source. Each model's `hf` table in [models.toml](models.toml) pins the revision and SHA-256, and `scripts/download.sh <model>` reuses and checks files already in `checkpoints/law-epfl-unibas/`. Hugging Face credentials are used only to download missing files from the private repository. [Adaptive stopping replication](experiments_pablo/settled_wrong_detection/adaptive_stopping_replication/AGENTS.md) · [Replication with the Sudoku checkpoint without carry injection](experiments_pablo/settled_wrong_detection/adaptive_stopping_replication_without_injection/AGENTS.md)

The `.ckpt` files there are Git LFS pointers; the configs and READMEs are real. When the lab announces new checkpoints, run `scripts/lab.sh update` (new commits in a known repo), and look for a new repo too. A new one is added with `scripts/lab.sh add <owner>/<name>`, which creates `hf/<name>`, disables pushes and keeps git-lfs from downloading; commit `.gitmodules` and `hf/<name>` on their own. `nadjushenka12/law` has no Sudoku or Maze checkpoints.

### 3.3 Downloading

```bash
scripts/download.sh <model>                                  # e.g. sudoku-hard
scripts/download.sh <path in hf/law> ...                     # any file of hf/law
scripts/download.sh --repo LAW-cs433 seed2/81-15385.ckpt     # any file of hf/<lab repo>
scripts/download.sh --include "tinygsm/pretrain/lddm/**"
```

- The same files, in the same folder, as `scripts/lab.sh download` (which needs a system-wide `hf`; this script uses the venv's): `checkpoints/<path>` for `hf/law`, `checkpoints/<lab repo>/<path>` for any other (e.g. `checkpoints/LAW-cs433/seed1/81-15385.ckpt`). The revision is the one the submodule is pinned to; the Hugging Face repo comes from its URL in `.gitmodules`. It uses the venv's `hf` CLI, with `HF_HOME` in `.cache/huggingface`.
- Every `.ckpt` named explicitly is checked against the `oid sha256:` of its LFS pointer (`[download] sha256 OK`). Check a size before downloading many: `grep '^size' hf/<lab repo>/<path>`.
- **A checkpoint from a new source: audit its pickle before the first load.** The checkpoints are full pickles, and our scripts load them with `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, as the lab's do, so `torch.load` runs whatever callables the pickle names. [`scripts/audit_checkpoint.py`](scripts/audit_checkpoint.py) lists them without running anything (a restricted unpickler that returns stubs) and exits with status 1 on a module outside torch, collections, omegaconf, typing, builtins, the lab's `dataloader` and the HF tokenizer libraries: `.venv/bin/python -I scripts/audit_checkpoint.py <file.ckpt>`. On 2026-11-16: 15 globals for `sudoku-hard` and 20 for `gsm8k-ft50k`, all expected. On 2026-11-17: 15 for each Maze model (the Sudoku set, with `dataloader.MazeTokenizer`). On 2026-11-29: 20 for `gsm8k-scratch`, the same set as `gsm8k-ft50k`.
- Downloaded so far (keep this list current; `registry.py` shows it too):

| Model | Local file (under `checkpoints/`) | Verified |
|---|---|---|
| `gsm8k-ft50k` | `tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/2-50000.ckpt` | sha256 OK (2026-11-14) |
| `gsm8k-scratch` | `tinygsm/pretrain/law/02_temperature_x_mode_embedding/tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3/9-192000.ckpt` | sha256 OK, pickle audited (2026-11-29) |
| `sudoku-hard` | `LAW-cs433/seed1/81-15385.ckpt`, plus every seed's `config.yaml` and `overrides.yaml` | sha256 OK, pickle audited (2026-11-16) |
| `maze-hard`, `maze-hard-seed2`, `maze-hard-seed3`, `maze-hard-noreg` | `LAW-cs433/maze/{rho2-seed1,rho2-seed2,rho2-seed3,noreg-seed1}/19999-80000.ckpt` | sha256 OK, pickle audited (2026-11-17) |

## 4. Running a model (evaluation and recording)

There are two ways to run a model (§3.1), and both take its name: the lab's own evaluation, which scores the final answers only (§4.1), and the recorder, which saves what the model predicts at every step (§4.6). For LAW, **STEPS = NFE**: one network call per step. What differs between tasks (GSM8K, Sudoku, Maze) is in §4.7.

### 4.1 With the wrapper (recommended)

```bash
NUM_EXAMPLES=16 STEPS=64 TEMPERATURE=0.1 scripts/run_lab_sample.sh gsm8k-ft50k
NUM_EXAMPLES=16 STEPS=100 TEMPERATURE=0.3 scripts/run_lab_sample.sh sudoku-hard
NUM_EXAMPLES=16 STEPS=256 TEMPERATURE=1 scripts/run_lab_sample.sh maze-hard
```

[`scripts/run_lab_sample.sh`](scripts/run_lab_sample.sh) runs the model's lab script, **unmodified**, with the model's checkpoint and `env`. A path to a lab sampling script also works in place of a model name; the checkpoint is then the script's default under `checkpoints/`, or `CKPT_PATH`. It changes only the following:

- `python` is our stand-in [`scripts/bin/python`](scripts/bin/python). It runs `.venv`'s Python, turns `-m main` into `-m law_local_main` (CPU checkpoint loading, §7.2), appends our Hydra overrides and prints the final command.
- `shims/` goes on `PYTHONPATH` (flash-attn stand-in, §7.1).
- Everything is kept in our own folders at the repo root, never in `github/law` or `hf/`:
  - `CKPT_PATH` defaults to the model's checkpoint (§3.3);
  - `OUTPUT_DIR` defaults to `runs/<model>/<RUN_TAG>` (with a lab script path: `runs/<script path under github/law/scripts/sample/>/<RUN_TAG>`);
  - `CACHE_DIR` defaults to `data_cache/`;
  - `HF_HOME` is `.cache/huggingface`, and `PYTHONPYCACHEPREFIX` (`.cache/pycache`) keeps `__pycache__` out of `github/law`.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces GPU memory fragmentation.
- It writes `run_info.txt` (model, settings, lab commits, GPU, start and end times, duration) and `run.log` in the output folder, and prints a summary row at the end.

To run long jobs in the background and follow them:

```bash
STEPS=64 nohup scripts/run_lab_sample.sh gsm8k-ft50k > /dev/null 2>&1 &
tail -f runs/gsm8k-ft50k/<RUN_TAG>/run.log     # progress bar: "Rank 0 sampling: k/165"
```

### 4.2 Fully manual, without the wrapper

This is exactly what the wrapper runs for `gsm8k-ft50k`, with every piece visible. Run it from `github/law`, because `main` must be importable from the current directory:

```bash
cd /home/pablo/ML-P2-LAW/github/law
ROOT=/home/pablo/ML-P2-LAW                        # the repo root
OUT=$ROOT/runs/manual/steps64                     # any folder of ours, outside github/law
export PYTHONPATH=$ROOT/shims                     # flash_attn stand-in + law_local_main
export PYTHONPYCACHEPREFIX=$ROOT/.cache/pycache   # no __pycache__ inside github/law
export HF_HOME=$ROOT/.cache/huggingface           # tokenizer downloads
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1         # set by the lab scripts too (the checkpoints are full pickles)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$ROOT/.venv/bin/python -u -m law_local_main \
    mode=gsm8k_eval \
    eval.checkpoint_path=$ROOT/checkpoints/tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/2-50000.ckpt \
    data=gsm8k-test \
    data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M \
    data.data_path=$PWD/data/gsm8k_test.json \
    data.cache_dir=$ROOT/data_cache \
    model=small-loop model.length=512 model.mode_embedding=False \
    algo=law sampler=law \
    sampler.steps=64 sampler.temperature_schedule=constant-1.0 \
    gsm8k.bootstrap_size=1000 gsm8k.output_dir=$OUT \
    loader.eval_batch_size=8 \
    trainer.num_nodes=1 trainer.devices=1 \
    hydra.run.dir=$OUT
```

- These are the arguments of the lab's script, with `loader.eval_batch_size=8` instead of 128. For another model, copy the arguments of its lab script; the full command the wrapper ran is also in every `run.log` (`[run_lab_sample] command`).
- `-m law_local_main` can be replaced by the lab's `-m main`. The run then loads the checkpoint onto the GPU and usually runs out of memory on the first batch (§7.2).
- Manual runs don't write `run_info.txt` or `run.log`. Note the settings in the notebook yourself.

### 4.3 Settings

Environment variables read by `run_lab_sample.sh` (the lab script reads `STEPS` and `TEMPERATURE` too):

| Variable | Default | Meaning |
|---|---|---|
| `STEPS` | the lab script's (512 for TinyGSM, 180 for Sudoku, 800 for Maze) | Sampling steps = NFE. The paper sweeps 1, 2, 4, …, 1024 for GSM8K and 1, 2, 4, …, 512, 800 for Maze. **Always set it explicitly**: 512 GSM8K steps take about 12 h here. |
| `TEMPERATURE` | 1.0 | Sampling temperature (`sampler.temperature_schedule=constant-T`). The paper reports T=1 and T=0.1 for GSM8K, T=1 for Sudoku and Maze. |
| `NUM_EXAMPLES` | all | Only the first N problems of the task's evaluation set (§4.7): 1319 GSM8K test problems, 2000 Sudoku validation puzzles, 1000 Maze validation mazes. |
| `BATCH_SIZE` | per task: 8 (GSM8K), 64 (Sudoku), 16 (Maze) | Problems per batch (§4.7): `loader.eval_batch_size` for GSM8K, where 8 is the measured safe maximum on 6 GB (§4.4); `sudoku.batch_size` for Sudoku; `maze.batch_size` for Maze. |
| `RUN_TAG` | `steps<S>_T<T>_n<N>_<date-time>` | Name of the output subfolder. |
| `CKPT_PATH`, `OUTPUT_DIR`, `CACHE_DIR` | see §4.1 | Override only if needed. Keep them out of `github/law` and `hf/`. |

- The model's `env` (models.toml) is exported for its lab script and wins over the same variable in your shell: `sudoku-hard` always runs with `DIFFICULTY=hard`.
- **Extra Hydra overrides** can follow the model name. They are appended last, so they win over the lab script's own values, e.g. `... run_lab_sample.sh gsm8k-ft50k sampler.noise_removal=greedy seed=2`.
- Subset results are noisy. With accuracy p over n problems the 95% half-width is about 1.96·√(p(1−p)/n): about ±2.6 points for n=1319 and ±9.6 for n=100 (at p≈0.4).
- Seeds: `seed=1` (lab default). The batch size changes which random numbers each problem gets, so individual answers differ from a run with another batch size, but the expected accuracy does not.

### 4.4 Runtime and memory on the RTX 2060

Measured on 2026-11-14 with `gsm8k-ft50k` and the lab's bf16 path, which this GPU emulates:

| Quantity | Value |
|---|---|
| Startup (imports, loading the 2.7 GB checkpoint from NVMe, tokenizer) | about 10–15 s |
| Sampling, batch 8, sequence length 512 | **0.45 s per step** in steady state (29 s per batch at 64 steps; 0.52 in a short warm-up run), about 3.5–4 TFLOPS, compute-bound |
| Full GSM8K test set (165 batches) | **about 75 s × STEPS**: 8 → 10 min, 64 → 1.4 h, 512 → 11 h, 1024 → 21 h |
| GPU memory at batch 8 | peak 4.65 GiB on the card, including about 1 GiB used by the desktop |
| Weights on the GPU | parameters plus the `ema.store()` backup: 1.25 GiB. The EMA shadow stays on the CPU (§7.2). |

- Batch 4 and 8 ran out of memory without the CPU-loading patch. Batch 16 has not been tried and is unlikely to fit: each extra sample needs about 0.3 GiB for the 49k-vocabulary logits.
- Possible speed-ups, not done yet (see `experiments_pablo/RESEARCH_PLAN.md`, H2): fp16 matmuls run at about 23 TFLOPS on this GPU against about 3.3 for emulated bf16, and fp32 at 3.7–5.2. Both require changing the backbone's hard-coded `torch.autocast(dtype=torch.bfloat16)` (github/law/models/dit.py:688) in a copy or a patch, and validating the accuracy against bf16.
- **Sudoku** (`sudoku-hard`; 8 blocks of width 512, 180 tokens, $\lvert V\rvert = 12$) is cheap: 128 puzzles at 256 steps took 2 min 34 s with the lab's evaluation (2 batches of 64, 2026-11-16); 16 puzzles at 100 steps take 14 s, mostly start-up. The 2,000 validation puzzles at 180 NFE would be about 25 min.
- **Maze** (`maze-hard*`; 8 blocks of width 256, 800 tokens, $\lvert V\rvert = 6$): **0.21 s per step** for a batch of 16, with the lab's evaluation and with the recorder alike, and 0.92 GiB at peak (2026-11-17). The 800 tokens make it slower per step than Sudoku. 16 mazes at 256 steps: 61 s; the 1,000 validation mazes at the lab's 800 NFE would be about 3 h (63 batches × 800 × 0.21 s).

### 4.5 Re-scoring saved samples without the GPU

GSM8K only. `gsm8k.input_file` skips sampling and only scores a saved list of records (`results.json` or `rank_0000.json`):

```bash
scripts/run_lab_sample.sh gsm8k-ft50k gsm8k.input_file=/abs/path/to/results.json
```

The checkpoint isn't loaded in this mode, but the wrapper still checks that it exists. Note that samples are only written at the end of sampling, so an interrupted run leaves nothing to re-score.

### 4.6 Recording per-step trajectories

[`scripts/record_trajectories.py`](scripts/record_trajectories.py) runs a model exactly as its lab evaluation does (§4.1) and records what the model predicts after **every** step, not only the last. This is the raw data for the stopping-time study (`experiments_pablo/RESEARCH_PLAN.md` O5). NOTATION.md §5 defines the quantities, and NOTATION.md §6 explains why they are computed during the run instead of storing every $\hat p$ vector.

```bash
.venv/bin/python scripts/record_trajectories.py \
    gsm8k-ft50k --num-examples 16 --steps 32 --temperature 0.1     # the first recording, 2026-11-14
.venv/bin/python scripts/record_trajectories.py \
    sudoku-hard --num-examples 128 --steps 256 --temperature 1     # 2026-11-16
.venv/bin/python scripts/record_trajectories.py \
    maze-hard --num-examples 16 --steps 256 --temperature 1        # 2026-11-17
.venv/bin/python scripts/record_trajectories.py --list   # the models
```

It sets up its own environment, so it needs no wrapper: `HF_HOME`, the `.pyc` prefix, `shims/` on the path and CPU checkpoint loading (§7.2). Check that the GPU is free first.

| Option | Default | Meaning |
|---|---|---|
| `model` | (required) | A model of `models.toml` (§3.1): lab script, checkpoint, `env` |
| `--num-examples` | 16 | First N problems of the task's evaluation set (§4.7) |
| `--problems` | none | Instead of the first N, these evaluation-set indices (GSM8K test index, Sudoku or Maze validation index), in this order: `0-99,150`, or `@file` with a JSON list or whitespace-separated indices. Sets N. Row i of every array is then problem `problem_ids[i]` of `meta.json`, and `problems.jsonl` `dataset_index` / `gsm8k_test_index` hold the real indices. GSM8K writes the selection to its own subset file, `data_cache/gsm8k_ids<N>_<hash>/`. The default tag gets `_ids<hash>` after `n<N>`. Since 2026-11-19 |
| `--steps`, `--temperature` | the lab script's steps (512 TinyGSM, 180 Sudoku, 800 Maze), 1.0 | $N$ (= NFE) and $T$. Set both. |
| `--batch-size` | per task: 4 (GSM8K), 64 (Sudoku), 16 (Maze) | Problems per batch. GSM8K peaks at about 3.2 GiB at 4, Maze at 0.9 GiB at 16. |
| `--seed` | 1 | `config.seed`, as in the lab. It sets the random tokens $z$, the decode noise and the `--init` noise, never the problems: GSM8K reads the first N test problems, and the Sudoku puzzles depend only on `data.data_seed` (42) |
| `--state-update` | `law` | How the state moves between passes (NOTATION.md §3, "Variants of the state update"): `law` = the lab's sampler, $c_{n-1} = \hat p_n E$; `flow` = Pablo's flow-matching step, $c_{n-1} = \tfrac{t_{n-1}}{t_n} c_n + (1 - \tfrac{t_{n-1}}{t_n})\,\hat p_n E$. A variant adds `_<name>` to the tag (`..._seed1_flow_<date>`) |
| `--init` | `tokens` | The first pass's input at the generated slots (NOTATION.md §3, "Variants of the initial state"): `tokens` = the lab's prior, $c_N = E(z)$; `gauss` = random soft tokens, $c_N = \mathrm{softmax}(\varepsilon/T)\,E$ with $\varepsilon \sim \mathcal N(0, I)$ over the vocabulary. A variant adds `_<name>init` to the tag, before the update's suffix (`..._seed1_gaussinit_flow_<date>`) |
| `--time` | `lab` | The time $t$ each pass is conditioned on (NOTATION.md §3, "Variants of the time conditioning"): `lab` = the lab's grid, $t$ from 1 down to about $1/N$; `const<v>` = $t = v$ at every pass (`const1`); `lab<M>-const<v>` = the lab's grid of an $M$-step run for passes $1..M$, then $t = v$ (`lab180-const0`); $0 \le v \le 1$. Only with `--state-update law`. A variant adds `_time-<spec>` to the tag, after the init's and update's suffixes (`..._seed1_time-lab180-const0_<date>`). Since 2026-11-23; $v = 0$ since 2026-11-24 |
| `--time @file` | | Since 2026-11-29: one time per pass read from a file (a JSON list, or numbers separated by whitespace or commas; exactly $N$ of them, each in $[0, 1]$), for any clock. The tag gets `_time-file-<stem>`, `metrics.npz` `t` holds the times and `time_formula` names the file and its SHA-1 |
| `--replicas` | 1 | Since 2026-11-29: each problem $R$ times, in consecutive rows of the same batch, so row $j$ of every array is problem $\lfloor j/R\rfloor$ (`problem_ids[j]`), replica $j \bmod R$ (`meta.json` `replicas`, `replica_layout`). The replicas differ only through the global RNG stream (their $z$ and decode noise). The batch size must be a multiple of $R$. The tag gets `n<N>x<R>` |
| `--probe-train D` | off | Since 2026-11-29, config sweep E1 (NOTATION.md §5, "Probes"): at about 40 passes, $D$ training first passes on the answer corrupted at the pass's time, compared with the sampler's outputs; writes `probe_train.npz`. Sudoku and Maze only (GSM8K has no token-level answer), with the lab's sampler (`--state-update law`, `--init tokens`). The tag gets `_probetrain<D>` |
| `--probe-time` | off | Since 2026-11-29, config sweep E2: fixed inputs (corrupted tokens, training's soft states, the sampler's states and their argmax as tokens) given at 13 times $t'$ each; writes `probe_time.npz`. Sudoku and Maze only, without `--replicas`. The tag gets `_probetime` |
| `--route-a`, `--sample-hidden` | off | For settled and wrong detection. Record Route A's four vectors on the pass grid, the untempered entropy at every pass, and, with `--sample-hidden`, the generated block outputs at four passes per run of A. [Study files and queue](experiments_pablo/settled_wrong_detection/AGENTS.md#recording-and-reading-the-data). |
| `--route-b MODELS --repeat-from FIRST` | off | Apply the six frozen per-slot models while sampling, verify the predictions and tokens against the first recording, and write Route B's pooled features. Give a fresh `--out-dir`. [Model files](experiments_pablo/settled_wrong_detection/AGENTS.md#fitting-route-bs-per-slot-models) and [outputs](experiments_pablo/settled_wrong_detection/AGENTS.md#second-recordings). |
| `--p2-route-b VERSION=MODELS ...`, `--p2-part1-route-b MODELS` | off | Since 2026-12-05, part 2 of settled and wrong detection (study block version 2). Record Route A's nine vectors (mean, max and min over the slots, then over the layers) and the mean, max and min over the slots of each part-2 per-slot bundle's logits, stored as `VERSION` in `route_b.npz`. With `--repeat-from FIRST`, repeat a version-1 first recording, check its trajectory and write only `route_a.npz` and `route_b.npz` (mode `third`); without it, a new recording with every first-recording file except the sample of block outputs (mode `first_v2`), and `--p2-part1-route-b` adds part 1's features (`route_b_part1.npz`). Give a fresh `--out-dir`. [Part 2's code](experiments_pablo/settled_wrong_detection/AGENTS.md#part-2-code-and-commands). |
| `--topk` | 16 | Tokens of $\hat p$ kept per step and slot, at most $\lvert V\rvert$ (Sudoku: 12, Maze: 6, so all of $\hat p$) |
| `--metrics` | `loop` | How the per-step metrics are computed: `loop` = one problem at a time (every recording before 2026-11-30); `batched` = the whole batch at once, for batches whose problems all have the same prompt and generated lengths (Sudoku, Maze; refused for GSM8K). Same values and decodes: the private RNG is still drawn once per problem, in batch order and with the loop's shape, and the two modes gave bit-identical recordings on an A100 (§10.3), and on the RTX 2060 together with `--replicas` and either probe (2026-11-30). It matters on fast GPUs, where the loop's small kernels, not the model, set the pace (35–50 times faster metrics). `meta.json` `metrics` names the mode. Since 2026-11-30 |
| `--ckpt` | the model's | Another checkpoint for the same lab script, e.g. a local training output |
| `--workers`, `--timeout` | 8, 5.0 | GSM8K only: parallel sandbox processes; sandbox timeout |
| `--tag`, `--out-dir` | `steps<S>_T<T>_n<N>_bs<B>_seed<seed>_<date>`, `raw_data/<model>/<tag>` | Where to write. An existing folder is never overwritten. |

**How it works.**

1. It runs the lab's own `LAWSampler`, unmodified, one step at a time, exactly like `samplers.run_sampler`. A forward hook on the LM head (`backbone.output_layer`) reads the logits $g(h)$ of every pass.
2. For each step and generated slot it computes, in float64 on the GPU, the entropy, the top-K tokens with their log-probabilities, JS and TV against the previous step (whose $\log\hat p$ it keeps on the GPU; in a numerically stable form, NOTATION.md §5 "Precision"), and one sampled decode ($\eta_{\mathrm{raw}}$). The decode draws from a private RNG stream, so the sampler's own random numbers are untouched.
3. At the end it scores every per-step decode, sampled and argmax, the way the task's lab evaluation scores the final one (§4.7): GSM8K programs in the lab's sandbox, Sudoku grids by exact match, Maze grids by the lab's four criteria (correct = valid solution), plus, for the grids, their wrong cells and violations.
4. **State update.** With `--state-update law` the recorder leaves the lab's carry as it is. With another update (`STATE_UPDATES` in the script), after every step but the last it replaces the carry $\hat p_n E$ with the update, computed from the current pass's input $c_n$ and the time grid; prompt slots keep their clean embeddings. No update draws random numbers, so a variant run with the same seed and batch size starts from the same $z$ as its `law` run: their first pass is identical, and they diverge from pass 2. To add a variant, add a function and an entry to `STATE_UPDATES`.
5. **Initial state.** With `--init tokens` the first pass reads $E(z)$, as in the lab. With another init (`INITS` in the script), the recorder gives every generated slot weights $q$ over the vocabulary and hands $c_N = qE$ (prompt slots: their clean embeddings) to the first pass as its carry, which the transformer reads instead of $E(z)$ (replace injection). The lab's prior still draws $z$, so the global RNG stream and the final-decode noise are unchanged. The init's own noise comes from a second private generator (seed $2{,}000{,}003 + $ `seed`, one draw of context × $\lvert V\rvert$ per problem, in batch order), so runs that differ only in `--state-update` start from the same $c_N$ and share their first pass. `meta.json` `init_stats` summarizes $q$ (entropy, effective number of tokens, top weight). The recorder refuses an init for a model with `model.mode_embedding`, where a carry at the first pass would also flip the loop-mode conditioning. To add a variant, add a weights function and an entry to `INITS`.
6. **Step 0** (since 2026-11-17). Before the first pass, the recorder writes the first pass's input as weights $q_0$ over the vocabulary at every generated slot, one-hot on $z$ or the init's $q$, and records it like a step (NOTATION.md §5, "Step 0"): entropy, margin, top-K, both decodes and their scores, and the JS and TV of step 1 against it. It only reads the state; for an init other than `tokens`, its sampled decode draws from a third private generator (seed $3{,}000{,}003 + $ `seed`). It goes to two extra files, `step0.npz` and `decodes_step0.jsonl` (§5.2), so the files of steps $1, \dots, S$ are byte-identical to a recording made before step 0 existed.
7. **Time conditioning** (since 2026-11-23). With `--time lab` the sampler runs on its own grid. With another schedule (`time_schedule` and `time_grid` in the script), the recorder replaces `state.timesteps` right after `init_state` with a grid of the same length, $N + 1$ times of which `LAWSampler.step` reads the first $N$ (one per pass) and nothing else reads any; the first $M$ come from the same `torch.linspace` call as an $M$-step run. Nothing draws random numbers, so a time variant with the same seed and batch size shares step 0 and the first pass with its `lab` run ($t = 1$ in all three schedules). The times used are `metrics.npz` `t`. Check of 2026-11-23, Sudoku pilot (16 × 100, $T = 0.3$): `--time lab` reproduced the recording bit for bit; `--time lab100-const1 --steps 104` equalled it in every array over passes 1–100 (the sampled decode of pass 100 excepted, which the 100-step run draws as its final decode from the global stream), with its `t` the lab's grid there and 1 after; `--time const1 --steps 4` shared step 0 and pass 1, and differed from pass 2.
8. **State check** (every run, any update or init). A forward pre-hook on the first transformer block reads the input of every pass. The recorder compares it with the intended state: $c_N$ at the first pass ($E(z)$, or the init recomputed in float64 from its weights $q$), then the update recomputed in float64 from the previous pass's actual input and the lab's carry. It stops if they differ by more than $10^{-5}$ (relative), and stores the largest deviation in `meta.json` `state_check`: exactly 0 for `law` with `tokens`, about $10^{-7}$ (fp32 rounding) otherwise.
9. **Probes** (`--probe-train`, `--probe-time`; since 2026-11-29; code in `scripts/probes.py`, definitions in NOTATION.md §5, "Probes of the training distribution"). After the recorder has read a pass, it pauses its hooks and runs the probe's extra passes of $f_\theta$ through the lab's `forward_law`, reading their logits and $h$ through temporary hooks on the LM head. The probes read the sampler's state and never write it, and their only random numbers are their own numpy noise draws, so every file a run without probes writes is identical with them. They read the training settings ($\delta$, $\rho$, the noise schedule, `sampling_eps`) from the checkpoint's `hyper_parameters` (`meta.json` `training_settings`), not from the composed `config.yaml` (§5.2). Each run checks itself: the probe's $\sigma(\tau_k)$ against `_pass_schedule`'s for a one-pass update (`probe_train.sigma_check`, exactly 0), the training state $\hat pE$ against the lab's `_build_carry` (`carry_check`, about $2 \cdot 10^{-3}$ relative, the bf16 softmax), and for E2 every $C(k)$ given at its own time against the sampler's own pass $k+1$ (`probe_time.own_time_check`, bit-identical). **Checks of 2026-11-29**, before the config sweep: the three pilots of the faithfulness check (GSM8K 16 × 32 at $T = 0.1$, Sudoku 16 × 100 at $T = 0.3$, Maze 16 × 256) re-recorded with the default options reproduce their recordings (every array of `metrics.npz`, `topk.npz` and `step0.npz` bit-identical, both `decodes` files byte-identical, `problems.jsonl` the same records plus `prompt_tokens`, which they predate); the Sudoku and Maze pilots with `--probe-train 2` and with `--probe-time` are byte-identical to the same runs without probes; and `experiments_pablo/config_sweep/checks.py` passes on them (the draws' share of correct slots within binomial error of $b(t)$, max $\lvert z\rvert$ 1.6–2.0 over 40 passes; the typicality ratio at pass 1, where both sides start from noise, 1.05 and 0.98 with 95% bands containing 1; every stored distance recomputed from the stored $\hat p$ within $10^{-6}$; $Z(s)$ within binomial error of $b(s)$).
10. Everything task-specific is a class in the script (`TASKS`): which problems, the prompt of a batch (built as the lab's evaluation builds it, so the RNG use is the same), the Hydra overrides, the scoring, and for the probes the token-level answer (`answer`). The lab script's fixed arguments are read by joining its `python -u -m main` command across line continuations and splitting it like the shell does; arguments with shell variables are set by the task. (Until 2026-11-16 a line-based parser dropped quoted arguments such as Sudoku's `'algo.pass_count_probabilities=[0.1,0.9]'`; no GSM8K script has one.)

**Faithfulness check** (re-run it after changing the recorder or bumping a lab repo). The final decodes must be identical to the lab's evaluation of the same model with the same subset, steps, temperature and batch size:

```bash
NUM_EXAMPLES=16 STEPS=32 TEMPERATURE=0.1 BATCH_SIZE=4 RUN_TAG=steps32_T0.1_n16_bs4_check-recorder \
  scripts/run_lab_sample.sh gsm8k-ft50k
# compare results.json["records"][i]["response"] (Sudoku, Maze: ["generated"]) with problems.jsonl "final_response"
```

| Date | Model, settings | Result |
|---|---|---|
| 2026-11-14 | `gsm8k-ft50k`, 16 problems, 32 steps, T=0.1, batch 4 | 16/16 responses identical; both 8/16 |
| 2026-11-16 | `sudoku-hard`, 16 puzzles, 100 steps, T=0.3 | 16/16 grids identical; both 15/16 |
| 2026-11-16 | `sudoku-hard`, 128 puzzles, 256 steps, T=1 | 128/128 grids identical; both 122/128 |
| 2026-11-16 | `sudoku-hard`, 16 puzzles, 100 steps, T=0.3, **seed 2** (lab: `run_lab_sample.sh sudoku-hard seed=2`) | 16/16 grids identical; both 14/16 |
| 2026-11-17 | `maze-hard`, 16 mazes, 256 steps, T=1, batch 16 | 16/16 grids identical; both 15/16 by each of the lab's four criteria, the prompt intact in all 16 |
| 2026-11-29 | `gsm8k-scratch` (first run of this model), 16 problems, 128 steps, T=0.1, batch 4 | 16/16 responses identical; both 5/16 |
| 2026-11-29 | **A100 (sciCORE)**, `gsm8k-ft50k` 16 × 32 (T=0.1, batch 4), 64 × 32 (batch 64, and batch 32); `sudoku-hard` 250 × 32 (T=1, batch 250, `--metrics loop` and `batched`); `maze-hard` 125 × 32 (T=1, batch 125, both modes) | all identical: 16/16, 64/64, 64/64, 250/250 (twice), 125/125 (twice); §10.6 |

After the restructuring of 2026-11-16 (tasks, registry), again after adding `--state-update` and the state check (2026-11-16 18:50), and again after adding `--init` (2026-11-16 21:30), the pilot settings of both tasks (GSM8K 16 × 32 at T=0.1, Sudoku 16 × 100 at T=0.3) were re-recorded with the default update and init: every array of `metrics.npz` and `topk.npz` and every line of `decodes.jsonl` and `problems.jsonl` were identical to the earlier recordings. On 2026-11-16 21:30 the Sudoku pilot with `--state-update flow` was also re-recorded, identical to its recording of 18:53. After the Maze task was added (2026-11-17), both pilots were re-recorded identical once more. After step 0 was added (2026-11-17 14:45), all 15 existing recordings were rerun by `scripts/add_step0.py` (below), each with every file of steps $1, \dots, S$ identical to its recording. After `--problems` was added (2026-11-19), the three pilots (Sudoku 16 × 100 at T=0.3, Maze 16 × 256, GSM8K 16 × 32 at T=0.1) were re-recorded both with the default and with `--problems 0-15`: `metrics.npz`, `topk.npz` and `step0.npz` bit-identical and `decodes.jsonl` byte-identical to their recordings in all six; scrambled selections (Sudoku 5,3,100; Maze 9,0; GSM8K 7,2,1318) held the right puzzles, mazes and questions. Without a lab counterpart for a scrambled selection, the faithfulness check stays the first-N one.

**Adding step 0 to an older recording.** Step 0 cannot be computed afterwards: $z$ comes from the global RNG stream, which advances with every batch. [`scripts/add_step0.py`](scripts/add_step0.py) reruns the recorder with the recording's own settings (from its `meta.json`) into `.cache/step0_rerun/`, checks that the rerun reproduces it (every array of `metrics.npz` and `topk.npz` bit-identical, `decodes.jsonl` and `problems.jsonl` with the same records, the per-step accuracies), and only then copies `step0.npz` and `decodes_step0.jsonl` in and adds the rerun's `step0` block and a `step0_added` note to `meta.json`. Nothing else changes. If the rerun differs, the rerun is kept for inspection and nothing is added. A rerun takes as long as the recording did and needs the GPU.

```bash
.venv/bin/python scripts/add_step0.py --list    # which recordings have step 0
.venv/bin/python scripts/add_step0.py --all     # every one without it, shortest first
.venv/bin/python scripts/add_step0.py sudoku-hard/steps100_T0.3_n16_bs64_seed1_20261116-154742
.venv/bin/python scripts/add_step0.py --compare A B   # only the check: does B reproduce A?
```

A new task's recording also gets an independent recomputation of its arrays. For the first Maze recording (2026-11-17), 19 checks passed: entropy, margin, top-1/top-2, JS and TV recomputed from `topk.npz` (which holds all of $\hat p$); the four criteria, wrong cells and violations recomputed from the token arrays with the lab's checker and a separate BFS; `decodes.jsonl` and `problems.jsonl` against the arrays.

A variant has no lab evaluation to compare with. Its checks are the per-pass state check above, and pairing with the recording of the same settings that differs only in the variant: same problems, and an identical first pass for a variant update with the same init (all four `flow` runs of 2026-11-16 18:53–18:59 passed both, and the two `gauss` `law`/`flow` pairs of 21:37–21:52). A variant init changes the first pass, so it pairs by problems only.

**Runtime and memory:**

| Run | Sampling | Total | GPU peak | Written |
|---|---|---|---|---|
| `gsm8k-ft50k`, 16 problems × 32 steps, batch 4 | 0.22 s per step | 75–110 s (scoring 3 s) | 3.16 GiB (2.48 before JS/TV moved into the step loop, which keeps each problem's previous $\log\hat p$ on the GPU) | 6 MB |
| `sudoku-hard`, 16 puzzles × 100 steps, batch 64 | 0.08 s per step | 16 s | 0.35 GiB | 6.4 MB |
| `sudoku-hard`, 128 puzzles × 256 steps, 2 batches of 64 | 0.28 s per step | 173–203 s (GPU stage 143–170 s, scoring 12 s) | 0.60–0.68 GiB | 149–173 MB |
| `gsm8k-ft50k`, 32 problems × 64 steps, batch 4 | 0.22 s per step | 264–390 s (the most with `flow`: GPU stage 325 s, scoring 52 s for 3,049 distinct programs). `--init gauss` adds about 1 s per batch | 3.2–3.5 GiB | 22–40 MB |
| `gsm8k-ft50k` and `gsm8k-scratch`, 16 problems × 128 steps, batch 4 (2026-11-29) | 0.22 s per step | 344–348 s (GPU stage 326–328 s, scoring 8–9 s) | 3.31 GiB | 20–22 MB |
| `maze-hard`, 16 mazes × 256 steps, batch 16 | 0.21 s per step (the model itself: the lab's evaluation is as slow) | 71 s (GPU stage 61 s, scoring 0.5 s for 174 distinct grids). The dataset is generated once before, 21.5 min (§4.7) | 0.92 GiB | 49 MB (`metrics.npz` 25 MB, `topk.npz` 19 MB, `decodes.jsonl` 5 MB) |
| `sudoku-hard` 16 × 100 ($T = 0.3$) and `maze-hard` 16 × 256 with `--probe-train 2` (2026-11-29; 40 probed passes) | Sudoku 0.08, Maze 0.21 s per step | Sudoku 22 s, Maze 83 s (probes 7 s and 18 s) | 0.45 and 1.70 GiB | `probe_train.npz` 6.7 and 29 MB |
| The same two runs with `--probe-time` (416 extra passes of 16 rows) | as without | Sudoku 48 s, Maze 156 s (probes 31 s and 87 s) | 0.37 and 0.92 GiB | `probe_time.npz` 19 and 65 MB |

Everything scales linearly with problems × steps: the full GSM8K test set at 32 steps would be about 1.5 h. After a recording, rebuild the dashboard data to see it (§5.3).

### 4.7 Tasks, and adding a model or a task

The task is the lab script's `mode=`. What differs between tasks lives in four places: a class in `record_trajectories.py` (`TASKS`), the "per task" block of `run_lab_sample.sh`, `TASK_REGIONS` / `TASK_INFO` / `GRID_TASKS` in `build_dashboard.py`, and `TASK_UI` plus the task-specific views of `dashboard/app.js`.

**GSM8K** (`gsm8k_eval`; TinyGSM checkpoints)
- Problems: the 1319 GSM8K test problems in `github/law/data/gsm8k_test.json`. For each one the model writes a Python function `simple_math_problem()`; the scorer runs it and compares its return value with the reference answer (`sandbox_gsm8k.py`, §9).
- First N: a subset JSON in `data_cache/gsm8k_first<N>/`, shared by both scripts. **Pitfall:** the tokenized GSM8K cache is keyed by tokenizer only, not by `data.data_path` (`dataloader.get_gsm8k_test_dataset`). If you point `data.data_path` at another file by hand, also use a fresh `CACHE_DIR`, or the old cached set is reused silently.
- Batch size: `loader.eval_batch_size`, 8 for the evaluation and 4 for the recorder (6 GB).
- Dashboard: slot regions content (the program, before the first EOS) / tail / all; the decoded text at each step.

**Sudoku** (`sudoku_eval`; hard puzzles)
- Problems: the lab's generated validation puzzles, not a file: 48,000 training and 2,000 validation puzzles with unique solutions, seed 42; hard means 30 clues. [`scripts/sudoku_data.py`](scripts/sudoku_data.py) generates them once with the lab's own function into `data_cache/sudoku_hard_train48000_valid2000_seed42/` (44 MB; 13 min on 16 processes), which the lab's evaluation and the recorder both read. Checked on 2026-11-16: every solution is a valid grid, every puzzle agrees with its solution and has exactly 30 clues, and no validation solution is in the training set.
- First N: the first N of the full validation split. The evaluation reads a copy holding only those, `data_cache/sudoku_<difficulty>_first<N>/` (`sudoku_data.py --first N`); the recorder slices the full set. **Pitfall:** `data.num_valid=16` would give 16 other puzzles, because the split follows a shuffle of all 50,000.
- Score: exact match of the 89 solution tokens (`main._sudoku_eval`); `results.json` has `accuracy`, `num_correct`, `num_total` and per puzzle `generated`, `ground_truth`, `correct`, with no bootstrap CI. The recorder also counts wrong cells and constraint violations (NOTATION.md §5, item 7).
- Batch size: `sudoku.batch_size`, the lab's 64.
- Paper: hard Sudoku is reported only at 180 NFE and T = 1 (Table 1; ablations in Tables 7–9, Suppl. D.1); there is no sweep over NFE or temperature. The lab script's comment "the paper sweeps 1, 2, 4, ..., 128, 180" has no counterpart in the paper (v3).
- Dashboard: slot regions blank cells / clue cells / all; the decoded grid at each step (§5.3).

**Maze** (`maze_eval`; Maze-Hard, 20 × 20 grids)
- Problems: the lab's generated validation mazes, not a file: 1,000 training and 1,000 validation mazes from seed 42, kept when the shortest S → G path has at least 71 cells (HRM's Maze-Hard recipe, rescaled from 30 × 30). [`scripts/maze_data.py`](scripts/maze_data.py) generates them once with the lab's own function into `data_cache/maze_hrmhard_twocopy_grid20_rating71_train1000_valid1000_seed42/` (11 MB; 21.5 min on the 8 processes the generator always uses), which the lab's evaluation and the recorder both read; the wrapper and the recorder call it first. Checked on 2026-11-17 against the four released `results.json` (`maze_data.py --check <results.json>`): every ground truth identical; every prompt is its target with the path unmarked; every labelled path is a valid shortest path, of 70–89 moves (median 72, as in the paper); no validation maze is in the training split.
- First N: the lab's own `maze.max_examples=N` (the first N validation mazes), so no copy of the dataset is needed; the recorder slices the same N.
- Score: correct = the lab's `valid_solution` (`utils.maze_solution_validity`): one shortest path marked, every other cell copied. This is the accuracy the paper reports. The lab's `results.json` also has `accuracy` (exact match with the labelled path; its `num_correct` counts this one), `path_accuracy`, `valid_path_accuracy`, `prompt_intact_frac`, and per maze `generated`, `ground_truth`, the four booleans and `prompt_intact`. `summarize_runs.py` reports the valid-solution count, with exact match in parentheses. The recorder also stores the cells that differ from the label and the violations (NOTATION.md §5, item 8).
- Batch size: `maze.batch_size`, the lab's 16 (0.9 GiB).
- Paper: valid-solution accuracy at T = 1 from 1 to 800 NFE, in Figure 3 only; its text gives 90.9% at 4 NFE and 92.2% at 800 for $\rho = 2$, and 91.7% at 800 without regularization. The released checkpoints score less: 84.5–87.3% ($\rho = 2$, seeds 1–3) and 88.2% (no regularization) at 800 NFE (`hf/LAW-cs433/README.md`).
- Dashboard: slot regions open cells / path cells of the final decode / walls, start and goal / all; the decoded maze at each step (§5.3).

**Adding a model.** Add a `[<name>]` table to `models.toml` (fields in §3.1 and the file's header). For a new public lab repository, add its submodule with `scripts/lab.sh add <owner>/<name>`. For a direct team download, add the model's `hf` table with the repository, revision and SHA-256. Download and audit it (§3.3), then run the faithfulness check (§4.6) on a few problems.

**Adding a task** (a model whose lab script has a new `mode=`; Maze was added this way on 2026-11-17):
1. `record_trajectories.py`: a `Task` subclass registered in `TASKS`, with `default_batch_size`, `prepare` (data and Hydra overrides), `select`, `prefix` (built exactly as the lab's `_<task>_eval` builds a batch) and `score` (the lab's criterion for every per-step decode, plus `decodes.jsonl` and `problems.jsonl`).
2. `run_lab_sample.sh`: a case in the "per task" block (batch-size override, `NUM_EXAMPLES` subset).
3. `build_dashboard.py`: the task's label (`TASKS`), slot regions (`TASK_REGIONS`, `REGION_SPECS`) and wording (`TASK_INFO`); for a grid task, an entry in `GRID_TASKS` (fixed vocabulary, kind of each slot, regions, per-problem extras). The page reads region slots from the per-problem masks the build writes, so new regions need no page code. `dashboard/app.js`: the task's wording in `TASK_UI`, and a view of one decode, if text is not the right one (as the grids are for Sudoku and Maze).
4. Validate as was done for Sudoku and Maze: the faithfulness check, an independent recomputation of the recorded arrays, the dashboard data against numpy, and a headless render (§5.3).

## 5. Reading results

### 5.1 Evaluation runs (`runs/`)

Each run folder `runs/<model>/<RUN_TAG>/` (for a lab script given by path: `runs/<script path>/<RUN_TAG>/`) contains:

| File | Content |
|---|---|
| `run_info.txt` | Settings, lab commits (`github/law`, `hf/law`), GPU, start/end, duration, exit status |
| `results.json` | `accuracy` (mean of 1000 bootstrap resamples), `accuracy_ci_lo/hi` (95% percentile CI), `num_correct`, `num_total`, and `records`: prompt, `response_ground_truth` and the model's `response` for every problem |
| `run.log` | Full console output, including the exact command (`[run_lab_sample] command`) |
| `main.log`, `.hydra/`, `config_tree.txt` | Hydra's log and the fully composed config |
| `rank_0000.json` | Raw records written before scoring (git-ignored; duplicates `results.json`) |

```bash
.venv/bin/python scripts/summarize_runs.py           # Markdown table of every run
.venv/bin/python scripts/summarize_runs.py <run dir>
```

`summarize_runs.py` reports accuracy as `num_correct / num_total`. The lab's log line reports the bootstrap mean, which differs by a few hundredths of a point. To see individual generations: `jq -r '.records[0].response' <run dir>/results.json`, or load the JSON in Python.

### 5.2 Trajectory recordings (`raw_data/`)

Folders mirror `runs/`: `raw_data/<setting>/<tag>/`, written by §4.6. About 6 MB per run of 16 problems at 32 steps, 149 MB for 128 Sudoku puzzles at 256 steps, 49 MB for 16 mazes at 256 steps. **Not in git** (`raw_data/` is ignored since 2026-11-16, now by the root `.gitignore`): share recordings with §5.4.

| File | Content |
|---|---|
| `meta.json` | Settings, exact command, checkpoint, git commits, versions, timings, final accuracy, per-step accuracy for both decoders, the array conventions and a description of every array. Since 2026-11-16 18:50 also `state_update` (`law` or a variant; absent = `law`), `state_update_formula`, `state_update_ratio` (the $s/t$ of each of the S − 1 updates, null for `law`) and `state_check` (§4.6). Since 2026-11-16 21:30 also `init` (`tokens` or a variant; absent = `tokens`), `init_formula` and `init_stats` (entropy, effective number of tokens and top weight of the initial weights $q$ over the generated slots; null for `tokens`). Since 2026-11-17 also `step0`: what $q_0$ is, how its sampled decode is drawn, its accuracy for both decoders, mean entropy, mean TV to step 1, and the scoring counts of its decodes; plus `step0_added` when `scripts/add_step0.py` added it (date, rerun command, what was checked). Since 2026-11-19 also `problem_ids` (the `--problems` indices, row by row; null for the first N) and `problem_selection`. Since 2026-11-23 also `time` (`lab` or a variant; absent = `lab`), `time_formula`, `time_lab_passes` (the $M$ passes on the lab grid of an $M$-step run; $N$ for `lab`, 0 for `const<v>` and `@file`) and `time_value` (the $t$ of the later passes; null for `lab`; the list of times for `@file`) (§4.6, `--time`). Since 2026-11-29, with `--replicas` $R > 1$, also `replicas`, `num_distinct_problems` and `replica_layout` (`problem_ids` then repeats each index $R$ times); with a probe, `training_settings` (read from the checkpoint's `hyper_parameters`: pass-count probabilities, $\delta$, $\rho$, loss, noise schedule, `sampling_eps`) and `probe_train` or `probe_time` (what was probed, the noise formula, the passes or levels, and the self-checks). Since 2026-11-30 also `metrics` (`loop` or `batched`; absent = `loop`), `mean_metrics_step_s` (the metrics' time per step, next to the sampler's `mean_sampler_step_s`; the probes' passes are not in it, they have their own `seconds`) and `machine` (host, Slurm job ID, `CUDA_VISIBLE_DEVICES`) |
| `problems.jsonl` | One line per problem: question, ground truth, gold answer, `prompt_len`, `gen_len`, `prompt_tokens` (the prompt as fed, `[BOS] question separator`; since 2026-11-17 22:00), final response, answer and correctness |
| `decodes.jsonl` | One line per (problem, `step` 1..S, `decoder` `sample` or `argmax`): `correct`, `answer` (the program's value, or null), `status` (`ok`, `no_function`, `no_answer`, `timeout`, `error:<Type>`, `killed`), `response` text |
| `metrics.npz` | The per-step metrics, below |
| `topk.npz` | `topk_logp`, `topk_id`: (P, S, J, K), the top-K log-probabilities and tokens of $\hat p$, sorted |
| `step0.npz` | Step 0, the first pass's input as weights $q_0$ (NOTATION.md §5, "Step 0"), below. Since 2026-11-17; older recordings get it from `scripts/add_step0.py` (§4.6) |
| `decodes_step0.jsonl` | The lines of `decodes.jsonl` for step 0 (`step: 0`): its decodes, scored the same way. A separate file, so code that reads `decodes.jsonl` as steps 1..S still works |
| `probe_train.npz` | Only with `--probe-train` (since 2026-11-29; NOTATION.md §5, "Probes"). Shapes: n probed passes, P problems, m pairs, D draws, R replicas, J slots. `pass_index`, `t`, `sigma` (n,): the probed passes as 0-based pass indices $k$ (pass $k+1$, at $\tau_k$, on $c_k$); `problem`, `dataset_index` (P,) and `answer` (P, J), the answer $x$ that training corrupts; `pair_a`, `pair_b`, `pair_kind` (m,): `s<a>` is replica $a$ (row $R\,p + a$), `tr<r>` training draw $r + 1$, kind `cross`, `train` or `sampler`; `d_js`, `d_tv`, `d_c`, `d_h` (n, P, m, J) float32, the per-slot distances of each pair; `tr_input_id` (n, P, D, J), the corrupted input tokens; `tr_top1_id`, `tr_top2_id`, `tr_top1_logp`, `tr_top2_logp`, `tr_entropy` (at $T$), `tr_entropy_lo`, `tr_entropy_hi` (at $T_c = 1/\rho$ and $\rho$), `tr_softness` (n, P, D, J) and `s_softness` (n, P, R, J); for $\lvert V\rvert \le 64$ also `tr_logp` (n, P, D, J, $\lvert V\rvert$), all of $\log\hat p$ of the training outputs, and `embed`, the table $E$; `d_e`, $D_E$. With `--replicas`, the sampler's own arrays are in the other files, row $R\,p + a$ |
| `probe_time.npz` | Only with `--probe-time` (since 2026-11-29). Shapes: n inputs (8 levels of each of the kinds `Z`, `Ctr`, `C`, `H`), n_t = 13 times, P problems, J slots. `kind`, `level` ($s$ or $k$), `own_time`, `build_time` (for `Ctr`) (n,); `t_prime`, `sigma` (n, n_t): the 12 times of `meta.json` `probe_time.times`, then the input's own time; `problem`, `dataset_index`, `answer`; `input_id` (n, P, J), the input's top token; `out_top1`, `out_entropy`, `change_js`, `change_vec` (n, n_t, P, J); for $\lvert V\rvert \le 64$ also `input_logq` (n, P, J, $\lvert V\rvert$), the input's log-weights (one-hot for tokens), and `out_logp` (n, n_t, P, J, $\lvert V\rvert$) |
| `config.yaml`, `run.log` | Composed Hydra config; console output. The config is what sampling used, not how the checkpoint was trained: training-only fields that the lab script does not set keep the lab's defaults. For `gsm8k-scratch` it shows `algo.pass_count_probabilities [0, 1]`, temperature regularization off and `pass_objective mean`, whereas the checkpoint was trained with `[0.1, 0.9]`, $\rho = 3$ and `last_only` (its `hyper_parameters`, read on 2026-11-29). Read training settings from the checkpoint's `hyper_parameters`, or from the `config.yaml` that `hf/LAW-cs433` ships with each run |

Shapes use P problems, S steps, J slots and K top tokens. **Step axis:** index s = 0..S−1 is pass s+1, in sampling order, at time `t[s]` (1 down to 1/S); in the paper's indexing that is $n = S - s$. **Slot axis:** index j is sequence position `prompt_len[i] + j`. Prompt slots are not stored in the arrays (the sampler keeps the clean prompt there at every step; its token ids are in `problems.jsonl`), and arrays are padded to the longest generation: entries with `j >= gen_len[i]` are NaN or −1 (`gen_mask`).

`metrics.npz` arrays:

| Array | Shape | Meaning (NOTATION.md §5) |
|---|---|---|
| `problem`, `prompt_len`, `gen_len` | (P,) | GSM8K test index, prompt length, number of generated slots |
| `gen_mask` | (P, J) | True for real slots |
| `t` | (S,) | Diffusion time of each pass |
| `correct_sample`, `correct_argmax` | (P, S) | 0/1: the $\eta_{\mathrm{raw}}$ or argmax decode of $\hat p$ at that step is correct. `correct_sample[:, -1]` is the run's own result. |
| `top1_id`, `top2_id`, `top1_logp`, `top2_logp` | (P, S, J) | Top-1 and top-2 tokens and their log-probabilities. Log-gap = `top1_logp - top2_logp`. |
| `margin` | (P, S, J) | $\hat p(\text{top-1}) - \hat p(\text{top-2})$. Saturates at 1.0 at $T = 0.1$; use the log-gap instead. |
| `entropy` | (P, S, J) | Shannon entropy of $\hat p$, nats |
| `js_prev`, `tv_prev` | (P, S, J) | JS and TV between steps s and s−1 (NaN at s = 0). Recordings made before 2026-11-16 had TV up to 2× too low below ~1e-16; both existing recordings were corrected (see their `meta.json` `note`). |
| `sample_id` | (P, S, J) | Tokens of the $\eta_{\mathrm{raw}}$ decode at each step |

`step0.npz` holds the same quantities for step 0, without the step axis: `entropy`, `margin`, `top1_id`, `top2_id`, `top1_logp`, `top2_logp`, `sample_id` (P, J); `topk_id`, `topk_logp` (P, J, K); `correct_sample`, `correct_argmax` and the task's per-step scores (`wrong_cells_*`, `violations_*`, Maze's `exact_*`, ...) as (P,); and `js_step1`, `tv_step1` (P, J), the JS and TV of step 1 against step 0, which `js_prev` and `tv_prev` leave undefined. Tokens of zero weight are not candidates: a one-hot $q_0$ has `top2_id` −1, `top2_logp` $-\infty$, `margin` 1 and `entropy` 0.

```python
import json, numpy as np
run = 'raw_data/gsm8k-ft50k/steps32_T0.1_n16_bs4_seed1_20261114-182823'
m = np.load(f'{run}/metrics.npz')                 # m.files lists the arrays
acc_per_step = m['correct_sample'].mean(0)        # (S,)
H = np.where(m['gen_mask'][:, None, :], m['entropy'], np.nan)
decodes = [json.loads(l) for l in open(f'{run}/decodes.jsonl')]
```

**Sudoku recordings** (e.g. `raw_data/sudoku-hard/<tag>/`) have the same files and arrays, with $J = 89$ slots (all generated, so no padding) and $K = 12$, i.e. all of $\hat p$. Slot $j$ is cell $(\lfloor j/10 \rfloor, j \bmod 10)$ when $j \bmod 10 < 9$, and a row separator otherwise. In addition:

| Array or field | Content |
|---|---|
| `wrong_cells_sample`, `wrong_cells_argmax` | (P, S) int16: cells of the decoded grid that differ from the solution |
| `violations_sample`, `violations_argmax` | (P, S) int16: constraint violations of the decoded grid, computable without the solution; 0 exactly when correct (NOTATION.md §5, item 7) |
| `decodes.jsonl` | `answer` is the decoded grid as 81 characters (`.` for a non-digit token); `status` is `ok` or `malformed` (a cell without a digit, or a separator slot without the separator); also `wrong_cells` and `violations`. `response` is `tokenizer.decode` of the 89 slots, the format of the lab's `results.json` field `generated`. |
| `problems.jsonl` | `dataset_index` (validation index), `difficulty`, `n_clues`; `puzzle` and `solution` as 81 characters (`.` blank); `puzzle_tokens` and `solution_tokens`, the 89 tokens aligned with the slots; `prompt_tokens`, the 91 tokens of the prompt as fed (`[BOS] puzzle [BOS]`; since 2026-11-17 22:00); `final_correct`, `final_wrong_cells`, `final_violations`, `final_response` |
| `meta.json` | `task: sudoku`, `difficulty`, `dataset` (sizes, seed, cache folder), `checkpoint_source` (HF repo, path, revision), `malformed_decodes`, and `violations_correct_inconsistencies`, which must be 0 |

**Maze recordings** (e.g. `raw_data/maze-hard/<tag>/`) have the same files and arrays, with $J = 400$ slots (all generated, so no padding) and $K = 6$, i.e. all of $\hat p$. Slot $j$ is cell $(\lfloor j/20 \rfloor, j \bmod 20)$. `correct_*` is the valid-solution criterion, the paper's (NOTATION.md §5, item 8). In addition:

| Array or field | Content |
|---|---|
| `exact_*`, `path_correct_*`, `valid_path_*` | (P, S) int8: the lab's three other criteria at every step: exact match with the labelled solution; every labelled path cell marked; a valid shortest path, other cells unchecked |
| `wrong_cells_sample`, `wrong_cells_argmax` | (P, S) int16: cells that differ from the labelled solution (not 0 for a correct grid with another shortest path) |
| `violations_sample`, `violations_argmax` | (P, S) int16: violations of the decoded grid, computable from the maze alone; 0 exactly when correct |
| `decodes.jsonl` | `answer` is the decoded grid as 400 characters (`#`, `.`, `S`, `G`, `o`, `_` for the reserved token); the lab's `generated` format is these characters joined by spaces, so there is no separate `response`. `status` is `ok` or `malformed` (a reserved token). Also `exact`, `path_correct`, `valid_path`, `wrong_cells`, `violations`, and the three terms of the violations: `structure_errors`, `path_cells`, `breaks` |
| `problems.jsonl` | `dataset_index` (validation index), `grid_size`; `maze` and `solution` as 400 characters; `puzzle_tokens` (the maze) and `solution_tokens`, aligned with the slots; `prompt_tokens`, the prompt as fed (the maze again; since 2026-11-17 22:00); `start` and `goal` as [row, column]; `shortest_path_moves` and `shortest_path_cells`; `n_walls`; the final decode's four criteria, wrong cells and violations; `final_response` in the lab's `generated` format |
| `meta.json` | `task: maze`, `grid_size`, `dataset` (generator, sizes, minimum path length, seed, cache folder), `token_ids`, `final_scores` (the lab's four counts for the final decode), `malformed_decodes`, `violations_correct_inconsistencies` (must be 0) and `distinct_decodes_scored` |

### 5.3 Trajectory dashboard (`dashboard/`)

A static web page that plots every recording in `raw_data/`, for choosing and comparing experiments. Build its data, then open the page; it needs no server.

```bash
.venv/bin/python scripts/build_dashboard.py   # raw_data/ -> dashboard/data/
xdg-open dashboard/index.html                                     # or open the file in any browser
```

- **Rebuild after every recording.** The build takes 1–5 s per GSM8K run or 16-puzzle Sudoku run, 9 s for 16 mazes at 256 steps and 19 s for 128 Sudoku puzzles: about 2 min for all 15 experiments of 2026-11-18. It took 6 min until 2026-11-18, when the builder stopped calling `len()` of the GSM8K tokenizer for every token (`Vocab`; 1.6 ms a call); the output is byte-identical and skips recordings whose files have not changed (the stamp is in `data/<id>/entry.json`). It also deletes the data of recordings that no longer exist. Options: `--only <text>` (only paths containing it), `--force`, `--offline` (never download a tokenizer), `--topk K` (top tokens kept per step and slot, default 8), `--raw-dir`, `--out-dir`.
- **Tokenizer.** GSM8K token text comes from the recording's HF tokenizer (`data.tokenizer_name_or_path` in its `config.yaml`, `HuggingFaceTB/SmolLM-135M`), loaded from `.cache/huggingface/`. On a fresh clone that cache is empty, so the first build downloads it (a few MB). Without network, or with `--offline`, tokens are shown as ids (`⟨123⟩`) and the experiment is marked `tokens_text: false`; the next build that can load the tokenizer rebuilds it, even though its files are unchanged. Sudoku and Maze use fixed vocabularies (`GRID_TASKS`) and never download anything.
- **`dashboard/data/` is generated and not committed.** It is about 4 MB per 16-problem run at 32 steps (about 250 KB per problem at top-8, linear in problems × steps × slots); 60 MB for 16 mazes at 256 steps, 914 MB for the 15 experiments of 2026-11-18. The page files (`index.html`, `app.js`, `charts.js`, `stopping.js`, `style.css`) are committed.
- **Why scripts instead of JSON:** browsers refuse `fetch()` on `file://` URLs but do load `<script src>`. So every data file is a script that hands one object to the page. Numeric arrays inside it are zlib-compressed little-endian typed arrays in base64, which the page inflates with `DecompressionStream`.
- **Math** is rendered by KaTeX from cdn.jsdelivr.net. Offline, it falls back to plain text and everything else still works.

**What it shows.** The "Plots" panel at the top has a checkbox per plot and per group. Your choice is remembered in the browser.

| Group | Plots |
|---|---|
| Overview | Headline numbers. Accuracy per step for both decoders, with "correct at some step ≤ $s$", the paper's number and, for Maze, exact match with the labelled solution. Correctness raster: problem × step, sortable; a bar marks the step from which the problem's decoded tokens are final; click a row to open the problem. Sudoku and Maze: wrong cells and violations per step, one line per puzzle or maze. |
| Decoded tokens | Share of slots whose decoded token changed since the previous step; share settled by each step; histogram of settling steps. The first two are pooled, plus one line per problem. |
| Metric distributions | Per metric: a step × value heatmap of the share of slots in each bin. Log bins for log-scale metrics, with exact zeros in their own row. The mean is drawn on top. |
| Per-problem trajectories | Per metric: one line per problem (mean, max or min over its slots). Split by final correctness, with a dot at the step from which each problem stays correct. |
| Settle detection (off by default) | A threshold on one per-problem signal, simulated on the recording and judged by whether it stops each problem only once its correctness has settled ("Settle detection" below): headline numbers against the references; the share of problems stopped settled and the mean NFE against the threshold, every threshold swept; settled share against mean NFE for every signal, with the fixed budget, the oracle and the 0-violations rule; the all-settled NFE against the relaxation $b$ of a time-dependent threshold; the signal per problem with the threshold $\tau(s)$, each problem's settling pass and its stop. |
| Problem explorer | The problem and its answer at every step, for both decoders. The decoded text at step $s$ (the program scored at that step; for Sudoku and Maze, the grid): slider and play, colored by settling or by any metric, hover a token for its top candidates. A decoded-token map and one map per metric over slot × step. Slot detail: $\log p_s^\ell(v)$ of the 5 most likely tokens of each step, down to $-25$ ("Slot detail" below), and every metric over the steps. |
| Compare experiments | Accuracy and the mean of each metric per step, for up to 8 experiments, against step $s$ or progress $s/N$. |

**Controls.** The sticky bar holds the experiment, the slot region, the per-problem aggregate, the decoder and the problem. It scopes every plot.

**Finding an experiment** (since 2026-11-19). The experiment menu groups the recordings by task, one heading per task with its number of recordings. Within a task they are ordered by model and checkpoint, then $N$, $T$, number of problems and seed, then the lab's sampler before its variants (`--init`, then `--state-update`), so each variant sits right under the run it pairs with; the oldest comes first among otherwise equal runs. The experiments table and the compare panel's list use the same order and grouping (`expOrder`, `expGroups` in `app.js`). Under a task heading the options leave out the task; the menu's tooltip gives the selected experiment's full name. Without an experiment in the URL the page opens the newest recording, as before: the index stays sorted newest first. A new task gets its own group from its `task_label`, with no page code.

**One decoder for every plot.** The decoder switch chooses $y_s$, the tokens read out of $p_s$ at step $s$: $\eta_{\mathrm{raw}}$ (sampled, `sample_id`; the default, because it is what the lab's evaluation scores) or $\eta_{\max}$ (argmax, `top1_id`). Everything that depends on tokens follows it: per-step correctness, the decoded text and token map, token changes and settling steps, the bar on the raster, and the content/tail split (and so every per-region metric statistic). The two accuracy curves and the "answer at each step" rows still show both decoders side by side. Until 2026-11-16 the token plots always used argmax while correctness and the regions used $\eta_{\mathrm{raw}}$, so a step could look correct in one plot and unsettled in another. Under $\eta_{\mathrm{raw}}$ each intermediate step is a fresh draw from $p_s$, so part of its token changes is sampling noise, not a change in $p_s$. The state lives in the URL hash (`#exp=…&p=3&slot=99&step=12…`), so a view can be bookmarked. Every chart has a table view with CSV download.

**Sudoku experiments** (`meta.task` is `sudoku`; since BUILD_VERSION 3, 2026-11-16) differ in five places. Everything else, every metric plot included, works as for GSM8K.

- **Slot regions:** blank cells (default), clue cells, or all 89 slots. They come from the puzzle and are the same for both decoders. GSM8K's content/tail split would be wrong here, because the Sudoku tokenizer's EOS id is the row separator. The region menu lists each experiment's own regions.
- **Decoded grid at step $s$** replaces the decoded text. It has the same slider, play, decoder switch, coloring (settling or any metric) and candidate tooltips. Clues are bold, a red digit with a corner mark differs from the solution, and cells outside the region are grey and uncolored. Beside the grid: solved or not, wrong cells, violations, and cells changed since $s - 1$, plus any separator slot holding another token.
- **Problem card:** the puzzle and its solution as small grids, the number of clues, and the final wrong cells and violations.
- **Answer at each step:** each cell shows the number of wrong cells (✓ when solved). The labels are drawn only where they fit, so at 100 steps they are in the tooltip and the table.
- **Compare:** an experiment that lacks the chosen region (GSM8K under "blank cells", Sudoku under "content") uses its own default region, and the card says so.

**Maze experiments** (`meta.task` is `maze`; since BUILD_VERSION 4, 2026-11-17) work like Sudoku's, with:

- **Slot regions:** open cells (the default: the cells where the path can go), path cells (those marked `o` in the chosen decoder's final decode; they follow the decoder, as GSM8K's content slots do), walls with start and goal, and all 400.
- **Decoded maze at step $s$** in place of the decoded text, with the same slider, play, decoder switch, coloring and candidate tooltips. Walls are dark squares (light in the dark theme), S and G letters, path cells dots: blue on the labelled path and pink off it, since another shortest path is also correct. A blue ring is a labelled path cell left unmarked, and a red corner a cell that does not copy the maze. Beside the grid: solved or not, the violations, path cells against a shortest path's, cells not copied, cells that differ from the label, cells changed since $s - 1$.
- **Problem card:** the maze and the labelled solution as small grids, the shortest path's length, the open cells, and the final decode (solved with the labelled path or another one; otherwise its violations and wrong cells).
- **Answer at each step** and the problem menu show the **violations** (Sudoku: the wrong cells), because a correct maze can differ from its label.
- **Accuracy per step** adds a thin line for exact match with the labelled solution, the metric of prior work (paper, Suppl. D.5).

**Step 0** (BUILD_VERSION 5, 2026-11-17). For a recording with `step0.npz`, the builder puts step 0 in front of every per-step array (`with_step0` in `build_dashboard.py`), so every plot runs over steps $s = 0, \dots, N$: accuracy, raster, token changes and settling, metric distributions and trajectories, the answers, the decoded text, grid or maze (the slider starts at "s = 0: the input"), the maps, the slot detail and the compare panel. The summary's `dims.s0` is the first step (0, or 1 for a recording without step 0, which is shown as before), and the index entry's `first_step` the same. What changes with step 0:

- JS and TV are defined from step 1 on (step 1 against the input), and undefined at step 0. Token changes at step 1 count the change from the input.
- A slot settles at step 0 if its input token is already its final token and never changes; per problem, "tokens final from" is −1 for an empty region (it was 0).
- "Problems that oscillate" counts correctness changes between predictions only (steps 1..N), so the always-wrong input does not add one.
- A one-hot input has an infinite log-gap and top-2 surprisal: the builder turns infinities into NaN, so they are not drawn at step 0. Zero-weight top-K entries (id −1) are skipped by every candidate list. In the slot detail, a token drawn at one isolated step (such as the random token $z$ at step 0) is a dot.
- The details of the experiment say what step 0 is ("Step 0" row) and whether `add_step0.py` added it.

Checks (2026-11-17): the step-0 arrays against numpy references (TV and JS of step 1 against step 0 to 1e-7, entropy of the `gauss` weights equal to `init_stats`, sampled decodes with nonzero weight); a build of a recording without step 0 identical to its BUILD_VERSION 4 build except for three new keys; headless Chrome renders GSM8K, Sudoku with both starts, and a recording without step 0 with no console error.

**Prompt, slot types and the whole sequence** (BUILD_VERSION 6, 2026-11-17). Only the generated slots start random. The lab's sampler draws $z$ for the whole context and then writes the prompt into positions $0, \dots, P-1$ (`_project_prefix`, `github/law/samplers.py:961-969`), and keeps their clean embeddings at every step. Sudoku's clue cells and Maze's walls, start and goal are generated slots whose answer repeats the prompt, so they start random like the others. In the recordings, they match the prompt at step 0 only at chance level: 8–10% of the Sudoku clue cells ($1/12$) and 16% of the Maze fixed cells ($1/6$).

- **Prompt tokens.** Every problem file has `prompt` = `{tokens, bos}`: the token ids at positions $0, \dots, P-1$, and the positions holding a `[BOS]`, shown as `⟨bos⟩` (GSM8K's BOS id is also its EOS). The builder takes them from `problems.jsonl` `prompt_tokens` (recordings since 2026-11-17 22:00). For older recordings it rebuilds them (`prompt_tokens()` in `build_dashboard.py`): `[BOS] puzzle [BOS]` for Sudoku, the maze for Maze, and for GSM8K `[BOS] question separator` with the recording's tokenizer and `data.separator`, as `dataloader.get_gsm8k_test_dataset` does. Each is checked against `prompt_len`. A recording whose prompt cannot be rebuilt gets no whole-sequence option (`has.prompt` false). Checked on 2026-11-17: the prompts in the built data equal the lab's tokenized datasets for all 768 problems of the 15 experiments, and in smoke recordings of all three tasks the recorded `prompt_tokens` equal the rebuilt ones. The GSM8K separator is the two characters `\n` (tokens `\`, `n`), not a newline. The lab's configs write `separator: '\n'` in single quotes, which YAML does not unescape, in training (`tiny-gsm.yaml`) and evaluation alike.
- **Slot options.** The menu names are the same for every task: "Generated content" (GSM8K: the program; Sudoku: blank cells; Maze: open cells), "Copies of the prompt" (clue cells; walls, start and goal), GSM8K's "Tail (EOS, [PAD])", Maze's "Path cells", "All generated slots", and **"Whole sequence (prompt + generated)"** (`seq`, a page option, not a region of the data). With it, the problem views show the prompt before the generated slots:
  - the decoded text, in gray;
  - the Sudoku and Maze views, the prompt grid to the left of the generated one;
  - the token and metric maps, as blank columns: the prompt is the same at every step and has no per-step data.
  
  Hovering a prompt token gives its position and token. The experiment-level plots and the compare panel have no data for the prompt, so they aggregate every generated slot, as under "All generated slots" (`dataRegion()` in `app.js`).
- **Slot types.** Wherever a view mixes several types, a thin strip on top of each token, cell or map column marks its type, with a legend. The types are: prompt (gray), generated content (aqua), generated copy of the prompt (violet: Sudoku's clues and row separators, Maze's walls, start and goal), and tail (yellow: GSM8K's final EOS and `[PAD]`, from the chosen decoder's final decode). The views are the decoded text, the grids and the maps (`band` in `charts.js` `heatmap`). The strip is a background image, so it sits above the settling or metric tint without replacing it. The hues are slots 3, 7 and 4 of the palette, which no metric, settling or correctness color uses; the palette validator passes them as a set, all pairs, in both modes. The map views no longer draw the "final EOS" line, because the strip shows where the tail starts.

Checks (2026-11-17): the prompt rebuild against the lab's datasets (above); headless Chrome renders all three tasks with no console error, under the whole sequence, "All generated slots", a single-type region, metric coloring, and the compare panel with all three tasks under the whole sequence.

**Regions in the data** (BUILD_VERSION 4): every problem file holds, per decoder, a bit mask of each slot's regions (bit $r$ = the summary's `regions[r]`), and the page reads the slots of a region from it, for any task. A new task's regions need code in `build_dashboard.py` only.

Checks (2026-11-17): 20 numpy recomputations of the Maze data (the regions of every problem and decoder, correctness, exact match, wrong cells, violations, settling, token changes, per-region entropy statistics). The GSM8K and Sudoku data are identical to a BUILD_VERSION 3 build except for the new masks and keys, and the masks select the same slots as the page's old region code in all 15 experiments. Headless Chrome rendered all three tasks with no console error: a solved and a failed maze, the dark theme, region "all" with metric coloring, the argmax decoder, and the compare panel with all three tasks.

Checks (2026-11-16): 27 numpy recomputations of the Sudoku data, covering regions, correctness, wrong cells, violations, settling, token changes and per-region entropy statistics. The two GSM8K experiments' data are identical to the BUILD_VERSION 2 build except for four new summary keys. Headless Chrome rendered every plot with no console error under each region, both decoders, settling and metric coloring, the compare panel with mixed tasks, the dark theme and a 500 px window (headless Chrome's minimum), without horizontal scrolling.

**Settle detection** (BUILD_VERSION 7, 2026-11-18, as "Stopping rules"; Pablo's request: a threshold on one existing metric, every threshold swept, per experiment, possibly time-dependent). Since 2026-11-24, at Pablo's request, the group judges a threshold by whether it stops each problem only once the problem has settled, not by the accuracy it keeps, and it is **off by default** (tick it in the Plots panel). The group simulates early stopping on the recording; nothing is re-run, because stopping does not change the trajectory before the stop. Definitions: NOTATION.md §5, "Stopping rules and settling".

- **Settling.** Problem $i$ settles at pass $s^\star_i$, the first pass from which the correctness of its decode under the bar's decoder no longer changes up to pass $N$. A stop is **settled** when it comes at or after $s^\star_i$, and **early** before it, whatever the decode there: two problems whose correctness alternates 0, 1, 0, 1, … and 1, 0, 1, 0, … keep the accuracy when both stop after pass 1, and both stops are early. The problem card of the explorer shows $s^\star_i$ ("Correctness settles at").
- **The rule.** Per problem, a signal $x_i(s)$ at passes $s = 1, \dots, N$: a metric reduced over the problem's slots of the bar's region (the **worst slot**, i.e. the max of a metric whose low values mean settled and the min of a high one, or the **mean**), or the share of those slots whose decoded token changed since $s - 1$. The direction of each metric is `settled` in `METRICS` (`build_dashboard.py`): low for entropy, JS, TV, top-1 surprisal and token changes; high for margin, log-gap and top-2 surprisal. A metric without it is not offered. The rule stops problem $i$ after the first pass whose signal crosses $\tau(s)$; one that never crosses runs all $N$ passes, which is always settled. The answer is the decode at the stop under the bar's decoder, and the cost is $s$ NFE. Step 0 is never a stop.
- **Thresholds.** Constant, or relaxing by $b$ decades from pass 1 to pass $N$, linearly in $s$ or in $\log s$ ($b > 0$ always relaxes, whatever the direction). The page sweeps every threshold $\tau(1)$ exactly and marks the **all-settled threshold**: the one with the fewest mean NFE that stops every problem settled, ties to the most conservative. A larger threshold only moves stops earlier, so it is the last one before the first early stop. The dashboard chooses and scores the threshold on the same problems (in-sample). `scripts/stopping_rules.py` evaluates thresholds on held-out folds (§5.5). The accuracy at the stop is still shown, as a thin line and in the tooltips and tables.
- **References.** The full run; the **oracle**, every problem stopped at its own settling pass (mean $s^\star_i$), the fewest mean NFE with every problem settled; the **fixed budget**, every problem stopped after the same pass, whose settled share at pass $s$ is the share of problems with $s^\star_i \le s$ (all of them from the latest $s^\star_i$ on); for Sudoku and Maze, stopping at the first decode with **0 violations**, with its settled share.
- **Causal regions.** A region the bar takes from the final decode (GSM8K's content and tail, Maze's path cells) would let a rule peek at the future. For the rules, the builder recomputes every region from the decode at each pass, with the same code (`task_regions`), and stores, per stream, region, problem and pass, the mean, min and max of every metric and the share of changed tokens over the region at that pass, for each region whose slots change over the passes (summary `stop.signals[<stream>][<region>]`; step 0 is NaN). The other regions come from the puzzle or the maze and serve as they are. A region change in another task needs no code here.
- **Controls** in the group header: signal, worst slot or mean, schedule, $b$. Clicking a sweep chart chooses a threshold ("Back to the all-settled threshold" resets it), and clicking the relaxation chart sets $b$. The state is in the URL hash: `ssig`, `sagg`, `ssch`, `sb`, `stau` (the chosen $\tau(1)$), `sx` (linear or log step axis of the per-problem plot). A new signal, reduction, schedule, $b$, experiment, decoder or region resets the chosen threshold.
- **Panel ids.** `settle_kpis`, `settle_sweep`, `settle_trade`, `settle_time`, `settle_traj`, all with `default: false`. Until 2026-11-24 they were `stop_*` and on by default. The page remembers each browser's choice of plots by id (`localStorage` `lawdash.plots`), so the new ids make the new default apply in a browser that had saved the old ones.
- **Code.** The math is `dashboard/stopping.js` (`window.LawStop`; no page code): the settling passes (`settlePass`); the score $q_i(s) = \pm\log_{10} x_i(s) - b\,\varphi(s)$, so a rule stops at the first $q_i(s) \le \theta$, $\theta = \pm\log_{10}\tau(1)$; an exact sweep over the record lows of each problem's $q$ (O($PN \log PN$)), which tracks the settled share, the early stops, the passes after settling, the accuracy and the NFE; the all-settled threshold (`allSettled`); the oracle and fixed budget (`settleRefs`) and the verifier. Sweeps are cached per experiment, decoder, region and rule. The per-signal table of the "settled stops against NFE" card computes every signal with the best $b$ (about 270 sweeps) only when opened.

Checks (2026-11-18, for the accuracy criterion): the builder's per-pass signals equal an independent computation from `raw_data/` (float32 rounding only; GSM8K content, Maze path, both decoders, entropy, TV and token changes). `stopping.js` agreed with `scripts/stopping_rules.py` in 620 checks.

Checks (2026-11-24, settle detection): `stopping.js`, run in headless Chrome on the signals and correctness of 6 recordings (GSM8K, Sudoku, Maze; $N$ from 64 to 2048; with and without a step-0 row), agrees with `scripts/stopping_rules.py` on all 384 rules (2 decoders × 8 signals × 4 schedules): settling passes, all-settled NFE and stops, settled share, accuracy and passes after settling there, oracle, fixed budget and verifier (3,712 comparisons); its incremental sweep equals stops recomputed from scratch at 5,950 sampled thresholds. Headless Chrome under `ulimit -Sn 1024`: with a fresh profile, and with a profile that had saved the old `stop_*` panels as shown, the group is hidden and its boxes unticked; switched on through the page's own "None" and group boxes, it renders with no console error on 6 experiments (GSM8K, Sudoku, Maze, $N = 2048$, a `flow` recording; both decoders, Maze's path cells, a chosen threshold, a relaxing threshold, token changes, both step axes, the dark theme). Fixed on the way: a plot switched on in the Plots panel was not drawn until the next change of state (`afterToggle` read the card's hidden state after `syncPanel()` had shown it), so it stayed empty, or showed an older state, since the dashboard's first version.

**Models and paper numbers.** Each experiment is labelled by its model (`meta.model`, or the model of `models.toml` whose checkpoint it used), and the "paper" line and column come from that model's `[<model>.paper]` table when the recording's temperature and NFE are in it. Editing `models.toml` rebuilds every experiment on the next build.

**Sampler variants.** A recording made with a variant update, initial state or time conditioning (§4.6, `--state-update`, `--init`, `--time`) says so wherever experiments are named: the Init and Update columns and the "t schedule" column of the experiments table (the schedule in words, e.g. "lab grid over passes 1–180 …, then t = 1 for passes 181–2048"; the `--time` spec in its tooltip), the experiment menu (`· gauss init · flow update`, `· time lab180-const1`), the compare panel's legend, the headline subtitle, and the "Initial state", "State update" and "Time conditioning" rows of the experiment's details, with their formulas (and, for an init, the statistics of its weights $q$). A `lab<M>-const<v>` run also gets a vertical line between steps $M$ and $M + 1$ on every per-step line chart (`x.marks` in `charts.js`), where it leaves the lab's grid. The experiment lists order the schedules of one setting as `lab`, then `lab<M>-const<v>`, then `const<v>`, and the accuracy plot's readout gives the $t$ of the step (`metrics.npz` `t`). Entries built before 2026-11-23 have no `time` field and count as `lab`. (Until 2026-11-23 the $t$ column of the accuracy table was one pass off on recordings with step 0, showing pass $s + 1$'s $t$ at step $s$.) Its paper number is still shown, labelled as the lab's LAW sampler, because the paper has no number for a variant. To compare a variant with its lab-sampler run, tick both in the compare panel.

**Slot detail** (2026-11-29, Pablo's request). Its log-probability chart draws, at each step $s$, the 5 most likely tokens $v$ with $\log p_s^\ell(v) > -25$, on an axis fixed to $[-25, 0]$ nats. Each token is one line, drawn only at the steps where it is among them, so at most 5 lines run at once: a line breaks where its token leaves them, and a token drawn at one step alone is a dot (`dots: 'lone'` in `charts.js`, sized to the step spacing). Colors follow the token: the final token of the bar's decoder takes the palette's first color, the others the next ones by first appearance; past the palette's 8 colors, the tokens drawn at the fewest steps are gray ("other tokens") and the tooltip names them. The tooltip lists the step's drawn tokens, most likely first, and the card's table gives the token and $\log p$ of ranks 1 to 5 at each step, blank where the chart draws none. Every recording keeps at least the top 6 tokens per step (GSM8K 16; Sudoku 12 and Maze 6, their whole vocabularies), step 0 included, and the build keeps 8 (`--topk`), so the chart is complete for every recording without a rebuild. A build that keeps fewer than 5 shows the ranks it has and says so. Until 2026-11-29 the chart drew the first 6 tokens that were ever top-1 or top-2, each only where it was in the kept top 8, on a free axis, so a slot whose later candidates came after those 6 went blank: problem 8, slot 152 of the GSM8K run at 64 steps and $T = 0.3$ was blank for its last 57 of 65 steps, its final token never drawn.

Checks (2026-11-29): for 7 slots (GSM8K at 32 and 64 steps, with the `gauss` init, Sudoku at 100 and 2048 steps, Maze at 16 and 2048; up to 23 tokens and 2,049 one-step dots per slot), the table equals the top 5 above $-25$ recomputed from `raw_data/` at every displayed step, and its top-1 column equals the old page's; headless Chrome renders every card of those experiments with no console error, in both themes.

**Derived quantities** (computed by `build_dashboard.py`; definitions in NOTATION.md §5):

- Per decoder (`DECODERS` in `build_dashboard.py`, each with its `tokens` array): slot regions, **content** ("Generated content (the program)") = the slots before the first EOS or `[PAD]` of that decoder's final decode, i.e. the program; **tail** = from there on; **all** = every generated slot. About 70% of the pilot's slots are tail, so the default region is content. Sudoku: `TASK_REGIONS` (blank, clue, all), from the puzzle. Maze: open and fixed (walls, start, goal) from the maze, path from each decoder's final decode, all.
- Log-gap = `top1_logp - top2_logp`.
- Per decoder: the settling step of every slot and the token changes between steps, from its own tokens.
- Per decoder, step and region: mean, 5/25/50/75/95% quantiles, share of exact zeros, and a histogram. Per decoder, problem, step and region: mean, min and max over slots.
- `top1_logp` and `top2_logp` are shown as surprisals $-\log p$ on a log axis. Their plots are off by default.

**Differences between experiments** come from the data: number of problems, steps, slots and top-K, and which metrics and decoders exist. A plot whose data an experiment lacks is skipped, with the reason. Checked on synthetic recordings: 8 or 16 steps, 100 or 200 slots, an unknown metric, no correctness, no top-K, no tokenizer.

**Adding a quantity.**

1. **A float array of shape (P, S, J)** (problem, step, slot) in `metrics.npz` needs no code. The next build picks it up, and every per-metric plot and checkbox appears for it: distribution, trajectories, map, slot detail, compare. For a proper label, LaTeX symbol, unit and axis scale, add an entry to `METRICS` in `scripts/build_dashboard.py`; the next build then redoes every experiment.
2. **Anything else** (another shape, a per-problem value, a new kind of plot):
   - In `build_dashboard.py`, put the data in the summary (experiment level) or problem files, and record its availability in `has`.
   - In `dashboard/app.js`, write a render function (§5 of the file) and register it in `buildCatalog()` (§3) with `needs`. `needs` returns the reason the plot cannot be drawn for an experiment, or null.
   - Bump `BUILD_VERSION` if the file format changes.

**Checks.** The data were validated against numpy recomputations from the raw arrays: accuracy, content lengths, settling steps, top-1 change and settled fractions, per-step means, per-problem aggregates, histogram and zero counts, tokens and top-K (31 checks, 2026-11-14). To see the page render without a display:

```bash
google-chrome --headless=new --window-size=1400,3000 --virtual-time-budget=10000 \
  --screenshot=/tmp/dashboard.png "file://$PWD/dashboard/index.html"
```

Start headless Chrome under `ulimit -Sn 1024`. Its renderers inherit the shell's open-file limit (524288 in a terminal here), while the desktop Chrome's renderers have 1024, and a page that runs out of file descriptors fails only there (2026-11-24: "Failed to fetch", §8).

### 5.4 Sharing recordings: export and import

`raw_data/` is local only. Recordings travel between teammates as `.tar.gz` archives made by `scripts/recordings.py` (standard library only: any `python3` runs it, no venv needed).

```bash
python3 scripts/recordings.py list                      # local recordings, size, id
python3 scripts/recordings.py export --all              # every recording
python3 scripts/recordings.py export steps256_T1_n128   # one (or several): path under raw_data/, unique part of it, or id prefix
python3 scripts/recordings.py import FILE.tar.gz        # add what you don't have; -n = dry run
.venv/bin/python scripts/build_dashboard.py   # after an import
```

- **Archives** go to `exports/recordings_<name>_<date>.tar.gz` (ignored by git), or to `-o FILE`. Inside: `manifest.json` (each recording's path, id, and every file's sha256 and size) and `recordings/<path>/<files>`. All 4 recordings of 2026-11-16 (194 MB) make a 161 MB archive in about 3 s.
- **Id of a recording** = sha256 over the sorted list of (file sha256, relative file name) of its folder, hidden files skipped. It does not depend on where the folder is or what it is called, so a renamed copy is still recognised as the same experiment.
- **Import only adds; it never deletes or overwrites.** A recording whose id exists locally under any path is skipped. A new one goes to `raw_data/<its path>`; if that folder exists with different content, it goes to `raw_data/<path>__<id[:8]>`. Files are extracted to a hidden staging folder `raw_data/.import-*`, checked against the manifest's sha256, and moved in with one rename, so an interrupted import leaves no partial recording. Only regular files are extracted; paths with `..` or absolute paths are refused. Example: you have A, B, C, a teammate has A, B, D; after importing your `--all` archive they have A, B, C, D.
- `--raw-dir DIR` points any command at another folder (used to test the script on copies).
- **Adding step 0 changes a recording's id** (two new files, and `meta.json`). A teammate who imported the recording before 2026-11-17 and imports it again gets a second copy at `raw_data/<path>__<id[:8]>`; they should delete their old copy first, or add step 0 themselves with `scripts/add_step0.py`.

### 5.5 Settle detection offline

`scripts/stopping_rules.py` simulates the dashboard's settle-detection rules (§5.3, "Settle detection"; NOTATION.md §5) straight from `raw_data/`, for every recording at once, and adds what the page does not: a step cap as a control, and cross-validation. It needs no GPU and runs nothing; the 16 lab-sampler recordings take about 3 min with cross-validation (`--no-cv` is faster). Until 2026-11-24 it judged the rules by the accuracy they kept (the "no-loss" threshold; git history).

```bash
.venv/bin/python scripts/stopping_rules.py                        # every lab-sampler recording, eta_raw
.venv/bin/python scripts/stopping_rules.py --decoder argmax --only maze-hard
.venv/bin/python scripts/stopping_rules.py --signals entropy:worst,tv_prev:mean,change --region all --no-cv
.venv/bin/python scripts/stopping_rules.py --include-variants --json /path/out.json   # flow recordings too; every number to JSON
```

- **Signals:** `metric:worst`, `metric:mean` (metric keys of `METRICS` with a `settled` direction: `margin`, `log_gap`, `entropy`, `js_prev`, `tv_prev`, `top1_logp`, `top2_logp`) and `change`. **Region:** the task's first by default (GSM8K content, Sudoku blank cells, Maze open cells), taken from the decode at each pass as on the page. It imports `METRICS`, `GRID_TASKS`, `TASK_REGIONS` and `task_regions` from `build_dashboard.py`, and computes the signals in float32 as the builder does, so its in-sample numbers are the page's.
- **Families:** `const`; `lin` and `log` (relaxing by $b$ decades, $b$ over `B_GRID` and 0); `cap` (a constant threshold plus a step cap $c$: every problem stops after pass $c$ at the latest, $c$ over 24 log-spaced values; a cap below the latest settling pass stops some problem early whatever the threshold).
- **Per signal and family:** the in-sample all-settled NFE (the fewest mean NFE with every problem stopped at or after its settling pass), split over the problems whose full run ends correct and wrong, and the best $b$ or $c$; then the cross-validated share settled and mean NFE (`cv_settled`, `cv_nfe`, and `cv_acc` in the JSON). To cross-validate, the threshold and $b$ (or $c$) are chosen on the other problems: the fewest training NFE with every training problem settled, ties to the smaller $\lvert b\rvert$, then to the smaller threshold. They are then applied to the held-out ones: leave-one-out up to 32 problems, else 16 random folds (seed 0). **Per recording:** the full run, the oracle (mean settling pass), the fixed budget (the latest settling pass) and the 0-violations rule with its settled share.
- The lab-sampler recordings only, by default. The `flow` variants answer late and save little (`--include-variants`).
- The adaptive stopping study fits single-signal thresholds on A to flag done and doomed runs, then evaluates them on B and on the extra GSM8K test set C. [Single-threshold baseline](experiments_pablo/settled_wrong_detection/AGENTS.md#single-threshold-baseline)

## 6. Lab sampling scripts without a model

`run_lab_sample.sh` also accepts the path of any script in `github/law/scripts/sample/`, with the checkpoint the script defaults to under `checkpoints/` (download it by its path in `hf/law`, §3.3) or `CKPT_PATH`. To record trajectories, or to run it often, register it as a model instead (§4.7).

- **Other TinyGSM runs** (`github/law/scripts/sample/tinygsm/**`): same procedure, timings and memory as §4. The main ones are registered (`gsm8k-ft15k`, `gsm8k-scratch`); `tinygsm/finetune/duo_original/duo-250000.ckpt`, the Duo starting point, has no sampling script under `law/` and would need the Duo sampler setup.
- **Carry ablations and LDDM-style runs** (`hidden-replace`, `ee-add`) use `algo=law_carry_ablation`. They should work the same way through the wrapper. Not tested yet; the recorder supports `algo=law` only.
- **OWT** (`github/law/scripts/sample/owt/**`): untested here, and expensive. These scripts generate 32 batches × 16 samples of length 1024 (`STEPS` default 1024) and score generative perplexity with GPT-2 Large (`eval.compute_generative_perplexity=True`; downloads about 3 GB and needs extra VRAM). Expect to lower the batch size and raise `sampler.num_sample_batches` to keep 512 samples, possibly to drop the perplexity step, and to add packages. Document the procedure here once it works.
- **Maze**: the main run's checkpoints are released since 2026-11-17 (`maze-hard*`, §3.1); the task is supported (§4.7). The paper's other Maze runs (Table 5) have none.
- **Sudoku**: only the main run's hard-puzzle checkpoints are released (`sudoku-hard*`, §3.1); the other Sudoku runs and difficulties have none.

## 7. Local patches

Nothing in `github/law/` is modified. Everything below lives in our own folders at the repo root (`shims/`, `scripts/`) and only takes effect through our scripts.

### 7.1 flash-attn stand-in (`shims/flash_attn/`)

- **Why:** `github/law/models/dit.py` and `models/flm_dit.py` run `import flash_attn` at module level. flash-attn has no Turing (sm_75) kernels, and its wheels must match torch/CUDA/Python exactly.
- **What the LAW path uses:** only `flash_attn.layers.rotary.apply_rotary_emb_qkv_`, in `DDiTBlock.forward`. Attention itself already goes through `torch.nn.functional.scaled_dot_product_attention`, because `softcap == 0` and attention is non-causal.
- **What the stand-in does:**
  - Rotary embeddings are computed in fp32 and written back in the input dtype, in place, like flash-attn's Triton kernel.
  - `flash_attn_func` and `flash_attn_qkvpacked_func` are SDPA or plain-PyTorch versions, for the AR baseline (causal, KV-cache with bottom-right alignment) and for `softcap > 0`.
- **Verified** by `scripts/check_shim.py` against the classic non-flash formula `qkv*cos + rotate_half(qkv)*sin`, built from the lab's own `Rotary` and `rotate_half`. It is bit-exact in fp32 and bf16, and the attention paths match SDPA exactly. Re-run it after updates.

### 7.2 CPU checkpoint loading (`shims/law_local_main.py`)

- **Problem:** Lightning restores every checkpoint tensor to the device it was saved on, which is the GPU. The whole 2.7 GB checkpoint (weights, EMA weights, Adam state) therefore lands in VRAM. After `load_from_checkpoint`, 3.2 GiB was allocated; `gc.collect()` freed 1.9 GiB of it, because the unused part sits in a reference cycle. Whether that garbage was still there at the first batch depended on when Python's GC ran, so batch 8 and even batch 4 ran out of memory.
- **Fix:** `law_local_main` wraps `lightning.pytorch.core.module._load_from_checkpoint` to use `map_location='cpu'` and run `gc.collect()` afterwards. It then runs the lab's `main.py`, unchanged, as `__main__`.
  - Every eval mode in `main.py` moves the model to the GPU itself (`model.to(fabric.device)`, or the Trainer for `ppl_eval`).
  - The EMA weights are copied exactly into the GPU parameters (`ema.copy_to`) and simply stay on the CPU. Net weights on the GPU: 1.25 GiB.
- Only applied when the command has `mode=` other than `train`. Results are identical: the patch changes where tensors live, not what is computed.
- It relies on a private Lightning function, so `lightning==2.5.1` is pinned. If Lightning is upgraded, check that `_load_from_checkpoint` still exists in `lightning/pytorch/core/module.py`.

The team’s `law-epfl-unibas/gsm8k/model.ckpt` contains model and EMA weights without the full Lightning training state. The wrapper and trajectory recorder use [law_compact.py](shims/law_compact.py) for that path. It checks the vocabulary and special tokens, loads the state strictly on CPU, and restores the EMA for the normal evaluation step. The [replication compatibility check](experiments_pablo/settled_wrong_detection/adaptive_stopping_replication/check_models.py) also checks the tokenizer against the supplied tokenizer and compares every loaded EMA tensor with the team’s native implementation. Other checkpoints still use Lightning.

### 7.3 `python` stand-in and appended overrides (`scripts/bin/python`)

The lab scripts hard-code `loader.eval_batch_size=128` and call `python -u -m main ...`, and their arguments cannot be extended. `run_lab_sample.sh` therefore puts `scripts/bin/` first on `PATH`. The stand-in swaps `-m main` for `-m law_local_main` and appends the overrides in `LAW_EXTRA_OVERRIDES`. Hydra keeps the **last** value of a repeated key (checked with `--cfg job`), so ours win. The stand-in prints the final command to stderr, and it appears in `run.log`.

### 7.4 Precision on Turing

The backbone hard-codes `torch.amp.autocast('cuda', dtype=torch.bfloat16)` (models/dit.py:688). The RTX 2060 has no bf16 tensor cores, so PyTorch emulates bf16 (`torch.cuda.is_bf16_supported()` is True, but False with `including_emulation=False`). We keep it, so the numerics follow the lab's bf16 runs. The cost is speed:

| Operation | fp32 | emulated bf16 | fp16 |
|---|---|---|---|
| Matmul (DiT MLP, output layer) | 3.7–5.2 TFLOPS | 3.2–3.3 TFLOPS | 23 TFLOPS |
| SDPA, B=8, H=12, S=512 | 2.2 ms | 5.1 ms | 0.5 ms |

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `torch.OutOfMemoryError` on the first batch | Run through the wrapper or `-m law_local_main`, not `-m main` (§7.2). Close GPU-heavy apps (browsers use about 0.5 GB; check `nvidia-smi`). Lower `BATCH_SIZE`. |
| `ModuleNotFoundError: flash_attn` | `shims/` is not on `PYTHONPATH`. Use the wrapper or §4.2. |
| `Missing checkpoint: ...` | Download it with the `download.sh` command the wrapper prints. |
| Subset gives the same number of records as before | Stale GSM8K cache (§4.3 pitfall). Use `NUM_EXAMPLES` or a fresh `CACHE_DIR`. |
| `__pycache__/` appears in `git -C github/law status` | Something ran Python without `PYTHONPYCACHEPREFIX`. Delete those folders. |
| Warning "checkpoint was produced with Lightning v2.6.5, newer than v2.5.1" | Harmless. The weights load, strict key matching passes, and the version the lab pins is used. |
| `FutureWarning: clean_up_tokenization_spaces` | Harmless (transformers 4.45). |
| Stopped a run early and there is no `results.json` or `rank_0000.json` | Expected: `main._sample_gsm8k` keeps all generations in memory and only writes and scores them after the last batch. A stopped run gives no partial accuracy. For quick numbers, use `NUM_EXAMPLES`. |
| Accuracy far below the paper | Compare like for like: the same STEPS (NFE), temperature and checkpoint (`experiments_pablo/RESEARCH_PLAN.md` §8). 64 NFE is far below the paper's 1024. |
| Dashboard says "No data yet" | Its data are not built: run `scripts/build_dashboard.py` (§5.3), then reload. |
| `[dashboard] tokenizer ... unavailable (OSError: We couldn't connect to 'https://huggingface.co' ...)`; tokens show as `⟨123⟩` | The tokenizer is not in `.cache/huggingface/` (fresh clone) and could not be downloaded. Re-run the build with network; it fetches the tokenizer and rebuilds the affected experiments (§5.3). |
| `pip install -U huggingface_hub` fails with `externally-managed-environment` | Debian/Ubuntu protect the system Python (PEP 668). Not needed here: `scripts/download.sh` uses the venv's `hf`. For the repo's `scripts/lab.sh download`, use `pipx install huggingface_hub`. |
| A new recording is missing from the dashboard | Rebuild (§5.3); the page only knows what `dashboard/data/index.js` lists. |
| Dashboard math shows as plain text (`p_s`, `H_s^ℓ`) | No network: KaTeX comes from cdn.jsdelivr.net. Harmless. |
| Every plot of one experiment says "Could not draw this plot: Failed to fetch" | Fixed on 2026-11-24: reload the page. The page inflated a data file's arrays all at once through `Blob` streams, each holding one of the renderer's file descriptors, and a 2048-step Maze summary (818 arrays) needed about 1000, past the desktop Chrome's limit of 1024 per renderer on Linux. It now inflates without `Blob` or `Response` (48 descriptors open at the peak), and a decode error names the file and the cause. |
| A dashboard plot says "Skipped for this experiment" | The experiment lacks the data the plot needs; the note names it. Expected for older or other-task recordings. |
| A piped run (`... \| grep ...`) stops right after starting | If the filter fails (for example `ugrep` rejects the pattern), the run dies of a broken pipe. Write to a file or `/dev/null` and read `run.log` instead. |
| Sudoku eval: `IndexError: list index out of range` in `datasets` (`concat_tables`) | A subset copy whose train split is empty (written before 2026-11-16 15:46): `datasets` cannot reload a 0-row split. Delete `data_cache/sudoku_<difficulty>_first<N>/` and rerun; `sudoku_data.py` now keeps one train row. |
| The first Maze run sits for about 20 min before sampling | It generates the 2,000 mazes once (`maze_data.py`, §4.7); later runs load them from `data_cache/`. |
| Maze accuracy lower in the lab's log line or `results.json` `accuracy` than in the recorder | The lab's `accuracy` and `num_correct` are exact match with the labelled path. The paper, the recorder's `correct` and `summarize_runs.py` count any shortest path (`valid_solution_accuracy`). |
| Sudoku puzzles or accuracy differ from expectations | The dataset folder must be `sudoku_<difficulty>_train48000_valid2000_seed42` (§4.7: changing `data.num_valid` or `data.num_train` changes every puzzle). |
| `This lab script has no default checkpoint under checkpoints/` | A lab script given by path whose default checkpoint is a training output (Maze, Sudoku). Use a model name (§3.1), register one (§4.7), or pass `CKPT_PATH`. |
| `Unknown model '...'` | Not in `models.toml`; the message lists the models. `scripts/registry.py` shows them with their tasks and whether they are downloaded. |
| `No lab repo hf/<name>` from `download.sh` | The model's checkpoint is in a lab repo that is not a submodule here: `scripts/lab.sh init` (after a fresh clone or a teammate's `add`), or `scripts/lab.sh add <owner>/<name>`. |

## 9. Map of the lab code used by GSM8K, Sudoku and Maze evaluation

| Step | Where (`github/law/`) |
|---|---|
| Entry point, mode dispatch | `main.py`: `main()` → `_gsm8k_eval` → `_sample_gsm8k` (batches over problems, decodes) → scoring |
| Model loading | `main.py:_load_from_checkpoint` → Lightning `load_from_checkpoint`; `trainer_base.py:_eval_mode` swaps in the EMA weights |
| LAW algorithm / config checks | `algo.py`: `LAW_BASE`, `LAW` |
| Sampler (one forward per step; decodes only at the last step) | `samplers.py`: `LAWSampler.init_state` / `step`. Its per-step $\hat p$ is computed every step but discarded; `record_trajectories.py` reads it through a hook on `backbone.output_layer` (§4.6). |
| Backbone with the expected-embedding carry | `models/dit_loop.py`: `LoopDiT.forward_law`, `forward_carry`, `_build_carry` |
| DiT blocks, rotary embedding, bf16 autocast | `models/dit.py`: `DIT.forward`, `DDiTBlock` |
| GSM8K data (prompt = `[BOS] question \n`) | `dataloader.py`: `get_gsm8k_test_dataset`; data in `data/gsm8k_test.json` |
| Sudoku evaluation | `main.py`: `_sudoku_eval` (batches of `sudoku.batch_size`; the prompt is the first 91 tokens; exact match of the 89 solution tokens) |
| Sudoku data and tokenizer | `dataloader.py`: `SudokuTokenizer` (12 tokens, sequence layout), `get_sudoku_dataset` (cache folder name, generation on first use); `sudoku_generator.py` (puzzles with unique solutions, each seeded by its index) |
| Maze evaluation | `main.py`: `_maze_eval` (batches of `maze.batch_size` over the first `maze.max_examples` mazes; the prompt is the first 400 tokens; checks that the prompt stays intact; scores the four criteria) |
| Maze data, tokenizer and checker | `dataloader.py`: `MazeTokenizer` (6 tokens; the maze, then the same grid with the path), `get_maze_dataset` (cache folder name, generation on first use); `build_maze_hard_dataset.py` (HRM's Maze-Hard recipe at 20 × 20: rejection sampling on 8 processes, labels by BFS with a fixed neighbour order); `utils.py`: `maze_solution_validity` (valid path, valid solution) |
| Scoring | `sandbox_gsm8k.py`: `evaluate_samples` extracts the code, `exec`s it with a few whitelisted builtins plus `math`, under a 5 s alarm, calls `simple_math_problem()` and compares with the number after `####`. This is not a real sandbox. It is fine for these checkpoints, but keep in mind that it executes model-written code. |

## 10. sciCORE: the A100 cluster of the University of Basel

Pablo's sciCORE account was set up on 2026-11-29. The clone is `/scicore/home/boguno0000/gonzal0025/ML-P2-LAW`. The timing and memory measurements come from the 2026-11-29 smoke jobs on A100-SXM4-40GB GPUs in `a100-fast`. The adaptive stopping study records on these A100s. [Study procedures](experiments_pablo/settled_wrong_detection/AGENTS.md) · [Pablo's cluster rules and fees](experiments_pablo/AGENTS.md#pablos-compute-clusters)

### 10.1 Rules in short

- No Slurm job (`sbatch`, `srun`, `salloc`, arrays, smoke tests) without Pablo's confirmation. Each request names the job's partition, QoS, GPUs, CPUs, memory, time limit, its estimated GPU-hours and CPU-hours, and its estimated cost at the University of Basel internal rate (0.20 CHF per A100-hour and 0.002 CHF per CPU core-hour). Pablo confirmed this rate for `boguno0000` on 2026-12-03. `sbatch --test-only` submits nothing and needs no confirmation.
- A100 GPUs only (`a100`, `a100-fast`, `a100-80g`), and any CPU partition. Never H200, H100, L40s, RTX 4090 or Titan.
- Nothing outside the repo's folder, and no change to the cluster's configuration. **`source scripts/scicore/env.sh`** in every shell and job: it keeps every cache and tool inside the repo (§10.2).
- The login (`vscode`) node is shared by about 90 users: editing, git, downloads and short checks only. Datasets, recordings and model fits go into jobs.
- Record every job in the research notebook: job ID, partition, QoS, resources, elapsed time and cost (§10.6).

### 10.2 Setting up a clone (done 2026-11-29)

The cluster has no `uv` and no `pip` for its Python 3.10, and no Python 3.12. `uv` is a single static binary, so it is taken from its PyPI wheel (sha256-checked against PyPI) and extracted into the git-ignored `.cache/tools/uv/`. No installer runs, and nothing is written outside the repo. uv then downloads its own CPython 3.12 into `.cache/uv-python/`.

```bash
cd /scicore/home/boguno0000/gonzal0025/ML-P2-LAW
scripts/lab.sh init                                  # submodules; LFS pointers only; repo-local git config only
# uv 0.13.8 (2026-11-12): its manylinux wheel from PyPI, checked against the sha256 PyPI lists,
# then only the two binaries extracted (python3 -I -c 'import zipfile; ...'; the wheel in a scratch folder):
#   .cache/tools/uv/uv, .cache/tools/uv/uvx
source scripts/scicore/env.sh                        # caches and tools into .cache/; uv on PATH
scripts/setup_env.sh                                 # .venv: CPython 3.12.16 (uv-managed), env/requirements.txt; 2 min
for m in sudoku-hard maze-hard gsm8k-ft50k; do scripts/download.sh $m; done     # sha256 OK; 3.1 GB
.venv/bin/python -I scripts/audit_checkpoint.py <each .ckpt>                     # 15, 15 and 20 globals, as locally
.venv/bin/python -c "from transformers import AutoTokenizer as T; T.from_pretrained('HuggingFaceTB/SmolLM-135M')"
mkdir -p .cache/slurm                                # Slurm's output files (it does not create folders)
sbatch --cpus-per-task=32 --time=00:45:00 scripts/scicore/make_dataset.sbatch sudoku   # CPU job, with confirmation
sbatch --cpus-per-task=8  --time=01:30:00 scripts/scicore/make_dataset.sbatch maze
```

- **`scripts/scicore/env.sh`** sets, into `.cache/`: uv's cache, its managed Pythons and tools (and `UV_PYTHON_INSTALL_BIN=0`, so nothing is linked into `~/.local/bin`); `XDG_CACHE_HOME`, `XDG_DATA_HOME`, `XDG_CONFIG_HOME` and `XDG_STATE_HOME`; `PIP_CACHE_DIR`; `HF_HOME`; `TORCH_HOME`; `TORCHINDUCTOR_CACHE_DIR`; `TRITON_CACHE_DIR`; `CUDA_CACHE_PATH` (the CUDA JIT cache, `~/.nv` by default); `MPLCONFIGDIR`; `IPYTHONDIR` and `JUPYTER_*_DIR` (the report notebooks are executed with nbconvert); `WANDB_DIR`; `PYTHONPYCACHEPREFIX`. It also sets `PYTHONNOUSERSITE=1`, so packages in `~/.local` are ignored, and loads no module. After setting up and after the smoke jobs, `~/.cache`, `~/.config` and `~/.local` held nothing new.
- **Datasets** are generated by the lab's code on a CPU node, never in a GPU job: inside a job `os.cpu_count()` is the node's 128, not the CPUs given, so a recorder or lab evaluation that finds no dataset would start 128 generator processes while holding the GPU. `make_dataset.sbatch sudoku` (32 CPUs: 7 min) then checks the first 128 validation solutions against a lab evaluation made on Pablo's machine (`scripts/scicore/check_sudoku_data.py`, against `runs/sudoku-hard/steps256_T1_n128_bs64_check-recorder/results.json`). `make_dataset.sbatch maze` (the generator's fixed 8 processes: about 20 min) checks all 1,000 validation mazes against the lab's released `results.json` (`scripts/maze_data.py --check`).
- **The first import is slow**: uv installs without bytecode, so the first Python process that imports torch, Lightning and the lab code compiles them into `.cache/pycache/` (about 2 min once, on NFS). Later processes start in 10–20 s.
- Disk, all inside the repo: `.venv` 5.9 GB, `checkpoints/` 3.1 GB, `.cache/` about 0.3 GB, and the datasets about 60 MB. Each study documents its recording sizes. [Adaptive stopping outputs](experiments_pablo/settled_wrong_detection/AGENTS.md) The home file system is the group's NFS share (`/scicore/home/boguno0000`, 20 TB, 3.9 TB free on 2026-11-29). No quota command exists on the login node.

### 10.3 What the A100 changes, and the settings chosen

| | RTX 2060 (Pablo's machine) | A100-SXM4-40GB (sciCORE) |
|---|---|---|
| bf16 | emulated, about 3.3 TFLOPS | native: 230 TFLOPS on an 8192³ matmul; fp32 18 TFLOPS, fp64 19 TFLOPS |
| Attention | SDPA's math or memory-efficient kernel | SDPA's own FlashAttention-2 kernel (`pytorch_flash::flash_fwd_kernel`), picked by default: 0.33 ms for a GSM8K batch of 64 (efficient kernel 0.65 ms, math 9.5 ms) |
| Rotary embedding (`shims/flash_attn`) | | 1.1 ms (batch 4) to 2.7 ms (batch 64) per block call, 8 times the attention itself |
| GSM8K pass, batch 4 | 0.22 s, mostly the model | 81 ms: 23 ms model, 58 ms the recorder's metrics |
| What limits a recording | the model (emulated bf16) | the recorder: float64 metrics over $\lvert V\rvert$ = 49,152 (GSM8K), the per-problem loop (Sudoku, Maze), and the CPU work after sampling |

- **flash-attn stays out.** The lab's LAW path calls the `flash_attn` package only for the rotary embedding; attention itself already runs on FlashAttention-2 kernels through PyTorch (§7.1). The real package would replace the stand-in's rotary (about 30 ms of the 0.2 s model pass of a GSM8K batch of 64), and can round differently from the stand-in. The stand-in runs on both the A100 and the RTX 2060.
- **`--metrics batched`** (new recorder option, 2026-11-30; §4.6). The recorder computed the per-step metrics one problem at a time: about 30 small kernels and 7 copies to the host per problem and pass. With the model now fast, that loop set the pace on Sudoku and Maze: 283 ms against 65 ms for the model, per pass of a Sudoku batch of 250. Batched, it takes 7–8 ms (35–50 times less). It is used where every problem of a batch has the same prompt and generated lengths (Sudoku, Maze), and draws the private RNG once per problem, in batch order and with the loop's shape. On the A100 the two modes gave **bit-identical** recordings: every array of `metrics.npz`, `topk.npz` and `step0.npz`, and `decodes.jsonl` and `problems.jsonl` byte for byte (Sudoku 250 × 32 at batch 250, Maze 125 × 32 at batch 125). The default stays `loop`, so local runs are unchanged. GSM8K keeps the loop: its prompts differ in length, and each problem's metrics are already large kernels (14.7 ms per problem and pass, about 82% of a GSM8K recording's GPU time; the float64 metrics are memory-bound, the GPU is 98% busy).
- **Batch sizes:** one batch per chunk for Sudoku (250, 1.5 GiB) and Maze (125, 1.4 GiB). For GSM8K 32 (16 GiB peak), not 64 (30 GiB): the cost per problem and pass is the same (18.1 against 18.0 ms), and two recordings fit on one 40 GB A100, so one samples while the other runs its CPU work. All recordings of a task in a study must use one batch size: the batch decides each problem's random tokens $z$ (§4.3, Seeds). Since the sampler draws from the global stream only $z$ and the final decode's noise, the same for any $N$ and $T$, a batch starts from the same $z$ at every $N$ and $T$.
- **GSM8K scoring** (`--workers`): each distinct program runs in a fresh Python process, about 0.6 s each on the NFS home (numpy import, two runs of the program). With 30 processes, 1,381 programs took 26 s; the queue gives each GSM8K recording 16 (§10.5).
- **Several recordings per GPU.** After sampling, a recording scores its decodes and writes its files on one CPU core: for a Sudoku chunk (250 × 512) 33 s of GPU stage and then 185 s of CPU (90 s writing the 256,000 decodes, about 60 s compressing the `.npz` files), so the GPU is busy 14% of the recording (Maze 24%, GSM8K 68%). The recording scheduler therefore runs up to three recordings per GPU by default, GPU memory permitting, longest estimated runs first. Two GSM8K recordings at batch 32 on one GPU, the second started 60 s after the first, took 223 s for both against about 244 s one after the other. Where their GPU stages overlap, each runs 1.5–1.8 times slower. Three recordings at once, one per task (Sudoku 250 × 256, Maze 125 × 256, GSM8K 64 × 64), were done in 169 s against about 322 s one after another. A single recording leaves gaps between its kernels that another one fills, so sharing hides the CPU work and adds some GPU throughput too. In full queues, recordings on the same GPU start 30 s apart by default (`--stagger`) to spread out their CPU work. [Recording scheduler](experiments_pablo/settled_wrong_detection/lib/recording_queue.py)

### 10.4 Runtime and memory on the A100

Smoke jobs of 2026-11-29 (`scripts/scicore/smoke.sbatch`: jobs 34937631 `gsm8k`, 34938138 `grids`, 34938607 `queue`; outputs in `.cache/smoke/<job>-<part>/`, git-ignored; `scripts/scicore/smoke_report.py summary <folder>` prints these). One recording alone on one A100-SXM4-40GB, 30 sandbox processes for GSM8K. "Pass" = sampler step + metrics; "GPU busy" = nvidia-smi's utilization averaged over the recording.

| Recording | Batch, metrics | Model per pass | Metrics per pass | GPU stage | Scoring | Total | GPU busy | Peak GPU memory |
|---|---|---|---|---|---|---|---|---|
| GSM8K 16 × 32, T = 0.1 | 4, loop | 25 ms | 60 ms | 13 s | 6 s (200 programs) | 34 s | 28% | 3.3 GiB |
| GSM8K 64 × 32, T = 0.1 | 64, loop | 212 ms | 944 ms | 38 s | 27 s (924) | 83 s | 45% | 30.3 GiB |
| GSM8K 64 × 32, T = 0.1 | 32, loop | 107 ms | 472 ms | 38 s | 26 s (949) | 83 s | 45% | 15.9 GiB |
| **GSM8K 64 × 256, T = 0.1** (a base chunk) | 64, loop | 203 ms | 945 ms | 294 s | 82 s (1,381) | 427 s | 68% | 30.3 GiB |
| GSM8K 64 × 64, T = 1 | 64, loop | 195 ms | 941 ms | 73 s | 111 s (5,043) | 210 s | 35% | 27.3 GiB |
| Sudoku 250 × 32, T = 1 | 250, loop | 64 ms | 283 ms | 12 s | 6 s | 36 s | 11% | 1.5 GiB |
| Sudoku 250 × 32, T = 1 | 250, batched | 65 ms | 8 ms | 3 s | 6 s | 25 s | 8% | 1.5 GiB |
| **Sudoku 250 × 512, T = 1** (a base chunk) | 250, batched | 57 ms | 7 ms | 33 s | 90 s | 218 s | 14% | 1.5 GiB |
| Maze 125 × 32, T = 1 | 125, loop | 73 ms | 348 ms | 14 s | 2 s | 34 s | 17% | 1.4 GiB |
| Maze 125 × 32, T = 1 | 125, batched | 73 ms | 7 ms | 3 s | 2 s | 23 s | 10% | 1.4 GiB |
| **Maze 125 × 512, T = 1** (a base chunk) | 125, batched | 65 ms | 6 ms | 37 s | 13 s (949 distinct grids) | 146 s | 24% | 1.4 GiB |

- Per problem and pass on the GPU: GSM8K 18.0–18.5 ms at batch 32 or 64; Sudoku 0.26 ms and Maze 0.58 ms batched at the chunk sizes above. What follows the GPU stage (scoring, writing `decodes.jsonl`, compressing the `.npz` files) costs about 6 ms per problem and pass for GSM8K, plus its sandbox (0.02 s per distinct program with 30 processes), and 1.3–1.5 ms for Sudoku and Maze, on one core. Start-up is 15–20 s once the `.pyc` files exist.
- The lab's own evaluations are fast: GSM8K 64 × 32 in 20 s, Sudoku 128 × 256 in 35 s, Maze 125 × 32 in 23 s, start-up included.
- Files: a Sudoku base chunk writes 566 MB (`metrics.npz` 194, `topk.npz` 268, `decodes.jsonl` 103), a Maze one 674 MB (346, 246, 81), a GSM8K one about 250 MB.
- GSM8K writes more distinct programs at higher $T$: 64 problems give 924 (N = 32) and 1,381 (N = 256) at $T = 0.1$, and 5,043 at N = 64, $T = 1$. At $T = 1$ the sandbox takes longer than the GPU stage.

### 10.5 Running jobs

Every job script sources `scripts/scicore/env.sh`, runs from the repo root, and writes its Slurm log to `.cache/slurm/<name>-<job id>.out` (`mkdir -p .cache/slurm` first: Slurm does not create the folder). Before asking Pablo, look at the queue, then ask Slurm when the job would start, which submits nothing:

```bash
sinfo -N -p a100,a100-fast,a100-80g -O 'NodeList:8,StateCompact:8,GresUsed:30,CPUsState:18'   # free GPUs
squeue -p a100,a100-fast,a100-80g -t PD                                                       # who waits
sbatch --test-only <the same options and script>     # "Job N to start at <time> ... on nodes ..."
```

Check `AllowQos` with `scontrol -o show partition <partition>` when choosing a partition. For CPU jobs on `scicore-fast`, use `--qos=fast` (up to 6 h). `sbatch --test-only` gave a start estimate for the incompatible `scicore-fast` and `6hours` combination on 2026-12-03, but the submitted job stayed pending. [sciCORE QoS documentation](https://docs.scicore.unibas.ch/HPC%20Cluster/batchcomputing/#quality-of-service-qos)

| Script | What | Default resources |
|---|---|---|
| `scripts/scicore/make_dataset.sbatch sudoku\|maze` | The lab's dataset of a task, generated once and checked (§10.2) | `scicore`, QoS `6hours`, 32 GB; set `--cpus-per-task` and `--time` |
| `scripts/scicore/smoke.sbatch gsm8k\|grids\|queue` | The smoke tests of §10.4 and §10.6 | `a100-fast`, `a100-6hours`, 1 GPU, 32 CPUs, 96 GB, 45 min |
| `scripts/scicore/queue.sbatch <queue script> <args>` | A recording queue over every GPU of the job, e.g. `experiments_pablo/settled_wrong_detection/lib/run_recordings.py --run` | the whole `a100-fast` node: 4 GPUs, 128 CPUs, 480 GB, `a100-6hours`, 6 h |

- **`a100-fast` first.** It is one node with 4 A100s and takes only `a100-30min` and `a100-6hours` jobs. On 2026-11-29 it was idle while `a100` had all 40 GPUs busy and 111 jobs waiting (other users' 6-hour and 1-day jobs), with estimated starts hours away. `--test-only` shows which applies at the time.
- **The adaptive stopping study's queue** (`experiments_pablo/settled_wrong_detection/lib/run_recordings.py`) lists the full recording plan with no arguments. Add `--commands` to print the recorder commands or `--pilot` for eight problems and eight passes per recording. With `--run` inside an A100 job, it starts up to `--per-gpu` recordings per GPU (default three), subject to the memory budget. It stops starting recordings after a failure, when `data/STOP` exists, or when none of the remaining recordings fits before the job's time limit at 1.5 times its estimate. It moves incomplete recording folders aside before retrying. [Queue procedures](experiments_pablo/settled_wrong_detection/AGENTS.md#recording-and-reading-the-data)
- **Follow a job:** `squeue -u $USER`, `tail -f .cache/slurm/<name>-<id>.out`, `sstat -j <id>.batch --format=AveCPU,MaxRSS` (CPU time and memory so far), and for the queue `tail -f experiments_pablo/settled_wrong_detection/data/queue.log`. Cancel only our own jobs: `scancel <id>`.
- **Cost of a finished job,** to record in the notebook:

  ```bash
  sacct -j <id> --format=JobID,JobName,Partition,QOS,AllocTRES%60,Elapsed,TotalCPU,State -P
  ```

  GPU-hours = allocated GPUs × elapsed hours. CPU-hours = allocated CPU cores × elapsed hours. Cost in CHF at the internal rate is 0.20 × GPU-h + 0.002 × CPU-h. [sciCORE user fees](https://scicore.unibas.ch/using-scicore/user-fees/)

### 10.6 Checks on the A100 (2026-11-29)

| Check | Result |
|---|---|
| `scripts/check_shim.py` | shim OK |
| Faithfulness (§4.6): the recorder's final decodes against the lab's evaluation of the same settings | identical: GSM8K 16 × 32 at batch 4 (16/16), 64 × 32 at batch 64 and at 32 (64/64 each); Sudoku 250 × 32 at batch 250 (250/250, both metrics modes); Maze 125 × 32 at batch 125 (125/125, both modes) |
| `--metrics loop` against `batched` | bit-identical recordings (Sudoku 250 × 32, Maze 125 × 32; `smoke_report.py same`) |
| Recording queue pilot of 2026-11-29, on 2 GPUs | 56 distinct recordings of 8 problems by 8 passes in 200 s, no failure. Each ran on the GPU assigned by the queue (`meta.json` `machine`). For 20/20 pairs of the same chunk and seed with different $T$, the initial $z$ matched. |
| Datasets against Pablo's machine and the lab | Sudoku: the first 128 validation solutions equal the ground truths of `runs/sudoku-hard/steps256_T1_n128_bs64_check-recorder` (128/128). Maze: all 1,000 validation mazes pass `maze_data.py --check` against the lab's released `results.json` |
| The A100 against the RTX 2060, the lab's evaluation at the same settings, seed, batch and subset (runs/ in git) | GSM8K 16 × 32, $T = 0.1$, batch 4: **5/16** final programs identical, 6 against 8 correct. Sudoku 128 × 256, $T = 1$, batch 64: 123/128 grids identical, correctness the same on 128/128 (122 correct each). Maze 16 × 256, $T = 1$, batch 16: 16/16 identical (15 correct each) |

**So recordings from the two machines must not be mixed in one comparison** (experiments_pablo/AGENTS.md, "One machine per comparison"). The rule covers machines with different hardware only: sciCORE's A100 40 GB nodes count as one machine, and a job need not be pinned to one node (Pablo, 2026-12-12). GSM8K diverges most: at $T = 0.1$ a different bf16 rounding of the logits changes which token wins near-ties, and a different token changes the rest of the program.

### 10.7 Troubleshooting on sciCORE

| Symptom | Cause / fix |
|---|---|
| The first Python process of a new clone sits for 2 min before doing anything | uv installs without bytecode; the first imports compile into `.cache/pycache/`. Once only |
| A CPU job's last step sat almost idle for 8 min (`make_dataset.sbatch sudoku` on a busy node, `sca04`), where the same check took 12–64 s on the login node | Probably imports from the NFS home on a loaded node. Harmless; give CPU jobs some slack in `--time` |
| A job script hangs after its tests, with the GPU idle | A bare `wait` also waits for background helpers such as the `nvidia-smi` monitor. Wait for the PIDs of the steps (`wait "$P1" "$P2"`). Fixed in `smoke.sbatch` on 2026-11-29, after job 34938138 idled for 11 min |
| `torch.OutOfMemoryError` with two GSM8K recordings on one GPU | Batch 64 takes 30 GiB; use 32 (16 GiB), as the recording queues do |
| A recording or lab evaluation starts generating a dataset inside a GPU job | The dataset is missing from `data_cache/`: generate it with `make_dataset.sbatch` (§10.2) |
| A CPU job on node `sca02` is "CANCELLED by 0" after 2 min, or runs with no log file and an empty `sstat` (2026-11-30, jobs 34963235 and 34963350) | Something on that node, not our code: the same job ran on `sca08` in 2 min. Cancel it and resubmit with `--exclude=sca02`; recheck the node another day |
| Recording queue leaves GPUs idle while GSM8K recordings score their programs | Two full GSM8K recordings reserve 19.5 GiB each in the current queue, filling its 39 GiB budget. Another recording can start when one finishes. |
| `~/.cache/...` or `~/.local/...` appears | Something ran without `source scripts/scicore/env.sh`. Move nothing by hand without checking what wrote it |

Los experimentos históricos de Maze y Sudoku de Jacobo comparten un lanzador para las recetas desde cero, fine-tunings y evaluaciones. La guía incluye los comandos de reproducción y la ubicación de los logs y manifiestos originales. [Guía de experimentos](train_law/README.md)

### 10.8 From-scratch LAW pass curricula

The [pass curriculum study](experiments_pablo/pass_curriculum/README.md) uses the lab trainer and runs the Sudoku and Maze variants from fresh weights on A100s. Its pilot measures batch-256 training at each pass count and evaluates the released controls. The study directory documents the schedule math, the proposed resources, and the commands for planning, submitting after confirmation, evaluating, and resuming a run.
