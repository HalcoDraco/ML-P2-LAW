# Agent documentation: procedures for experiments_pablo/

How to do things in this folder on Pablo's machine (Ryzen 7 5800X, 30 GB RAM, RTX 2060 6 GB). Paths are relative to the repo root (`/home/pablo/ML-P2-LAW`) unless they start with `/`.

## Index

1. [How to use this file](#1-how-to-use-this-file)
2. [Environment setup](#2-environment-setup)
3. [Downloading checkpoints](#3-downloading-checkpoints)
4. [Running a GSM8K evaluation (TinyGSM checkpoints)](#4-running-a-gsm8k-evaluation-tinygsm-checkpoints)
   - 4.1 [With the wrapper (recommended)](#41-with-the-wrapper-recommended)
   - 4.2 [Fully manual, without the wrapper](#42-fully-manual-without-the-wrapper)
   - 4.3 [Settings: steps, temperature, batch size, subsets, extra overrides](#43-settings)
   - 4.4 [Runtime and memory on the RTX 2060](#44-runtime-and-memory-on-the-rtx-2060)
   - 4.5 [Re-scoring saved samples without the GPU](#45-re-scoring-saved-samples-without-the-gpu)
   - 4.6 [Recording per-step trajectories (raw data for the stopping-time study)](#46-recording-per-step-trajectories)
5. [Reading results](#5-reading-results)
   - 5.1 [Evaluation runs (`runs/`)](#51-evaluation-runs-runs)
   - 5.2 [Trajectory recordings (`raw_data/`)](#52-trajectory-recordings-raw_data)
   - 5.3 [Trajectory dashboard (`dashboard/`)](#53-trajectory-dashboard-dashboard)
6. [Other lab sampling scripts (other TinyGSM runs, LDDM, OWT)](#6-other-lab-sampling-scripts)
7. [Local patches: what differs from the lab's setup, and why](#7-local-patches)
8. [Troubleshooting](#8-troubleshooting)
9. [Map of the lab code used by GSM8K evaluation](#9-map-of-the-lab-code-used-by-gsm8k-evaluation)

## 1. How to use this file

- Each section is a self-contained procedure. Use the index to jump to the one you need.
- Change this file when a procedure changes or a new one is established, and say so in RESEARCH_NOTEBOOK.md. Keep measured numbers (timings, memory) up to date: future runs are planned from them.
- Results do not go here. They go in RESEARCH_NOTEBOOK.md (events) and RESEARCH_PLAN.md §8 (reference table).

## 2. Environment setup

```bash
experiments_pablo/scripts/setup_env.sh
```

- Creates `experiments_pablo/.venv` with **Python 3.12**, the lab's version, using `uv`. The system Python is 3.14, which is too new for the pinned packages.
- Installs [env/requirements.txt](env/requirements.txt): **torch 2.7.0** (cu126 wheel; the driver supports CUDA 13.2) and **numpy 1.26.4**, as in the lab's README, plus the lab's pinned packages that sampling needs.
- Not installed: flash-attn (no Turing support; replaced by `shims/`, see §7.1), lm-eval-harness, mauve, wandb, jupyter. Add packages to `env/requirements.txt` and re-run the script if a code path needs them.
- Safe to re-run. It ends by printing the torch version and the GPU.
- Check that the flash-attn stand-in still matches the reference math, after any torch or lab-code update:
  `experiments_pablo/.venv/bin/python experiments_pablo/scripts/check_shim.py` (prints `shim OK`).

## 3. Downloading checkpoints

```bash
experiments_pablo/scripts/download.sh <path as in hf/law/>
experiments_pablo/scripts/download.sh --include "tinygsm/pretrain/lddm/**"
```

- Same as the repo's `scripts/lab.sh download`, but the files land in `experiments_pablo/checkpoints/<same path>`. It uses the exact revision `hf/law` is pinned to, and the venv's `hf` CLI. `HF_HOME` is set to `experiments_pablo/.cache/huggingface`.
- Every `.ckpt` is about 2.6–2.7 GB: weights, EMA weights, Adam state and config. All runs use the same DiT-small backbone (168M parameters). Check a size before downloading: `grep '^size' hf/law/<path>`.
- Verify a download against its LFS pointer: `sha256sum experiments_pablo/checkpoints/<path>` must equal the `oid sha256:` line of `hf/law/<path>`.
- Downloaded so far (keep this list current):

| Path (under `checkpoints/` and `hf/law/`) | What | Verified |
|---|---|---|
| `tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/2-50000.ckpt` | LAW fine-tuned from Duo, batch 512, 50k steps: the paper's **main fine-tuning result** | sha256 OK (2026-11-14) |

## 4. Running a GSM8K evaluation (TinyGSM checkpoints)

TinyGSM checkpoints are evaluated on the GSM8K test set: 1319 problems, in `github/law/data/gsm8k_test.json`. For each problem the model writes a Python function `simple_math_problem()`. The scorer runs it and compares its return value with the reference answer (see §9 for `sandbox_gsm8k.py`). For LAW, **STEPS = NFE**: one network call per step.

### 4.1 With the wrapper (recommended)

```bash
STEPS=64 experiments_pablo/scripts/run_lab_sample.sh \
  github/law/scripts/sample/tinygsm/finetune/law/finetune-tinygsm-law-ee-replace-p10-p90-elbo-last-only-temperature-rng-3-bs-512.sh
```

[`scripts/run_lab_sample.sh`](scripts/run_lab_sample.sh) runs the **lab's own, unmodified** sampling script. It changes only the following:

- `python` is our stand-in [`scripts/bin/python`](scripts/bin/python). It runs `.venv`'s Python, turns `-m main` into `-m law_local_main` (CPU checkpoint loading, §7.2), appends our Hydra overrides and prints the final command.
- `shims/` goes on `PYTHONPATH` (flash-attn stand-in, §7.1).
- Everything is kept inside `experiments_pablo/`:
  - `CKPT_PATH` defaults to `checkpoints/<the lab script's default path>`;
  - `OUTPUT_DIR` defaults to `runs/<script path under github/law/scripts/sample/>/<RUN_TAG>`;
  - `CACHE_DIR` defaults to `data_cache/`;
  - `HF_HOME` is `.cache/huggingface`, and `PYTHONPYCACHEPREFIX` (`.cache/pycache`) keeps `__pycache__` out of `github/law`.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces GPU memory fragmentation.
- It writes `run_info.txt` (settings, lab commits, GPU, start and end times, duration) and `run.log` in the output folder, and prints a summary row at the end.

To run long jobs in the background and follow them:

```bash
STEPS=64 nohup experiments_pablo/scripts/run_lab_sample.sh <lab script> > /dev/null 2>&1 &
tail -f experiments_pablo/runs/<...>/<RUN_TAG>/run.log     # progress bar: "Rank 0 sampling: k/165"
```

### 4.2 Fully manual, without the wrapper

This is exactly what the wrapper runs for the main checkpoint, with every piece visible. Run it from `github/law`, because `main` must be importable from the current directory:

```bash
cd /home/pablo/ML-P2-LAW/github/law
EXP=/home/pablo/ML-P2-LAW/experiments_pablo
OUT=$EXP/runs/manual/steps64                      # any folder inside experiments_pablo/
export PYTHONPATH=$EXP/shims                      # flash_attn stand-in + law_local_main
export PYTHONPYCACHEPREFIX=$EXP/.cache/pycache    # no __pycache__ inside github/law
export HF_HOME=$EXP/.cache/huggingface            # tokenizer downloads
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1         # set by the lab scripts too (the checkpoints are full pickles)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$EXP/.venv/bin/python -u -m law_local_main \
    mode=gsm8k_eval \
    eval.checkpoint_path=$EXP/checkpoints/tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/2-50000.ckpt \
    data=gsm8k-test \
    data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M \
    data.data_path=$PWD/data/gsm8k_test.json \
    data.cache_dir=$EXP/data_cache \
    model=small-loop model.length=512 model.mode_embedding=False \
    algo=law sampler=law \
    sampler.steps=64 sampler.temperature_schedule=constant-1.0 \
    gsm8k.bootstrap_size=1000 gsm8k.output_dir=$OUT \
    loader.eval_batch_size=8 \
    trainer.num_nodes=1 trainer.devices=1 \
    hydra.run.dir=$OUT
```

- These are the arguments of the lab's script, with `loader.eval_batch_size=8` instead of 128. The other TinyGSM scripts differ only in `model.mode_embedding` and, for the carry ablations and LDDM runs, `algo`/`sampler`. Copy them from the lab script you want.
- `-m law_local_main` can be replaced by the lab's `-m main`. The run then loads the checkpoint onto the GPU and usually runs out of memory on the first batch (§7.2).
- Manual runs don't write `run_info.txt` or `run.log`. Note the settings in the notebook yourself.

### 4.3 Settings

Environment variables read by `run_lab_sample.sh` (the lab script reads `STEPS` and `TEMPERATURE` too):

| Variable | Default | Meaning |
|---|---|---|
| `STEPS` | lab default (512 for TinyGSM) | Sampling steps = NFE. The paper sweeps 1, 2, 4, …, 1024. **Always set it explicitly**: 512 takes about 12 h here. |
| `TEMPERATURE` | 1.0 | Sampling temperature (`sampler.temperature_schedule=constant-T`). The paper reports T=1 and T=0.1. |
| `BATCH_SIZE` | 8 | `loader.eval_batch_size`. 8 is the measured safe maximum on 6 GB (§4.4). Larger batches don't run faster here. |
| `NUM_EXAMPLES` | all (1319) | Score only the first N test problems. The subset JSON and its tokenized cache go in `data_cache/gsm8k_first<N>/`. |
| `RUN_TAG` | `steps<S>_T<T>_n<N>_<date-time>` | Name of the output subfolder. |
| `CKPT_PATH`, `OUTPUT_DIR`, `CACHE_DIR` | see §4.1 | Override only if needed. Keep them inside `experiments_pablo/`. |

- **Extra Hydra overrides** can follow the lab script path. They are appended last, so they win over the lab script's own values, e.g. `... run_lab_sample.sh <script> sampler.noise_removal=greedy seed=2`.
- **Pitfall:** the tokenized GSM8K cache is keyed by tokenizer only, not by `data.data_path` (`dataloader.get_gsm8k_test_dataset`). If you point `data.data_path` at another file by hand, also use a fresh `CACHE_DIR`, or the old cached set is reused silently. `NUM_EXAMPLES` already handles this.
- Subset results are noisy. With accuracy p over n problems the 95% half-width is about 1.96·√(p(1−p)/n): about ±2.6 points for n=1319 and ±9.6 for n=100 (at p≈0.4).
- Seeds: `seed=1` (lab default). The batch size changes which random numbers each problem gets, so individual answers differ from a batch-128 run, but the expected accuracy does not.

### 4.4 Runtime and memory on the RTX 2060

Measured on 2026-11-14 with the main checkpoint and the lab's bf16 path, which this GPU emulates:

| Quantity | Value |
|---|---|
| Startup (imports, loading the 2.7 GB checkpoint from NVMe, tokenizer) | about 10–15 s |
| Sampling, batch 8, sequence length 512 | **0.45 s per step** in steady state (29 s per batch at 64 steps; 0.52 in a short warm-up run), about 3.5–4 TFLOPS, compute-bound |
| Full GSM8K test set (165 batches) | **about 75 s × STEPS**: 8 → 10 min, 64 → 1.4 h, 512 → 11 h, 1024 → 21 h |
| GPU memory at batch 8 | peak 4.65 GiB on the card, including about 1 GiB used by the desktop |
| Weights on the GPU | parameters plus the `ema.store()` backup: 1.25 GiB. The EMA shadow stays on the CPU (§7.2). |

- Batch 4 and 8 ran out of memory without the CPU-loading patch. Batch 16 has not been tried and is unlikely to fit: each extra sample needs about 0.3 GiB for the 49k-vocabulary logits.
- Possible speed-ups, not done yet (see RESEARCH_PLAN.md): fp16 matmuls run at about 23 TFLOPS on this GPU against about 3.3 for emulated bf16, and fp32 at 3.7–5.2. Both require changing the backbone's hard-coded `torch.autocast(dtype=torch.bfloat16)` (github/law/models/dit.py:688) in a copy or a patch, and validating the accuracy against bf16.

### 4.5 Re-scoring saved samples without the GPU

`gsm8k.input_file` skips sampling and only scores a saved list of records (`results.json` or `rank_0000.json`):

```bash
experiments_pablo/scripts/run_lab_sample.sh <lab script> gsm8k.input_file=/abs/path/to/results.json
```

The checkpoint isn't loaded in this mode, but the wrapper still checks that it exists. Note that samples are only written at the end of sampling, so an interrupted run leaves nothing to re-score.

### 4.6 Recording per-step trajectories

[`scripts/record_trajectories.py`](scripts/record_trajectories.py) runs the same GSM8K sampling as §4.1 and records what the model predicts after **every** step, not only the last. This is the raw data for the stopping-time study (RESEARCH_PLAN.md O5). NOTATION.md §5 defines the quantities, and NOTATION.md §6 explains why they are computed during the run instead of storing every $\hat p$ vector.

```bash
experiments_pablo/.venv/bin/python experiments_pablo/scripts/record_trajectories.py \
    --num-examples 16 --steps 32 --temperature 0.1          # the first recording, 2026-11-14
```

It sets up its own environment, so it needs no wrapper: `HF_HOME`, the `.pyc` prefix, `shims/` on the path and CPU checkpoint loading (§7.2). Check that the GPU is free first.

| Option | Default | Meaning |
|---|---|---|
| `--setting` | the main fine-tuned LAW script | Lab GSM8K script under `github/law/scripts/sample/`, without `.sh`. Its fixed Hydra overrides and default checkpoint are reused. |
| `--ckpt` | `checkpoints/<that script's default>` | Checkpoint to load |
| `--num-examples` | 16 | First N GSM8K test problems (same `data_cache/gsm8k_first<N>/` subset as `NUM_EXAMPLES` in §4.3) |
| `--steps`, `--temperature` | 32, 0.1 | $N$ (= NFE) and $T$ |
| `--batch-size` | 4 | Problems per batch. Peak GPU memory is about 2.5 GiB at 4. |
| `--seed` | 1 | `config.seed`, as in the lab |
| `--topk` | 16 | Tokens of $\hat p$ kept per step and slot |
| `--workers`, `--timeout` | 8, 5.0 | Parallel sandbox processes; sandbox timeout |
| `--tag`, `--out-dir` | `steps<S>_T<T>_n<N>_bs<B>_seed<seed>_<date>`, `raw_data/<setting>/<tag>` | Where to write. An existing folder is never overwritten. |

**How it works.**

1. It runs the lab's own `LAWSampler`, unmodified, one step at a time, exactly like `samplers.run_sampler`. A forward hook on the LM head (`backbone.output_layer`) reads the logits $g(h)$ of every pass.
2. For each step and generated slot it computes, in float64 on the GPU, the entropy, the top-16 tokens with their log-probabilities, JS and TV against the previous step (whose $\log\hat p$ it keeps on the GPU), and one sampled decode ($\eta_{\mathrm{raw}}$). The decode draws from a private RNG stream, so the sampler's own random numbers are untouched.
3. At the end it detokenizes every per-step decode, sampled and argmax, as `main._sample_gsm8k` does. Each distinct response is scored with the lab's sandbox in its own process ([`scripts/gsm8k_score.py`](scripts/gsm8k_score.py)), which is killed after 2 × timeout + 30 s. The sandbox's SIGALRM cannot stop a program stuck inside one C call, and intermediate decodes are much more likely to contain such programs than final ones. `correct` is exactly `sandbox_gsm8k.evaluate_samples`. The script also stores the program's returned value (`answer`) and a `status`.

**Faithfulness check** (re-run it after changing the recorder or bumping `github/law`). The final responses must be identical to a §4.1 run with the same subset, steps, temperature and batch size:

```bash
NUM_EXAMPLES=16 STEPS=32 TEMPERATURE=0.1 BATCH_SIZE=4 RUN_TAG=steps32_T0.1_n16_bs4_check-recorder \
  experiments_pablo/scripts/run_lab_sample.sh github/law/scripts/sample/tinygsm/finetune/law/finetune-tinygsm-law-ee-replace-p10-p90-elbo-last-only-temperature-rng-3-bs-512.sh
# then compare results.json["records"][i]["response"] with raw_data/.../problems.jsonl "final_response"
```

On 2026-11-14 all 16 of 16 responses were identical, and both runs scored 8/16.

**Runtime and memory** (measured on 2026-11-14: 16 problems, 32 steps, batch 4):

| Part | Value |
|---|---|
| Sampling | 0.22 s per step at batch 4, so 28 s in all |
| Scoring 1024 decodes (202 distinct) | 3 s |
| Total, including startup and the per-step metrics | 75 s |
| GPU | 2.48 GiB allocated at peak (PyTorch), plus the desktop |

Everything scales linearly with problems × steps: the full test set at 32 steps would be about 1.5 h.

After a recording, rebuild the dashboard data to see it (§5.3).

## 5. Reading results

### 5.1 Evaluation runs (`runs/`)

Each run folder `experiments_pablo/runs/<setting>/<run>/<RUN_TAG>/` contains:

| File | Content |
|---|---|
| `run_info.txt` | Settings, lab commits (`github/law`, `hf/law`), GPU, start/end, duration, exit status |
| `results.json` | `accuracy` (mean of 1000 bootstrap resamples), `accuracy_ci_lo/hi` (95% percentile CI), `num_correct`, `num_total`, and `records`: prompt, `response_ground_truth` and the model's `response` for every problem |
| `run.log` | Full console output, including the exact command (`[run_lab_sample] command`) |
| `main.log`, `.hydra/`, `config_tree.txt` | Hydra's log and the fully composed config |
| `rank_0000.json` | Raw records written before scoring (git-ignored; duplicates `results.json`) |

```bash
experiments_pablo/.venv/bin/python experiments_pablo/scripts/summarize_runs.py           # Markdown table of every run
experiments_pablo/.venv/bin/python experiments_pablo/scripts/summarize_runs.py <run dir>
```

`summarize_runs.py` reports accuracy as `num_correct / num_total`. The lab's log line reports the bootstrap mean, which differs by a few hundredths of a point. To see individual generations: `jq -r '.records[0].response' <run dir>/results.json`, or load the JSON in Python.

### 5.2 Trajectory recordings (`raw_data/`)

Folders mirror `runs/`: `experiments_pablo/raw_data/<setting>/<tag>/`, written by §4.6. About 6 MB per run of 16 problems at 32 steps, all committed.

| File | Content |
|---|---|
| `meta.json` | Settings, exact command, checkpoint, git commits, versions, timings, final accuracy, per-step accuracy for both decoders, the array conventions and a description of every array |
| `problems.jsonl` | One line per problem: question, ground truth, gold answer, `prompt_len`, `gen_len`, final response, answer and correctness |
| `decodes.jsonl` | One line per (problem, `step` 1..S, `decoder` `sample` or `argmax`): `correct`, `answer` (the program's value, or null), `status` (`ok`, `no_function`, `no_answer`, `timeout`, `error:<Type>`, `killed`), `response` text |
| `metrics.npz` | The per-step metrics, below |
| `topk.npz` | `topk_logp`, `topk_id`: (P, S, J, K), the top-K log-probabilities and tokens of $\hat p$, sorted |
| `config.yaml`, `run.log` | Composed Hydra config; console output |

Shapes use P problems, S steps, J slots and K top tokens. **Step axis:** index s = 0..S−1 is pass s+1, in sampling order, at time `t[s]` (1 down to 1/S); in the paper's indexing that is $n = S - s$. **Slot axis:** index j is sequence position `prompt_len[i] + j`. Prompt slots are never stored, and arrays are padded to the longest generation: entries with `j >= gen_len[i]` are NaN or −1 (`gen_mask`).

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
| `js_prev`, `tv_prev` | (P, S, J) | JS and TV between steps s and s−1 (NaN at s = 0). |
| `sample_id` | (P, S, J) | Tokens of the $\eta_{\mathrm{raw}}$ decode at each step |

```python
import json, numpy as np
run = 'experiments_pablo/raw_data/tinygsm/finetune/law/finetune-tinygsm-law-ee-replace-p10-p90-elbo-last-only-temperature-rng-3-bs-512/steps32_T0.1_n16_bs4_seed1_20261114-182823'
m = np.load(f'{run}/metrics.npz')                 # m.files lists the arrays
acc_per_step = m['correct_sample'].mean(0)        # (S,)
H = np.where(m['gen_mask'][:, None, :], m['entropy'], np.nan)
decodes = [json.loads(l) for l in open(f'{run}/decodes.jsonl')]
```

### 5.3 Trajectory dashboard (`dashboard/`)

A static web page that plots every recording in `raw_data/`, for choosing and comparing experiments. Build its data, then open the page; it needs no server.

```bash
experiments_pablo/.venv/bin/python experiments_pablo/scripts/build_dashboard.py   # raw_data/ -> dashboard/data/
xdg-open experiments_pablo/dashboard/index.html                                     # or open the file in any browser
```

- **Rebuild after every recording.** The build takes about 8 s per 16-problem run and skips recordings whose files have not changed (the stamp is in `data/<id>/entry.json`). It also deletes the data of recordings that no longer exist. Options: `--only <text>` (only paths containing it), `--force`, `--topk K` (top tokens kept per step and slot, default 8), `--raw-dir`, `--out-dir`.
- **`dashboard/data/` is generated and not committed.** It is about 4 MB per 16-problem run at 32 steps (about 250 KB per problem at top-8, linear in problems × steps × slots). The page files (`index.html`, `app.js`, `charts.js`, `style.css`) are committed.
- **Why scripts instead of JSON:** browsers refuse `fetch()` on `file://` URLs but do load `<script src>`. So every data file is a script that hands one object to the page. Numeric arrays inside it are zlib-compressed little-endian typed arrays in base64, which the page inflates with `DecompressionStream`.
- **Math** is rendered by KaTeX from cdn.jsdelivr.net. Offline, it falls back to plain text and everything else still works.

**What it shows.** The "Plots" panel at the top has a checkbox per plot and per group. Your choice is remembered in the browser.

| Group | Plots |
|---|---|
| Overview | Headline numbers. Accuracy per step for both decoders, with "correct at some step ≤ $s$" and the paper's number. Correctness raster: problem × step, sortable; a bar marks the step from which the problem's top-1 tokens are final; click a row to open the problem. |
| Top-1 token | Share of slots whose top-1 token changed since the previous step; share settled by each step; histogram of settling steps. The first two are pooled, plus one line per problem. |
| Metric distributions | Per metric: a step × value heatmap of the share of slots in each bin. Log bins for log-scale metrics, with exact zeros in their own row. The mean is drawn on top. |
| Per-problem trajectories | Per metric: one line per problem (mean, max or min over its slots). Split by final correctness, with a dot at the step from which each problem stays correct. |
| Problem explorer | The problem and its answer at every step, for both decoders. The decoded text at step $s$: slider and play, colored by settling or by any metric, hover a token for its top candidates. A top-1 map and one map per metric over slot × step. Slot detail: $\log p_s^\ell(v)$ of the candidate tokens and every metric over the steps. |
| Compare experiments | Accuracy and the mean of each metric per step, for up to 8 experiments, against step $s$ or progress $s/N$. |

**Controls.** The sticky bar holds the experiment, the slot region, the per-problem aggregate, the decoder and the problem. It scopes every plot. The state lives in the URL hash (`#exp=…&p=3&slot=99&step=12…`), so a view can be bookmarked. Every chart has a table view with CSV download.

**Derived quantities** (computed by `build_dashboard.py`; definitions in NOTATION.md §5):

- Slot regions. **content** = the slots before the first EOS or `[PAD]` of the final $\eta_{\mathrm{raw}}$ decode, i.e. the program. **tail** = from there on. **all** = every generated slot. About 70% of the pilot's slots are tail, so the default region is content.
- Log-gap = `top1_logp - top2_logp`.
- Settling step of every slot, from `top1_id`. The page recomputes it for the sampled tokens.
- Per step and region: mean, 5/25/50/75/95% quantiles, share of exact zeros, and a histogram. Per problem, step and region: mean, min and max over slots.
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
  --screenshot=/tmp/dashboard.png "file://$PWD/experiments_pablo/dashboard/index.html"
```

## 6. Other lab sampling scripts

`run_lab_sample.sh` accepts any script in `github/law/scripts/sample/`. It derives the checkpoint path from the script's own default, so you only download the matching file (§3).

- **Other TinyGSM runs** (`github/law/scripts/sample/tinygsm/**`): same procedure, timings and memory as §4. Notable checkpoints:
  - `tinygsm/pretrain/law/02_temperature_x_mode_embedding/tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3/9-192000.ckpt`: LAW trained from scratch, the paper's main from-scratch result;
  - `tinygsm/finetune/law/..._bs_512/0-15000.ckpt`: the same fine-tuning run at 15k steps, which the paper finds better at low NFE;
  - `tinygsm/finetune/duo_original/duo-250000.ckpt`: the Duo starting point. It has no sampling script under `law/`; it would need the Duo sampler setup.
- **Carry ablations and LDDM-style runs** (`hidden-replace`, `ee-add`) use `algo=law_carry_ablation`. They should work the same way. Not tested yet.
- **OWT** (`github/law/scripts/sample/owt/**`): untested here, and expensive. These scripts generate 32 batches × 16 samples of length 1024 (`STEPS` default 1024) and score generative perplexity with GPT-2 Large (`eval.compute_generative_perplexity=True`; downloads about 3 GB and needs extra VRAM). Expect to lower the batch size and raise `sampler.num_sample_batches` to keep 512 samples, possibly to drop the perplexity step, and to add packages. Document the procedure here once it works.
- **Maze / Sudoku**: no released checkpoints. They need training first.

## 7. Local patches

Nothing in `github/law/` is modified. Everything below lives in `experiments_pablo/` and only takes effect through our scripts.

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
| Accuracy far below the paper | Compare like for like: the same STEPS (NFE), temperature and checkpoint (RESEARCH_PLAN.md §8). 64 NFE is far below the paper's 1024. |
| Dashboard says "No data yet" | Its data are not built: run `scripts/build_dashboard.py` (§5.3), then reload. |
| A new recording is missing from the dashboard | Rebuild (§5.3); the page only knows what `dashboard/data/index.js` lists. |
| Dashboard math shows as plain text (`p_s`, `H_s^ℓ`) | No network: KaTeX comes from cdn.jsdelivr.net. Harmless. |
| A dashboard plot says "Skipped for this experiment" | The experiment lacks the data the plot needs; the note names it. Expected for older or other-task recordings. |
| A piped run (`... \| grep ...`) stops right after starting | If the filter fails (for example `ugrep` rejects the pattern), the run dies of a broken pipe. Write to a file or `/dev/null` and read `run.log` instead. |

## 9. Map of the lab code used by GSM8K evaluation

| Step | Where (`github/law/`) |
|---|---|
| Entry point, mode dispatch | `main.py`: `main()` → `_gsm8k_eval` → `_sample_gsm8k` (batches over problems, decodes) → scoring |
| Model loading | `main.py:_load_from_checkpoint` → Lightning `load_from_checkpoint`; `trainer_base.py:_eval_mode` swaps in the EMA weights |
| LAW algorithm / config checks | `algo.py`: `LAW_BASE`, `LAW` |
| Sampler (one forward per step; decodes only at the last step) | `samplers.py`: `LAWSampler.init_state` / `step`. Its per-step $\hat p$ is computed every step but discarded; `record_trajectories.py` reads it through a hook on `backbone.output_layer` (§4.6). |
| Backbone with the expected-embedding carry | `models/dit_loop.py`: `LoopDiT.forward_law`, `forward_carry`, `_build_carry` |
| DiT blocks, rotary embedding, bf16 autocast | `models/dit.py`: `DIT.forward`, `DDiTBlock` |
| GSM8K data (prompt = `[BOS] question \n`) | `dataloader.py`: `get_gsm8k_test_dataset`; data in `data/gsm8k_test.json` |
| Scoring | `sandbox_gsm8k.py`: `evaluate_samples` extracts the code, `exec`s it with a few whitelisted builtins plus `math`, under a 5 s alarm, calls `simple_math_problem()` and compares with the number after `####`. This is not a real sandbox. It is fine for these checkpoints, but keep in mind that it executes model-written code. |
