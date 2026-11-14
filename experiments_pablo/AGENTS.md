# experiments_pablo/: Pablo's workspace for the LAW project

Pablo's personal experiments for the LAW project (*Loopholing All the Way*, arXiv 2610.30068), run locally on his machine. The project's main objective is to **find out when to stop reasoning in LAW** ([../AGENTS.md](../AGENTS.md#research-objective)). The repo-wide rules in [../AGENTS.md](../AGENTS.md) still apply; this file adds what is specific to this folder. `CLAUDE.md` here just imports this file.

## Start here: which file to read, and when

| File | What it holds | Read it when | Update it when |
|---|---|---|---|
| [RESEARCH_PLAN.md](RESEARCH_PLAN.md) | Current state: goal, status, objectives, hypotheses, next steps, reference numbers. Edited in place; it is not a log. | **First thing every session**, at least its index and "Current status". | Status, an objective, a hypothesis or the next steps change. |
| [RESEARCH_NOTEBOOK.md](RESEARCH_NOTEBOOK.md) | Append-only, timestamped log of events: one 1–4 sentence paragraph per event, **newest at the bottom**. | To know what happened recently: `tail -n 30 RESEARCH_NOTEBOOK.md`. Search it (`grep`) for the history of a run or decision. | After every relevant event (run started or finished, result, problem found or fixed, decision). Append only, never edit past entries. |
| [AGENT_DOCUMENTATION.md](AGENT_DOCUMENTATION.md) | Procedures: environment, downloading checkpoints, running evaluations (wrapper and fully manual), recording per-step trajectories, reading results and `raw_data/`, the trajectory dashboard, local patches, troubleshooting. | Before you set up, download, run or debug anything. Its index tells you which section you need. | You establish a new procedure, or an existing one changes. |
| [NOTATION.md](NOTATION.md) | Pablo's notation ($z$, $E$, $f_\theta$, $h$, $g$, $T$, $\hat p$, $c$) mapped to the paper's and the code's; the LAW sampling procedure, checked; the check of the diagram in `related_work/`; definitions of the trajectory metrics and why they are stored instead of full $\hat p$ vectors. | Before writing math about LAW (use this notation, in LaTeX), and before computing or plotting anything from `raw_data/`. | A definition, the notation or the stored quantities change. |

All four files explain their own structure at the top. Plan, documentation and notation start with an index, so reading their first ~30 lines tells you where things are.

## Folder layout

| Path | What | In git? |
|---|---|---|
| `AGENTS.md`, `CLAUDE.md`, `RESEARCH_*.md`, `AGENT_DOCUMENTATION.md`, `NOTATION.md` | The docs above | yes |
| `README.md` | Short guide for humans: record a run, build the dashboard | yes |
| `scripts/` | Our tools: `setup_env.sh`, `download.sh`, `run_lab_sample.sh` (runs any lab sampling script locally), `record_trajectories.py` (per-step LAW trajectories into `raw_data/`), `gsm8k_score.py` (sandbox scoring of one response, used by the recorder), `build_dashboard.py` (`raw_data/` → `dashboard/data/`), `summarize_runs.py`, `check_shim.py`, and `bin/python` (internal stand-in used by `run_lab_sample.sh`) | yes |
| `shims/` | Python put on `PYTHONPATH` by our scripts: a pure-PyTorch `flash_attn` stand-in, plus `law_local_main.py`, which runs the lab's `main.py` with checkpoints loaded on the CPU | yes |
| `env/requirements.txt` | Pinned packages of the local venv | yes |
| `runs/` | Evaluation outputs, mirroring `github/law/scripts/sample/`: `runs/<setting>/<run>/<tag>/` with `run_info.txt`, `results.json`, logs | yes (`rank_*.json` ignored) |
| `raw_data/` | Per-step trajectory recordings, same layout as `runs/`: `meta.json`, `problems.jsonl`, `decodes.jsonl`, `metrics.npz`, `topk.npz` (AGENT_DOCUMENTATION.md §5.2) | yes (about 6 MB per run of 16 problems × 32 steps) |
| `dashboard/` | Static page that plots every recording: `index.html`, `app.js`, `charts.js`, `style.css`. Its `data/` is built from `raw_data/` by `scripts/build_dashboard.py` (AGENT_DOCUMENTATION.md §5.3). | yes (`data/` no) |
| `checkpoints/` | Real checkpoints, same paths as in `hf/law/` (about 2.7 GB each) | no |
| `data_cache/` | Tokenized datasets (`CACHE_DIR`) | no |
| `.venv/` | Python 3.12 venv | no |
| `.cache/` | HF cache (tokenizers) and `.pyc` files | no |

## Rules for this folder

- **Everything stays inside `experiments_pablo/`**: venv, checkpoints, data cache, HF cache, `.pyc` files, outputs and docs. Never write to the repo root or the lab folders (`github/law/`, `hf/law/`). The scripts set `HF_HOME`, `PYTHONPYCACHEPREFIX`, `CACHE_DIR` and `OUTPUT_DIR` to enforce this. If `git -C github/law status --short` ever shows files (for example `__pycache__/`), delete them.
- **Run the lab's code through `scripts/run_lab_sample.sh`**, or reproduce its environment by hand as described in AGENT_DOCUMENTATION.md §4.2. A plain `python -m main` fails here: there is no flash-attn, and loading a checkpoint onto the GPU runs out of memory.
- **Hardware:** Ryzen 7 5800X, 30 GB RAM, RTX 2060 with 6 GB (Turing, sm_75), and the desktop uses about 1 GB of it. There is no flash-attn, and bf16 is only emulated, at ~3.3 TFLOPS. A full GSM8K evaluation takes **~75 s × STEPS** (64 steps ≈ 1.4 h, 512 ≈ 11 h, 1024 ≈ 21 h), and a stopped run gives no partial result. Use `NUM_EXAMPLES` for quick checks and run long jobs in the background.
- **Before a long run, check the GPU is free** (`nvidia-smi`). Only one evaluation fits at a time.
- **Record every run** in RESEARCH_NOTEBOOK.md: what was started, then the result. Update the plan's status, results table and hypotheses when a result arrives.
- **After every recording, rebuild the dashboard data** (`scripts/build_dashboard.py`). A new kind of recorded data may need the dashboard extended (AGENT_DOCUMENTATION.md §5.3, "Adding a quantity").
- **Math about LAW** uses the notation of [NOTATION.md](NOTATION.md) ($z$, $E$, $f_\theta$, $h$, $g$, $T$, $\hat p$, $c$), written in LaTeX.

## Quick start

```bash
experiments_pablo/scripts/setup_env.sh                       # once: .venv with Python 3.12 + env/requirements.txt
experiments_pablo/scripts/download.sh tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/2-50000.ckpt
STEPS=64 experiments_pablo/scripts/run_lab_sample.sh \
  github/law/scripts/sample/tinygsm/finetune/law/finetune-tinygsm-law-ee-replace-p10-p90-elbo-last-only-temperature-rng-3-bs-512.sh
experiments_pablo/.venv/bin/python experiments_pablo/scripts/summarize_runs.py   # table of all results
experiments_pablo/.venv/bin/python experiments_pablo/scripts/record_trajectories.py \
  --num-examples 16 --steps 32 --temperature 0.1                                # per-step trajectories -> raw_data/
experiments_pablo/.venv/bin/python experiments_pablo/scripts/build_dashboard.py  # raw_data/ -> dashboard/data/
xdg-open experiments_pablo/dashboard/index.html                                  # the dashboard (no server needed)
```

Run these from the repo root. Each script also works from any other directory.
