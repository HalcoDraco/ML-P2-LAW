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
| `README.md` | Short guide for humans: models, record a run, build the dashboard | yes |
| `models.toml` | **The runnable models**: a lab sampling script plus a released checkpoint, the paper's numbers. Every script takes a model name from it (AGENT_DOCUMENTATION.md §3.1; adding one: §4.7) | yes |
| `scripts/` | Our tools: `setup_env.sh`, `registry.py` (reads `models.toml`; run it to list the models), `download.sh` (a model's checkpoint, or any file of a lab repo), `audit_checkpoint.py` (lists what a checkpoint's pickle imports, before the first load), `run_lab_sample.sh` (runs any lab sampling script locally), `record_trajectories.py` (per-step LAW trajectories of a model into `raw_data/`, step 0 = the first pass's input included; one class per task; `--state-update` and `--init` for variants of the sampler's state update and initial state), `add_step0.py` (adds step 0 to a recording made before 2026-11-17, from a rerun that reproduces it), `gsm8k_score.py` (sandbox scoring of one response, used by the recorder), `sudoku_data.py` (the lab's generated Sudoku dataset, and copies with its first N validation puzzles), `maze_data.py` (the lab's generated Maze dataset, and its check against the lab's released `results.json`), `build_dashboard.py` (`raw_data/` → `dashboard/data/`), `stopping_rules.py` (threshold stopping rules simulated on `raw_data/`, with cross-validation; AGENT_DOCUMENTATION.md §5.5), `recordings.py` (list, export and import recordings, to share `raw_data/` with teammates), `summarize_runs.py`, `check_shim.py`, and `bin/python` (internal stand-in used by `run_lab_sample.sh`) | yes |
| `shims/` | Python put on `PYTHONPATH` by our scripts: a pure-PyTorch `flash_attn` stand-in, plus `law_local_main.py`, which runs the lab's `main.py` with checkpoints loaded on the CPU | yes |
| `env/requirements.txt` | Pinned packages of the local venv | yes |
| `runs/` | Evaluation outputs of the lab's scripts: `runs/<model>/<tag>/` with `run_info.txt`, `results.json`, logs | yes (`rank_*.json` ignored) |
| `raw_data/` | Per-step trajectory recordings: `raw_data/<model>/<tag>/` with `meta.json`, `problems.jsonl`, `decodes.jsonl`, `metrics.npz`, `topk.npz`, and step 0 in `step0.npz`, `decodes_step0.jsonl` (AGENT_DOCUMENTATION.md §5.2) | **no** (about 6 MB per 16 problems × 32 steps; 149 MB for 128 Sudoku puzzles × 256 steps). Shared with `scripts/recordings.py export` / `import` (AGENT_DOCUMENTATION.md §5.4) |
| `exports/` | Archives written by `scripts/recordings.py export` | no |
| `dashboard/` | Static page that plots every recording: `index.html`, `app.js`, `charts.js`, `stopping.js` (the math of its stopping rules), `style.css`. Its `data/` is built from `raw_data/` by `scripts/build_dashboard.py` (AGENT_DOCUMENTATION.md §5.3). | yes (`data/` no) |
| `checkpoints/` | Real checkpoints: the same paths as in `hf/law/` (about 2.7 GB each), and `<lab repo>/<path>` for the lab's other Hugging Face repos, e.g. `LAW-cs433/seed1/81-15385.ckpt` (Sudoku, 457 MB) and `LAW-cs433/maze/rho2-seed1/19999-80000.ckpt` (Maze, 128 MB) from `hf/LAW-cs433/` (AGENT_DOCUMENTATION.md §3) | no |
| `data_cache/` | Tokenized datasets (`CACHE_DIR`), including the generated Sudoku puzzles and mazes | no |
| `.venv/` | Python 3.12 venv | no |
| `.cache/` | HF cache (tokenizers) and `.pyc` files | no |

## Rules for this folder

- **Everything stays inside `experiments_pablo/`**: venv, checkpoints, data cache, HF cache, `.pyc` files, outputs and docs. Never write to the repo root or the lab folders (`github/law/`, `hf/law/`). The scripts set `HF_HOME`, `PYTHONPYCACHEPREFIX`, `CACHE_DIR` and `OUTPUT_DIR` to enforce this. If `git -C github/law status --short` ever shows files (for example `__pycache__/`), delete them.
- **Run the lab's code through `scripts/run_lab_sample.sh`**, or reproduce its environment by hand as described in AGENT_DOCUMENTATION.md §4.2. A plain `python -m main` fails here: there is no flash-attn, and loading a checkpoint onto the GPU runs out of memory.
- **Hardware:** Ryzen 7 5800X, 30 GB RAM, RTX 2060 with 6 GB (Turing, sm_75), and the desktop uses about 1 GB of it. There is no flash-attn, and bf16 is only emulated, at ~3.3 TFLOPS. A full GSM8K evaluation takes **~75 s × STEPS** (64 steps ≈ 1.4 h, 512 ≈ 11 h, 1024 ≈ 21 h), and a stopped run gives no partial result. Use `NUM_EXAMPLES` for quick checks and run long jobs in the background.
- **New checkpoints from the lab are routine, not exceptions.** When Pablo says the lab uploaded something: run `scripts/lab.sh update` (new commits in a known lab repo) and look for a new Hugging Face repo too (`scripts/lab.sh add <owner>/<name>` makes it the submodule `hf/<name>`; commit that on its own). Register each runnable checkpoint as a model in `models.toml`, download and audit it, and run the faithfulness check. If its lab script has a task no model has yet (a new `mode=`), add the task to the recorder, the wrapper and the dashboard (AGENT_DOCUMENTATION.md §4.7).
- **Before a long run, check the GPU is free** (`nvidia-smi`). Only one evaluation fits at a time.
- **Record every run** in RESEARCH_NOTEBOOK.md: what was started, then the result. Update the plan's status, results table and hypotheses when a result arrives.
- **Recordings are not in git.** To give them to a teammate, `scripts/recordings.py export` (one, several, or `--all`); to receive theirs, `scripts/recordings.py import` (adds only what is missing, never deletes). Then rebuild the dashboard.
- **After every recording, rebuild the dashboard data** (`scripts/build_dashboard.py`). A new kind of recorded data may need the dashboard extended (AGENT_DOCUMENTATION.md §5.3, "Adding a quantity").
- **Math about LAW** uses the notation of [NOTATION.md](NOTATION.md) ($z$, $E$, $f_\theta$, $h$, $g$, $T$, $\hat p$, $c$), written in LaTeX.

## Quick start

```bash
experiments_pablo/scripts/setup_env.sh                       # once: .venv with Python 3.12 + env/requirements.txt
experiments_pablo/.venv/bin/python experiments_pablo/scripts/registry.py       # the models (models.toml)
experiments_pablo/scripts/download.sh sudoku-hard            # a model's checkpoint, sha256-checked
NUM_EXAMPLES=16 STEPS=100 TEMPERATURE=0.3 \
  experiments_pablo/scripts/run_lab_sample.sh sudoku-hard    # the lab's own evaluation -> runs/<model>/
experiments_pablo/.venv/bin/python experiments_pablo/scripts/summarize_runs.py   # table of all results
experiments_pablo/.venv/bin/python experiments_pablo/scripts/record_trajectories.py \
  gsm8k-ft50k --num-examples 16 --steps 32 --temperature 0.1   # per-step trajectories -> raw_data/<model>/
experiments_pablo/.venv/bin/python experiments_pablo/scripts/build_dashboard.py  # raw_data/ -> dashboard/data/
xdg-open experiments_pablo/dashboard/index.html                                  # the dashboard (no server needed)
```

Run these from the repo root. Each script also works from any other directory. Any model of `models.toml` can take the place of `sudoku-hard` or `gsm8k-ft50k`.
