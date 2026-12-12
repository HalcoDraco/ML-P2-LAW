# ML-P2-LAW

Our team's working repo for the LAW research project with the lab (paper: *Loopholing All the Way*). Our own code, notebooks, notes and results live here and are pushed to our private GitHub repo (`HalcoDraco/ML-P2-LAW`). [README.md](README.md) has the team-facing version of this file.

## Research objective

**Main objective: find out when to stop reasoning in the LAW model.**

LAW refines a continuous state for a fixed number of steps. Every step feeds the next one the expected embedding $c = \hat p\,E$ under the model's prediction $\hat p$, and tokens are decoded only once, after the last step. We want to know when this refinement can stop without losing accuracy: per problem, using signals visible during sampling, so that fewer steps (NFE) are spent or a correct answer is not overwritten later.

The papers in `related_work/` study this question for discrete diffusion language models, and we borrow ideas from them:

| Paper | Idea to borrow |
|---|---|
| Prophet, *Diffusion Language Models Know the Answer Before Decoding* (arXiv 2508.19982) | Answers often converge long before the last step. Stop and decode everything once the top-1 vs top-2 logit gap over the answer region clears a threshold. |
| SchED, *Progress-Aware Confidence Schedules* (Findings of ACL 2026) | The same early exit, with a confidence threshold that relaxes smoothly as decoding progresses. |
| *Time Is a Feature* (arXiv 2508.09138) | Intermediate answers oscillate, and a correct one can be overwritten. Vote over the answers seen across steps, or use their temporal stability (temporal semantic entropy). |
| Loopholing (arXiv 2510.19304) and LAW (arXiv 2610.30068) | The models themselves: a continuous state carried between steps. The LAW paper never reads answers from intermediate steps, so none of these signals has been tested on LAW yet. |

`related_work/Diffusion_Loopholing_LAW.html` compares the samplers visually. [NOTATION.md](NOTATION.md) maps our notation to the paper's and the code's, and defines the per-step signals (correctness, top-1 token, margin, entropy, JS and TV between steps) that `scripts/record_trajectories.py` records and the static dashboard `dashboard/index.html` plots (build its data with `scripts/build_dashboard.py`).

## Start here: which file to read, and when

| File | What it holds | Read it when | Update it when |
|---|---|---|---|
| [AGENT_DOCUMENTATION.md](AGENT_DOCUMENTATION.md) | Procedures: environment, models and checkpoints, running evaluations (wrapper and fully manual), recording per-step trajectories, reading results and `raw_data/`, the trajectory dashboard, sharing recordings, stopping rules offline, local patches, troubleshooting. | Before you set up, download, run or debug anything. Its index tells you which section you need. | You establish a new procedure, or an existing one changes. |
| [NOTATION.md](NOTATION.md) | Pablo's notation ($z$, $E$, $f_\theta$, $h$, $g$, $T$, $\hat p$, $c$) mapped to the paper's and the code's; the LAW sampling procedure, checked; the check of the diagram in `related_work/`; definitions of the trajectory metrics and why they are stored instead of full $\hat p$ vectors. | Before writing math about LAW (use this notation, in LaTeX), and before computing or plotting anything from `raw_data/`. | A definition, the notation or the stored quantities change. |
| [experiments_pablo/AGENTS.md](experiments_pablo/AGENTS.md) | How to use Pablo's research plan (status, objectives, hypotheses, next steps, reference numbers) and his append-only research notebook. | When you work for Pablo: at the start of every session. | His notes change shape. |

Both docs explain their own structure at the top and start with an index, so reading their first ~30 lines tells you where things are.

## Layout

| Path | What | In git |
|---|---|---|
| `hf/law/` | Submodule of https://huggingface.co/nadjushenka12/law: the lab's OWT and TinyGSM checkpoints and per-run READMEs | Read-only submodule |
| `hf/LAW-cs433/` | Submodule of https://huggingface.co/aerdna/LAW-cs433: the lab's hard-Sudoku checkpoints (3 training seeds) and, under `maze/`, its Maze-Hard checkpoints (3 training seeds and a run without regularization), with their configs | Read-only submodule |
| `github/law/` | Submodule of https://github.com/ilievanadezhda/law: the lab's training, sampling and evaluation code | Read-only submodule |
| `models.toml` | **The runnable models**: a lab sampling script plus a released checkpoint, the paper's numbers. Every script takes a model name from it (AGENT_DOCUMENTATION.md §3.1; adding one: §4.7) | yes |
| `scripts/` | Our tools: `lab.sh` (`init`, `update`, `add`, `download` for the lab folders), `setup_env.sh`, `registry.py` (reads `models.toml`; run it to list the models), `download.sh` (a model's checkpoint, or any file of a lab repo, sha256-checked), `audit_checkpoint.py` (lists what a checkpoint's pickle imports, before the first load), `run_lab_sample.sh` (runs any lab sampling script locally), `record_trajectories.py` (per-step LAW trajectories of a model into `raw_data/`, step 0 = the first pass's input included; one class per task; `--state-update`, `--init` and `--time` for variants of the sampler's state update, initial state and time conditioning, `--replicas` for each problem several times, and `--probe-train` and `--probe-time` for passes of $f_\theta$ on training's inputs beside the sampler's, with `probes.py`), `add_step0.py` (adds step 0 to a recording made before 2026-11-17, from a rerun that reproduces it), `gsm8k_score.py` (sandbox scoring of one response, used by the recorder), `sudoku_data.py` (the lab's generated Sudoku dataset, and copies with its first N validation puzzles), `maze_data.py` (the lab's generated Maze dataset, and its check against the lab's released `results.json`), `build_dashboard.py` (`raw_data/` → `dashboard/data/`), `stopping_rules.py` (settle detection: threshold stopping rules simulated on `raw_data/`, judged by whether they stop each problem only once its correctness has settled, with cross-validation; AGENT_DOCUMENTATION.md §5.5), `recordings.py` (list, export and import recordings, to share `raw_data/` with teammates), `summarize_runs.py`, `check_shim.py`, `bin/python` (internal stand-in used by `run_lab_sample.sh`), and `scicore/` (the sciCORE cluster, AGENT_DOCUMENTATION.md §10: `env.sh`, to source in every shell and job there, keeps every cache and tool in the repo; `make_dataset.sbatch`, `smoke.sbatch` and `queue.sbatch`, the job scripts; `gpu_check.py`, `check_sudoku_data.py`, `smoke_report.py`) | yes |
| `shims/` | Python put on `PYTHONPATH` by our scripts: a pure-PyTorch `flash_attn` stand-in, plus `law_local_main.py`, which runs the lab's `main.py` with checkpoints loaded on the CPU | yes |
| `env/requirements.txt` | Pinned packages of the venv | yes |
| `dashboard/` | Static page that plots every recording: `index.html`, `app.js`, `charts.js`, `stopping.js` (the math of its settle-detection group), `style.css`. Its `data/` is built from `raw_data/` by `scripts/build_dashboard.py` (AGENT_DOCUMENTATION.md §5.3) | yes (`data/` no) |
| `runs/` | Evaluation outputs of the lab's scripts: `runs/<model>/<tag>/` with `run_info.txt`, `results.json`, logs | yes (`rank_*.json` no) |
| `raw_data/` | Per-step trajectory recordings: `raw_data/<model>/<tag>/` with `meta.json`, `problems.jsonl`, `decodes.jsonl`, `metrics.npz`, `topk.npz`, and step 0 in `step0.npz`, `decodes_step0.jsonl` (AGENT_DOCUMENTATION.md §5.2) | **no** (about 6 MB per 16 problems × 32 steps; 149 MB for 128 Sudoku puzzles × 256 steps). Shared with `scripts/recordings.py export` / `import` (AGENT_DOCUMENTATION.md §5.4) |
| `exports/` | Archives written by `scripts/recordings.py export` | no |
| `checkpoints/` | Real checkpoints, downloaded on demand: the same paths as in `hf/law/` (about 2.7 GB each), and `<lab repo>/<path>` for the lab's other Hugging Face repos, e.g. `LAW-cs433/seed1/81-15385.ckpt` (Sudoku, 457 MB) and `LAW-cs433/maze/rho2-seed1/19999-80000.ckpt` (Maze, 128 MB) (AGENT_DOCUMENTATION.md §3) | no |
| `data_cache/` | Tokenized datasets (`CACHE_DIR`), including the generated Sudoku puzzles and mazes | no |
| `.venv/`, `.cache/` | Python 3.12 venv; HF cache (tokenizers) and `.pyc` files | no |
| `AGENT_DOCUMENTATION.md`, `NOTATION.md` | The docs above | yes |
| `experiments_pablo/` | Pablo's research plan and notebook, and his studies: `settled_wrong_detection/` (2026-12-03, replaces `learned_detection/`; done stage by stage under Pablo's control; brief `AGENTS.md`, design `SKETCH.md`, code in `lib/`; stage 3, first recordings, complete on sciCORE), `learned_detection/` (planned 2026-11-29, Phases 1–3 done 2026-11-30 on sciCORE: classifiers that read several per-pass signals and the pass predict whether a problem has settled, whether it ends wrong, and whether it is wrong and will not be corrected, at one setting and across $N$ and $T$; plan `PLAN.md`, report `learned_detection.ipynb`, summary `SUMMARY.md`, code `features.py`, `models.py`, `evaluate.py`, `rules.py`, `phase2.py`, `evaluate2.py`, `phase3.py`), with the two threshold studies it builds on in its `old/`: `settle_detection/` (a threshold that stops each problem only once its correctness has settled, chosen on half of each evaluation set and tested on the other half; report `settle_detection.ipynb`; `heldout_stopping/` until 2026-11-24, `experiments_pablo/settle_detection/` until 2026-11-29) and `wrong_detection/` (whether a threshold on one per-pass signal tells which problems the model gets wrong, on the same halves; report `wrong_detection.ipynb`); `long_refinement/` (2048 passes with the lab's time grid, a full run then $t = 0$, or $t = 1$ throughout: does further refinement change the correctness?), `config_sweep/` (2026-11-29/30, Sudoku and Maze: does sampling stay in its training distribution, i.e. does $f_\theta$ map its own state and training's corrupted answer to the same outputs, and what does $t$ tell it? 64 + 8 + 24 runs over task, $T$, $N$, seed and clock; report `config_sweep.ipynb`, summary `README.md`) | yes (`learned_detection/data/` and `dev/`, `learned_detection/old/settle_detection/data/` with its recordings, `learned_detection/old/wrong_detection/dev/`, and `config_sweep/data/` and `figures/` no) |
| `related_work/` | PDFs of related-work papers, kept for reference (named by arXiv ID / ACL Anthology ID) and some auxiliary diagrams | yes |
| everything else | Our own work | yes |

Until 2026-11-19 the experiment setup (`models.toml`, `scripts/` except `lab.sh`, `shims/`, `env/`, `dashboard/`, `runs/`, the local folders and the two docs) lived in `experiments_pablo/`. Older notebook entries, `run_info.txt` files and recordings name the old paths.

## Rules

- **The lab folders are read-only.** Never edit, commit or push inside `hf/*/` or `github/law/`. Their push URLs are disabled, and nobody else can see commits made there. To change lab code, copy it into our own folders and edit the copy.
- Our repo only records which commit of each lab repo is used. Bump a version only with `scripts/lab.sh update`, then commit the bump on its own.
- **The lab publishes checkpoints in more than one Hugging Face repo.** Each is a submodule `hf/<name>`; `scripts/lab.sh` reads the list from `.gitmodules`. Add a new one with `scripts/lab.sh add <owner>/<name>` and commit `.gitmodules` and `hf/<name>` on their own.
- **The `.ckpt` files in `hf/*/` are Git LFS pointers** (tiny text stubs), not weights. In `hf/law/` the real files are about 2.5 GB each, about 249 GB in total. Download only the ones needed: `scripts/download.sh <model>` (any file: `scripts/download.sh <path>`, or `--repo <name> <path>` for `hf/<name>`), which uses the venv's `hf` and checks the sha256, or `scripts/lab.sh download` with the same arguments and a system-wide `hf`. Both put them at `checkpoints/<same path>` (`checkpoints/<name>/<same path>` for repos other than `hf/law`). Load weights from `checkpoints/`.
- **Run the lab's code through `scripts/run_lab_sample.sh`** (or `scripts/record_trajectories.py`, which sets up the same environment), or reproduce its environment by hand as described in AGENT_DOCUMENTATION.md §4.2. A plain `python -m main` fails without flash-attn, and loading a checkpoint onto a 6 GB GPU runs out of memory.
- **The lab's scripts write inside `github/law/` by default.** Everything stays in our own folders at the repo root instead: venv, checkpoints, data cache, HF cache, `.pyc` files, outputs. Our scripts set `HF_HOME`, `PYTHONPYCACHEPREFIX`, `CKPT_PATH`, `CACHE_DIR` and `OUTPUT_DIR` to absolute paths into our repo; do the same when you run a lab script any other way. If `git -C github/law status --short` ever shows files (for example `__pycache__/`), delete them.
- **The setup was built on Pablo's machine:** Ryzen 7 5800X, 30 GB RAM, RTX 2060 with 6 GB (Turing, sm_75), of which the desktop uses about 1 GB. There is no flash-attn, and bf16 is only emulated, at ~3.3 TFLOPS. A full GSM8K evaluation takes **~75 s × STEPS** there (64 steps ≈ 1.4 h, 512 ≈ 11 h, 1024 ≈ 21 h), and a stopped run gives no partial result. Use `NUM_EXAMPLES` for quick checks and run long jobs in the background.
- **New checkpoints from the lab are routine, not exceptions.** When the lab uploads something: run `scripts/lab.sh update` (new commits in a known lab repo) and look for a new Hugging Face repo too (`scripts/lab.sh add <owner>/<name>` makes it the submodule `hf/<name>`; commit that on its own). Register each runnable checkpoint as a model in `models.toml`, download and audit it, and run the faithfulness check. If its lab script has a task no model has yet (a new `mode=`), add the task to the recorder, the wrapper and the dashboard (AGENT_DOCUMENTATION.md §4.7).
- **Before a long run, check the GPU is free** (`nvidia-smi`). Only one evaluation fits at a time on a 6 GB GPU.
- **On a cluster, follow its section of AGENT_DOCUMENTATION.md** (sciCORE: §10). Pablo's accounts come with his rules (experiments_pablo/AGENTS.md, "Pablo's compute clusters"). In short: no Slurm job without his confirmation, nothing outside the repo's folder, and recordings from different hardware (the RTX 2060 and an A100, say) are never mixed in one comparison; nodes with the same GPU may be (Pablo, 2026-12-12).
- **Record every run** in the research notebook of the person you work for, and update their plan when a result arrives (Pablo's: `experiments_pablo/RESEARCH_NOTEBOOK.md` and `experiments_pablo/RESEARCH_PLAN.md`; his AGENTS.md says how).
- **Recordings are not in git.** To give them to a teammate, `scripts/recordings.py export` (one, several, or `--all`); to receive theirs, `scripts/recordings.py import` (adds only what is missing, never deletes). Then rebuild the dashboard.
- **After every recording, rebuild the dashboard data** (`scripts/build_dashboard.py`). A new kind of recorded data may need the dashboard extended (AGENT_DOCUMENTATION.md §5.3, "Adding a quantity").
- **Math about LAW** uses the notation of [NOTATION.md](NOTATION.md) ($z$, $E$, $f_\theta$, $h$, $g$, $T$, $\hat p$, $c$), written in LaTeX.
- Never commit checkpoints or other large binaries. GitHub rejects files over 100 MB, and `.gitignore` blocks `*.ckpt`, `*.pt`, `*.pth`, `*.safetensors`, `checkpoints/`, `data_cache/`, `raw_data/`, `dashboard/data/`, `exports/`, `.venv/` and `.cache/`.
- Clone with plain `git clone`, then run `scripts/lab.sh init`. If git-lfs is installed later, re-run `init`, which stops git-lfs from auto-downloading all the checkpoints into `hf/`.

## Commands

```bash
scripts/lab.sh init                                      # first time, after cloning
scripts/lab.sh update                                    # pull the lab's updates and show what changed
scripts/lab.sh add <owner>/<name>                        # a new lab Hugging Face repo -> submodule hf/<name>
scripts/setup_env.sh                                     # once: .venv with Python 3.12 + env/requirements.txt (needs uv)
.venv/bin/python scripts/registry.py                     # the models (models.toml)
scripts/download.sh sudoku-hard                          # a model's checkpoint, sha256-checked -> checkpoints/
scripts/lab.sh download owt/baselines/ar-400000.ckpt     # any file of hf/law; needs a system-wide `hf` CLI: pipx install huggingface_hub (plain pip fails on Debian/Ubuntu, PEP 668)
scripts/lab.sh download --repo LAW-cs433 seed1/81-15385.ckpt   # a file of hf/LAW-cs433 -> checkpoints/LAW-cs433/
NUM_EXAMPLES=16 STEPS=100 TEMPERATURE=0.3 \
  scripts/run_lab_sample.sh sudoku-hard                  # the lab's own evaluation -> runs/<model>/
.venv/bin/python scripts/summarize_runs.py               # table of all results
.venv/bin/python scripts/record_trajectories.py \
  gsm8k-ft50k --num-examples 16 --steps 32 --temperature 0.1   # per-step trajectories -> raw_data/<model>/
.venv/bin/python scripts/build_dashboard.py              # raw_data/ -> dashboard/data/
xdg-open dashboard/index.html                            # the dashboard (no server needed)

# A lab script run directly, only with flash-attn and a large GPU (otherwise use run_lab_sample.sh):
CKPT_PATH=$PWD/checkpoints/owt/baselines/ar-400000.ckpt \
OUTPUT_DIR=$PWD/runs/owt/baselines/ar \
CACHE_DIR=$PWD/data_cache \
  github/law/scripts/sample/owt/baselines/ar.sh
```

Run these from the repo root. Each script also works from any other directory. Any model of `models.toml` can take the place of `sudoku-hard` or `gsm8k-ft50k`.
