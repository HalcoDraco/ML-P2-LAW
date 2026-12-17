# delivery/: brief for agents building the CS-433 code delivery

ML-P2-LAW is graded as Project 2 of EPFL's CS-433 (Machine Learning for Science, with the LAW lab). Teammates write the report. This folder builds the **code delivery**. Read this file first, then the code parts of [project2_description.pdf](project2_description.pdf): p. 2 "Final Submission of Your Project" and p. 4 "Grading Criteria → Code".

**Deadline: Thursday 17 Dec 2026, 16:00 sharp** (PDF p. 1). The submission gives a link to the last commit of branch `ML-delivery`: `https://github.com/HalcoDraco/ML-P2-LAW/tree/<last-commit-hash>`.

For work in this folder, this file overrides the root [AGENTS.md](../AGENTS.md) where the two disagree.

## How the delivery is built

1. Branch `ML-delivery` was made from `main` at `de30c07`. **Keep its history**: no orphan branch, squash or rewrite. The report's AI disclosure points to the repo's commit history to show who wrote the code.
2. Everything to deliver goes into `delivery/`, laid out as the final repo root. Everything outside `delivery/` is source material: read it and copy from it, never edit or move it.
3. At the end, when the user says so, the branch's tree is replaced by the contents of `delivery/`, this file, `CLAUDE.md` and the PDF are deleted, and the result is committed and pushed. That commit's hash goes in the link above ([Final replacement](#final-replacement-only-when-the-user-asks)).
4. `main` keeps everything else. Nothing is lost.

So:
- Write every path in `delivery/` relative to `delivery/`, as if it were the repo root: no `../`, no `experiments_pablo/...`.
- Nothing delivered may refer to the PDF, this file or `CLAUDE.md`.

## Structure

The user chose this layout on 2026-12-17: our own structure, not LauzHack's template. The delivery is built step by step: first the parts the team is sure to keep, then possibly others. Experiments the report does not use go in `other_experiments/`, described in its README.

| Path | What goes there |
|---|---|
| `README.md` | The README the PDF requires. Its sections are placeholders (`<!-- To fill -->`) |
| `pyproject.toml` | Makes `src/law_refinement` installable with `pip install -e .`. It declares no dependencies |
| `requirements.txt` | Exact versions of every package, Python 3.12 |
| `.gitignore` | Only what the delivered code writes: the anchored `/.cache/`, `/checkpoints/`, `/data_cache/`, `/raw_data/`, `/dashboard/data/`, `/outputs/`, plus Python files, `.env` and weights. Add any new local output folder here |
| `src/law_refinement/` | All Python code of the report's parts, in one package with one subpackage per part: `common` (registry, downloads, datasets, scoring, recordings), `training`, `schedule_sweep`, `adaptive_stopping`, `interpretability`. `paths.py` defines every repository path |
| `src/shims/` | Patches that run the lab's code (`flash_attn` stand-in, CPU loading, compact checkpoint). Not installed: scripts put it on `PYTHONPATH` |
| `scripts/` | Entry points: setup, downloads, one command per result, cluster jobs |
| `configs/` | `models.toml` (every model pinned to a Hugging Face repo, revision and sha256), one config per part, e.g. `adaptive_stopping.toml` (the checkpoint per task: change it to rerun a part on other checkpoints) |
| `notebooks/` | Notebook reports, thin: a setup cell, then one function call per cell, as in the current notebooks. The code stays in the package |
| `data/`, `results/` | Small shipped inputs, and the derived results the report's tables and figures are rebuilt from |
| `tests/` | unittest tests, moved here from beside the modules (`test_*.py`); run `python -m unittest discover -s tests -t .` from the root |
| `external/` | The lab's LAW code: `external/law`, a git submodule pinned to commit `3055c55d` (decision 3), added at the final replacement |
| `other_experiments/` | Experiments the report does not use: one folder each, with a brief `README.md`, its notebook and the code only it uses; `other_experiments/README.md` lists them |
| `outputs/` | Not in git (`.gitignore`): the large outputs of the pipelines (recordings, fits, scores), created on demand |

Conventions:
- Import code as `law_refinement.<part>`. Rewrite the repo-root imports (`scripts.registry`, `experiments_pablo.settled_wrong_detection.lib`, `BAIGES.interpretability`) and drop `sys.path` hacks.
- Compute repository paths in one module, not with `Path(__file__).parents[k]` in each file.
- Any checkpoint must work: a part reads its models from its config in `configs/`, never from names in the code.
- The `.gitkeep` files only hold empty folders in git. Delete each one when its folder gets real files.
- **No `AGENTS.md` or `CLAUDE.md` anywhere in `delivery/`**, except the two at its root, which are deleted at the end. When copying a source folder, leave out its `AGENTS.md`, `CLAUDE.md`, `SKETCH*.md` and `PLAN*.md`.

## Progress and decisions

| Part | State | Where |
|---|---|---|
| Adaptive stopping (Pablo) | Ported 2026-12-17: the version on the team's checkpoints (A/B splits, no GSM8K C) | `src/law_refinement/adaptive_stopping/` (its `README.md` documents stages, routes and heads), `pipeline/`, `configs/adaptive_stopping.toml`, `notebooks/adaptive_stopping/`, `results/adaptive_stopping/`, `data/adaptive_stopping/splits.json`, `tests/adaptive_stopping/`, `scripts/adaptive_stopping/`, `other_experiments/route_b_perslot_models/` |
| Shared infrastructure | Ported with it | `src/law_refinement/common/` (with `NOTATION.md`, the quantities the recorder stores), `src/shims/`, `configs/models.toml`, `scripts/download.sh`, `scripts/setup_env.sh`, `scripts/scicore/env.sh` |
| Training: Jacobo's On-policy and Persistent States, Pablo's pass curriculum, Roger's GSM8K correction, Maze targets and GSM8K mixture | Ported 2026-12-17 | `src/law_refinement/training/` (its `README.md`: every training, the recipe of each row of Tables 1 and A14), `pass_curriculum/`, `post_training/`, `math_training/`, `interpretability/native.py`, `configs/training/` (254 recipes, `catalog.json`, `law-source.sha256`, `pass_curriculum/`), `scripts/training/`, `results/training/`, `tests/training/`, `other_experiments/gsm8k_teacher_pilots/` |
| Schedule sweep, interpretability | Not started | |

Checks done on the ported parts (2026-12-17):
- Adaptive stopping: all modules import; the 110 tests pass, as on `main`; the 11 tables are byte-identical to the report's from line 2 on (line 1 names the delivered generator); 2 of 3 PNGs are byte-identical and the 3 PDFs pixel-identical; the per-slot module is AST-identical to the original and its notebook's outputs are unchanged; a dry run of `submit.py` with a fake `sbatch` submits 33 jobs, and a second run submits none.
- Training (2026-12-17): the 28 tests pass (about 30 s). On all 83 training recipes, 7 seeded CPU updates of a tiny model give the same losses, weights, RNG state and persistent pools with the delivered strategies as with `train_law/code`, bit for bit; Hydra composes all 254 recipes; `verify` passes (lab files match `external/law`). Pass curriculum: per-update pass counts and schedule hashes identical to the original for all 8 runs, composed training and evaluation configs identical. Roger's code: `maths --dry-run` prints the original's plan, the Maze configs equal the original's, `report_intervals` rebuilds its two interval CSVs byte for byte, `check_loss_path` passes (loss and gradients equal the lab's).
- `reset_by_ending.png` (2026-12-17): `paper_figures.draw_reset_by_ending()` draws the report's version from `figure_data.json`. No code for it existed. Under matplotlib 3.10.9 it differs from the report's PNG in 99 pixels (tick ends); under the pinned 3.11.2 only text antialiasing differs. The other figures and tables are unchanged (PNGs, tables byte-identical; PDFs pixel-identical).
- Shared infrastructure: on a tiny `maze-hard` run the delivered recorder writes the same arrays as the original (58 of 58, and 77 of 77 with probes); the registry's checkpoint identities match the old registry for 13 of 13 models; `download.sh` checks sha256 without downloading again.

User's decisions on adaptive stopping (2026-12-17):
- Keep the three reports `settled_detection`, `reset_policies` and `models_report`, in their team-checkpoint version (`adaptive_stopping_replication/`).
- `W_F_report.ipynb` stays out: outdated (stage 16 on the lab's checkpoints with GSM8K C; the team-checkpoint run never produced its inputs). Its module `W_F_report.py` is kept, as other modules import its names.
- `route_b_perslot_models_report.ipynb` goes to `other_experiments/route_b_perslot_models/` (user, 2026-12-17): a record of the run on the lab's checkpoints, outputs kept. The delivered pipeline does not produce its inputs (stage 4's fits and stage 11's comparison).
- The study's `paper/` folders are not copied. The code that makes the report's figures and tables is kept (`pipeline/figures.py`, `paper_figures.py`, `paper_assets.py`), writing to `results/adaptive_stopping/`.
- `settled_wrong_detection/pass_curriculum_checkpoints/` goes in later, with the teammates' trainings.

User's decisions, second round (2026-12-17):
- **Lab code (decision 3): a pinned git submodule** at `external/law` (https://github.com/ilievanadezhda/law, commit `3055c55d42ef9ad2964fc500a95f6d416648bb16`, the one `github/law` holds). Never copy its contents. It is set up at the final replacement, when `delivery/` becomes the root ([Final replacement](#final-replacement-only-when-the-user-asks)). Until then `external/law` is a **temporary symlink** to `../../github/law` for local checks: never commit it.
- **`tmp_report.pdf`** is the report in progress (build of 2026-12-17 13:28), copied here only as a reference: it shows which contents the report keeps, mainly for the teammates' parts. Read it to decide what to deliver, never link or cite it, and delete it at the end with this file.
- `reset_by_ending.png`: the delivery must hold the code that draws the report's version. The report will not change.
- `other_experiments/`: one folder per experiment, each with a brief `README.md`; `other_experiments/README.md` lists them.
- **Training:** every training the team tried goes to `src/law_refinement/training/`, with a `README.md` explaining them. A training that is really different, does not fit and is not in the report goes to `other_experiments/` instead. Running another variant must take one parameter. Test the structure without training runs: tiny CPU runs, Hydra compose, dry runs.

Open points found while porting (not fixed; tell the user):
- `reset_by_ending.png`: 12 of its numbers (6 shares, 6 interval bounds; the run counts are exact) were read off the report's PNG (±0.22 points), since the exact ones come from `p2/resets_a/runs.npz`, only on sciCORE. `figure_data.json` says so in `reset_by_ending.source`; `pipeline.figures --export` there replaces them.
- Training: 4 recipes (`maze/law-maze-persistent/35297622`, `sudoku/law-sudoku-persistent/35154443`, `35154445`, `35154447`) name a timing callback `persistent_timing.PersistentTiming` that is in no branch: they compose, but `run` fails on them. Which runs made `sudoku-persistent-8-injection` (36327397 from scratch or 36280760 fine-tuned) and `maze-persistent-8` (probably 36327400) is not recorded. Table 1's Sudoku Persistent 75/25 (94.40%) is the run without injection (36327396); with injection (36327397) scored 96.25%. Table 1's Sudoku baseline is 95.95% (job 35190435) and Table A14's 96.05% (job 36288618), the same checkpoint on other GPUs. The Maze rows of Table 1 have no saved summary.
- Training recipes keep the cluster's absolute paths (`/scicore/home/<account>/<user>/ML-P2-LAW/...`, 946 times), `wandb.entity` and Slurm user IDs in `catalog.json`, byte-identical so that `verify` works (decision 8). The launcher maps the paths into the repository.
- Pass curriculum: the code that computed the bootstrap CIs of `results/training/pass_curriculum_accuracy.md` is in no branch; the table is a record. `train.py` requires one A100, as the original. Roger's: `math_training` needs a hand-written `plan.json`; the optional teacher packages are not pinned (versions not recorded); `report_intervals`' CSVs are not the source of Table 1's CIs and Holm p-values, which no delivered code computes.
- The report's Methods say the heads are selected on A "to maximize accuracy". The code chooses the restart heads by the lowest CV log-loss; only their cutoffs maximize accuracy.
- `p2_heads.run_units` with `workers <= 1` does not call `_init_worker()`, so with several threads stage 13's GRU fits differ from the refits by about 3e-7 and fail `check_fold`'s 1e-9 check. The study ran on one thread, so its results are unaffected. The test pins one thread.
- The recordings used lab commit `3055c55d42ef9ad2964fc500a95f6d416648bb16`, and `hidden_states.replay_reference` compares `lab_git = git_head(external/law)`: the submodule must stay at that commit. The 35 lab files hashed in `train_law/manifests/law-source.sha256` also match it.

## Gitignored files survive branch switches

`git switch` leaves ignored files alone, and they stay on disk at the root after the final replacement:

| Path | What |
|---|---|
| `.venv/`, `.cache/` | Python 3.12 venv, HF cache, `.pyc` files |
| `checkpoints/` | downloaded checkpoints (several GB) |
| `data_cache/` | generated Sudoku and Maze datasets, tokenized data |
| `raw_data/`, `exports/`, `dashboard/data/` | trajectory recordings and their archives |
| `experiments_pablo/config_sweep/data/`, `.../figures/` | 2.5 GB of recordings |
| `__pycache__/`, LaTeX build files of `experiments_pablo/settled_wrong_detection/paper/`, `runs/**/rank_*.json`, `experiments_pablo/long_refinement/queue.log` | small leftovers |

- The root `.gitignore` also applies inside `delivery/` now. After the replacement only the delivery's own `.gitignore` applies, and it covers only what the delivered code writes. The other leftovers then show up as untracked: never stage them. Check a path with `git check-ignore -v <path>`.
- Stage files by explicit path, never `git add -A` or `git add .` at the root. Before each commit, read `git status --short` and `git diff --cached --stat`.
- `delivery/` is untracked until committed on `ML-delivery`, so it follows the user across `git switch`.

## What the PDF asks of the code

- [ ] Complete, executable Python code, documented in the code itself and readable: helper functions instead of copy-paste, clear names for files, functions and variables.
- [ ] An English README that explains the code's organization and how to reproduce the setup, with every installation step and the package versions.
- [ ] Reproducibility: all data preparation, feature generation and cross-validation steps; pre-trained models when possible, plus the code that produces them.
- [ ] Data included whenever possible. GitHub rejects files over 100 MB, so larger data goes to an external host (timestamped), with instructions to fetch it and ideally a download script.
- [ ] External libraries, models and datasets cited and documented ([To cite](#to-cite)).
- [ ] The README followed at least once from a fresh copy ([Testing](#testing-the-delivery)).
- [ ] The code is checked for plagiarism, so the lab's code must be clearly marked as the lab's.
- Optional: LauzHack's PyTorch project template (Hydra configs, pre-commit).
- Not part of this folder: the report, its AI-usage appendix and its ethics section (teammates).

## What the report claims, and the code behind it

Read the report at [../report/main.tex](../report/main.tex) and its `sections/`, `appendices/` and `tables/`. Teammates edit it: never edit it. Its title is *Better Starts, Earlier Stops: Training and Adaptive Inference in LAW*.

| Report part | Source (on `main` unless noted) | Author | Data and checkpoints | Ran on |
|---|---|---|---|---|
| Training on model-generated states: *On-policy*, *Persistent States*, 75/25 mixtures (Table "from-scratch accuracy", appendix "fine-tuning accuracy") | [../train_law/](../train_law/README.md): `run.py`, `code/` (`rollout.py`, `persistent.py`, `hybrid.py`, `evaluate.py`), `configs/`, `manifests/`, `checks/compare_training.py`. Notes: `TRAINING_STRATEGIES_RESULTS.md` and `MAZE_SUDOKU_EXPERIMENTS.md` (Spanish) | Jacobo | Released datasets, trained from scratch. Team checkpoints on HF `jromerodiaz/law-epfl-unibas` (`models.toml`: `sudoku-persistent-8-injection`, `maze-persistent-8`) | sciCORE (Slurm) |
| Inference schedule sweep (appendix figure `law-schedules.pdf`) | `train_law/code/sweeps/` (`schedule_sweep.py`, `full_schedule_sweep.py`), notes in `SCHEDULE_ABLATIONS_RESULTS.md`. The figure's plotting code is not in the repo | Jacobo | Released checkpoints, 256 NFE | sciCORE A100 |
| Team GSM8K checkpoint `gsm8k-correction` (FT15k EMA plus 200 supervised program-correction updates with an OpenAI teacher) | `BAIGES/post_training/` and `BAIGES/math_training/`, **only on the unmerged branch `origin/baiges/report-review`** (`git show origin/baiges/report-review:<path>`) | Roger | HF `jromerodiaz/law-epfl-unibas`, `gsm8k/model.ckpt`; loaded by `shims/law_compact.py` | GPU cluster |
| Adaptive stopping: settled detection (Chain, OR and 3-case rules) and restarts of doomed runs (main results, Pablo's appendix, tables marked "Generated by lib/paper_assets.py") | [../experiments_pablo/settled_wrong_detection/](../experiments_pablo/settled_wrong_detection/AGENTS.md): `lib/` (features, heads, 5-fold CV by problem, cutoffs, policies, `test_*.py`, splits A/B in `splits.json`), notebooks `settled_detection.ipynb`, `reset_policies.ipynb`, `models_report.ipynb` | Pablo | 34,280 recorded runs, fits and executed notebooks under the ignored `data/`, on sciCORE only | sciCORE (A100s, CPUs) |
| The same, rerun on the team checkpoints: **the version whose tables and figures the report uses** (byte-identical), and Table "adaptive-checkpoint-comparison" | `settled_wrong_detection/adaptive_stopping_replication/`: same `lib/`, its own notebooks, `paper/build_assets.py`, `paper/figures/data.json`, `COMPARISON_SUMMARY.md` | Pablo | Ignored `adaptive_stopping_replication/data/`, on sciCORE only | sciCORE |
| Interpretability appendix: state reuse after problem edits, latent geometry, dimension readouts | [../BAIGES/](../BAIGES/README.md): `run.py` and `interpretability/`, self-contained. `python BAIGES/run.py` rebuilds the tables and figures from bundled evidence without weights | Roger | Bundled CSV/NPZ (about 50 MB tracked; largest file 8.7 MB) | Local CPU (collection on GPU) |
| Figure 1, `diagram_AR_vs_LAW_side.pdf` | Drawn, no code | | | |

Shared infrastructure behind these parts:

- `github/law/` is a submodule with the lab's LAW code (model, training, sampling). It is external and read-only: cite it.
- `hf/law/` and `hf/LAW-cs433/` are submodules holding only LFS pointers to the released checkpoints.
- `models.toml` with `scripts/registry.py` (model registry), `scripts/download.sh` (downloads checked against sha256), `scripts/setup_env.sh` with `env/requirements.txt` (Python 3.12, torch 2.7.0; needs `uv`), `scripts/lab.sh` (`init` fetches the submodules), `scripts/run_lab_sample.sh` (the lab's evaluation), `scripts/record_trajectories.py` with `scripts/probes.py` (per-pass recordings), `scripts/sudoku_data.py` and `scripts/maze_data.py` (datasets), `scripts/gsm8k_score.py` (sandboxed scoring), `shims/` (flash-attn stand-in, CPU checkpoint loading), `scripts/scicore/` (cluster environment and jobs).
- Procedures: [../AGENT_DOCUMENTATION.md](../AGENT_DOCUMENTATION.md) (§2 environment, §3 checkpoints, §4 running and recording, §7 local patches, §10 sciCORE), [../NOTATION.md](../NOTATION.md), [../README.md](../README.md).

The report does not seem to use the following, so they are candidates to leave out: `experiments_pablo/pass_curriculum/` and `settled_wrong_detection/pass_curriculum_checkpoints/` (curricula V1–V4), `config_sweep/`, `long_refinement/`, `clock_alignment/`, `clock_calibration/`, `dashboard/`, `runs/`, `scripts/stopping_rules.py` and the branch `codex/law-step-ablations`. Personal and agent material is not code and stays out unless the user decides otherwise: `experiments_pablo/RESEARCH_*.md`, every `AGENTS.md`, `CLAUDE.md`, `SKETCH*.md` and `PLAN*.md`, and `UNLOCK_CODEX_CONVERSATIONS.md`.

## Decisions to take with the user first

Ask about these instead of deciding them:

1. **Scope.** Deliver only what the report's results need, plus the shared infrastructure (recommended), or more.
2. **Who can open the link.** The repo is private. Making it public exposes every branch and the whole history, including `main`'s notes and this branch's PDF and agent files. The alternative is giving the graders access.
3. ~~**Lab code** in `external/`~~: decided, a pinned submodule (above). GitHub's "Download ZIP" leaves submodules out, so the README must say to clone with `--recurse-submodules` (or run `git submodule update --init`). The `hf/*` submodules only point to checkpoints and are not kept: `scripts/download.sh` replaces them.
4. **Team checkpoints.** The root AGENTS.md calls `jromerodiaz/law-epfl-unibas` private. Graders must be able to download them, or the README must say how to retrain them.
5. **Data only on sciCORE.** The adaptive-stopping recordings, fits and executed notebooks and the training outputs are not on this PC. One option: ship the small derived results (e.g. `paper/figures/data.json`, CSV tables) that rebuild the report's tables and figures locally, plus the scripts and jobs that regenerate the raw data.
6. **Unmerged branch** `origin/baiges/report-review`. Check with Roger that it is final, then copy from it (`git archive origin/baiges/report-review <path> | tar -x -C <dest>`).
7. **Language.** `train_law/README.md` and `MAZE_SUDOKU_EXPERIMENTS.md` are in Spanish. The delivery is in English.
8. **Cluster specifics** (sciCORE account, RunAI, W&B links, absolute paths in `train_law/manifests/`): keep them as a record of how the code ran, or strip them.
9. **Report source.** Include it or not. The report is submitted separately as a PDF.

## How to work

- Work only in `delivery/`, on branch `ML-delivery` (`git branch --show-current`). Copy sources in (`cp`, `git show`, `git archive`), then adapt the copies.
- The root rules still hold: the lab folders are read-only, checkpoints and large binaries stay out of git, and Python runs through `.venv/bin/python`. Packaging is not research, so it needs no notebook entries and no dashboard rebuild.
- Everything runs on this PC, never on the cluster: RTX 2060 with 6 GB, one GPU job at a time (check `nvidia-smi` first). Use quick checks only: small subsets (`--num-examples`), and the CPU where possible.
- **Check everything you move in.** For every piece of code moved into `delivery/`, run a small check or test that it works there, and report it: imports, its unit tests, a tiny run compared with the original's outputs (same arrays), regenerated tables and figures compared byte for byte with the report's. Run checks with `PYTHONPATH=src` (or the editable install) and keep `__pycache__` and outputs out of `delivery/` (`PYTHONPYCACHEPREFIX`, a scratch output folder).
- Packaging must not change results. A refactor that moves a number in the report is a bug. After touching code, rerun its tests (`settled_wrong_detection/lib/test_*.py`, `train_law/checks/`, `BAIGES/interpretability/tests/`, `BAIGES/post_training/test_post_training.py`) and compare outputs before and after.
- When code moves, update its imports. For example, `lib/` imports itself as the package `experiments_pablo.settled_wrong_detection.lib`.
- Never deliver secrets: `.env` files, API keys (the GSM8K teacher reads `OPENAI_API_KEY`), tokens. Search the staged files for them before each commit.
- Commit only when the user asks, and only on `ML-delivery`. Push only when asked.
- The user wants short, schematic messages: lead with the answer, list each change in one line, and put decisions as short questions.

## To cite

In the README, and in the docstrings of any copied lab code:

- LAW: paper (arXiv 2610.30068), code https://github.com/ilievanadezhda/law, checkpoints https://huggingface.co/nadjushenka12/law and https://huggingface.co/aerdna/LAW-cs433.
- Backbone: Duo (Sahoo et al., 2025), DiT (Peebles and Xie, 2023). Tokenizer: SmolLM.
- Datasets: Sudoku-Hard (Kim et al., as used by LAW), Maze-Hard (Wang et al., HRM), GSM8K (Cobbe et al., 2021), TinyGSM (the GSM8K checkpoints' pretraining), GSM-Plus (Li et al., 2024; interpretability).
- Libraries: PyTorch, Lightning, Hydra, transformers, scikit-learn, LightGBM, NumPy, pandas, SciPy, matplotlib, and the OpenAI API (GSM8K teacher). Versions: `env/requirements.txt` and `BAIGES/interpretability/requirements*.txt`.

The report's `references.tex` has the exact references.

## Testing the delivery

1. Commit `delivery/` on `ML-delivery` (with the user's OK), then export exactly what will be delivered: `git archive ML-delivery:delivery | tar -x -C <scratch dir>`.
2. Follow the README there from scratch: setup, downloads, one quick run of every part, and rebuilding the tables and figures that can be rebuilt locally.
3. Check that no file is over 100 MB and that nothing refers to `../`, `experiments_pablo/`, the PDF or the agent files.

## Final replacement (only when the user asks)

- First delete `AGENTS.md`, `CLAUDE.md`, `project2_description.pdf` and `tmp_report.pdf` from `delivery/`, and the temporary symlink `delivery/external/law` (with `external/.gitkeep`).
- Remove every tracked path outside `delivery/` except the lab submodule (`git rm -r -- . ':(exclude)delivery' ':(exclude)github/law'`), then `git mv` every entry of `delivery/` to the root, dotfiles such as `.gitignore` included.
- Submodules: `git rm` also deletes a submodule's working tree and its `.gitmodules` entry, so the `hf/*` submodules go. Move the lab's: `mkdir -p external && git mv github/law external/law` (keeps the gitlink at `3055c55d…` and rewrites its `.gitmodules` entry). Check that `.gitmodules` lists only `external/law` with url `https://github.com/ilievanadezhda/law`, that `git ls-tree HEAD external/law` shows commit `3055c55d42ef9ad2964fc500a95f6d416648bb16`, and that `github/` is gone.
- Before committing, check that `git status --short --ignored` stages nothing unexpected and that `git ls-tree -r --name-only HEAD` matches the delivery. After pushing, test from a fresh `git clone --branch ML-delivery`.
