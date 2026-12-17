# Better Starts, Earlier Stops: Training and Adaptive Inference in LAW

Code for our EPFL CS-433 Project 2 (Machine Learning for Science) on LAW (*Loopholing All the Way*, arXiv 2610.30068).

Pablo González Monfort, Roger Baiges Trilla, Jacobo Romero Díaz (EPFL), Andrea Miele (Universität Basel).

## Overview

<!-- To fill: what the code does, and a table mapping each report section to its code, notebook and command. -->

## Repository structure

| Path | Contents |
|---|---|
| `src/law_refinement/` | Our Python package, installed in editable mode by the setup |
| `src/law_refinement/common/` | Shared tools to run LAW: model registry, checkpoint downloads, datasets, scoring, per-pass recordings ([notation and recorded quantities](src/law_refinement/common/NOTATION.md)) |
| `src/law_refinement/training/` | Training LAW on its own intermediate states, the team's checkpoints, and the other trainings we tried ([README](src/law_refinement/training/README.md)) |
| `src/law_refinement/schedule_sweep/` | Inference time and temperature schedule sweep |
| `src/law_refinement/adaptive_stopping/` | Settled detection and restarts of doomed runs ([README](src/law_refinement/adaptive_stopping/README.md)) |
| `src/law_refinement/interpretability/` | Latent structure and state reuse after problem edits |
| `src/shims/` | Patches that run the lab's LAW code on our setup, put on `PYTHONPATH` by our scripts (not part of the package) |
| `scripts/` | Command-line entry points: setup, downloads, one command per result |
| `configs/` | The model registry (`models.toml`) and one configuration per part, e.g. the checkpoints of the adaptive-stopping study |
| `notebooks/` | Reports as Jupyter notebooks, each cell calling one function of the package |
| `data/` | Small data shipped with the code |
| `results/` | Derived results used by the report, and the figures and tables made from them |
| `tests/` | Unit tests |
| `external/` | Third-party code: the lab's LAW implementation |
| `other_experiments/` | Experiments the report does not use ([README](other_experiments/README.md)) |
| `outputs/` | Large outputs of the pipelines (recordings, fits, scores), written on demand; not in git |

## Installation

Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). The lab's LAW code is the git submodule `external/law`, pinned to the commit we used, so clone with submodules:

```bash
git clone --branch ML-delivery --recurse-submodules https://github.com/HalcoDraco/ML-P2-LAW.git
cd ML-P2-LAW
git submodule update --init    # only if external/law is empty (e.g. a download without submodules)
scripts/setup_env.sh           # .venv: Python 3.12, requirements.txt, then this package in editable mode
source .venv/bin/activate
```

`requirements.txt` pins the exact version of every package. The shipped results rebuild on a CPU. Training, recording runs and evaluating checkpoints need an NVIDIA GPU: we used A100 40 GB and L40S GPUs on Slurm clusters.

<!-- To fill: the GPU memory each step needs. -->

## Data

<!-- To fill: for each dataset, its source and citation, how it is prepared (generation, splits), what data/ holds, and what to download from where. -->

## Models

<!-- To fill: released and team checkpoints, where they are hosted, how to download them (sha256-checked), and which code trains them. -->

## Reproducing the results

<!-- To fill: one subsection per report section, with commands, runtime, hardware used and the tables and figures produced. Say which steps need a GPU cluster and which run from the shipped results. -->

### Training on model-generated states

The code is in `src/law_refinement/training/`. [Its README](src/law_refinement/training/README.md) documents every training we tried, the recipe behind each row of Tables 1 and A14, and how to run a variant by changing one parameter. The recipes (the full Hydra configuration of every run) are in `configs/training/`.

| What | Command or file | Hardware and time |
|---|---|---|
| One recipe, on this machine's GPU | `python -m law_refinement.training.run run <recipe>`, e.g. `training/sudoku/table2-from-scratch/36327396-train` (Table 1, Persistent States 75/25, Sudoku); `--set <key>=<value>` changes one parameter | One GPU. We used one NVIDIA L40S per training: 4–8 h for Sudoku, 36–48 h for Maze |
| The same as a Slurm job | `SLURM_ACCOUNT=<account> python -m law_refinement.training.run submit <job ID>` (`scripts/training/batch.sh`) | The job's resources are in `configs/training/catalog.json` |
| What a recipe passes to the lab's `main.py` | `python -m law_refinement.training.run compose <recipe>` | CPU, seconds |
| The team's GSM8K checkpoint `gsm8k-correction` | `python -m law_refinement.training.post_training.maths ...` (README: [Post-training](src/law_refinement/training/README.md#post-training-gsm8k-program-correction-and-maze-targets)) | One GPU and an OpenAI API key for the teacher |

### Inference schedule sweep

### Adaptive stopping

The code is in `src/law_refinement/adaptive_stopping/`. [Its README](src/law_refinement/adaptive_stopping/README.md) documents the labels, heads, routes, rules and stages, and how to run them. The checkpoints and the output folder are set in `configs/adaptive_stopping.toml`.

| What | Command or file | Hardware and time |
|---|---|---|
| The report's figures and tables, from the shipped results | `python -m law_refinement.adaptive_stopping.pipeline.figures` writes `results/adaptive_stopping/{figures,tables}/` | CPU, about 20 s. The PDFs need LaTeX with the newtx fonts |
| The numbers in the text | The executed notebooks in `notebooks/adaptive_stopping/`, and `results/adaptive_stopping/checkpoint_comparison.md` | None: the outputs are kept |
| The whole study, from the checkpoints | `SLURM_ACCOUNT=<account> python scripts/adaptive_stopping/submit.py all` submits 33 Slurm jobs, which write to `outputs/adaptive_stopping/team_checkpoints/` | A100 40 GB GPUs: about 14 GPU-hours and 370 CPU core-hours |
| Another checkpoint | Edit `[models]` and `output_dir` in `configs/adaptive_stopping.toml`, or set `ADAPTIVE_STOPPING_CONFIG` to an edited copy | The checkpoint needs the architecture of the lab's model for the task |

### Interpreting LAW

## Tests

From the repository root, after the installation:

```bash
python -m unittest discover -s tests -t .
```

The 138 tests take about 2.5 min on a CPU and need no checkpoint, recording or API key: 110 for adaptive stopping, 28 for training (tiny trainings of every method, Hydra composition of every recipe, the curriculum's budgets, the GSM8K revision filters).

## External code, models and datasets

<!-- To fill: citations of the lab's LAW code and checkpoints, Duo and DiT, the datasets (Sudoku-Hard, Maze-Hard, GSM8K, TinyGSM, GSM-Plus), the tokenizer and the libraries. -->
