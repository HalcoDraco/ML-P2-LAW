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
| `src/law_refinement/training/` | Training the team's checkpoints |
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

<!-- To fill: OS, Python 3.12, GPU and memory, tools (uv), exact commands. Package versions: requirements.txt. -->

## Data

<!-- To fill: for each dataset, its source and citation, how it is prepared (generation, splits), what data/ holds, and what to download from where. -->

## Models

<!-- To fill: released and team checkpoints, where they are hosted, how to download them (sha256-checked), and which code trains them. -->

## Reproducing the results

<!-- To fill: one subsection per report section, with commands, runtime, hardware used and the tables and figures produced. Say which steps need a GPU cluster and which run from the shipped results. -->

### Training on model-generated states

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

The adaptive-stopping tests (110) take about 1.5 min on a CPU and need no checkpoint or recording.

## External code, models and datasets

<!-- To fill: citations of the lab's LAW code and checkpoints, Duo and DiT, the datasets (Sudoku-Hard, Maze-Hard, GSM8K, TinyGSM, GSM-Plus), the tokenizer and the libraries. -->
