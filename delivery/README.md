# Better Starts, Earlier Stops: Training and Adaptive Inference in LAW

Code for our EPFL CS-433 Project 2 (Machine Learning for Science) on LAW (*Loopholing All the Way*, arXiv 2610.30068).

Pablo González Monfort, Roger Baiges Trilla, Jacobo Romero Díaz (EPFL), Andrea Miele (Universität Basel).

## Overview

<!-- To fill: what the code does, and a table mapping each report section to its code, notebook and command. -->

## Repository structure

| Path | Contents |
|---|---|
| `src/law_refinement/` | Our Python package, installed in editable mode by the setup |
| `src/law_refinement/common/` | Shared tools to run LAW: model registry, checkpoint downloads, datasets, scoring, per-pass recordings |
| `src/law_refinement/training/` | Training the team's checkpoints |
| `src/law_refinement/schedule_sweep/` | Inference time and temperature schedule sweep |
| `src/law_refinement/adaptive_stopping/` | Settled detection and restarts of doomed runs |
| `src/law_refinement/interpretability/` | Latent structure and state reuse after problem edits |
| `src/shims/` | Patches that run the lab's LAW code on our setup, put on `PYTHONPATH` by our scripts (not part of the package) |
| `scripts/` | Command-line entry points: setup, downloads, one command per result |
| `configs/` | Configurations of models, training and evaluation |
| `notebooks/` | Reports as Jupyter notebooks, each cell calling one function of the package |
| `data/` | Small data shipped with the code |
| `results/` | Derived results used by the report, and the figures and tables made from them |
| `tests/` | Unit tests |
| `external/` | Third-party code: the lab's LAW implementation |
| `other_experiments/` | Experiments the report does not use ([README](other_experiments/README.md)) |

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

### Interpreting LAW

## Tests

<!-- To fill: how to run the unit tests. -->

## External code, models and datasets

<!-- To fill: citations of the lab's LAW code and checkpoints, Duo and DiT, the datasets (Sudoku-Hard, Maze-Hard, GSM8K, TinyGSM, GSM-Plus), the tokenizer and the libraries. -->
