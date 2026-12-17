# Better Starts, Earlier Stops: Training and Adaptive Inference in LAW

Code for our EPFL CS-433 Project 2 (Machine Learning for Science) on LAW (*Loopholing All the Way*, arXiv 2610.30068).

Pablo González Monfort, Roger Baiges Trilla, Jacobo Romero Díaz (EPFL), Andrea Miele (Universität Basel).

## Overview

We study how LAW learns from its own intermediate states and how to recognize when a prediction is ready to return or a run should restart. The experiments cover hard Sudoku, Maze-Hard, and Python program synthesis for GSM8K. This repository includes the training and evaluation code, the recorded job configurations, and the evidence needed to rebuild the figures and tables below on a CPU.

## Repository structure

| Path | Contents |
|---|---|
| `src/law_refinement/` | Our Python package, installed in editable mode by the setup |
| `src/law_refinement/common/` | Shared tools to run LAW: model registry, checkpoint downloads, datasets, scoring, per-pass recordings ([notation and recorded quantities](src/law_refinement/common/NOTATION.md)) |
| `src/law_refinement/training/` | Training LAW on its own intermediate states, the team's checkpoints, and the other trainings we tried ([README](src/law_refinement/training/README.md)) |
| `src/law_refinement/schedule_sweep/` | Inference time and temperature schedule sweep ([README](src/law_refinement/schedule_sweep/README.md)) |
| `src/law_refinement/adaptive_stopping/` | Settled detection and restarts of doomed runs ([README](src/law_refinement/adaptive_stopping/README.md)) |
| `src/law_refinement/interpretability/` | Latent structure, state reuse after prompt edits and clock alignment ([README](src/law_refinement/interpretability/README.md)) |
| `src/shims/` | Patches that run the lab's LAW code on our setup, put on `PYTHONPATH` by our scripts (not part of the package) |
| `scripts/` | Command-line entry points: setup, downloads, one command per result |
| `configs/` | The model registry (`models.toml`) and one configuration per part, e.g. the checkpoints of the adaptive-stopping study |
| `notebooks/` | Reports as Jupyter notebooks, each cell calling one function of the package |
| `data/` | Small data shipped with the code |
| `results/` | Derived results used by the report, and the figures and tables made from them |
| `tests/` | Unit tests |
| `external/` | Third-party code: the lab's LAW implementation |
| `other_experiments/` | Exploratory experiments and additional views ([README](other_experiments/README.md)) |
| `outputs/` | Large outputs of the pipelines (recordings, fits, scores), written on demand; not in git |

## Installation

The setup uses Linux, Python 3.12, and `uv`. Clone with submodules to get the lab's LAW code at the pinned revision. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone --branch ML-delivery --recurse-submodules https://github.com/HalcoDraco/ML-P2-LAW.git
cd ML-P2-LAW
scripts/setup_env.sh           # installs the pinned requirements and this package in .venv
source .venv/bin/activate
```

For an existing clone with an empty `external/law`, run `git submodule update --init external/law`. The setup installs the versions in [requirements.txt](requirements.txt), including PyTorch 2.7.0 with CUDA 12.6 wheels. Rendering the adaptive-stopping PDFs also requires a TeX distribution with LaTeX and `newtx` (`newtxtext` and `newtxmath`).

The bundled analyses and tests run on a CPU. We used NVIDIA L40S GPUs for the main training comparisons and A100 40 GB GPUs for adaptive inference and the independent Maze study. The per-study instructions below describe the original batch sizes and resources.

## Data

| Dataset | Preparation and scoring |
|---|---|
| Hard Sudoku | `python -m law_refinement.common.sudoku_data --difficulty hard` generates LAW's seed-42 split of 48,000 training and 2,000 validation puzzles with 30 givens. A solution must exactly match the target grid. |
| Maze-Hard | `python -m law_refinement.common.maze_data` generates LAW's seed-42 split of 1,000 training and 1,000 validation mazes on 20×20 grids with a shortest route of at least 71 cells. Any valid shortest path counts. The independent Maze study uses 5,000 fresh boards with seed `43313`. |
| GSM8K and TinyGSM | The lab's loader fetches the 1,319 official GSM8K test problems and the SmolLM tokenizer through Hugging Face. The GSM8K scorer checks the number returned by the generated program. The training tools use TinyGSM for ordinary updates and GSM8K training questions for revision batches. |
| Adaptive inference | `data/adaptive_stopping/splits.json` identifies the problems assigned to splits A and B. Each split includes 1,000 Sudoku puzzles, 500 mazes, and 128 GSM8K questions. Fitting, cross-validation and cutoff choice use A, with every run of a problem kept in the same fold. B supplies held-out results. |
| Interpretability | `data/interpretability/` holds the inputs and recorded evidence for the edit, geometry and clock analyses, including GSM-Plus examples. The interpretability README describes the protocols and the command to check the evidence hashes. |

The full inference recordings and fits are generated under `outputs/`. The adaptive-stopping notebooks contain executed outputs, and `results/` holds the data used by the figure and table commands. [Adaptive-stopping inputs and pipeline](src/law_refinement/adaptive_stopping/README.md)

## Models

The model registry pins the source revision and SHA-256 of each checkpoint. The lab's released models include `sudoku-hard`, `maze-hard`, `gsm8k-ft15k` and `gsm8k-ft50k`. The adaptive-stopping experiments use `sudoku-persistent-8-injection`, `maze-persistent-8`, and `gsm8k-correction` from the team's Hugging Face repository. To download the team checkpoints, use a token with repository access via `HF_TOKEN` or run `HF_HOME="$PWD/.cache/huggingface" hf auth login`. [Model registry](configs/models.toml) · [Team checkpoints](https://huggingface.co/jromerodiaz/law-epfl-unibas)

```bash
python -m law_refinement.common.registry
scripts/download.sh maze-hard
scripts/download.sh sudoku-persistent-8-injection
```

`download.sh` writes to `checkpoints/` and verifies the SHA-256 of every required file, including files already present. The training README maps evaluation rows and uploaded checkpoints to job recipes. [Training and checkpoint provenance](src/law_refinement/training/README.md)

## Reproducing the results

Use the commands from the repository root after activating `.venv`. The CPU commands use the bundled evidence.

### Training on model-generated states

The recipes in `configs/training/` record the Hydra configuration of each run. The training README maps Tables 1, A22 and A23 to their source jobs and explains how to change a parameter. [Training recipes](src/law_refinement/training/README.md)

| What | Command or file | Hardware and time |
|---|---|---|
| One recipe, on this machine's GPU | `python -m law_refinement.training.run run <recipe>`, e.g. `training/sudoku/table2-from-scratch/36327396-train` (Table 1, Persistent States 75/25, Sudoku); `--set <key>=<value>` changes one parameter | One GPU. We used one NVIDIA L40S per training: 4–8 h for Sudoku, 36–48 h for Maze |
| The same as a Slurm job | `SLURM_ACCOUNT=<account> python -m law_refinement.training.run submit <job ID>` (`scripts/training/batch.sh`) | The job's resources are in `configs/training/catalog.json` |
| What a recipe passes to the lab's `main.py` | `python -m law_refinement.training.run compose <recipe>` | CPU, seconds |
| Table 1 paired confidence intervals and Holm-adjusted p-values | `python -m law_refinement.training.paired_accuracy scratch` reads the bundled per-problem outcomes | CPU, seconds |
| The team's GSM8K checkpoint `gsm8k-correction` | `python -m law_refinement.training.post_training.maths ...` (README: [Post-training](src/law_refinement/training/README.md#post-training-gsm8k-program-correction-and-maze-targets)) | One GPU and an OpenAI API key for the teacher |
| Maze equivalent-path figures A8–A9 | `python -m law_refinement.training.post_training.maze_figures` | CPU, seconds |

### Inference schedule sweep

The sweep evaluates five time schedules at seven temperature settings on each task. The recorded Slurm jobs are in `configs/schedule_sweep/`. [Schedule definitions and evaluation protocol](src/law_refinement/schedule_sweep/README.md)

| What | Command or file | Hardware and time |
|---|---|---|
| Figure A7, from the shipped table | `python -m law_refinement.schedule_sweep.figure` reads `results/schedule_sweep/accuracy.csv` and writes `results/schedule_sweep/schedules.pdf` | CPU, seconds |
| Paired McNemar tests and Holm adjustment | `python -m law_refinement.schedule_sweep.paired_tests` reads the bundled discordance counts | CPU, seconds |
| One cell: task, time schedule, temperature schedule | `python -m law_refinement.schedule_sweep.full <model> outputs/schedule_sweep/<name> --time-schedule <lab\|cosine\|log\|const1\|const0> --temperature <const2\|const1\|const0\|linear4\|...\|linear1>` | One GPU. We used one NVIDIA A100: under 30 min per cell at 256 passes |
| The whole grid of a task | `python -m law_refinement.schedule_sweep.full <sudoku-hard\|maze-hard\|gsm8k-ft50k> outputs/schedule_sweep/<name>` | One A100 40 GB: at most 2 h for Sudoku-Hard or Maze-Hard; GSM8K ran in shards |
| A recorded job on Slurm | `SLURM_ACCOUNT=<account> python -m law_refinement.schedule_sweep.run submit <recipe>` (`scripts/training/batch.sh`) | The job's resources are in `configs/schedule_sweep/catalog.json` |

### Adaptive stopping

The code is in `src/law_refinement/adaptive_stopping/`. [Its README](src/law_refinement/adaptive_stopping/README.md) documents the labels, heads, routes, rules and stages, and how to run them. The checkpoints and the output folder are set in `configs/adaptive_stopping.toml`.

| What | Command or file | Hardware and time |
|---|---|---|
| The report's figures and tables, from the shipped results | `python -m law_refinement.adaptive_stopping.pipeline.figures` writes `results/adaptive_stopping/{figures,tables}/` | CPU, about 20 s. The PDFs need LaTeX with the newtx fonts |
| The numbers in the text | The executed notebooks in `notebooks/adaptive_stopping/`, and `results/adaptive_stopping/checkpoint_comparison.md` | None: the outputs are kept |
| The whole study, from the checkpoints | `SLURM_ACCOUNT=<account> python scripts/adaptive_stopping/submit.py all` submits 33 Slurm jobs, which write to `outputs/adaptive_stopping/team_checkpoints/` | A100 40 GB GPUs: about 14 GPU-hours and 370 CPU core-hours |
| Another checkpoint | Edit `[models]` and `output_dir` in `configs/adaptive_stopping.toml`, or set `ADAPTIVE_STOPPING_CONFIG` to an edited copy | The checkpoint needs the architecture of the lab's model for the task |

### Interpreting LAW

The interpretability code studies the geometry of refinement states, tests whether those states can be reused after changes to a problem, and compares hidden states across pass budgets. The evidence is in `data/interpretability/` and the protocols are in `configs/interpretability/`. [Interpretability experiments](src/law_refinement/interpretability/README.md)

| What | Command or file | Hardware and time |
|---|---|---|
| Figures A4–A6 and Tables A17–A21 from bundled evidence | `python -m law_refinement.interpretability.run assets` writes `results/interpretability/{figures,tables,latex}/` | CPU, seconds |
| Check the evidence hashes and the numbers | `python -m law_refinement.interpretability.run validate` | CPU, seconds |
| New data from the checkpoints | `python -m law_refinement.interpretability.run collect revision --help` or use `full-width`, `dimensions`, or `clock` in place of `revision` | One GPU (collected with PyTorch 2.7.1, CUDA 12.8) |

## Tests

From the repository root, after the installation:

```bash
python -m unittest discover -s tests -t .
```

The 175 tests took about 2½ minutes on a CPU. They use tiny simulated runs, Hydra recipe checks, and the bundled evidence without checkpoints or API keys.

## External code, models and datasets

- **Model and implementation.** Deschenaux et al., *Loopholing All the Way*. The pinned lab implementation includes the LAW backbone, training loop, sampler and evaluators. [LAW paper](https://arxiv.org/abs/2610.30068) · [Lab repository](https://github.com/ilievanadezhda/law) · [Math checkpoints](https://huggingface.co/nadjushenka12/law) · [Sudoku and Maze checkpoints](https://huggingface.co/aerdna/LAW-cs433)
- **Architecture and tokenizer.** The implementation builds on Duo (Sahoo et al.), DiT (Peebles and Xie), and the SmolLM tokenizer for math. [Duo](https://proceedings.mlr.press/v267/sahoo25a.html) · [DiT](https://arxiv.org/abs/2212.09748) · [SmolLM](https://huggingface.co/HuggingFaceTB/SmolLM-135M)
- **Data.** LAW's benchmark implementations derive from Kim et al. for Sudoku and Wang et al. for Maze. Math uses GSM8K (Cobbe et al.) and TinyGSM (Liu et al.). Interpretability also uses GSM-Plus (Li et al.). [Sudoku](https://arxiv.org/abs/2510.01384) · [Maze](https://arxiv.org/abs/2506.21734) · [GSM8K](https://arxiv.org/abs/2110.14168) · [TinyGSM](https://arxiv.org/abs/2312.09241) · [GSM-Plus](https://aclanthology.org/2024.acl-long.163/)
- **Libraries.** The experiments use PyTorch, Lightning, Hydra, Transformers, scikit-learn, LightGBM, NumPy, pandas, SciPy, Matplotlib and seaborn. The GSM8K teacher uses the OpenAI API. [Package versions](requirements.txt)
