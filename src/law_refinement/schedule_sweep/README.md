# Inference schedule sweep

This sweep supports the report's inference methods, training results, and Appendix Figure A7 (`schedules.pdf`).

The sweep measures the accuracy of the released LAW checkpoints when the sampler's time conditioning $t$ and temperature $T$ change from pass to pass. The Sudoku and Maze reference uses the lab grid (`lab`) and constant $T=1$. The GSM8K reference uses the lab grid and constant $T=0.1$, solving 705 of 1,319 problems. Each setting keeps the lab's state update $c=\hat p\,E$ and changes the $t$ given to $f_\theta$ and the temperature of $\hat p$. Every setting starts each batch from the same initial tokens.

| Module | What |
|---|---|
| `schedules.py` | Values of $t$ and $T$ at each pass and the labels in Figure A7 |
| `pilot.py` | `sample`, the sampler of every sweep (the lab's, with a setting's $t$ and $T$), `load_environment`, and the pilot sweep (100 problems) |
| `full.py` | Evaluates a task's full split for the grid, one row, or one cell |
| `run.py` | The 48 recorded Slurm jobs (`configs/schedule_sweep/`): list, verify, compose, run, submit |
| `summarize.py` | Builds the figure input and the paired counts from full-sweep outputs |
| `figure.py` | Draws Figure A7 from `results/schedule_sweep/accuracy.csv` |
| `paired_tests.py` | Computes the 313 paired tests and applies Holm within each comparison family |

## The grid of Figure A7

256 passes (NFE); 5 time schedules × 7 temperature schedules × 3 tasks = 105 cells. Pass $j=0..N-1$, $u_j=j/(N-1)$, $r_j=1-u_j$.

| Time schedule (row) | `--time-schedule` | $t_j$ |
|---|---|---|
| Lab | `lab` | first $N$ entries of `linspace(1, 1e-5, N+1)` |
| Linear | `linear` | $1-u_j$ |
| Log | `log` | $1-\log(1+9u_j)/\log 10$ |
| $t=1$, $t=0$ | `const1`, `const0` | 1, 0 |

| Temperature schedule (column) | `--temperature` | $T_j$ |
|---|---|---|
| 2, 1, 0 | `const2`, `const1`, `const0` | constant; $T=0$ is the argmax limit, for the carried state and the final decode |
| 4→0, 3→0, 2→0, 1→0 | `linear4` … `linear1` | $A\,r_j$, zero on the last pass |

| Task | Checkpoint (`configs/models.toml`) | Problems | Batch | Correct means |
|---|---|---|---|---|
| Sudoku-Hard | `sudoku-hard` | 2,000 (validation) | 100 | exact solution |
| Maze-Hard | `maze-hard` | 1,000 (validation) | 100 | a valid shortest path |
| GSM8K | `gsm8k-ft50k` | 1,319 (test) | 64 | the generated program returns the answer |

The GSM8K full-grid run also evaluates the $T=0.1$ reference. The cosine follow-up used $t_j=(1+\cos(\pi u_j))/2$ and ran one cell at a time (`--time-schedule cosine --temperature <T>`).

## Commands

Run from the repository root after `scripts/setup_env.sh` and `source .venv/bin/activate`. The figure and paired tests run on a CPU using the shipped tables.

```bash
python -m law_refinement.schedule_sweep.figure
python -m law_refinement.schedule_sweep.paired_tests --output outputs/schedule_sweep/paired_tests.csv
```

For fresh runs, download the checkpoints, generate the puzzle datasets, and save the tokenizers before running on a GPU. The lab initializes GPT-2 even when perplexity evaluation is disabled. SmolLM is used for GSM8K.

```bash
for model in sudoku-hard maze-hard gsm8k-ft50k; do
  scripts/download.sh "$model"
done
python -m law_refinement.common.sudoku_data --difficulty hard
python -m law_refinement.common.maze_data
HF_HOME="$PWD/.cache/huggingface" python - <<'PY'
from pathlib import Path
from transformers import AutoTokenizer

cache = Path('.cache/huggingface')
AutoTokenizer.from_pretrained('gpt2-large').save_pretrained(cache / 'gpt2-large-schedule-tokenizer')
AutoTokenizer.from_pretrained('HuggingFaceTB/SmolLM-135M').save_pretrained(cache / 'smollm-135m-schedule-tokenizer')
PY
```

```bash
# One cell (one time schedule, one temperature schedule, one task)
python -m law_refinement.schedule_sweep.full maze-hard outputs/schedule_sweep/maze-log-linear2 --time-schedule log --temperature linear2
# One row: a time schedule at all 7 temperatures
python -m law_refinement.schedule_sweep.full sudoku-hard outputs/schedule_sweep/sudoku-linear --time-schedule linear
# The whole grid of one task (repeat for maze-hard and gsm8k-ft50k)
python -m law_refinement.schedule_sweep.full sudoku-hard outputs/schedule_sweep/sudoku-full
# Quick check on the CPU: 3 passes, 2 problems
python -m law_refinement.schedule_sweep.full sudoku-hard outputs/schedule_sweep/preflight --preflight
# A recorded job, locally or on Slurm (resources from the catalog; SLURM_ACCOUNT optional)
python -m law_refinement.schedule_sweep.run list cosine
python -m law_refinement.schedule_sweep.run run evaluation/maze/schedule-sweeps/cosine-const2
SLURM_ACCOUNT=<account> python -m law_refinement.schedule_sweep.run submit evaluation/sudoku/schedule-sweeps/full
```

- GSM8K answers are scored in a sandboxed process (`common/gsm8k_score.py`). Long GSM8K runs can be split and resumed: `--shards`, `--shard-index`, `--complete-from`, `--equalize-from`, `--plan-only`, `--score-existing` (`--help`).
- `--seconds` stops a run cleanly before a Slurm time limit; finished batches stay saved.
- Hardware and time: one NVIDIA A100 on sciCORE (A100-SXM4-40GB for the whole grids). The whole grid of Sudoku-Hard or Maze-Hard ran in one job of at most 2 h; a Cosine cell in under 30 min. `small` and `full` jobs run under `scripts/schedule_sweep/watch.sh`, which logs GPU use to `gpu.csv` and ends a job whose GPU stays idle.
- Outputs: `outputs/schedule_sweep/` (not in git). Per setting `t-<time>_T-<temperature>/batch-NNN.json` (answers, correctness, the prior's sha256), and `metadata.json`, `progress.json`, `finished.json`.

Summarize fresh runs after all splits finish. Score each GSM8K folder with `full --score-existing` first. If GSM8K ran in shards, pass the original and continuation folders after `--gsm8k`. The summarizer checks the problem indices, reference answers and initial tokens before comparing settings.

```bash
python -m law_refinement.schedule_sweep.full gsm8k-ft50k outputs/schedule_sweep/gsm8k-full --score-existing
python -m law_refinement.schedule_sweep.summarize \
  --sudoku outputs/schedule_sweep/sudoku-full \
  --maze outputs/schedule_sweep/maze-full \
  --gsm8k outputs/schedule_sweep/gsm8k-full
python -m law_refinement.schedule_sweep.figure --csv outputs/schedule_sweep/summary/accuracy.csv \
  --output outputs/schedule_sweep/summary/schedules.pdf
python -m law_refinement.schedule_sweep.paired_tests --counts outputs/schedule_sweep/summary/paired_counts.csv \
  --output outputs/schedule_sweep/summary/paired_tests.csv
```

## Results

| File | What |
|---|---|
| `results/schedule_sweep/accuracy.csv` | Figure A7's 105 cells with exact counts and the source percentages at two decimals |
| `results/schedule_sweep/schedules.pdf` | Figure A7, drawn by `figure.py` |
| `results/schedule_sweep/paired_counts.csv` | Joint correctness counts for all 103 reference comparisons and 210 time comparisons at matched temperatures |
| `results/schedule_sweep/cosine_accuracy.csv` | The 21 supplementary cosine settings |

`accuracy.csv` and `paired_counts.csv` transcribe the complete score grids and the two appendices in `SCHEDULE_ABLATIONS_RESULTS.md` from commit `ae3273a`. The original per-problem outputs are on sciCORE in `runs/full-schedule-sweeps/` under `35011588-sudoku-hard`, `35011589-maze-hard`, `35011590-gsm8k-ft50k` and `35052120-gsm8k-complete`. `cosine_accuracy.csv` records the Sudoku and Maze cosine counts from `MAZE_SUDOKU_EXPERIMENTS.md` (job array 36217643) and the seven one-decimal GSM8K cosine percentages from an earlier draft figure.

The renderer ports the heatmap from `BAIGES/report_draft/figures.py` at commit `ff391de`. It formats the source percentages to one decimal, the same two-step rounding used in the report. Matplotlib 3.10.9 reproduces the rasterized report figure exactly. The delivery's Matplotlib 3.11.2 renders with small visual differences and the same printed values.

The paired tests use exact two-sided McNemar p-values and adjust them separately across the 210 matched-temperature and 103 reference comparisons. The first family covers three tasks, seven temperatures and all ten clock pairs. The second compares each cell to the task's reference, excluding the two reference cells already present in the grid for Sudoku and Maze.
