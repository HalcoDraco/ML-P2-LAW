#!/bin/bash
# Generate the lab's Sudoku or Maze dataset once, on a CPU node of sciCORE, into data_cache/
# (AGENT_DOCUMENTATION.md §4.7, §10). Recordings and the lab's evaluations only read it, so it
# must exist before any GPU job of that task; a GPU job would otherwise generate it itself, with
# os.cpu_count() = 128 processes on the CPUs it was given, while holding the GPU.
#
#   mkdir -p .cache/slurm
#   sbatch --cpus-per-task=32 --time=00:45:00 scripts/scicore/make_dataset.sbatch sudoku
#   sbatch --cpus-per-task=8  --time=01:30:00 scripts/scicore/make_dataset.sbatch maze
#
# Sudoku uses every CPU it is given (13 min on 16 processes of a Ryzen 7 5800X). Maze always runs
# 8 processes, whatever it is given (21.5 min on the Ryzen), then checks the mazes against the
# lab's released results.json. Submit from the repo root, and only with Pablo's confirmation.
#SBATCH --job-name=law-data
#SBATCH --partition=scicore
#SBATCH --qos=6hours
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --output=.cache/slurm/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/scicore/env.sh
echo "[data] $(date '+%F %T') $1 on $(hostname), ${SLURM_CPUS_PER_TASK:-?} CPUs, job ${SLURM_JOB_ID:-none}"
case "${1:-}" in
  sudoku)
    .venv/bin/python scripts/sudoku_data.py --difficulty hard --workers "${SLURM_CPUS_PER_TASK:-8}"
    # Same puzzles as on Pablo's machine: the first 128 validation solutions against the ground
    # truths of a lab evaluation made there (runs/ is in git).
    .venv/bin/python scripts/scicore/check_sudoku_data.py \
      runs/sudoku-hard/steps256_T1_n128_bs64_check-recorder/results.json ;;
  maze)
    .venv/bin/python scripts/maze_data.py --check hf/LAW-cs433/maze/rho2-seed1/results.json ;;
  *)
    echo "usage: sbatch ... scripts/scicore/make_dataset.sbatch sudoku|maze" >&2; exit 2 ;;
esac
echo "[data] $(date '+%F %T') done"
