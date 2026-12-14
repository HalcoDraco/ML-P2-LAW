#!/bin/bash
# Any command of the repo as a CPU job on sciCORE (AGENT_DOCUMENTATION.md §10.5), e.g. an analysis
# script, a notebook's execution or a model fit. It runs from the repo root, with
# scripts/scicore/env.sh sourced, and tells numpy, scikit-learn and torch how many CPUs it has
# (OMP_NUM_THREADS etc. = --cpus-per-task; inside a job os.cpu_count() is the node's 128).
# Submit only with Pablo's confirmation, after `sbatch --test-only` with the same arguments:
#
#   mkdir -p .cache/slurm
#   sbatch --cpus-per-task=32 --mem=64G --time=04:00:00 scripts/scicore/cpu.sbatch \
#     .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.train_heads
#   sbatch --cpus-per-task=16 --qos=1day --time=12:00:00 scripts/scicore/cpu.sbatch \
#     .venv/bin/jupyter nbconvert --to notebook --execute --inplace <notebook>
#
# The QoS sets the longest time limit: 30min, 6hours (the default here), 1day, 1week, 2weeks.
#SBATCH --job-name=law-cpu
#SBATCH --partition=scicore
#SBATCH --qos=6hours
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=.cache/slurm/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/scicore/env.sh
n="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$n" MKL_NUM_THREADS="$n" OPENBLAS_NUM_THREADS="$n" NUMEXPR_NUM_THREADS="$n" \
  LOKY_MAX_CPU_COUNT="$n"
echo "[cpu] $(date '+%F %T') job ${SLURM_JOB_ID:-none} on $(hostname), $n CPUs: $*"
"$@"
status=$?
git -C github/law status --short | head
echo "[cpu] $(date '+%F %T') exit $status"
exit "$status"
