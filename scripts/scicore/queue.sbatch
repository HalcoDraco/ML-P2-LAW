#!/bin/bash
# A recording queue on sciCORE's A100s (AGENT_DOCUMENTATION.md §10): runs a queue script of the repo,
# such as experiments_pablo/learned_detection/run_recordings.py, inside one GPU job, with its arguments.
# The queue spreads its recordings over every GPU of the job, several per GPU (--per-gpu), and stops
# starting new ones when they would not end before the job's time limit. Submit from the repo root,
# only with Pablo's confirmation, after `sbatch --test-only` (same arguments) shows when it would start:
#
#   mkdir -p .cache/slurm
#   sbatch scripts/scicore/queue.sbatch experiments_pablo/learned_detection/run_recordings.py --run --phase 1
#   sbatch --gres=gpu:2 --cpus-per-task=64 --mem=240G --time=03:00:00 \
#     scripts/scicore/queue.sbatch experiments_pablo/learned_detection/run_recordings.py --run --phase 2
#
# The defaults take the whole a100-fast node (4 A100 40 GB, 128 CPUs, jobs of at most 6 h); on the
# a100 partition add --partition=a100 (QoS a100-6hours, a100-1day or a100-1week). 32 CPUs per GPU
# is the node's share: GSM8K's sandbox scoring uses them.
#SBATCH --job-name=law-queue
#SBATCH --partition=a100-fast
#SBATCH --qos=a100-6hours
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=480G
#SBATCH --time=06:00:00
#SBATCH --output=.cache/slurm/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/scicore/env.sh
echo "[queue] $(date '+%F %T') job ${SLURM_JOB_ID:-none} on $(hostname): GPUs ${CUDA_VISIBLE_DEVICES:-?}, ${SLURM_CPUS_PER_TASK:-?} CPUs"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
  --format=csv,noheader,nounits -l 5 > ".cache/slurm/law-queue-${SLURM_JOB_ID:-local}.gpu.csv" 2>/dev/null &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT
.venv/bin/python "$@"
status=$?
git -C github/law status --short | head
echo "[queue] $(date '+%F %T') exit $status"
exit "$status"
