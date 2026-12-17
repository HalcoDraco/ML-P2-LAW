#!/bin/bash
# Pass-curriculum training of LAW from scratch (law_refinement.training.pass_curriculum), one A100 40 GB per job.
# Submit from the repository root, after preparing the lab's datasets in data_cache/ and, for the pilot, downloading
# the released checkpoints (scripts/download.sh sudoku-hard maze-hard). SLURM_ACCOUNT is your Slurm account:
#
#   mkdir -p .cache/slurm
#   sbatch -A "$SLURM_ACCOUNT" --job-name=law-pass-pilot --qos=a100-30min --time=00:30:00 \
#       scripts/training/pass_curriculum.sbatch pilot
#   sbatch -A "$SLURM_ACCOUNT" --job-name=law-pass-sudoku --qos=a100-6hours --time=04:00:00 --array=1-4%2 \
#       scripts/training/pass_curriculum.sbatch sudoku
#   sbatch -A "$SLURM_ACCOUNT" --job-name=law-pass-maze --array=1-4%2 scripts/training/pass_curriculum.sbatch maze
#
# Arguments: `pilot` (96 updates of each task cycling through M = 1..4: finite losses, seconds per update and peak
# memory in timing.json, then the released seed-1 checkpoints scored as controls), or <sudoku|maze> [<variant 1-4>]
# [<existing run folder>] (the variant defaults to the Slurm array index; a run folder resumes that run from its
# newest checkpoint). Each run trains to train/checkpoints/final.ckpt, then scores it on the whole validation set
# (law_refinement.training.pass_curriculum.evaluate) into eval/results.json. Runs go to
# outputs/training/pass_curriculum/, logs to .cache/slurm/.
#
# For a continuation with a short wall time, add --no-requeue --signal=B:USR1@60: this script forwards Slurm's warning
# to the trainer, which saves a full hpc_ckpt_*.ckpt before the allocation ends.
#
# The partition and QoS names are those of sciCORE (University of Basel): change them for another cluster.
#SBATCH --job-name=law-pass-curriculum
#SBATCH --partition=a100
#SBATCH --qos=a100-1day
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=.cache/slurm/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the repository root}"
source scripts/scicore/env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1

module=law_refinement.training.pass_curriculum
run_root="$PWD/outputs/training/pass_curriculum"
python=.venv/bin/python
seed=1

evaluate() {   # <task> <checkpoint, or `released`> <output folder>: 180 NFE for Sudoku, 800 for Maze, T = 1
    "$python" -m "$module.evaluate" "$1" "$2" "$3" --seed "$seed"
}

if [[ "${1:?Expected sudoku, maze or pilot}" == pilot ]]; then
    run="$run_root/pilot-${SLURM_JOB_ID}"
    for task in sudoku maze; do
        "$python" -m "$module.train" "$task" pilot "$run/$task" --seed "$seed"
        evaluate "$task" released "$run/$task/released-control"
    done
else
    task="$1"
    variant="${2:-${SLURM_ARRAY_TASK_ID:-}}"
    [[ "$variant" =~ ^[1-4]$ ]] || { echo 'Expected variant 1 through 4 or a Slurm array' >&2; exit 2; }
    run="${3:-$run_root/${task}-v${variant}-seed${seed}-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}}"
    resume=()
    if [[ -n "${3:-}" ]]; then
        resume=(--resume)
    fi
    "$python" -m "$module.train" "$task" "$variant" "$run" --seed "$seed" "${resume[@]}" &
    trainer_pid=$!
    # A Slurm B:USR1 warning reaches the batch shell. Forward it only to Lightning.
    trap 'checkpoint_requested=1; kill -USR1 "$trainer_pid" 2>/dev/null || true' USR1
    while :; do
        checkpoint_requested=0
        if wait "$trainer_pid"; then
            break
        else
            status=$?
        fi
        # A trapped signal interrupts wait while the trainer saves its checkpoint.
        if (( ! checkpoint_requested || status <= 128 )); then
            exit "$status"
        fi
    done
    trap '' USR1
    evaluate "$task" "$run/train/checkpoints/final.ckpt" "$run/eval"
fi
