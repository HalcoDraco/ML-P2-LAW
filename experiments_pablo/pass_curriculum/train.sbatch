#!/bin/bash
#SBATCH --job-name=law-pass-curriculum
#SBATCH --account=boguno0000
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
cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root}"
source scripts/scicore/env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1

study=experiments_pablo/pass_curriculum
run_root="$PWD/.cache/pass_curriculum"
python=.venv/bin/python
seed=1

evaluate() {
    local task="$1" checkpoint="$2" output="$3" steps batch
    if [[ "$task" == sudoku ]]; then
        steps=180 batch=250
    else
        steps=800 batch=125
    fi
    local -a checkpoint_env=()
    if [[ -n "$checkpoint" ]]; then
        checkpoint_env=("CKPT_PATH=$checkpoint")
    fi
    env -u CKPT_PATH "${checkpoint_env[@]}" STEPS="$steps" BATCH_SIZE="$batch" TEMPERATURE=1.0 \
        DEVICES=1 NUM_NODES=1 DIFFICULTY=hard NUM_EXAMPLES= CACHE_DIR="$PWD/data_cache" \
        OUTPUT_DIR="$output" scripts/run_lab_sample.sh "$task-hard" "seed=$seed"
}

if [[ "${1:?Expected sudoku, maze or pilot}" == pilot ]]; then
    run="$run_root/pilot-${SLURM_JOB_ID}"
    for task in sudoku maze; do
        "$python" "$study/train.py" "$task" pilot "$run/$task" --seed "$seed"
        evaluate "$task" '' "$run/$task/released-control"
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
    "$python" "$study/train.py" "$task" "$variant" "$run" --seed "$seed" "${resume[@]}" &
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
