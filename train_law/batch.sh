#!/bin/bash
set -euo pipefail
# sbatch --chdir points to the repository root.
source scripts/scicore/env.sh
export PYTHONPATH="$PWD/shims:$PWD/.cache/law-rollout-python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg WANDB_MODE=offline
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
exec "$@"
