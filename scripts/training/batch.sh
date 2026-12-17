#!/bin/bash
# Slurm job script of `python -m law_refinement.training.run submit`: sets up the cluster environment, then runs
# the command it is given (the launcher's `run`). sbatch --chdir points to the repository root.
set -euo pipefail
source scripts/scicore/env.sh
export PYTHONPATH="$PWD/src/shims:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg WANDB_MODE=offline
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
exec "$@"
