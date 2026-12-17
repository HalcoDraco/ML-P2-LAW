#!/bin/bash
# One Slurm job of the adaptive-stopping study: runs a stage of law_refinement.adaptive_stopping.pipeline.
# Submitted by scripts/adaptive_stopping/submit.py (working directory: the repository root), e.g.
#   sbatch --chdir=<repo root> ... scripts/adaptive_stopping/job.sh heads cv sudoku
set -euo pipefail
source scripts/scicore/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# One numerical thread per process: the stages parallelize over worker processes instead.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# The same CPU code paths on every node, so that the fits and the exact cutoff comparisons reproduce across CPUs.
export OPENBLAS_CORETYPE=ZEN ATEN_CPU_CAPABILITY=avx2
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"
export MPLBACKEND=Agg
echo "$(date) ${SLURM_JOB_ID:-} $(hostname) $*"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
fi
exec .venv/bin/python -u -m "law_refinement.adaptive_stopping.pipeline.$1" "${@:2}"
