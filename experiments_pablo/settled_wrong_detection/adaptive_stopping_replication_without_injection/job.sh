#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/scicore/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPENBLAS_CORETYPE=ZEN ATEN_CPU_CAPABILITY=avx2
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"
export MPLBACKEND=Agg
echo "$(date) $SLURM_JOB_ID $(hostname) $*"
if [[ "$SLURM_JOB_PARTITION" == a100* ]]; then
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
fi
exec .venv/bin/python -u -m "experiments_pablo.settled_wrong_detection.adaptive_stopping_replication_without_injection.$@"
