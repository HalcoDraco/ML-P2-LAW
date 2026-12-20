#!/bin/bash
set -euo pipefail
source scripts/scicore/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_CORETYPE=ZEN ATEN_CPU_CAPABILITY=avx2
base=experiments_pablo.settled_wrong_detection
.venv/bin/python -m "$base.adaptive_stopping_replication_without_injection.test_replication" -v
.venv/bin/python -m unittest -v "$base".lib.test_{p2_queue,p2_recorder,p2_route_b,p2_heads,p2_models,p2_decisions,settled_detection,reset_frontier,reset_frontier_heads,reset_best_accuracy,models_report,reset_runs_a,reset_policies}
