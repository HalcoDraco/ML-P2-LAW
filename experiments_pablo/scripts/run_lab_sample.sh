#!/usr/bin/env bash
# Run one of the lab's sampling/evaluation scripts (github/law/scripts/sample/**.sh),
# unmodified, on this machine (RTX 2060, 6 GB, no flash-attn).
#
#   experiments_pablo/scripts/run_lab_sample.sh <lab sample script> [extra Hydra overrides...]
#
#   STEPS=64 experiments_pablo/scripts/run_lab_sample.sh \
#     github/law/scripts/sample/tinygsm/finetune/law/finetune-tinygsm-law-ee-replace-p10-p90-elbo-last-only-temperature-rng-3-bs-512.sh
#
# Env vars (all optional):
#   STEPS, TEMPERATURE  read by the lab script: sampling steps (= NFE for LAW) and temperature.
#                       Unset = the lab's defaults (STEPS=512 for TinyGSM: ~12 h here!).
#   BATCH_SIZE          loader.eval_batch_size (default 8, fits 6 GB; the lab uses 128).
#   NUM_EXAMPLES        GSM8K only: score the first N of the 1319 test problems (default all).
#   RUN_TAG             output subfolder name (default steps<S>_T<T>_n<N>_<date-time>).
#   CKPT_PATH           default experiments_pablo/checkpoints/<the lab script's default path>.
#   OUTPUT_DIR          default experiments_pablo/runs/<script path under scripts/sample/>/<RUN_TAG>.
#   CACHE_DIR           default experiments_pablo/data_cache.
#
# What it does differently from running the lab script directly (AGENT_DOCUMENTATION.md §3):
#   - python = experiments_pablo/.venv, with shims/ (flash-attn stand-in) on PYTHONPATH;
#   - checkpoint, data cache, outputs, HF cache and .pyc files all stay in experiments_pablo/;
#   - appends Hydra overrides to the lab's command: batch size, GSM8K subset, your extra args.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"   # experiments_pablo/
REPO="$(cd "$HERE/.." && pwd)"
LAB="$REPO/github/law"

[ $# -ge 1 ] || { sed -n '2,28p' "$0"; exit 1; }
[ -f "$1" ] || { echo "No such file: $1" >&2; exit 1; }
SCRIPT="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; shift
case "$SCRIPT" in
  "$LAB/scripts/sample/"*.sh) ;;
  *) echo "Not a lab sampling script (github/law/scripts/sample/**.sh): $SCRIPT" >&2; exit 1 ;;
esac
REL="${SCRIPT#"$LAB/scripts/sample/"}"; REL="${REL%.sh}"   # e.g. tinygsm/finetune/law/<run>
[ -x "$HERE/.venv/bin/python" ] || { echo "Run experiments_pablo/scripts/setup_env.sh first" >&2; exit 1; }

# --- settings -------------------------------------------------------------------------
STEPS="${STEPS:-$(sed -n 's/^STEPS="\${STEPS:-\([0-9]*\)}".*/\1/p' "$SCRIPT")}"
TEMPERATURE="${TEMPERATURE:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_EXAMPLES="${NUM_EXAMPLES:-}"
export STEPS TEMPERATURE

if [ -z "${CKPT_PATH:-}" ]; then   # same relative path as the lab's default, under our checkpoints/
  CKPT_REL="$(sed -n 's|.*CKPT_PATH:-\${REPO_ROOT}/checkpoints/\([^}]*\)}.*|\1|p' "$SCRIPT")"
  [ -n "$CKPT_REL" ] || { echo "Set CKPT_PATH: this lab script has no default under checkpoints/" >&2; exit 1; }
  CKPT_PATH="$HERE/checkpoints/$CKPT_REL"
fi
[ -f "$CKPT_PATH" ] || {
  echo "Missing checkpoint: $CKPT_PATH" >&2
  echo "Download it with: experiments_pablo/scripts/download.sh ${CKPT_REL:-<path in hf/law>}" >&2
  exit 1; }
export CKPT_PATH

overrides="loader.eval_batch_size=$BATCH_SIZE"
CACHE_DIR="${CACHE_DIR:-$HERE/data_cache}"
N_TAG=all
if [ -n "$NUM_EXAMPLES" ]; then
  # First N GSM8K test problems. The tokenized GSM8K cache is keyed by tokenizer only
  # (github/law/dataloader.py, get_gsm8k_test_dataset), so each subset gets its own cache dir.
  N_TAG="$NUM_EXAMPLES"
  CACHE_DIR="$HERE/data_cache/gsm8k_first$NUM_EXAMPLES"
  mkdir -p "$CACHE_DIR"
  "$HERE/.venv/bin/python" -c 'import json, sys; json.dump(json.load(open(sys.argv[1]))[:int(sys.argv[3])], open(sys.argv[2], "w"))' \
    "$LAB/data/gsm8k_test.json" "$CACHE_DIR/gsm8k_test.json" "$NUM_EXAMPLES"
  overrides+=$'\n'"data.data_path=$CACHE_DIR/gsm8k_test.json"
fi
export CACHE_DIR
for arg in "$@"; do overrides+=$'\n'"$arg"; done

RUN_TAG="${RUN_TAG:-steps${STEPS}_T${TEMPERATURE}_n${N_TAG}_$(date +%Y%m%d-%H%M%S)}"
export OUTPUT_DIR="${OUTPUT_DIR:-$HERE/runs/$REL/$RUN_TAG}"
mkdir -p "$OUTPUT_DIR"

# --- environment ------------------------------------------------------------------------
export LAW_VENV_PYTHON="$HERE/.venv/bin/python"
export LAW_EXTRA_OVERRIDES="$overrides"
export PATH="$HERE/scripts/bin:$PATH"                     # `python` -> scripts/bin/python
export PYTHONPATH="$HERE/shims${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPYCACHEPREFIX="$HERE/.cache/pycache"         # never write __pycache__ into github/law
export HF_HOME="$HERE/.cache/huggingface"                 # tokenizers downloaded here
# Less fragmentation: the 2.7 GB checkpoint is first loaded onto the GPU, leaving holes.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

{
  echo "start:        $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "lab_script:   ${SCRIPT#"$REPO/"}"
  echo "checkpoint:   $CKPT_PATH"
  echo "steps:        $STEPS"
  echo "temperature:  $TEMPERATURE"
  echo "batch_size:   $BATCH_SIZE"
  echo "num_examples: ${NUM_EXAMPLES:-all}"
  echo "extra_args:   $*"
  echo "github/law:   $(git -C "$LAB" rev-parse --short HEAD)"
  echo "hf/law:       $(git -C "$REPO/hf/law" rev-parse --short HEAD)"
  echo "gpu:          $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo unknown)"
} | tee "$OUTPUT_DIR/run_info.txt"
echo "output:       $OUTPUT_DIR"

start=$(date +%s)
status=0
bash "$SCRIPT" 2>&1 | tee "$OUTPUT_DIR/run.log" || status=$?
secs=$(( $(date +%s) - start ))
{
  echo "end:          $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "duration:     $((secs / 3600))h $((secs % 3600 / 60))m $((secs % 60))s"
  echo "exit_status:  $status"
} | tee -a "$OUTPUT_DIR/run_info.txt"

if [ -f "$OUTPUT_DIR/results.json" ]; then
  "$HERE/.venv/bin/python" "$HERE/scripts/summarize_runs.py" "$OUTPUT_DIR"
fi
exit "$status"
