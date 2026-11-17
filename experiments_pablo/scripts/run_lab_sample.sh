#!/usr/bin/env bash
# Run the lab's own evaluation of a model, i.e. its sampling script (github/law/scripts/sample/
# **.sh), unmodified, on this machine (RTX 2060, 6 GB, no flash-attn). It scores the final
# answers only; scripts/record_trajectories.py records every step.
#
#   experiments_pablo/scripts/run_lab_sample.sh <model> [extra Hydra overrides...]
#
#   NUM_EXAMPLES=16 STEPS=64 TEMPERATURE=0.1 experiments_pablo/scripts/run_lab_sample.sh gsm8k-ft50k
#   NUM_EXAMPLES=16 STEPS=100 TEMPERATURE=0.3 experiments_pablo/scripts/run_lab_sample.sh sudoku-hard
#   NUM_EXAMPLES=16 STEPS=256 TEMPERATURE=1 experiments_pablo/scripts/run_lab_sample.sh maze-hard
#
# <model> is a name from experiments_pablo/models.toml (list them: scripts/registry.py): it gives
# the lab script, the checkpoint and the script's settings (e.g. DIFFICULTY). A path to a lab
# sampling script also works, with the checkpoint the script defaults to under checkpoints/
# (or CKPT_PATH).
#
# Env vars (all optional):
#   STEPS, TEMPERATURE  read by the lab script: sampling steps (= NFE for LAW) and temperature.
#                       Unset = the lab's defaults: T=1, STEPS=512 for TinyGSM (~12 h here!),
#                       180 for Sudoku, 800 for Maze.
#   NUM_EXAMPLES        only the first N problems (default all): of the 1319 GSM8K test problems,
#                       of the 2000 Sudoku validation puzzles, or of the 1000 Maze validation mazes.
#   BATCH_SIZE          problems per batch. Default 8 for GSM8K (fits 6 GB; the lab uses 128),
#                       the lab script's 64 for Sudoku and 16 for Maze (the models are small).
#   RUN_TAG             output subfolder name (default steps<S>_T<T>_n<N>_<date-time>).
#   CKPT_PATH           default: the model's checkpoint (lab script path: experiments_pablo/
#                       checkpoints/<the lab script's default path>).
#   OUTPUT_DIR          default experiments_pablo/runs/<model>/<RUN_TAG> (lab script path:
#                       runs/<script path under scripts/sample/>/<RUN_TAG>).
#   CACHE_DIR           default experiments_pablo/data_cache.
#
# What it does differently from running the lab script directly (AGENT_DOCUMENTATION.md §4.1):
#   - python = experiments_pablo/.venv, with shims/ (flash-attn stand-in) on PYTHONPATH;
#   - checkpoint, data cache, outputs, HF cache and .pyc files all stay in experiments_pablo/;
#   - appends Hydra overrides to the lab's command: batch size, subset, your extra args.
# What differs between tasks (subset, batch size) is in the "per task" block below; a new task
# needs a case there (AGENT_DOCUMENTATION.md §4.7).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"   # experiments_pablo/
REPO="$(cd "$HERE/.." && pwd)"
LAB="$REPO/github/law"
PY="$HERE/.venv/bin/python"

[ $# -ge 1 ] || { sed -n '2,37p' "$0"; echo; "$PY" "$HERE/scripts/registry.py" 2>/dev/null || true; exit 1; }
[ -x "$PY" ] || { echo "Run experiments_pablo/scripts/setup_env.sh first" >&2; exit 1; }

# --- model or lab script ----------------------------------------------------------------
MODEL_NAME=""
if [ -f "$1" ]; then
  SCRIPT="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
else
  shell="$("$PY" "$HERE/scripts/registry.py" shell "$1")" || exit 1
  eval "$shell"   # MODEL_NAME, MODEL_TASK, MODEL_SCRIPT, MODEL_CKPT, ...; exports the model's env
  SCRIPT="$MODEL_SCRIPT"
fi
shift
case "$SCRIPT" in
  "$LAB/scripts/sample/"*.sh) ;;
  *) echo "Not a lab sampling script (github/law/scripts/sample/**.sh): $SCRIPT" >&2; exit 1 ;;
esac
REL="${SCRIPT#"$LAB/scripts/sample/"}"; REL="${REL%.sh}"   # e.g. tinygsm/finetune/law/<run>
TASK="$(sed -n 's/.*mode=\([a-z0-9]*\)_eval.*/\1/p' "$SCRIPT" | head -n 1)"   # gsm8k, sudoku, maze, sample

if [ -z "${CKPT_PATH:-}" ]; then
  if [ -n "$MODEL_NAME" ]; then
    CKPT_PATH="$MODEL_CKPT"; GET="$MODEL_NAME"
  else   # same relative path as the lab's default, under our checkpoints/
    CKPT_REL="$(sed -n 's|.*CKPT_PATH:-\${REPO_ROOT}/checkpoints/\([^}]*\)}.*|\1|p' "$SCRIPT")"
    [ -n "$CKPT_REL" ] || { echo "This lab script has no default checkpoint under checkpoints/: set CKPT_PATH, or register a model in models.toml" >&2; exit 1; }
    CKPT_PATH="$HERE/checkpoints/$CKPT_REL"; GET="$CKPT_REL"
  fi
  [ -f "$CKPT_PATH" ] || {
    echo "Missing checkpoint: $CKPT_PATH" >&2
    echo "Download it with: experiments_pablo/scripts/download.sh $GET" >&2
    exit 1; }
fi
[ -f "$CKPT_PATH" ] || { echo "Missing checkpoint: $CKPT_PATH" >&2; exit 1; }
export CKPT_PATH

STEPS="${STEPS:-$(sed -n 's/^STEPS="\${STEPS:-\([0-9]*\)}".*/\1/p' "$SCRIPT")}"
TEMPERATURE="${TEMPERATURE:-1.0}"
NUM_EXAMPLES="${NUM_EXAMPLES:-}"
export STEPS TEMPERATURE
CACHE_DIR="${CACHE_DIR:-$HERE/data_cache}"

# --- per task: batch size, subset of the first NUM_EXAMPLES problems --------------------
case "$TASK" in
  gsm8k)
    BATCH_SIZE="${BATCH_SIZE:-8}"
    overrides="loader.eval_batch_size=$BATCH_SIZE"
    if [ -n "$NUM_EXAMPLES" ]; then
      # The tokenized GSM8K cache is keyed by tokenizer only (github/law/dataloader.py,
      # get_gsm8k_test_dataset), so each subset gets its own cache dir.
      CACHE_DIR="$HERE/data_cache/gsm8k_first$NUM_EXAMPLES"
      mkdir -p "$CACHE_DIR"
      "$PY" -c 'import json, sys; json.dump(json.load(open(sys.argv[1]))[:int(sys.argv[3])], open(sys.argv[2], "w"))' \
        "$LAB/data/gsm8k_test.json" "$CACHE_DIR/gsm8k_test.json" "$NUM_EXAMPLES"
      overrides+=$'\n'"data.data_path=$CACHE_DIR/gsm8k_test.json"
    fi ;;
  sudoku)
    export DIFFICULTY="${DIFFICULTY:-hard}"
    [ -n "$MODEL_NAME" ] || REL="$REL-$DIFFICULTY"   # as the lab names its own output folders
    BATCH_SIZE="${BATCH_SIZE:-$(sed -n 's/.*sudoku\.batch_size=\([0-9]*\).*/\1/p' "$SCRIPT")}"
    overrides="loader.eval_batch_size=$BATCH_SIZE"$'\n'"sudoku.batch_size=$BATCH_SIZE"
    if [ -n "$NUM_EXAMPLES" ]; then
      # A copy of the lab's dataset with only its first N validation puzzles (the full dataset
      # is generated first if needed: ~13 min for hard), in its own cache dir.
      CACHE_DIR="$("$PY" "$HERE/scripts/sudoku_data.py" --difficulty "$DIFFICULTY" --first "$NUM_EXAMPLES" | tail -n 1)"
    fi ;;
  maze)
    BATCH_SIZE="${BATCH_SIZE:-$(sed -n 's/.*maze\.batch_size=\([0-9]*\).*/\1/p' "$SCRIPT")}"
    overrides="loader.eval_batch_size=$BATCH_SIZE"$'\n'"maze.batch_size=$BATCH_SIZE"
    # The lab's evaluation reads the first N validation mazes itself (maze.max_examples). The
    # mazes are generated here if needed (~22 min), before the evaluation has the GPU.
    [ -z "$NUM_EXAMPLES" ] || overrides+=$'\n'"maze.max_examples=$NUM_EXAMPLES"
    CACHE_DIR="$("$PY" "$HERE/scripts/maze_data.py" | tail -n 1)" ;;
  *)
    BATCH_SIZE="${BATCH_SIZE:-8}"
    overrides="loader.eval_batch_size=$BATCH_SIZE"
    [ -z "$NUM_EXAMPLES" ] || { echo "NUM_EXAMPLES is not supported for task '$TASK' yet (AGENT_DOCUMENTATION.md §4.7)" >&2; exit 1; } ;;
esac
export CACHE_DIR
for arg in "$@"; do overrides+=$'\n'"$arg"; done

RUN_TAG="${RUN_TAG:-steps${STEPS}_T${TEMPERATURE}_n${NUM_EXAMPLES:-all}_$(date +%Y%m%d-%H%M%S)}"
export OUTPUT_DIR="${OUTPUT_DIR:-$HERE/runs/${MODEL_NAME:-$REL}/$RUN_TAG}"
mkdir -p "$OUTPUT_DIR"

# --- environment ------------------------------------------------------------------------
export LAW_VENV_PYTHON="$PY"
export LAW_EXTRA_OVERRIDES="$overrides"
export PATH="$HERE/scripts/bin:$PATH"                     # `python` -> scripts/bin/python
export PYTHONPATH="$HERE/shims${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPYCACHEPREFIX="$HERE/.cache/pycache"         # never write __pycache__ into github/law
export HF_HOME="$HERE/.cache/huggingface"                 # tokenizers downloaded here
# Less fragmentation: the 2.7 GB checkpoint is first loaded onto the GPU, leaving holes.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

{
  echo "start:        $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "model:        ${MODEL_NAME:-(none: lab script given)}"
  echo "lab_script:   ${SCRIPT#"$REPO/"}"
  echo "checkpoint:   $CKPT_PATH"
  echo "steps:        $STEPS"
  echo "temperature:  $TEMPERATURE"
  echo "batch_size:   $BATCH_SIZE"
  echo "num_examples: ${NUM_EXAMPLES:-all}"
  [ "$TASK" = sudoku ] && echo "difficulty:   $DIFFICULTY"
  echo "extra_args:   $*"
  echo "github/law:   $(git -C "$LAB" rev-parse --short HEAD)"
  for sub in "$REPO"/hf/*/; do
    sub="${sub%/}"; printf '%-14s%s\n' "hf/${sub##*/}:" "$(git -C "$sub" rev-parse --short HEAD)"
  done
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
  "$PY" "$HERE/scripts/summarize_runs.py" "$OUTPUT_DIR"
fi
exit "$status"
