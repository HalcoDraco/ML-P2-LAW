#!/usr/bin/env bash
# Download real checkpoints from the lab's Hugging Face repo into
# experiments_pablo/checkpoints/<same path as in hf/law/>, at the exact revision
# hf/law is pinned to. Same as the repo's `scripts/lab.sh download`, but it writes
# inside experiments_pablo/ and uses the venv's `hf` CLI.
#
#   experiments_pablo/scripts/download.sh tinygsm/finetune/law/<run>/<epoch>-<step>.ckpt
#   experiments_pablo/scripts/download.sh --include "tinygsm/pretrain/lddm/**"
#
# Sizes: every .ckpt is ~2.6-2.7 GB (weights + EMA + optimizer state). Check before
# downloading many:  grep '^size' hf/law/<path>.ckpt
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"   # experiments_pablo/
REPO="$(cd "$HERE/.." && pwd)"             # repo root

[ $# -gt 0 ] || { sed -n '2,12p' "$0"; exit 1; }
HF="$HERE/.venv/bin/hf"
[ -x "$HF" ] || { echo "Missing $HF: run experiments_pablo/scripts/setup_env.sh first" >&2; exit 1; }

REV="$(git -C "$REPO/hf/law" rev-parse HEAD)"
export HF_HOME="$HERE/.cache/huggingface"   # keep HF state inside experiments_pablo/
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0      # don't keep a second copy of each checkpoint in a cache
exec "$HF" download nadjushenka12/law "$@" --revision "$REV" --local-dir "$HERE/checkpoints"
