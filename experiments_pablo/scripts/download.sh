#!/usr/bin/env bash
# Download real checkpoints into experiments_pablo/checkpoints/, at the revision our submodule
# of the lab's Hugging Face repo is pinned to. Same files as the repo's `scripts/lab.sh
# download`, but inside experiments_pablo/, with the venv's `hf` CLI, and every named .ckpt
# is checked against the sha256 of its Git LFS pointer.
#
#   experiments_pablo/scripts/download.sh <model>                 # a model of models.toml
#   experiments_pablo/scripts/download.sh <path in hf/law>...     # any file of hf/law
#   experiments_pablo/scripts/download.sh --repo <lab repo> <path in hf/<lab repo>>...
#   experiments_pablo/scripts/download.sh --include "tinygsm/pretrain/lddm/**"
#
# Files of hf/law land in checkpoints/<same path>; files of any other lab repo hf/<name> land
# in checkpoints/<name>/<same path>. List the models: scripts/registry.py. Check a size first:
# grep '^size' hf/<lab repo>/<path> (TinyGSM and OWT .ckpt files are ~2.7 GB, Sudoku 457 MB, Maze 128 MB).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"   # experiments_pablo/
REPO="$(cd "$HERE/.." && pwd)"             # repo root
PY="$HERE/.venv/bin/python"
HF="$HERE/.venv/bin/hf"

usage() { sed -n '2,15p' "$0"; echo; "$PY" "$HERE/scripts/registry.py" 2>/dev/null || true; exit 1; }
[ $# -gt 0 ] || usage
[ -x "$HF" ] || { echo "Missing $HF: run experiments_pablo/scripts/setup_env.sh first" >&2; exit 1; }

# A single argument without '/' is a model name (hf paths always have a folder).
if [ $# -eq 1 ] && [[ "$1" != */* && "$1" != -* ]]; then
  shell="$("$PY" "$HERE/scripts/registry.py" shell "$1")" || exit 1
  eval "$shell"
  echo "[download] model $MODEL_NAME: hf/$MODEL_REPO/$MODEL_IN_REPO"
  set -- --repo "$MODEL_REPO" "$MODEL_IN_REPO"
fi

SUB=law
if [ "$1" = "--repo" ]; then
  [ $# -ge 3 ] || usage
  SUB="$2"; shift 2
fi
URL="$(git -C "$REPO" config -f .gitmodules --get "submodule.hf/$SUB.url" || true)"
[ -n "$URL" ] && [ -d "$REPO/hf/$SUB" ] || {
  echo "No lab repo hf/$SUB. Add it first: scripts/lab.sh add <owner>/<name>" >&2; exit 1; }
REV="$(git -C "$REPO/hf/$SUB" rev-parse HEAD)"
DEST="$HERE/checkpoints"
[ "$SUB" = law ] || DEST="$HERE/checkpoints/$SUB"

export HF_HOME="$HERE/.cache/huggingface"   # keep HF state inside experiments_pablo/
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0      # don't keep a second copy of each checkpoint in a cache
"$HF" download "${URL#https://huggingface.co/}" "$@" --revision "$REV" --local-dir "$DEST"

# Verify every .ckpt named explicitly (not --include patterns) against its LFS pointer.
for arg in "$@"; do
  case "$arg" in
    *'*'*|*'?'*|-*) continue ;;
    *.ckpt) ;;
    *) continue ;;
  esac
  want="$(sed -n 's/^oid sha256://p' "$REPO/hf/$SUB/$arg" 2>/dev/null || true)"
  [ -n "$want" ] || { echo "[download] no LFS pointer hf/$SUB/$arg to verify against" >&2; continue; }
  got="$(sha256sum "$DEST/$arg" | cut -d' ' -f1)"
  if [ "$got" = "$want" ]; then echo "[download] sha256 OK: $DEST/$arg"
  else echo "[download] sha256 MISMATCH: $DEST/$arg ($got, expected $want)" >&2; exit 1; fi
done
