#!/usr/bin/env bash
# Download checkpoint files into checkpoints/ with the venv's hf CLI. A named model
# uses the pinned lab submodule or the direct source in models.toml. Check the files
# against the registry checksums or the submodule's Git LFS pointers.
#
#   scripts/download.sh <model>                 # a model of models.toml
#   scripts/download.sh <path in hf/law>...     # any file of hf/law
#   scripts/download.sh --repo <lab repo> <path in hf/<lab repo>>...
#   scripts/download.sh --include "tinygsm/pretrain/lddm/**"
#
# Files of hf/law land in checkpoints/<same path>; files of any other lab repo hf/<name> land
# in checkpoints/<name>/<same path>. List the models: scripts/registry.py. Check a size first:
# grep '^size' hf/<lab repo>/<path> (TinyGSM and OWT .ckpt files are ~2.7 GB, Sudoku 457 MB, Maze 128 MB).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # the repo root
PY="$ROOT/.venv/bin/python"
HF="$ROOT/.venv/bin/hf"

usage() { sed -n '2,15p' "$0"; echo; "$PY" "$ROOT/scripts/registry.py" 2>/dev/null || true; exit 1; }
[ $# -gt 0 ] || usage
[ -x "$HF" ] || { echo "Missing $HF: run scripts/setup_env.sh first" >&2; exit 1; }

export HF_HOME="$ROOT/.cache/huggingface"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
unset MODEL_HF_REPO

download_direct_checkpoint() {
  local dest="$ROOT/checkpoints/$MODEL_REPO"
  local index path
  local -a missing=() checksums=()
  for index in "${!MODEL_HF_FILES[@]}"; do
    path="${MODEL_HF_FILES[$index]}"
    checksums+=("${MODEL_HF_SHA256[$index]}  $path")
    if [[ ! -f "$dest/$path" ]]; then
      missing+=("$path")
    fi
  done
  if ((${#missing[@]})); then
    "$HF" download "$MODEL_HF_REPO" "${missing[@]}" --revision "$MODEL_HF_REVISION" --local-dir "$dest"
  fi
  (cd "$dest" && printf '%s\n' "${checksums[@]}" | sha256sum --check)
}

# A single argument without '/' is a model name (hf paths always have a folder).
if [ $# -eq 1 ] && [[ "$1" != */* && "$1" != -* ]]; then
  shell="$("$PY" "$ROOT/scripts/registry.py" shell "$1")" || exit 1
  eval "$shell"
  if [[ -n "${MODEL_HF_REPO:-}" ]]; then
    echo "[download] model $MODEL_NAME from $MODEL_HF_REPO at $MODEL_HF_REVISION"
    download_direct_checkpoint
    exit 0
  fi
  echo "[download] model $MODEL_NAME: hf/$MODEL_REPO/$MODEL_IN_REPO"
  set -- --repo "$MODEL_REPO" "$MODEL_IN_REPO"
fi

SUB=law
if [ "$1" = "--repo" ]; then
  [ $# -ge 3 ] || usage
  SUB="$2"; shift 2
fi
URL="$(git -C "$ROOT" config -f .gitmodules --get "submodule.hf/$SUB.url" || true)"
[ -n "$URL" ] && [ -d "$ROOT/hf/$SUB" ] || {
  echo "No lab repo hf/$SUB. Add it first: scripts/lab.sh add <owner>/<name>" >&2; exit 1; }
REV="$(git -C "$ROOT/hf/$SUB" rev-parse HEAD)"
DEST="$ROOT/checkpoints"
[ "$SUB" = law ] || DEST="$ROOT/checkpoints/$SUB"

"$HF" download "${URL#https://huggingface.co/}" "$@" --revision "$REV" --local-dir "$DEST"

# Verify every .ckpt named explicitly (not --include patterns) against its LFS pointer.
for arg in "$@"; do
  case "$arg" in
    *'*'*|*'?'*|-*) continue ;;
    *.ckpt) ;;
    *) continue ;;
  esac
  want="$(sed -n 's/^oid sha256://p' "$ROOT/hf/$SUB/$arg" 2>/dev/null || true)"
  [ -n "$want" ] || { echo "[download] no LFS pointer hf/$SUB/$arg to verify against" >&2; continue; }
  got="$(sha256sum "$DEST/$arg" | cut -d' ' -f1)"
  if [ "$got" = "$want" ]; then echo "[download] sha256 OK: $DEST/$arg"
  else echo "[download] sha256 MISMATCH: $DEST/$arg ($got, expected $want)" >&2; exit 1; fi
done
