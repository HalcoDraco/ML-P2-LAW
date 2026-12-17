#!/usr/bin/env bash
# Download a model's checkpoint into checkpoints/ from the Hugging Face repository and revision
# pinned in configs/models.toml, with the venv's hf CLI, and check its SHA-256. Files already
# there are not downloaded again, only checked.
#
#   scripts/download.sh <model>        # a model of configs/models.toml
#
# List the models: python -m law_refinement.common.registry. Sizes: GSM8K checkpoints are
# about 2.7 GB, Sudoku 457 MB, Maze 128 MB.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # the repo root
PY="$ROOT/.venv/bin/python"
HF="$ROOT/.venv/bin/hf"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"   # the package, even without pip install -e .
export PYTHONPYCACHEPREFIX="$ROOT/.cache/pycache"           # no __pycache__ in src/

usage() { sed -n '2,9p' "$0"; echo; "$PY" -m law_refinement.common.registry 2>/dev/null || true; exit 1; }
[ $# -eq 1 ] && [[ "$1" != -* ]] || usage

export HF_HOME="$ROOT/.cache/huggingface"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0

# MODEL_NAME, MODEL_CKPT, MODEL_IN_REPO, MODEL_HF_REPO, MODEL_HF_REVISION and the arrays
# MODEL_HF_FILES / MODEL_HF_SHA256 (the checkpoint, plus any other file of the model).
shell="$("$PY" -m law_refinement.common.registry shell "$1")" || exit 1
eval "$shell"
dest="${MODEL_CKPT%/"$MODEL_IN_REPO"}"   # the local copy of the repository's tree
echo "[download] model $MODEL_NAME from $MODEL_HF_REPO at $MODEL_HF_REVISION into $dest"

missing=() checksums=()
for index in "${!MODEL_HF_FILES[@]}"; do
  path="${MODEL_HF_FILES[$index]}"
  checksums+=("${MODEL_HF_SHA256[$index]}  $path")
  [[ -f "$dest/$path" ]] || missing+=("$path")
done
if ((${#missing[@]})); then
  [ -x "$HF" ] || { echo "Missing $HF: run scripts/setup_env.sh first" >&2; exit 1; }
  "$HF" download "$MODEL_HF_REPO" "${missing[@]}" --revision "$MODEL_HF_REVISION" --local-dir "$dest"
else
  echo "[download] already downloaded; checking it"
fi
(cd "$dest" && printf '%s\n' "${checksums[@]}" | sha256sum --check)
