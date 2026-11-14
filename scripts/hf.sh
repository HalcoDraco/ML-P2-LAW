#!/usr/bin/env bash
# Helper for hf/law, the read-only submodule of https://huggingface.co/nadjushenka12/law
set -euo pipefail

REPO_ID="nadjushenka12/law"
SUB="hf/law"
cd "$(dirname "$0")/.."

# The HF repo holds ~249 GB of Git LFS checkpoints. Never let git-lfs (if installed)
# download them all into the submodule: it only ever holds the small pointer files.
export GIT_LFS_SKIP_SMUDGE=1

usage() {
  cat <<EOF
Usage: scripts/hf.sh <command>
  init              Set up hf/law after cloning (never downloads checkpoints).
  update            Pull the lab's latest commits into hf/law and show what changed.
  download ARGS...  Download real files into checkpoints/ at the revision hf/law is pinned to.
                    e.g. scripts/hf.sh download owt/baselines/ar-400000.ckpt
                         scripts/hf.sh download --include "owt/law/*/19-308000.ckpt"
EOF
}

case "${1:-}" in
  init)
    git submodule update --init "$SUB"
    git -C "$SUB" remote set-url --push origin DISABLED-hf-repo-is-read-only
    if git lfs version >/dev/null 2>&1; then
      git -C "$SUB" lfs install --local --skip-smudge >/dev/null
    fi
    git config submodule.recurse true  # `git pull` also moves hf/law to the commit the team pinned
    echo "hf/law ready at $(git -C "$SUB" rev-parse --short HEAD)."
    ;;
  update)
    old=$(git -C "$SUB" rev-parse HEAD)
    git submodule update --remote "$SUB"
    new=$(git -C "$SUB" rev-parse HEAD)
    if [ "$old" = "$new" ]; then
      echo "hf/law is already up to date (${new:0:7})."
      exit 0
    fi
    echo "== New upstream commits =="
    git -C "$SUB" log --oneline "$old..$new"
    echo "== Changed files =="
    git -C "$SUB" diff --name-status -M "$old" "$new"
    echo
    echo "To pin this version for the team:"
    echo "  git add $SUB && git commit -m \"Bump hf/law to ${new:0:7}\" && git push"
    ;;
  download)
    shift
    [ $# -gt 0 ] || { usage; exit 1; }
    command -v hf >/dev/null || { echo "Needs the Hugging Face CLI: pip install -U huggingface_hub" >&2; exit 1; }
    hf download "$REPO_ID" "$@" --revision "$(git -C "$SUB" rev-parse HEAD)" --local-dir checkpoints
    ;;
  *)
    usage
    exit 1
    ;;
esac
