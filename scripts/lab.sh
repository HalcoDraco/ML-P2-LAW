#!/usr/bin/env bash
# Helper for the lab's two read-only submodules:
#   hf/law      https://huggingface.co/nadjushenka12/law  (checkpoints)
#   github/law  https://github.com/ilievanadezhda/law     (code)
set -euo pipefail

HF_REPO_ID="nadjushenka12/law"
SUBS=(hf/law github/law)
cd "$(dirname "$0")/.."

# hf/law holds ~249 GB of Git LFS checkpoints. Never let git-lfs (if installed)
# download them all into the submodule: it only ever holds the small pointer files.
export GIT_LFS_SKIP_SMUDGE=1

usage() {
  cat <<EOF
Usage: scripts/lab.sh <command>
  init              Set up hf/law and github/law after cloning (never downloads checkpoints).
  update            Pull the lab's latest commits into both folders and show what changed.
  download ARGS...  Download real checkpoints into checkpoints/, at the revision hf/law is pinned to.
                    e.g. scripts/lab.sh download owt/baselines/ar-400000.ckpt
                         scripts/lab.sh download --include "owt/law/*/19-308000.ckpt"
EOF
}

case "${1:-}" in
  init)
    git submodule update --init "${SUBS[@]}"
    for sub in "${SUBS[@]}"; do
      git -C "$sub" remote set-url --push origin DISABLED-lab-repo-is-read-only
    done
    if git lfs version >/dev/null 2>&1; then
      git -C hf/law lfs install --local --skip-smudge >/dev/null
    fi
    git config submodule.recurse true  # `git pull` also moves the lab folders to the versions the team pinned
    for sub in "${SUBS[@]}"; do
      echo "$sub ready at $(git -C "$sub" rev-parse --short HEAD)."
    done
    ;;
  update)
    changed=()
    for sub in "${SUBS[@]}"; do
      old=$(git -C "$sub" rev-parse HEAD)
      git submodule update --remote --quiet "$sub"
      new=$(git -C "$sub" rev-parse HEAD)
      if [ "$old" = "$new" ]; then
        echo "$sub: up to date (${new:0:7})."
        continue
      fi
      changed+=("$sub")
      echo "== $sub: new upstream commits =="
      git -C "$sub" log --oneline "$old..$new"
      echo "== $sub: changed files =="
      git -C "$sub" diff --name-status -M "$old" "$new"
      echo
    done
    if [ ${#changed[@]} -gt 0 ]; then
      echo "To pin the new version(s) for the team:"
      echo "  git add ${changed[*]} && git commit -m \"Bump ${changed[*]}\" && git push"
    fi
    ;;
  download)
    shift
    [ $# -gt 0 ] || { usage; exit 1; }
    command -v hf >/dev/null || { echo "Needs the Hugging Face CLI: pip install -U huggingface_hub" >&2; exit 1; }
    hf download "$HF_REPO_ID" "$@" --revision "$(git -C hf/law rev-parse HEAD)" --local-dir checkpoints
    ;;
  *)
    usage
    exit 1
    ;;
esac
