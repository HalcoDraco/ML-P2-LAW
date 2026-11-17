#!/usr/bin/env bash
# Helper for the lab's read-only submodules. Every submodule in .gitmodules is a lab repo:
#   hf/<name>    a Hugging Face repo of the lab's checkpoints, e.g.
#                  hf/law        https://huggingface.co/nadjushenka12/law  (OWT, TinyGSM)
#                  hf/LAW-cs433  https://huggingface.co/aerdna/LAW-cs433   (hard Sudoku)
#   github/law   https://github.com/ilievanadezhda/law (code)
# When the lab publishes checkpoints in a new Hugging Face repo, add it with `add`.
set -euo pipefail

cd "$(dirname "$0")/.."

# The hf/ repos hold hundreds of GB of Git LFS checkpoints. Never let git-lfs (if installed)
# download them all into the submodules: they only ever hold the small pointer files.
export GIT_LFS_SKIP_SMUDGE=1

usage() {
  cat <<EOF
Usage: scripts/lab.sh <command>
  init                    Set up every lab folder after cloning (never downloads checkpoints).
  update                  Pull the lab's latest commits into every lab folder and show what changed.
  add <owner>/<name>      Add a new lab Hugging Face repo as the submodule hf/<name> (or pass its URL).
  download [--repo <name>] ARGS...
                          Download real checkpoints of hf/<name> (default hf/law), at the revision
                          our submodule is pinned to, into checkpoints/ (hf/law) or checkpoints/<name>/.
                          e.g. scripts/lab.sh download owt/baselines/ar-400000.ckpt
                               scripts/lab.sh download --include "owt/law/*/19-308000.ckpt"
                               scripts/lab.sh download --repo LAW-cs433 seed1/81-15385.ckpt
EOF
}

subs() { git config -f .gitmodules --get-regexp '^submodule\..*\.path$' | awk '{print $2}'; }

protect() {  # read-only: pushes disabled, and git-lfs never fetches checkpoints into hf/
  local sub="$1"
  git -C "$sub" remote set-url --push origin DISABLED-lab-repo-is-read-only
  if [[ "$sub" == hf/* ]] && git lfs version >/dev/null 2>&1; then
    git -C "$sub" lfs install --local --skip-smudge >/dev/null
  fi
}

case "${1:-}" in
  init)
    mapfile -t SUBS < <(subs)
    git submodule update --init "${SUBS[@]}"
    for sub in "${SUBS[@]}"; do protect "$sub"; done
    git config submodule.recurse true  # `git pull` also moves the lab folders to the versions the team pinned
    for sub in "${SUBS[@]}"; do
      echo "$sub ready at $(git -C "$sub" rev-parse --short HEAD)."
    done
    ;;
  update)
    mapfile -t SUBS < <(subs)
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
  add)
    [ $# -eq 2 ] || { usage; exit 1; }
    url="$2"
    [[ "$url" == https://* ]] || url="https://huggingface.co/$url"
    url="${url%/}"
    path="hf/${url##*/}"
    [ ! -e "$path" ] || { echo "$path already exists" >&2; exit 1; }
    git submodule add -b main "$url" "$path"
    protect "$path"
    echo "Added $path ($url) at $(git -C "$path" rev-parse --short HEAD)."
    echo "To pin it for the team, commit it on its own:"
    echo "  git add .gitmodules $path && git commit -m \"Add lab repo $path\" && git push"
    ;;
  download)
    shift
    sub=hf/law
    if [ "${1:-}" = "--repo" ]; then
      [ $# -ge 3 ] || { usage; exit 1; }
      sub="hf/$2"; shift 2
    fi
    [ $# -gt 0 ] || { usage; exit 1; }
    url="$(git config -f .gitmodules --get "submodule.$sub.url" || true)"
    [ -n "$url" ] && [ -d "$sub" ] || { echo "No lab repo $sub: add it with scripts/lab.sh add <owner>/<name>" >&2; exit 1; }
    dest=checkpoints
    [ "$sub" = hf/law ] || dest="checkpoints/${sub#hf/}"
    command -v hf >/dev/null || { echo "Needs the Hugging Face CLI (hf): pipx install huggingface_hub, or use experiments_pablo/scripts/download.sh" >&2; exit 1; }
    hf download "${url#https://huggingface.co/}" "$@" --revision "$(git -C "$sub" rev-parse HEAD)" --local-dir "$dest"
    ;;
  *)
    usage
    exit 1
    ;;
esac
