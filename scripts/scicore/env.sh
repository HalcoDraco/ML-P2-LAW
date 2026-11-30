# Environment for working on the sciCORE cluster (University of Basel). Source it, in every
# shell and at the top of every job script, before running anything of the repo:
#
#   source scripts/scicore/env.sh
#
# Pablo's rule (experiments_pablo/AGENTS.md, "Pablo's compute clusters"): create, edit or delete
# nothing outside the repo's folder. Every tool and cache that would default to the home
# directory (~/.cache, ~/.local, ~/.config, ~/.nv, ~/.triton, ~/.ipython, ...) is pointed into the
# repo's git-ignored .cache/ instead. No module is loaded: the venv brings its own CUDA runtime
# (torch wheels) and its own Python (uv-managed, in .cache/uv-python).
#
# AGENT_DOCUMENTATION.md §10 describes the sciCORE setup; this file changes nothing locally.

_law_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export LAW_ROOT="$_law_root"

# uv (a static binary, extracted from its PyPI wheel into .cache/tools/uv; no installer ran) and
# everything it writes: package cache, managed Pythons, tools.
export PATH="$_law_root/.cache/tools/uv:$PATH"
export UV_CACHE_DIR="$_law_root/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$_law_root/.cache/uv-python"
export UV_PYTHON_BIN_DIR="$_law_root/.cache/uv-python/bin"
export UV_PYTHON_INSTALL_BIN=0          # never link python3.x executables into ~/.local/bin
export UV_TOOL_DIR="$_law_root/.cache/uv-tools"
export UV_TOOL_BIN_DIR="$_law_root/.cache/uv-tools/bin"
export UV_NO_MODIFY_PATH=1

# Generic per-user directories (XDG) and the tools that keep their own.
export XDG_CACHE_HOME="$_law_root/.cache/xdg/cache"
export XDG_DATA_HOME="$_law_root/.cache/xdg/data"
export XDG_CONFIG_HOME="$_law_root/.cache/xdg/config"
export XDG_STATE_HOME="$_law_root/.cache/xdg/state"
export PIP_CACHE_DIR="$_law_root/.cache/pip"
export PYTHONNOUSERSITE=1               # ignore ~/.local/lib/python3.x/site-packages
export PYTHONPYCACHEPREFIX="$_law_root/.cache/pycache"   # no __pycache__ in github/law
export HF_HOME="$_law_root/.cache/huggingface"
export TORCH_HOME="$_law_root/.cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$_law_root/.cache/torchinductor"
export TRITON_CACHE_DIR="$_law_root/.cache/triton"
export CUDA_CACHE_PATH="$_law_root/.cache/nv/ComputeCache"   # CUDA JIT cache (default ~/.nv)
export MPLCONFIGDIR="$_law_root/.cache/matplotlib"
export IPYTHONDIR="$_law_root/.cache/ipython"                # nbconvert's kernels (default ~/.ipython)
export JUPYTER_CONFIG_DIR="$_law_root/.cache/jupyter/config"
export JUPYTER_DATA_DIR="$_law_root/.cache/jupyter/data"
export JUPYTER_RUNTIME_DIR="$_law_root/.cache/jupyter/runtime"
export WANDB_MODE=offline
export WANDB_DIR="$_law_root/.cache/wandb"

mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" \
  "$XDG_CONFIG_HOME" "$XDG_STATE_HOME" "$PIP_CACHE_DIR" "$PYTHONPYCACHEPREFIX" "$HF_HOME" \
  "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$IPYTHONDIR" \
  "$JUPYTER_CONFIG_DIR" "$JUPYTER_DATA_DIR" "$JUPYTER_RUNTIME_DIR" "$WANDB_DIR"
unset _law_root
