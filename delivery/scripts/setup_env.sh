#!/usr/bin/env bash
# Create (or update) the repo's .venv: Python 3.12, the pinned packages of requirements.txt, then
# this repo's package (src/law_refinement) in editable mode. Needs uv (https://docs.astral.sh/uv/).
# Safe to re-run.
#
#   scripts/setup_env.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # the repo root
cd "$ROOT"

command -v uv >/dev/null || { echo "Needs uv: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e .

.venv/bin/python - <<'EOF'
import torch
import law_refinement
ok = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if ok else "no CUDA device"
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), GPU: {name}; law_refinement OK")
EOF
