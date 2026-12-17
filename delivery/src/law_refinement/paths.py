"""Paths of the repository, defined once here for every module.

The package is installed in editable mode (`pip install -e .`), so this file stays in `src/law_refinement/` and
`ROOT` is the repository root.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / 'configs'
DATA = ROOT / 'data'              # small inputs shipped with the code
RESULTS = ROOT / 'results'        # derived results shipped with the code
NOTEBOOKS = ROOT / 'notebooks'
SHIMS = ROOT / 'src' / 'shims'    # put on sys.path by the code that runs the lab's modules
LAB = ROOT / 'external' / 'law'   # the lab's LAW code

# Local folders, created on demand and never in git (.gitignore)
CHECKPOINTS = ROOT / 'checkpoints'
DATA_CACHE = ROOT / 'data_cache'  # the lab's tokenized and generated datasets
OUTPUTS = ROOT / 'outputs'        # large outputs of our pipelines: recordings, fits, scores
CACHE = ROOT / '.cache'
