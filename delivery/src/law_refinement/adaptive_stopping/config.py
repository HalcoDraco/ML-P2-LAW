"""The study's settings, from `configs/adaptive_stopping.toml`: the checkpoint of each task, the output folder and
the GPU of the recordings.

To run the whole study on other checkpoints, edit that file or set the environment variable
`ADAPTIVE_STOPPING_CONFIG` to another one. The modules read these values when they are imported, so set it before
starting Python, Jupyter or a job.
"""
import os
import tomllib
from pathlib import Path

from law_refinement.paths import CONFIGS, ROOT

TASKS = ('sudoku', 'maze', 'gsm8k')
FILE = Path(os.environ.get('ADAPTIVE_STOPPING_CONFIG') or CONFIGS / 'adaptive_stopping.toml').resolve()
_SETTINGS = tomllib.loads(FILE.read_text())

MODELS = {task: _SETTINGS['models'][task] for task in TASKS}                      # names in configs/models.toml
REFERENCE_MODELS = {task: _SETTINGS['reference_models'][task] for task in TASKS}
DATA = ROOT / _SETTINGS['output_dir']   # every output of the study; an absolute output_dir is kept as it is
GPU = _SETTINGS['gpu']
