#!/usr/bin/env python
"""The registry of runnable models, models.toml, for every script here.
(Named registry, not models: the lab code has a package `models`.)

A model is one of the lab's sampling scripts plus a checkpoint from Hugging Face.
The registry pins it through a lab submodule or an explicit download revision.
The scripts take a model name:
  scripts/download.sh <model>              downloads its checkpoint
  scripts/run_lab_sample.sh <model>        runs the lab's own evaluation
  scripts/record_trajectories.py <model>   records per-step trajectories
and scripts/build_dashboard.py reads the paper's numbers from it.

Usage (from the repo root)
  .venv/bin/python scripts/registry.py              # list the models
  .venv/bin/python scripts/registry.py shell <model>
      prints shell assignments (MODEL_SCRIPT, MODEL_CKPT, ..., and the model's env as exports)
      for the .sh scripts; exit status 2 for an unknown model
"""
import re
import shlex
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the repo root
LAB = ROOT / 'github' / 'law'
REGISTRY = ROOT / 'models.toml'
TASK_OF_MODE = {'gsm8k_eval': 'gsm8k', 'sudoku_eval': 'sudoku', 'maze_eval': 'maze'}
FIELDS = {'description', 'lab_script', 'checkpoint', 'env', 'paper', 'hf'}


@dataclass(frozen=True)
class Model:
  name: str
  description: str
  lab_script: str  # under github/law/scripts/sample/, without .sh
  repo: str        # repository name used in the local checkpoint path
  path: str        # the checkpoint's path inside it
  env: dict        # environment for the lab script
  paper: dict      # {temperature: {nfe: accuracy %}}
  hf: dict | None = None  # explicit Hugging Face repo, revision and checksums for a direct download

  @property
  def script(self):
    return LAB / 'scripts' / 'sample' / f'{self.lab_script}.sh'

  @property
  def checkpoint(self):
    """Where the downloaded checkpoint lives (scripts/download.sh)."""
    return ROOT / 'checkpoints' / (self.path if self.repo == 'law' else f'{self.repo}/{self.path}')

  @property
  def checkpoint_rel(self):
    return str(self.checkpoint.relative_to(ROOT))

  @property
  def pointer(self):
    """The Git LFS pointer of the checkpoint in our submodule of the lab repo."""
    return ROOT / 'hf' / self.repo / self.path

  @property
  def task(self):
    modes = re.findall(r'\bmode=([a-z0-9_]+)', self.script.read_text())
    return TASK_OF_MODE.get(modes[-1], modes[-1]) if modes else None

  @property
  def downloaded(self):
    return self.checkpoint.is_file()

  def paper_accuracy(self, temperature, steps):
    return self.paper.get(float(temperature), {}).get(int(steps))

  def source(self):
    """Hugging Face repo id, path and pinned revision of the checkpoint."""
    if self.hf is not None:
      return {'repo': self.hf['repo'], 'path': self.path, 'revision': self.hf['revision']}
    return {'repo': hf_repo_id(self.repo), 'submodule': f'hf/{self.repo}', 'path': self.path,
            'revision': _git(ROOT / 'hf' / self.repo, 'rev-parse', 'HEAD')}


def checkpoint_identity(source):
  """The pinned source of the weights, independent of how they were downloaded."""
  if source is None:
    return None
  return {key: value for key, value in source.items() if key != 'submodule'}


def _git(path, *args):
  try:
    return subprocess.run(['git', '-C', str(path), *args], capture_output=True, text=True,
                          check=True).stdout.strip()
  except (OSError, subprocess.CalledProcessError):
    return None


def hf_repo_id(repo):
  """'nadjushenka12/law' for hf/law: from the submodule's URL in .gitmodules."""
  url = _git(ROOT, 'config', '-f', '.gitmodules', '--get', f'submodule.hf/{repo}.url')
  return url.removeprefix('https://huggingface.co/') if url else None


def load():
  """Every model of models.toml, in file order."""
  data = tomllib.loads(REGISTRY.read_text())
  models = {}
  for name, m in data.items():
    unknown = set(m) - FIELDS
    if unknown or not {'lab_script', 'checkpoint'} <= set(m) or ':' not in m['checkpoint']:
      raise SystemExit(f'{REGISTRY}: [{name}] needs lab_script and checkpoint = "<lab repo>:<path>"'
                       + (f'; unknown fields {sorted(unknown)}' if unknown else ''))
    repo, path = m['checkpoint'].split(':', 1)
    paper = {float(t): {int(k): float(v) for k, v in table.items()} for t, table in m.get('paper', {}).items()}
    models[name] = Model(name, m.get('description', ''), m['lab_script'], repo, path,
                         {k: str(v) for k, v in m.get('env', {}).items()}, paper, m.get('hf'))
  return models


def get(name):
  models = load()
  if name not in models:
    raise SystemExit(f'Unknown model {name!r}. Models in {REGISTRY.relative_to(ROOT)}: '
                     + ', '.join(models))
  return models[name]


def find(meta):
  """The model of a recording's meta.json: by its 'model' field, else by its checkpoint path."""
  models = load()
  if meta.get('model') in models:
    return models[meta['model']]
  ckpt = str(meta.get('checkpoint', ''))
  return next((m for m in models.values() if m.checkpoint_rel == ckpt), None)


def print_list(file=sys.stdout):
  models = load()
  width = max(len(n) for n in models)
  print(f'{"model":<{width}}  {"task":<6}  {"checkpoint":<10}  description', file=file)
  for m in models.values():
    print(f'{m.name:<{width}}  {m.task or "?":<6}  {"downloaded" if m.downloaded else "-":<10}  '
          f'{m.description}', file=file)
  print(f'\n(models.toml: {REGISTRY}; download with scripts/download.sh <model>)',
        file=file)


def main():
  args = sys.argv[1:]
  if not args:
    print_list()
  elif args[0] == 'shell' and len(args) == 2:
    models = load()
    if args[1] not in models:
      print(f'Unknown model {args[1]!r}. Models: {", ".join(models)}', file=sys.stderr)
      sys.exit(2)
    m = models[args[1]]
    values = {'MODEL_NAME': m.name, 'MODEL_TASK': m.task or '', 'MODEL_SCRIPT': m.script,
              'MODEL_CKPT': m.checkpoint, 'MODEL_REPO': m.repo, 'MODEL_IN_REPO': m.path}
    if m.hf is not None:
      values.update(MODEL_HF_REPO=m.hf['repo'], MODEL_HF_REVISION=m.hf['revision'])
    for k, v in values.items():
      print(f'{k}={shlex.quote(str(v))}')
    if m.hf is not None:
      checksums = {m.path: m.hf['sha256'], **m.hf.get('files', {})}
      for key, items in (('MODEL_HF_FILES', checksums), ('MODEL_HF_SHA256', checksums.values())):
        print(f'{key}=({shlex.join(items)})')
    for k, v in m.env.items():
      print(f'export {k}={shlex.quote(v)}')
  else:
    raise SystemExit(__doc__)


if __name__ == '__main__':
  main()
