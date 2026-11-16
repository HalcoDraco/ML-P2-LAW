#!/usr/bin/env python
"""List every global a checkpoint's pickle imports, without running any of it.

The lab's checkpoints are full Lightning pickles, and our scripts load them with
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1, as the lab's do: torch.load then runs whatever callables
the pickle names. Before loading a checkpoint from a new source, audit it with this script
(AGENT_DOCUMENTATION.md §3). It reads every .pkl inside the checkpoint's zip archive with a
restricted Unpickler: find_class records the (module, name) and returns an inert stub, and
persistent_load (tensor storages) returns a stub too, so no real object is ever built.

Expected: torch storages and torch._utils._rebuild_tensor_v2, collections, omegaconf containers,
typing.Any, builtins (dict, list, int, ...), the lab's own classes (e.g.
dataloader.SudokuTokenizer) and, in TinyGSM checkpoints, the pickled Hugging Face tokenizer
(tokenizers.*, transformers...GPT2TokenizerFast). Stop at anything else that can run code:
os, subprocess, posix, builtins.eval / exec / getattr / __import__, importlib, runpy, and
similar.

Usage
  experiments_pablo/.venv/bin/python -I experiments_pablo/scripts/audit_checkpoint.py <file.ckpt>
Exit status 1 if a global outside the expected modules shows up.
"""
import collections
import pickle
import sys
import zipfile

EXPECTED_MODULES = ('torch', 'collections', 'omegaconf', 'typing', 'builtins', '__builtin__',
                    'numpy', '_codecs', 'pathlib', 'lightning', 'dataloader',
                    'tokenizers', 'transformers')  # TinyGSM checkpoints pickle their HF tokenizer
DANGEROUS = {('builtins', n) for n in ('eval', 'exec', 'getattr', 'setattr', '__import__', 'compile',
                                        'open', 'globals', 'vars')}


class _Stub:
  def __init__(self, *args, **kwargs):
    pass

  def __call__(self, *args, **kwargs):
    return _Stub()

  def __setstate__(self, state):
    pass

  def __setitem__(self, key, value):
    pass

  def append(self, value):
    pass

  def extend(self, values):
    pass


class _AuditUnpickler(pickle.Unpickler):
  def __init__(self, file, seen):
    super().__init__(file)
    self.seen = seen

  def find_class(self, module, name):
    self.seen[(module, name)] += 1
    return type(f'Stub_{name}', (_Stub,), {})

  def persistent_load(self, pid):
    return _Stub()


def main():
  if len(sys.argv) != 2:
    raise SystemExit(__doc__)
  seen = collections.Counter()
  with zipfile.ZipFile(sys.argv[1]) as archive:
    pickles = [n for n in archive.namelist() if n.endswith('.pkl')]
    print(f'{len(archive.namelist())} entries in the archive; pickles: {pickles}')
    for name in pickles:
      with archive.open(name) as f:
        _AuditUnpickler(f, seen).load()
  suspicious = []
  for (module, name), count in sorted(seen.items()):
    root = module.split('.')[0]
    bad = root not in EXPECTED_MODULES or (module.replace('__builtin__', 'builtins'), name) in DANGEROUS
    suspicious += [f'{module}.{name}'] if bad else []
    print(f'{"!!" if bad else "  "} {module}.{name}')
  if suspicious:
    print(f'UNEXPECTED globals: {suspicious}. Do not load this checkpoint before checking them.')
    sys.exit(1)
  print(f'{len(seen)} globals, all from expected modules.')


if __name__ == '__main__':
  main()
