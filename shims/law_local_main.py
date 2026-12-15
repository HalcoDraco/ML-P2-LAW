"""Stand-in for `python -m main` (github/law/main.py) used by scripts/run_lab_sample.sh.

scripts/bin/python rewrites the lab scripts' `-m main` into `-m law_local_main`. This
module applies one local patch and then runs the lab's own main.py, unchanged, as
__main__ (exactly like `python -m main`, so Hydra finds its configs the same way).

The patch changes where the checkpoint is loaded, never what is computed:
  Lightning restores every checkpoint tensor to the device it was saved from, so the
  whole 2.7 GB checkpoint (weights, EMA weights, Adam state) lands on the GPU, and its
  unused part (~1.9 GiB) is only freed whenever Python's cyclic GC happens to run.
  On the 6 GB RTX 2060 that made the first sampling batch run out of memory. Here
  checkpoints load on the CPU (map_location='cpu') and gc.collect() runs right after.
  Every eval mode in main.py then moves the model to the GPU (model.to(fabric.device),
  or the Lightning Trainer for ppl_eval). The EMA weights are copied into the GPU
  parameters exactly (TrainerBase._eval_mode -> ema.copy_to) but stay on the CPU, which
  saves another 640 MiB of VRAM.

Only eval runs (an explicit `mode=` other than train) are patched; training is left as is.
"""
import gc
import runpy
import sys

import lightning.pytorch.core.module as _lightning_module


def _is_eval_run(argv):
  modes = [a.split('=', 1)[1] for a in argv if a.startswith('mode=')]
  return bool(modes) and modes[-1] != 'train'


if _is_eval_run(sys.argv[1:]):
  _original_load = _lightning_module._load_from_checkpoint

  def _load_on_cpu(cls, checkpoint_path, map_location=None, *args, **kwargs):
    import law_compact
    if law_compact.is_compact(checkpoint_path):
      model = law_compact.load_compact(cls, checkpoint_path, config=kwargs['config'], tokenizer=kwargs['tokenizer'])
    else:
      model = _original_load(cls, checkpoint_path, map_location or 'cpu', *args, **kwargs)
    gc.collect()
    return model

  _lightning_module._load_from_checkpoint = _load_on_cpu
  print('[law_local_main] eval run: checkpoints load on the CPU, then gc.collect()',
        file=sys.stderr)

runpy.run_module('main', run_name='__main__', alter_sys=True)
