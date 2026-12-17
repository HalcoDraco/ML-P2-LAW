"""Inference loader for the team's compact GSM8K export (no Lightning training state)."""
from pathlib import Path


def is_compact(path):
  return Path(path).parts[-3:] == ('law-epfl-unibas', 'gsm8k', 'model.ckpt')


def load_compact(cls, path, *, config, tokenizer):
  import torch
  checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
  if (len(tokenizer), tokenizer.pad_token_id, tokenizer.eos_token_id) != (49153, 49152, 0):
    raise ValueError('Incompatible GSM8K tokenizer')
  model = cls(config=config, tokenizer=tokenizer)
  model.load_state_dict(checkpoint['state_dict'], strict=True)
  # Decay and update count are training-only. Use the lab's normal EMA shape checks
  # and let _eval_mode() copy the saved shadow weights, as for a full checkpoint.
  model.ema.load_state_dict({**model.ema.state_dict(), **checkpoint['ema']})
  return model
