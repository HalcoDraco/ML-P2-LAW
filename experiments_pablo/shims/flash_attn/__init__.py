"""Pure-PyTorch stand-in for the parts of `flash_attn` that github/law calls.

Why: flash-attn has no kernels for Turing GPUs (RTX 20xx, sm_75), and its wheels are
tied to exact torch/CUDA/Python builds. The lab's models import it unconditionally
(models/dit.py, models/flm_dit.py), so without a stand-in nothing can be imported.

What the LAW/DiT sampling path really uses (non-causal attention, softcap == 0):
  - flash_attn.layers.rotary.apply_rotary_emb_qkv_   (models/dit.py, DDiTBlock.forward)
  - flash_attn.layers.rotary.apply_rotary_emb_torch  (models/dit.py, helper)
Attention itself already runs through torch SDPA in that case. The two attention
functions below exist for the other code paths (AR baseline: causal + KV cache;
softcap > 0) and are plain-PyTorch, so they are slower than the real kernels.

This package is only importable when launched through experiments_pablo/scripts/
(they put experiments_pablo/shims on PYTHONPATH). It is checked against the
reference formulas by experiments_pablo/scripts/check_shim.py.
"""
import math

import torch
import torch.nn.functional as F

__version__ = "0.0.0+law-local-shim"


def _attention(q, k, v, *, causal, softmax_scale, softcap, dropout_p):
  """q: (B, Sq, H, D); k, v: (B, Sk, H, D) -> (B, Sq, H, D)."""
  q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, H, S, D)
  sq, sk = q.shape[-2], k.shape[-2]
  mask = None
  if causal and sq != sk:
    # flash-attn aligns the causal mask to the bottom-right corner (KV-cache decoding).
    mask = torch.ones(sq, sk, dtype=torch.bool, device=q.device).tril(sk - sq)
  if softcap and softcap > 0:
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    scores = softcap * torch.tanh(scores / softcap)
    if causal:
      if mask is None:
        mask = torch.ones(sq, sk, dtype=torch.bool, device=q.device).tril()
      scores = scores.masked_fill(~mask, float('-inf'))
    probs = scores.softmax(-1)
    if dropout_p > 0:
      probs = F.dropout(probs, p=dropout_p)
    out = torch.matmul(probs, v.float()).to(v.dtype)
  else:
    out = F.scaled_dot_product_attention(
      q, k, v, attn_mask=mask, dropout_p=dropout_p,
      is_causal=causal and mask is None, scale=softmax_scale)
  return out.transpose(1, 2)


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                    window_size=(-1, -1), softcap=0.0, alibi_slopes=None,
                    deterministic=False, return_attn_probs=False):
  if tuple(window_size) != (-1, -1) or alibi_slopes is not None or return_attn_probs:
    raise NotImplementedError('flash_attn shim: window_size/alibi/return_attn_probs unsupported')
  return _attention(q, k, v, causal=causal, softmax_scale=softmax_scale,
                    softcap=softcap, dropout_p=dropout_p)


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False,
                              window_size=(-1, -1), softcap=0.0, alibi_slopes=None,
                              deterministic=False, return_attn_probs=False):
  """qkv: (B, S, 3, H, D)."""
  return flash_attn_func(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], dropout_p,
                         softmax_scale, causal, window_size, softcap, alibi_slopes,
                         deterministic, return_attn_probs)


from . import layers  # noqa: E402,F401  (so `import flash_attn` exposes flash_attn.layers.rotary)
