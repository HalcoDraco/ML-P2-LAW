"""Rotary embeddings with the same math as flash_attn.layers.rotary.

apply_rotary_emb_torch is flash-attn's own pure-PyTorch reference implementation.
apply_rotary_emb_qkv_ replaces flash-attn's Triton kernel: like the kernel, it upcasts
x, cos and sin to float32, rotates, and writes the result back in the input dtype,
in place, for q and k (v untouched).
"""
import torch


def rotate_half(x, interleaved=False):
  if not interleaved:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)
  x1, x2 = x[..., ::2], x[..., 1::2]
  return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _expand(cs, interleaved):
  """(..., seqlen, ro_dim/2) -> (..., seqlen, 1, ro_dim), broadcastable over heads."""
  cs = cs.repeat_interleave(2, dim=-1) if interleaved else torch.cat((cs, cs), dim=-1)
  return cs.unsqueeze(-2)


def apply_rotary_emb_torch(x, cos, sin, interleaved=False):
  """x: (batch, seqlen, nheads, headdim); cos, sin: (seqlen, rotary_dim / 2)."""
  ro_dim = cos.shape[-1] * 2
  assert ro_dim <= x.shape[-1]
  cos, sin = _expand(cos, interleaved), _expand(sin, interleaved)
  return torch.cat(
    [x[..., :ro_dim] * cos + rotate_half(x[..., :ro_dim], interleaved) * sin,
     x[..., ro_dim:]], dim=-1)


def _rotate_fp32(x, cos, sin, interleaved):
  return apply_rotary_emb_torch(x.float(), cos.float(), sin.float(), interleaved).to(x.dtype)


def _offset(cs, seqlen, seqlen_offsets):
  if not isinstance(seqlen_offsets, int):
    raise NotImplementedError('flash_attn shim: tensor seqlen_offsets unsupported')
  return cs[seqlen_offsets:seqlen_offsets + seqlen]


def apply_rotary_emb(x, cos, sin, interleaved=False, inplace=False, seqlen_offsets=0,
                     cu_seqlens=None, max_seqlen=None):
  if cu_seqlens is not None:
    raise NotImplementedError('flash_attn shim: varlen (cu_seqlens) unsupported')
  seqlen = x.shape[1]
  out = _rotate_fp32(x, _offset(cos, seqlen, seqlen_offsets),
                     _offset(sin, seqlen, seqlen_offsets), interleaved)
  if inplace:
    x.copy_(out)
    return x
  return out


def apply_rotary_emb_qkv_(qkv, cos, sin, cos_k=None, sin_k=None, interleaved=False,
                          seqlen_offsets=0, num_heads_q=None):
  """qkv: (batch, seqlen, 3, nheads, headdim); cos, sin: (seqlen_ro, rotary_dim / 2)."""
  if num_heads_q is not None or qkv.dim() != 5:
    raise NotImplementedError('flash_attn shim: only the packed (B, S, 3, H, D) layout')
  seqlen = qkv.shape[1]
  cos_k = cos if cos_k is None else cos_k
  sin_k = sin if sin_k is None else sin_k
  q_rot = _rotate_fp32(qkv[:, :, 0], _offset(cos, seqlen, seqlen_offsets),
                       _offset(sin, seqlen, seqlen_offsets), interleaved)
  k_rot = _rotate_fp32(qkv[:, :, 1], _offset(cos_k, seqlen, seqlen_offsets),
                       _offset(sin_k, seqlen, seqlen_offsets), interleaved)
  qkv[:, :, 0] = q_rot
  qkv[:, :, 1] = k_rot
  return qkv
