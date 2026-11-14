"""Check experiments_pablo/shims/flash_attn against independent references.

    experiments_pablo/.venv/bin/python experiments_pablo/scripts/check_shim.py

1. Rotary: the shim's apply_rotary_emb_qkv_ (what models/dit.py calls) must match the
   classic non-flash formula from SEDD/MDLM, qkv * cos + rotate_half(qkv) * sin, built
   with the lab's own models.dit.Rotary and models.dit.rotate_half.
2. Attention: the shim's flash_attn_func / flash_attn_qkvpacked_func must match the
   lab's SDPA path, including causal masks and KV-cache (bottom-right) alignment.
Exits non-zero on any mismatch.
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # experiments_pablo/
sys.path[:0] = [os.path.join(HERE, 'shims'), os.path.join(HERE, '..', 'github', 'law')]
os.environ.setdefault('HF_HOME', os.path.join(HERE, '.cache', 'huggingface'))
sys.pycache_prefix = os.path.join(HERE, '.cache', 'pycache')   # never write __pycache__ into github/law

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import flash_attn  # noqa: E402  (the shim)
from models import dit  # noqa: E402

assert flash_attn.__version__.endswith('law-local-shim'), flash_attn.__file__
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
failures = []


def check(name, got, ref, atol):
  err = (got.float() - ref.float()).abs().max().item()
  ok = err <= atol
  print(f"{'OK  ' if ok else 'FAIL'} {name}: max abs err {err:.2e} (tol {atol:.0e})")
  if not ok:
    failures.append(name)


# 1. Rotary, as called by DDiTBlock.forward: qkv (B, S, 3, H, D), cos/sin cast to qkv dtype.
B, S, H, D = 2, 64, 12, 64
rotary = dit.Rotary(D).to(device)
for dtype in (torch.float32, torch.bfloat16):
  qkv = torch.randn(B, S, 3, H, D, device=device, dtype=dtype)
  cos, sin = rotary(qkv)                       # (1, S, 3, 1, D); v slot is identity
  cos, sin = cos.to(dtype), sin.to(dtype)
  # Reference in float32, rounded to the input dtype once at the end (as flash-attn's kernel does).
  ref = (qkv.float() * cos.float()) + (dit.rotate_half(qkv.float()) * sin.float())
  got = dit.apply_rotary_pos_emb(qkv.clone(), cos, sin)
  check(f'rotary qkv_ {dtype}', got, ref.to(dtype), 1e-6)
  q = qkv[:, :, 0]
  check(f'rotary torch {dtype}',
        flash_attn.layers.rotary.apply_rotary_emb_torch(
          q.float(), cos[0, :, 0, 0, :D // 2].float(), sin[0, :, 0, 0, :D // 2].float()),
        ref[:, :, 0], 1e-5)

# 2. Attention.
q, k, v = (torch.randn(B, S, H, D, device=device) for _ in range(3))
sdpa = lambda q, k, v, causal: F.scaled_dot_product_attention(  # noqa: E731
  q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal).transpose(1, 2)
check('attn non-causal', flash_attn.flash_attn_func(q, k, v), sdpa(q, k, v, False), 1e-4)
check('attn causal', flash_attn.flash_attn_func(q, k, v, causal=True), sdpa(q, k, v, True), 1e-4)
check('attn qkvpacked', flash_attn.flash_attn_qkvpacked_func(torch.stack([q, k, v], 2)),
      sdpa(q, k, v, False), 1e-4)
# KV cache: the last 5 queries against all keys must equal the last 5 rows of full causal attention.
check('attn causal kv-cache',
      flash_attn.flash_attn_func(q[:, -5:], k, v, causal=True), sdpa(q, k, v, True)[:, -5:], 1e-4)

print('shim OK' if not failures else f'shim FAILED: {failures}')
sys.exit(1 if failures else 0)
