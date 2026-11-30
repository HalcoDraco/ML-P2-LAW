#!/usr/bin/env python
"""What the GPU of a job can do for the lab's models (AGENT_DOCUMENTATION.md §10).

Prints the device, its bf16 matmul throughput, which attention kernels
torch.nn.functional.scaled_dot_product_attention can use for the GSM8K backbone's shapes and
which one it picks, and the cost of the rotary embedding of shims/flash_attn against that of
attention. The LAW path calls flash-attn only for the rotary embedding; attention goes through
SDPA, whose FlashAttention-2 kernel needs sm_80 or newer (the A100; not the RTX 2060).

  .venv/bin/python scripts/scicore/gpu_check.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'shims'))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402


def timed(fn, reps=20):
  fn()
  torch.cuda.synchronize()
  start = time.perf_counter()
  for _ in range(reps):
    fn()
  torch.cuda.synchronize()
  return (time.perf_counter() - start) / reps


def main():
  assert torch.cuda.is_available(), 'no CUDA device'
  dev = torch.device('cuda')
  p = torch.cuda.get_device_properties(0)
  print(f'torch {torch.__version__}, CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}')
  print(f'GPU: {p.name}, sm_{p.major}{p.minor}, {p.total_memory / 2**30:.1f} GiB, {p.multi_processor_count} SMs')
  print(f'bf16 supported natively: {torch.cuda.is_bf16_supported(including_emulation=False)}')

  n = 8192
  a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
  b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
  s = timed(lambda: a @ b, 10)
  print(f'bf16 matmul {n}^3: {2 * n**3 / s / 1e12:.0f} TFLOPS')
  a32, b32 = a.float(), b.float()
  torch.backends.cuda.matmul.allow_tf32 = False
  s = timed(lambda: a32 @ b32, 5)
  print(f'fp32 matmul {n}^3 (no TF32): {2 * n**3 / s / 1e12:.1f} TFLOPS')
  a64, b64 = a.double()[:4096, :4096], b.double()[:4096, :4096]
  s = timed(lambda: a64 @ b64, 3)
  print(f'fp64 matmul 4096^3: {2 * 4096**3 / s / 1e12:.1f} TFLOPS')
  del a, b, a32, b32, a64, b64

  # GSM8K backbone: 12 heads of 64, context 512; the recorder's GSM8K batch.
  for B in (4, 64):
    q, k, v = (torch.randn(B, 12, 512, 64, device=dev, dtype=torch.bfloat16) for _ in range(3))
    for name, backend in (('flash', SDPBackend.FLASH_ATTENTION), ('efficient', SDPBackend.EFFICIENT_ATTENTION),
                          ('math', SDPBackend.MATH)):
      try:
        with sdpa_kernel([backend]):
          s = timed(lambda: F.scaled_dot_product_attention(q, k, v))
        print(f'SDPA B={B} H=12 S=512 D=64 bf16, {name:9s}: {s * 1e3:.3f} ms')
      except RuntimeError as err:
        print(f'SDPA B={B}, {name}: not available ({str(err).splitlines()[0][:100]})')
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
      F.scaled_dot_product_attention(q, k, v)
      torch.cuda.synchronize()
    kernels = sorted({e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})
    print(f'SDPA B={B} default kernels: {", ".join(k[:70] for k in kernels)}')

    import flash_attn.layers.rotary as rot  # the stand-in in shims/
    qkv = torch.randn(B, 512, 3, 12, 64, device=dev, dtype=torch.bfloat16)
    cos = torch.randn(512, 32, device=dev, dtype=torch.bfloat16)
    sin = torch.randn(512, 32, device=dev, dtype=torch.bfloat16)
    s = timed(lambda: rot.apply_rotary_emb_qkv_(qkv, cos, sin))
    print(f'rotary stand-in (shims/flash_attn) B={B}: {s * 1e3:.3f} ms per call, one call per block')
  print(f'flash_attn module in use: {rot.__file__}')
  recorder_breakdown(dev)


def recorder_breakdown(dev):
  """Time the pieces of record_trajectories.py's per-problem metric block for one GSM8K problem
  (400 generated slots x |V| = 49152, float64), and check whether topk on the bf16 logits picks
  the same tokens, in the same order, as topk on the float64 log-probabilities."""
  sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'github' / 'law')]
  import record_trajectories as rt
  import samplers
  torch.manual_seed(0)
  J, V = 400, 49152
  logits = (torch.randn(J, V, device=dev) * 3).to(torch.bfloat16)
  prev = torch.log_softmax((torch.randn(J, V, device=dev) * 3).to(torch.bfloat16).double(), -1)
  scaled = logits / 0.1
  logp = torch.log_softmax(scaled.double(), -1)
  gen = torch.Generator(device=dev)
  gen.manual_seed(0)

  def sample():
    probs = scaled.log_softmax(-1).exp()
    u = torch.rand(probs.shape, generator=gen, device=dev, dtype=probs.dtype)
    return samplers.sample_categorical(probs, gumbel_noise=1e-10 - (u + 1e-10).log())

  parts = {
    'double + log_softmax': lambda: torch.log_softmax(scaled.double(), -1),
    'entropy': lambda: -(logp.exp() * logp).sum(-1),
    'topk(16) float64': lambda: logp.topk(16, dim=-1),
    'topk(16) bf16 logits': lambda: scaled.topk(16, dim=-1),
    'js + tv (chunks of 128)': lambda: rt.consecutive_js_tv(logp, prev),
    'eta_raw sample (bf16)': sample,
  }
  total = 0.0
  for name, fn in parts.items():
    s = timed(fn, 5)
    total += 0 if 'bf16 logits' in name else s
    print(f'GSM8K metrics, one problem (J={J}, |V|={V}): {name:26s} {s * 1e3:7.2f} ms')
  print(f'GSM8K metrics, one problem: about {total * 1e3:.1f} ms per pass in all (the recorder adds copies to the host)')
  # The same token choice from bf16? Real logits have many ties (bf16 has 8 bits of mantissa).
  for T in (0.1, 1.0):
    sc = (logits / T) if T != 1.0 else logits
    lp = torch.log_softmax(sc.double(), -1)
    a_val, a_id = lp.topk(16, dim=-1)
    b_val, b_id = sc.topk(16, dim=-1)
    same_id = bool((a_id == b_id).all())
    same_val = bool((lp.gather(-1, b_id) == a_val).all())
    print(f'topk from bf16 logits (T={T:g}): indices identical to the float64 topk: {same_id}; values: {same_val}')


if __name__ == "__main__":
  main()
