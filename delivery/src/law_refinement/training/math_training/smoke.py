"""Real CUDA backward, injection invariants, tiny overfit and memory/throughput checks."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from law_refinement.interpretability import native
from .train import Data, load_model, write_json, inference_checkpoint
from .objective import Objective, draw_plan


def main(args):
    torch.manual_seed(433)
    model = load_model(args.checkpoint)
    net = model.backbone.eval()
    objective = Objective(net, native.LAB)
    data = Data(args.home / "data", "train")
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=0., foreach=False)
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, probes=[])
    microbatch = 16
    # Test the heaviest NELBO branch first; fall back only for a real CUDA OOM.
    for microbatch in [16, 8, 4, 2, 1]:
        x, lengths = data.batch(np.arange(microbatch))
        plan = draw_plan(0, microbatch, "cuda")
        plan.update(on_policy=False, passes=2)
        try:
            optimizer.zero_grad(set_to_none=True)
            loss, n, _ = objective(x, lengths, plan, seed=1)
            (loss / n).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            break
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            del x, loss
            torch.cuda.empty_cache()
    else:
        raise RuntimeError("Even microbatch one does not fit")
    result["microbatch"] = microbatch
    x, lengths = data.batch(np.arange(microbatch))
    for on_policy, passes, injected in [(False, 1, False), (False, 2, False),
                                        (True, 1, False), (True, 2, True),
                                        (True, 8, True), (True, 32, True)]:
        optimizer.zero_grad(set_to_none=True)
        plan = draw_plan(1, microbatch, "cuda")
        plan.update(on_policy=on_policy, passes=passes, transition=0)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.monotonic()
        loss, n, corruption = objective(x, lengths, plan, injected=injected, seed=19)
        mean = loss / n
        assert torch.isfinite(mean)
        mean.backward()
        norms = {name: float(p.grad.norm()) for name, p in net.named_parameters()
                 if p.grad is not None and (name == "vocab_embed.embedding" or
                    name.startswith("blocks.0.") or name.startswith("output_layer."))}
        assert norms and all(np.isfinite(value) for value in norms.values())
        assert any(value > 0 for key, value in norms.items() if key.startswith("blocks.0."))
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        probe = dict(on_policy=on_policy, passes=passes, injected=injected,
                     loss=float(mean), seconds=time.monotonic() - started,
                     peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                     injection=corruption, gradients=norms)
        result["probes"].append(probe)
        print(json.dumps(probe), flush=True)
        del loss, mean
    # A fixed-batch optimization check distinguishes a broken graph from generalization.
    fixed = draw_plan(1, microbatch, "cuda")
    fixed.update(on_policy=True, passes=2, transition=0,
                 temperature=torch.ones(microbatch, 1, 1, device="cuda"))
    curve = []
    for step in range(11):
        optimizer.zero_grad(set_to_none=True)
        loss, n, _ = objective(x, lengths, fixed, injected=True, seed=7)
        mean = loss / n
        curve.append(float(mean.detach()))
        if step < 10:
            mean.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        del loss, mean
    assert curve[-1] < curve[0], f"Fixed-batch CE did not decrease: {curve}"
    result["fixed_batch_ce"] = curve
    from models.ema import ExponentialMovingAverage
    ema = ExponentialMovingAverage(net.parameters(), .9999)
    path = args.home / "smoke-roundtrip.ckpt"
    inference_checkpoint(net, ema, 10, path)
    restored = native.Model(native.read_checkpoint(path), type(net))
    for name, value in restored.backbone.state_dict().items():
        assert torch.equal(value, net.state_dict()[name].cpu()), name
    del restored, ema
    path.unlink()
    result["checkpoint_roundtrip"] = True
    write_json(args.home / "smoke.json", result)
    print(json.dumps(dict(event="smoke_passed", microbatch=microbatch, ce=curve)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    main(parser.parse_args())
