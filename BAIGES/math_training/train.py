"""Full-model, final-pass supervised fine-tuning with reproducible accumulation."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from BAIGES.interpretability import native
from objective import Objective, draw_plan


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_model(checkpoint):
    backbone, _ = native.import_law()
    model = native.Model(native.read_checkpoint(checkpoint), backbone)
    model.device = torch.device("cuda")
    model.backbone.to(model.device).train().requires_grad_(True)
    torch.set_autocast_cache_enabled(False)
    torch.set_float32_matmul_precision("high")
    return model


class Data:
    def __init__(self, directory, split):
        self.ids = np.load(directory / f"{split}_ids.npy", mmap_mode="r")
        self.lengths = np.load(directory / f"{split}_lengths.npy", mmap_mode="r")

    def batch(self, indices):
        return (torch.as_tensor(self.ids[indices].astype("int64"), device="cuda"),
                torch.as_tensor(self.lengths[indices].astype("int64"), device="cuda"))


def slice_plan(plan, start, end):
    return {key: (value[start:end] if key in {"t", "temperature"} else value)
            for key, value in plan.items()}


@contextmanager
def ema_weights(net, ema):
    # Only ~0.63 GiB of extra host memory, and no second model on the GPU.
    originals = [p.detach().cpu().clone() for p in net.parameters()]
    with torch.no_grad():
        for param, shadow in zip(net.parameters(), ema.shadow_params):
            param.copy_(shadow)
    try:
        yield
    finally:
        with torch.no_grad():
            for param, original in zip(net.parameters(), originals):
                param.copy_(original)


def inference_checkpoint(net, ema, step, path):
    shadows = [p.detach().cpu() for p in ema.shadow_params]
    state = {"backbone." + name: tensor for (name, _), tensor in zip(net.named_parameters(), shadows)}
    state.update({"backbone." + name: value.detach().cpu() for name, value in net.named_buffers()})
    atomic_save(dict(state_dict=state, ema=dict(shadow_params=shadows), step=step), path)


@torch.no_grad()
def validate(net, objective, data, ema, microbatch, size=256, examples_path=None):
    net.eval()
    loss, denominator = 0., 0
    with ema_weights(net, ema):
        for start in range(0, size, microbatch):
            x, lengths = data.batch(np.arange(start, min(size, start + microbatch)))
            captured, handle = {}, None
            if start == 0 and examples_path is not None:
                def capture(_module, _inputs, logits):
                    captured["logits"] = logits
                handle = net.output_layer.register_forward_hook(capture)
            plan = dict(on_policy=True, passes=32, transition=0,
                        times=torch.linspace(1, 1e-5, 33, device="cuda")[:-1],
                        temperature=torch.ones(len(x), 1, 1, device="cuda"))
            value, count, _ = objective(x, lengths, plan, seed=900000 + start)
            if handle is not None:
                handle.remove()
                tokenizer = native.Tokenizer.from_file(str(examples_path.parent.parent / "data/tokenizer.json"))
                ids = captured["logits"].argmax(-1).cpu()
                examples = []
                for i in range(min(4, len(x))):
                    p = int(lengths[i, 0])
                    examples.append(dict(prompt=tokenizer.decode(x[i, 1:p].cpu().tolist()),
                                         reference=native.decode(x[i, p:].cpu(), tokenizer),
                                         prediction=native.decode(ids[i, p:], tokenizer)))
                write_json(examples_path, examples)
            loss += float(value)
            denominator += int(count)
    net.train()
    return loss / denominator


def run(args):
    config = json.loads((args.home / "plan.json").read_text())
    manifest = json.loads((args.home / "data/manifest.json").read_text())
    tokenizer = native.Tokenizer.from_file(str(args.home / "data/tokenizer.json"))
    if manifest["pad"] == manifest["eos"] or tokenizer.token_to_id("[PAD]") != manifest["pad"]:
        raise ValueError("Invalid padding protocol. Prepare a new cohort with the lab's distinct "
                         "[PAD] token and restart from the released checkpoint, not legacy trained weights.")
    output = args.home / args.variant
    output.mkdir(exist_ok=True)
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    assert torch.cuda.is_available(), "CUDA is required; do not fall back silently"
    checkpoint = Path(config["checkpoint"])
    model = load_model(checkpoint)
    net = model.backbone
    from models.ema import ExponentialMovingAverage
    ema = ExponentialMovingAverage(net.parameters(), .9999)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config["lr"], betas=(.9, .999),
                                 eps=1e-8, weight_decay=0., foreach=False)
    objective = Objective(net, native.LAB)
    train, valid = Data(args.home / "data", "train"), Data(args.home / "data", "valid")
    batch, microbatch = config["batch"], config["microbatch"]
    total_steps, warmup = config["steps"], config["warmup"]
    first, best = 0, float("inf")
    resume = output / "last.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise ValueError("Resume protocol differs")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        ema.move_shadow_params_to_device("cuda")
        first, best = state["step"], state["best"]
        del state
    write_json(output / "protocol.json", dict(config=config, variant=args.variant,
               parameters=sum(p.numel() for p in net.parameters()),
               torch=torch.__version__, gpu=torch.cuda.get_device_name(),
               upstream_loss_sha256=hashlib.sha256((native.LAB / "algo.py").read_bytes()).hexdigest()))
    history = (output / "history.jsonl").open("a", buffering=1)
    started = time.monotonic()

    def record(value):
        history.write(json.dumps(value, allow_nan=False) + "\n")
        print(json.dumps(value, allow_nan=False), flush=True)

    if first == 0:
        baseline = validate(net, objective, valid, ema, microbatch,
                            examples_path=output / "baseline_examples.json")
        record(dict(event="validation", step=0, ce=baseline))
        # Selection among *trained* checkpoints, with the original retained as control.

    permutation, previous_epoch = None, -1
    for step in range(first, total_steps):
        epoch = step * batch // len(train.ids)
        if epoch != previous_epoch:
            permutation = np.random.default_rng(config["seed"] + epoch).permutation(len(train.ids))
            previous_epoch = epoch
        offset = (step * batch) % len(train.ids)
        indices = permutation[offset:offset + batch]
        assert len(indices) == batch  # Prepared sizes are multiples of the effective batch.
        denominator = int((512 - train.lengths[indices, 0].astype("int64")).sum())
        plan = draw_plan(step, batch, "cuda", seed=config["seed"])
        lr_scale = (min(1., (step + 1) / warmup) *
                    (.1 + .9 * .5 * (1 + math.cos(math.pi * max(0, step - warmup)
                                      / max(1, total_steps - warmup)))))
        for group in optimizer.param_groups:
            group["lr"] = config["lr"] * lr_scale
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        began = time.monotonic()
        total_loss, tokens, corruption = 0., 0, dict(correct=0, wrong=0, eligible=0)
        for start in range(0, batch, microbatch):
            end = min(batch, start + microbatch)
            x, lengths = train.batch(indices[start:end])
            seed = config["seed"] + step * 100003 + start
            torch.manual_seed(seed)  # Paired dropout draws; injection has its own RNG.
            loss, count, corrupt = objective(x, lengths, slice_plan(plan, start, end),
                        injected=args.variant == "injected", seed=seed)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at update {step + 1}")
            (loss / denominator).backward()
            total_loss += float(loss.detach())
            tokens += int(count)
            for key in corruption:
                corruption[key] += corrupt[key]
            del loss, x
        assert tokens == denominator
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        ema.update(net.parameters())
        torch.cuda.synchronize()
        elapsed = time.monotonic() - began
        record(dict(event="train", step=step + 1, branch="on_policy" if plan["on_policy"] else "law",
                    passes=plan["passes"], loss=total_loss / tokens, grad_norm=float(grad_norm),
                    lr=optimizer.param_groups[0]["lr"], seconds=elapsed,
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    elapsed_hours=(time.monotonic() - started) / 3600, injection=corruption))
        if (step + 1) % 500 == 0 or step + 1 == total_steps:
            score = validate(net, objective, valid, ema, microbatch)
            record(dict(event="validation", step=step + 1, ce=score))
            if score < best:
                best = score
                inference_checkpoint(net, ema, step + 1, output / "best.ckpt")
            inference_checkpoint(net, ema, step + 1, output / "final.ckpt")
            # torch.save writes GPU tensors via CPU without keeping a full history.
            atomic_save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(),
                             ema=ema.state_dict(), step=step + 1, best=best, config=config), resume)
            write_json(output / "progress.json", dict(step=step + 1, steps=total_steps,
                        best_validation_ce=best, elapsed_hours=(time.monotonic() - started) / 3600))
    history.close()
    write_json(output / "training_complete.json", dict(steps=total_steps,
               hours=(time.monotonic() - started) / 3600, best_validation_ce=best))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--variant", choices=["mixed", "injected"], required=True)
    run(parser.parse_args())
