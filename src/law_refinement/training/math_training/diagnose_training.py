"""Matched short continuations to isolate padding from the on-policy objective.

Uses the unchanged original cohort read-only. Only padding labels/inputs after the
recorded EOS are substituted in memory. GSM8K *train* supplies an independent dev
cohort; the test set is not used. Historical LR schedule, priors and seeds stay fixed.
"""
import argparse
import ast
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from law_refinement.interpretability import native
from .train import Data, load_model, slice_plan, inference_checkpoint, write_json
from .objective import Objective, draw_plan
from .evaluate import evaluate


class PaddingView(Data):
    def __init__(self, directory, split, pad):
        super().__init__(directory, split)
        self.pad = pad

    def batch(self, indices):
        tokens, lengths = super().batch(indices)
        padding = torch.arange(tokens.shape[1], device=tokens.device)[None] >= lengths[:, 1:]
        return tokens.masked_fill(padding, self.pad), lengths


def summarize_syntax(directory):
    counts = dict(total=0, raw_valid=0, has_return=0)
    for line in (directory / "nfe32.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["decoder"] != "greedy":
            continue
        counts["total"] += 1
        try:
            tree = ast.parse(row["code"])
            counts["raw_valid"] += 1
            counts["has_return"] += any(isinstance(node, ast.Return) for node in ast.walk(tree))
        except (SyntaxError, ValueError):
            pass
    return counts


def run(args):
    config = json.loads((args.source_home / "plan.json").read_text())
    output = args.home / args.arm
    output.mkdir(exist_ok=True)
    assert not (output / "history.jsonl").exists(), "Use a fresh diagnostic directory"
    torch.manual_seed(config["seed"])
    model = load_model(Path(config["checkpoint"]))
    net = model.backbone
    from models.ema import ExponentialMovingAverage
    ema = ExponentialMovingAverage(net.parameters(), .9999)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config["lr"], betas=(.9, .999),
                                 eps=1e-8, weight_decay=0., foreach=False)
    objective = Objective(net, native.LAB)
    pad = 0 if args.arm == "eos-mixed" else 49152
    data = PaddingView(args.source_home / "data", "train", pad)
    batch, microbatch = config["batch"], config["microbatch"]
    permutation = np.random.default_rng(config["seed"]).permutation(len(data.ids))
    assert args.steps * batch <= len(permutation)
    write_json(output / "protocol.json", dict(arm=args.arm, padding_id=pad, updates=args.steps,
               base_plan=config, source_home=str(args.source_home),
               dev_manifest=json.loads((args.home / "data/dev_manifest.json").read_text()),
               train_cohort_transformation="Only positions >= recorded sequence length get padding_id",
               evaluation_nfe=32, primary_decoder="greedy"))
    history = (output / "history.jsonl").open("w", buffering=1)

    def record(row):
        history.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)

    def check(step):
        candidate = output / "current.ckpt"
        inference_checkpoint(net, ema, step, candidate)
        destination = output / f"dev_step{step}"
        scores = evaluate(args.home, candidate, destination, [32],
                          data_path=args.home / "data/gsm8k_dev.jsonl")
        row = dict(event="dev", step=step, arm=args.arm, scores=scores,
                   syntax=summarize_syntax(destination))
        write_json(destination / "diagnostic.json", row)
        record(row)
        net.train()
        torch.cuda.empty_cache()

    started = time.monotonic()
    check(0)
    for step in range(args.steps):
        indices = permutation[step * batch:(step + 1) * batch]
        denominator = int((512 - data.lengths[indices, 0].astype("int64")).sum())
        plan = draw_plan(step, batch, "cuda", seed=config["seed"])
        if args.arm == "pad-law":
            generator = torch.Generator().manual_seed(config["seed"] + step * 1009)
            torch.rand((), generator=generator)  # Consume the original branch draw.
            plan.update(on_policy=False, passes=1 if torch.rand((), generator=generator) < .1 else 2)
        # Preserve the original 5,000-update LR curve during these short prefixes.
        warmup, total_steps = config["warmup"], config["steps"]
        scale = min(1., (step + 1) / warmup) * (.1 + .45 * (1 + math.cos(
            math.pi * max(0, step - warmup) / max(1, total_steps - warmup))))
        for group in optimizer.param_groups:
            group["lr"] = config["lr"] * scale
        optimizer.zero_grad(set_to_none=True)
        began = time.monotonic()
        value, tokens = 0., 0
        for start in range(0, batch, microbatch):
            end = min(batch, start + microbatch)
            x, lengths = data.batch(indices[start:end])
            seed = config["seed"] + step * 100003 + start
            torch.manual_seed(seed)
            loss, count, _ = objective(x, lengths, slice_plan(plan, start, end), seed=seed)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {step + 1}")
            (loss / denominator).backward()
            value += float(loss.detach())
            tokens += int(count)
            del loss, x
        assert tokens == denominator
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        ema.update(net.parameters())
        torch.cuda.synchronize()
        record(dict(event="train", arm=args.arm, step=step + 1,
                    branch="on_policy" if plan["on_policy"] else "law", passes=plan["passes"],
                    loss=value / tokens, grad_norm=float(norm), seconds=time.monotonic() - began,
                    lr=optimizer.param_groups[0]["lr"]))
        if step + 1 in {100, 250, 500, args.steps}:
            check(step + 1)
    history.close()
    write_json(output / "complete.json", dict(updates=args.steps, hours=(time.monotonic() - started) / 3600))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--source-home", type=Path, required=True)
    parser.add_argument("--arm", nargs="+", choices=["eos-mixed", "pad-mixed", "pad-law"], required=True)
    parser.add_argument("--steps", type=int, default=1000)
    arguments = parser.parse_args()
    for arm in arguments.arm:
        run(argparse.Namespace(**{**vars(arguments), "arm": arm}))
        torch.cuda.empty_cache()
