"""Full-model TinyGSM fine-tuning with synchronous on-policy GSM8K revision."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from revisions import generate, no_number_reason, questions, revision_loss, targets
from teacher import Teacher, correct

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "math_training"))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Prepared TinyGSM data directory")
    p.add_argument("--gsm-train", type=Path, help="Override gsm8k_train.jsonl")
    p.add_argument("--dev-file", type=Path, help="Optional fixed development split to exclude")
    p.add_argument("--dev-size", type=int, default=256)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--on-policy", type=float, default=0.10)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--nfe", type=int, nargs="+", default=[32, 64], help="Short and long grids")
    p.add_argument("--long-rate", type=float, default=0.25)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=433)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--quick-every", type=int, default=0, help="Check live weights on 64 dev problems (0 disables)")
    p.add_argument("--min-similarity", type=float, default=0.5)
    p.add_argument("--max-edits", type=int, default=24)
    p.add_argument("--editor", choices=["original", "minimal", "all"], default="original")
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--effort", choices=["omit", "none", "minimal", "low", "medium"], default="none")
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--max-output-tokens", type=int, default=512)
    p.add_argument("--max-usd", type=float, help="Estimated standard Luna spend cap for this job")
    p.add_argument("--max-calls", type=int, default=0, help="Per-run attempt cap, including retries")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if not 0 <= a.on_policy <= 1 or not 0 <= a.min_similarity <= 1:
        p.error("Mixture and similarity must be in [0,1]")
    if len(a.nfe) > 2 or a.nfe != sorted(set(a.nfe)) or a.nfe[0] < 2 or not 0 <= a.long_rate <= 1:
        p.error("Use one or two increasing NFE budgets >=2 and long-rate in [0,1]")
    if a.max_usd is not None and (a.model != "gpt-6-luna" or not 0 < a.max_usd < math.inf):
        p.error("The USD guard requires standard gpt-6-luna and a positive budget")
    if (
        min(
            a.batch,
            a.microbatch,
            a.steps,
            a.lr,
            a.temperature,
            a.clip,
            a.dev_size,
            a.eval_every,
            a.concurrency,
            a.timeout,
            a.max_output_tokens,
            a.max_edits,
        )
        <= 0
        or min(a.retries, a.warmup, a.max_calls, a.quick_every) < 0
    ):
        p.error("Invalid training or request limits")
    if a.on_policy and not a.dry_run and not a.max_calls:
        p.error("Set --max-calls explicitly for teacher training")
    a.gsm_train = a.gsm_train or a.data / "gsm8k_train.jsonl"
    return a


def batches(items, size):
    for start in range(0, len(items), size):
        yield start, items[start : start + size]


def revision_schedule(a):
    """Nested subsets across arms. Share an early end-to-end update after two ordinary ones."""
    count = round(a.on_policy * a.steps)
    order = np.random.default_rng(a.seed).permutation(a.steps).tolist()
    if a.steps >= 3:
        order.remove(2)
        order.insert(0, 2)
    return {
        i: a.nfe[-1] if round((j + 1) * a.long_rate) > round(j * a.long_rate) else a.nfe[0]
        for j, i in enumerate(order[:count])
    }


def run(a):
    from train import (
        Data,
        Objective,
        atomic_save,
        draw_plan,
        ema_weights,
        inference_checkpoint,
        load_model,
        native,
        slice_plan,
        write_json,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    if a.on_policy and not os.environ.get("OPENAI_API_KEY"):
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).with_name(".env"), interpolate=False)
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY via the job secret or private .env")
    manifest = json.loads((a.data / "manifest.json").read_text())
    tok = native.Tokenizer.from_file(str(a.data / "tokenizer.json"))
    if (
        manifest["length"] != 512
        or manifest["pad"] == manifest["eos"]
        or tok.token_to_id("[PAD]") != manifest["pad"]
        or not manifest["train_on_pad"]
    ):
        raise ValueError("Expected the corrected 512-token TinyGSM cohort with distinct PAD")
    pool, dev = questions(a.gsm_train, tok, manifest, a.dev_size, a.dev_file)
    data = Data(a.data, "train")
    if not dev or min(len(pool), len(data.ids)) < a.batch:
        raise ValueError("Insufficient train or dev examples")
    # Keep credentials out of training metadata and checkpoints.
    protocol = {
        k: str(v.resolve()) if isinstance(v, Path) else v
        for k, v in vars(a).items()
        if k not in ("resume", "max_calls", "max_usd", "dry_run")
    }
    if a.editor == "original":
        protocol.pop("editor")  # Existing runs predate the optional editor.
    if not a.quick_every:
        protocol.pop("quick_every")
    for path in (a.data / "manifest.json", a.gsm_train, a.dev_file, a.checkpoint):
        if path:
            with path.open("rb") as f:
                protocol[str(path.resolve())] = hashlib.file_digest(f, "sha256").hexdigest()
    out = a.output
    last = out / "last.pt"
    if a.resume:
        if json.loads((out / "protocol.json").read_text()) != protocol:
            raise ValueError("Resume protocol differs")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "protocol.json", protocol)

    teacher = Teacher(out, a) if a.on_policy else None
    torch.manual_seed(a.seed)
    model = load_model(a.checkpoint)
    net = model.backbone
    from models.ema import ExponentialMovingAverage

    ema = ExponentialMovingAverage(net.parameters(), 0.9999)
    optim = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0, foreach=False)
    objective = Objective(net, native.LAB)
    grids = {n: torch.linspace(1, 1e-5, n + 1, device=model.device) for n in a.nfe}
    schedule = revision_schedule(a)
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        revisions={n:list(schedule.values()).count(n) for n in grids},
        train=len(pool), dev=len(dev), pad=manifest["pad"], eos=manifest["eos"])), flush=True)
    first, best = 0, -1.0
    if a.resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        ema.move_shadow_params_to_device(model.device)
        first, best = state["step"], state["best"]
        del state
    if a.resume and (out / "history.jsonl").exists():
        # Drop metrics ahead of the last recoverable weights. Keep the API journal.
        history = out / "history.jsonl"
        lines = history.read_text().splitlines(keepends=True)
        history.write_text(
            "".join(
                line
                for line in lines
                if line.endswith("\n") and first and json.loads(line)["step"] <= first
            )
        )

    def save(step):
        atomic_save(
            dict(
                model=net.state_dict(),
                optimizer=optim.state_dict(),
                ema=ema.state_dict(),
                step=step,
                best=best,
            ),
            last,
        )

    def record(**event):
        line = json.dumps(event, allow_nan=False)
        with (out / "history.jsonl").open("a") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    def rollout(rows, grid, checks, seed):
        net.eval()
        return [
            d
            for j, chunk in batches(rows, a.microbatch)
            for d in generate(
                net, chunk, tok, objective.trajectory_type, grid, checks, a.temperature, seed + j,
                all_states=a.editor == "all" and checks is None,
            )
        ]

    def check_live(step):
        # Match the first 64 examples of the short-grid EMA baseline, including noise.
        n = a.nfe[0]
        initial = json.loads((out / f"dev-{n}-0.json").read_text())[:64]
        drafts = rollout(dev[:64], grids[n], [n], 733)
        matches = [correct(d.value, d.question.gold) for d in drafts]
        record(event="dev_live", step=step, nfe=n, n=len(matches),
               accuracy=sum(matches) / len(matches), baseline=sum(initial) / len(initial),
               numeric=sum(d.value is not None for d in drafts),
               gains=sum(y and not x for x, y in zip(initial, matches)),
               losses=sum(x and not y for x, y in zip(initial, matches)))

    def validate(step):
        nonlocal best
        with ema_weights(net, ema):
            for n, grid in grids.items():
                drafts = rollout(dev, grid, [n], 733)
                matches = [correct(d.value, d.question.gold) for d in drafts]
                baseline = out / f"dev-{n}-0.json"
                initial = json.loads(baseline.read_text()) if step else matches
                accuracy = sum(matches) / len(dev)
                record(
                    event="dev", step=step, nfe=n, accuracy=accuracy, n=len(dev),
                    numeric=sum(d.value is not None for d in drafts),
                    nonnumeric_reasons=dict(Counter(no_number_reason(d.code) for d in drafts
                                                     if d.value is None)),
                    gains=sum(y and not x for x, y in zip(initial, matches)),
                    losses=sum(x and not y for x, y in zip(initial, matches)),
                )
                write_json(out / f"dev-{n}-{step}.json", matches)
                if n == a.nfe[-1] and accuracy > best:
                    best = accuracy
                    inference_checkpoint(net, ema, step, out / "best.ckpt")

    if not first:
        validate(0)
    for step in range(first, a.steps):
        start = time.monotonic()
        seed = a.seed + step * 100003
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        revise = step in schedule
        lr = (
            a.lr
            * min(1.0, (step + 1) / max(1, a.warmup))
            * (0.55 + 0.45 * math.cos(math.pi * max(0, step - a.warmup) / max(1, a.steps - a.warmup)))
        )
        for group in optim.param_groups:
            group["lr"] = lr
        optim.zero_grad(set_to_none=True)
        stats, total = {}, 0.0
        if revise:
            n = schedule[step]
            grid = grids[n]
            rows = [pool[i] for i in rng.choice(len(pool), a.batch, replace=False)]
            drafts = rollout(rows, grid, None, seed)
            try:
                items, stats = targets(drafts, tok, teacher, manifest["eos"], a.min_similarity, a.max_edits,
                                       minimal=a.editor == "minimal", all_states=a.editor == "all")
            except RuntimeError:
                # No optimizer step yet. Resume the same drafts and reuse completed requests.
                save(step)
                raise
            stats.update(calls=teacher.calls, estimated_usd=teacher.usd, nfe=n,
                         selected_steps=[d.step for d in drafts if a.editor == "all" or d.rank],
                         selected_ranks=[d.rank for d in drafts if d.rank])
            denominator = len(items)
        else:
            items = rng.choice(len(data.ids), a.batch, replace=False)
            plan = draw_plan(step, a.batch, model.device, seed=a.seed, on_policy_rate=0)
            denominator = int((512 - data.lengths[items, 0].astype("int64")).sum())
        net.train()
        for j, chunk in batches(items, a.microbatch):
            if revise:
                raw = revision_loss(net, objective.trajectory_type, grid, chunk)
            else:
                x, lengths = data.batch(chunk)
                raw, _, _ = objective(x, lengths, slice_plan(plan, j, j + len(chunk)), seed=seed + j)
            loss = raw / denominator
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at update {step + 1}")
            loss.backward()
            total += loss.detach().item()
        norm = 0.0
        if denominator:
            norm = float(
                torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip, error_if_nonfinite=True)
            )
            optim.step()
            ema.update(net.parameters())
        done = step + 1
        record(
            event="revision" if revise else "law",
            step=done,
            loss=total,
            grad_norm=norm,
            skipped=not denominator,
            lr=lr,
            seconds=time.monotonic() - start,
            **stats,
        )
        if a.quick_every and (done == 3 or done % a.quick_every == 0):
            check_live(done)
        if done % a.eval_every == 0 or done == a.steps:
            validate(done)
            save(done)
    inference_checkpoint(net, ema, a.steps, out / "final.ckpt")


if __name__ == "__main__":
    args = parse()
    if args.dry_run:
        print(
            f"{args.steps} steps, {args.on_policy:.1%} expected revision rate, "
            f"grids {args.nfe}, call limit {args.max_calls}, output {args.output}"
        )
    else:
        os.umask(0o077)
        run(args)
