#!/usr/bin/env python3
"""Compare LAW time and temperature schedules with final-decode lab metrics."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_trajectories import LAB, ROOT, lab_default_steps, lab_script_overrides, registry


TIMES = ("const1", "const0", "linear", "log", "cosine")
TEMPERATURES = ("const2", "const1", "const0", "linear4", "linear3", "linear2", "linear1")


@dataclass(frozen=True)
class Setting:
    time: str
    temperature: str


BASELINE = Setting("lab", "const1")


def time_values(spec, steps):
    if spec == "lab":
        return None
    progress = [i / (steps - 1) for i in range(steps)]
    if spec == "const1":
        return [1.0] * steps
    if spec == "const0":
        return [0.0] * steps
    if spec == "linear":
        return [1 - u for u in progress]
    if spec.startswith("linear-to-"):
        end = float(spec.removeprefix("linear-to-"))
        if not 0 <= end <= 1:
            raise ValueError(f"Linear endpoint outside [0, 1]: {end}")
        return [(1 - u) + end * u for u in progress]
    if spec == "log":
        return [1 - math.log1p(9 * u) / math.log1p(9) for u in progress]
    if spec == "cosine":
        return [(1 + math.cos(math.pi * u)) / 2 for u in progress]
    raise ValueError(spec)


def temperature_at(spec, remaining):
    if spec.startswith("linear"):
        return int(spec.removeprefix("linear")) * remaining
    return float(spec.removeprefix("const"))


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def load_environment(model_name, preflight, out, *, steps=None):
    import algo
    import dataloader
    from hydra import compose, initialize_config_dir
    import lightning as L
    import main  # Registers the lab's Hydra resolvers.
    import torch

    registered = registry.get(model_name)
    steps = steps or lab_default_steps(registered.script)
    # The lab initializes this auxiliary tokenizer even with perplexity disabled.
    auxiliary_tokenizer = ROOT / ".cache" / "huggingface" / "gpt2-large-schedule-tokenizer"
    if not (auxiliary_tokenizer / "tokenizer.json").is_file():
        raise RuntimeError(f"Missing offline GPT-2 tokenizer: {auxiliary_tokenizer}")
    overrides = lab_script_overrides(registered.script) + [
        f"eval.gen_ppl_eval_model_name_or_path={auxiliary_tokenizer}",
        f"data.cache_dir={ROOT / 'data_cache'}",
        f"eval.checkpoint_path={registered.checkpoint}",
        f"sampler.steps={steps}",
        "sampler.temperature_schedule=constant-1.0",
        "trainer.num_nodes=1",
        "trainer.devices=1",
        f"{registered.task}.output_dir={out}",
        "seed=1",
    ]
    if registered.task == "sudoku":
        overrides.append(f"data.difficulty={registered.env['DIFFICULTY']}")
    if registered.task == "gsm8k":
        smollm = ROOT / ".cache" / "huggingface" / "smollm-135m-schedule-tokenizer"
        if not (smollm / "tokenizer.json").is_file():
            raise RuntimeError(f"Missing offline SmolLM tokenizer: {smollm}")
        overrides += [
            f"data.tokenizer_name_or_path={smollm}",
            f"data.data_path={LAB / 'data' / 'gsm8k_test.json'}",
        ]
    else:
        overrides.append(f"{registered.task}.batch_size=100")
    with initialize_config_dir(config_dir=str(LAB / "configs"), version_base=None):
        config = compose(config_name="config", overrides=overrides)
    if registered.task != "gsm8k":
        task_module = __import__(f"{registered.task}_data")
        dataset_path = task_module.CACHE / task_module.dataset_dir_name(config)
        for split in ("train", "validation"):
            if not (dataset_path / split / "state.json").is_file():
                raise RuntimeError(f"Missing prebuilt dataset: {dataset_path / split}")

    device = torch.device("cpu" if preflight else "cuda")
    if not preflight:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
        torch.backends.cudnn.benchmark = config.cudnn_benchmark
        if config.allow_tf32:
            torch.set_float32_matmul_precision("high")

    L.seed_everything(config.seed)
    tokenizer = dataloader.get_tokenizer(config)
    L.seed_everything(config.seed)
    model = algo.LAW.load_from_checkpoint(
        str(registered.checkpoint), tokenizer=tokenizer, config=config,
        strict=config.eval.strict_loading, map_location="cpu",
    ).to(device)
    if config.eval.disable_ema:
        model.ema = None
    model._eval_mode()
    dataset = dataloader.get_dataset(config, tokenizer, mode="valid")
    training_max = config.algo.carry_regularization.temperature.range_scale
    return model, tokenizer, dataset, steps, training_max


def sample(model, prefix, lengths, setting, steps, seed, deadline):
    import torch

    # Match the lab's prior, sampler and ancestral decoding for positive temperatures.
    torch.manual_seed(seed)
    sampler = model.sampler
    state = sampler.init_state(
        model, len(prefix), num_steps=steps, prefix_tokens=prefix, prefix_lengths=lengths,
    )
    starting_tokens = state.xt
    values = time_values(setting.time, steps)
    if values is not None:
        state.timesteps[:-1] = state.timesteps.new_tensor(values)
    sampler.temperature_schedule = lambda remaining: temperature_at(setting.temperature, remaining) or 1.0
    greedy = temperature_at(setting.temperature, 0.0) == 0
    sampler.noise_removal = "greedy" if greedy else "ancestral"

    def zero_limit(_layer, _args, logits):
        # One-hot raw argmax implements the T=0 limit for carry and final decode.
        remaining = 1 - state.step_idx / (steps - 1)
        if temperature_at(setting.temperature, remaining) == 0:
            winner = logits.argmax(dim=-1, keepdim=True)
            return torch.full_like(logits, -torch.inf).scatter_(-1, winner, 0.0)
        return logits

    handle = model.backbone.output_layer.register_forward_hook(zero_limit) if greedy else None
    try:
        while not state.done:
            if state.step_idx % 16 == 0 and time.monotonic() >= deadline:
                raise TimeoutError("Inference deadline reached")
            state = sampler.step(model, state)
    finally:
        if handle is not None:
            handle.remove()
    return state.xt, starting_tokens


def experiment(model, tokenizer, dataset, args, destination, deadline):
    import torch
    from utils import maze_solution_validity

    is_maze = args.model == "maze-hard"
    steps = args.steps
    prompt_len = tokenizer.prompt_len
    prior_hashes = {}
    rows = []

    def run(phase, setting, offset=0, count=100, seed=1):
        start = time.monotonic()
        batch = torch.stack([dataset[i]["input_ids"] for i in range(offset, offset + count)])
        prefix = batch[:, :prompt_len].to(model.device)
        lengths = torch.full((count,), prompt_len, device=model.device)
        print(f"start {phase} t={setting.time} T={setting.temperature} n={count}", flush=True)

        generated, prior = sample(model, prefix, lengths, setting, steps, seed, deadline)
        if args.preflight and setting == BASELINE:
            torch.manual_seed(seed)
            original, _ = model.generate_samples(
                num_samples=count, num_steps=steps, prefix_tokens=prefix, prefix_lengths=lengths,
            )
            if not torch.equal(generated, original):
                raise RuntimeError("Baseline differs from model.generate_samples")

        generated = generated.cpu()
        if not torch.equal(generated[:, :prompt_len], batch[:, :prompt_len]):
            raise RuntimeError("The sampler changed the prompt")
        prior_hash = hashlib.sha256(prior.cpu().numpy().tobytes()).hexdigest()
        cohort = (offset, count, seed)
        if prior_hashes.setdefault(cohort, prior_hash) != prior_hash:
            raise RuntimeError("Random initial states differ within the cohort")
        elapsed = time.monotonic() - start
        predictions, truths = generated[:, prompt_len:], batch[:, prompt_len:]
        records = []
        for index, (guess, truth) in enumerate(zip(predictions, truths), offset):
            answer, reference = tokenizer.decode(guess), tokenizer.decode(truth)
            exact = bool(torch.equal(guess, truth))
            valid_path, correct = maze_solution_validity(answer, reference) if is_maze else (None, exact)
            records.append({
                "index": index, "generated": answer, "ground_truth": reference,
                "exact": exact, "correct": correct, "valid_path": valid_path,
            })
        row = {
            "phase": phase, "time": setting.time, "temperature": setting.temperature,
            "seed": seed, "steps": steps, "count": count, "offset": offset,
            "correct": sum(record["correct"] for record in records),
            "exact": sum(record["exact"] for record in records),
            "seconds": round(elapsed, 3), "prior_sha256": prior_hash,
        }
        write_json(destination / f"{phase}-{setting.time}-{setting.temperature}.json", {
            **row, "time_values": time_values(setting.time, steps),
            "temperature_values": [
                temperature_at(setting.temperature, 1 - i / (steps - 1)) for i in range(steps)
            ],
            "records": records,
        })
        rows.append(row)
        write_json(destination / "summary.json", rows)
        print(f"done  {phase} t={setting.time} T={setting.temperature} "
              f"{row['correct']}/{count} in {elapsed:.1f}s", flush=True)
        return row["correct"]

    if args.preflight:
        for setting in (BASELINE, Setting("const0", "const0"), Setting("cosine", "linear4")):
            run("preflight", setting, count=2)
        return

    run("discovery", BASELINE)
    time_scores = {t: run("time", Setting(t, "const1")) for t in TIMES}
    temperature_scores = {"const1": rows[0]["correct"]}
    for temperature in TEMPERATURES:
        if temperature != "const1":
            temperature_scores[temperature] = run("temperature", Setting("lab", temperature))

    # Ties follow the fixed grid order. All choices are frozen before inspecting the holdout.
    best_t = sorted(TIMES, key=lambda name: -time_scores[name])[:2]
    best_T = sorted(TEMPERATURES, key=lambda name: -temperature_scores[name])[:2]
    holdout = dict(offset=100, seed=2)
    run("holdout", BASELINE, **holdout)
    for t in best_t:
        run("holdout-time", Setting(t, "const1"), **holdout)
    for temperature in best_T:
        if temperature != "const1":
            run("holdout-temperature", Setting("lab", temperature), **holdout)
    for t in best_t:
        for temperature in best_T:
            if temperature != "const1":
                run("holdout-combined", Setting(t, temperature), **holdout)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["sudoku-hard", "maze-hard"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--seconds", type=int, default=3540)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    import torch

    with torch.no_grad():
        model, tokenizer, dataset, steps, training_max = load_environment(
            args.model, args.preflight, args.output,
        )
        args.steps = 3 if args.preflight else steps
        print(f"{args.model} on {model.device}, {args.steps} passes, trained T max={training_max:g}", flush=True)
        write_json(args.output / "metadata.json", {
            "model": args.model, "steps": args.steps,
            "device": torch.cuda.get_device_name() if model.device.type == "cuda" else "cpu",
            "training_temperature_range": [1 / training_max, training_max],
            "checkpoint": registry.get(args.model).source(),
        })
        experiment(model, tokenizer, dataset, args, args.output, started + args.seconds)


if __name__ == "__main__":
    main()
