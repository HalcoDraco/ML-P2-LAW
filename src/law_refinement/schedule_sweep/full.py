"""Evaluate the full time × temperature grid at 256 LAW passes (the sweep behind the appendix heatmap).

One run evaluates a task's whole validation or test set (Sudoku-Hard 2,000, Maze-Hard 1,000, GSM8K 1,319) for
every setting of the grid: time schedules lab, const1, const0, linear and log, crossed with the 7 temperature
schedules of schedules.py. Each batch of problems starts from the same initial tokens in every setting (seed
1 + batch number; the prior's sha256 is checked). Outputs, per setting: batch-NNN.json (decoded answers and their
correctness; GSM8K's are scored into batch-NNN.scored.json), and metadata.json, progress.json, finished.json.

    python -m law_refinement.schedule_sweep.full sudoku-hard OUT                     # the whole grid of a task
    python -m law_refinement.schedule_sweep.full maze-hard OUT --time-schedule cosine          # one time schedule
    python -m law_refinement.schedule_sweep.full maze-hard OUT --time-schedule log --temperature linear2  # one cell
    python -m law_refinement.schedule_sweep.full gsm8k-ft50k OUT --score-existing    # score GSM8K answers again
    python -m law_refinement.schedule_sweep.full sudoku-hard OUT --preflight         # 3 passes, 2 problems, CPU

The models are those of configs/models.toml. Without --preflight it needs a CUDA GPU.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
import time

from law_refinement.schedule_sweep.pilot import load_environment, registry, sample
from law_refinement.schedule_sweep.schedules import (
    BASELINE, Setting, TEMPERATURES, temperature_at, time_values, write_json,
)

SIZES = {"sudoku-hard": 2000, "maze-hard": 1000, "gsm8k-ft50k": 1319}
TIMES = ("lab", "const1", "const0", "linear", "log")
STEPS = 256
GSM_CONTROL = Setting("lab", "const0.1")
# The time schedules one run can evaluate alone. The original accepted only cosine (the others came from the
# whole grid); the rest give the same results as the grid, since each batch has its own seed.
TIME_SCHEDULES = ("cosine", *TIMES)


def name(setting):
    return f"t-{setting.time}_T-{setting.temperature}"


def sweep_settings(gsm):
    settings = [BASELINE]
    settings.extend(s for s in (Setting(t, T) for t, T in product(TIMES, TEMPERATURES))
                    if s != BASELINE)
    if gsm:
        settings.insert(0, GSM_CONTROL)
    return settings


def continuation_plan(source, settings, batches, full=False):
    metadata = json.loads((source / "metadata.json").read_text())
    expected_settings = {name(setting) for setting in settings}
    if (
        metadata["model"] != "gsm8k-ft50k"
        or metadata["steps"] != STEPS
        or metadata["dataset_size"] != SIZES["gsm8k-ft50k"]
        or metadata["batch_size"] != len(batches[0])
        or set(metadata["settings"]) != expected_settings
        or metadata["checkpoint"] != registry.get("gsm8k-ft50k").source()
    ):
        raise ValueError("Source must be the matching 256-pass GSM8K sweep")

    completed = set()
    prior_hashes = {}
    for setting in settings:
        label = name(setting)
        for path in (source / label).glob("batch-[0-9][0-9][0-9].json"):
            batch_number = int(path.stem.removeprefix("batch-"))
            batch = json.loads(path.read_text())
            indices = [record["index"] for record in batch["records"]]
            if (
                batch_number >= len(batches)
                or batch["setting"] != label
                or batch["batch"] != batch_number
                or indices != list(batches[batch_number])
            ):
                raise ValueError(f"Unexpected batch contents: {path}")
            if prior_hashes.setdefault(batch_number, batch["prior_sha256"]) != batch["prior_sha256"]:
                raise ValueError(f"Different initial noise in source batch {batch_number}")
            completed.add((setting, batch_number))
    if not completed:
        raise ValueError("No completed batches found in the source sweep")

    target_batches = range(len(batches) if full else max(i for _, i in completed) + 1)
    missing = [(setting, i) for i in target_batches for setting in settings
               if (setting, i) not in completed]
    count = sum(len(batches[i]) for i in target_batches)
    return metadata, completed, prior_hashes, missing, count


def prepare_batch(dataset, indices, tokenizer, device, gsm):
    import torch

    ids = [torch.as_tensor(dataset[i]["input_ids"]) for i in indices]
    if gsm:
        from main import _pad_prefix_batch

        padded, lengths = _pad_prefix_batch(ids, device)
        return padded, lengths, [len(row) for row in ids], None
    batch = torch.stack(ids)
    prompt = tokenizer.prompt_len
    return batch[:, :prompt].to(device), torch.full((len(ids),), prompt, device=device), [prompt] * len(ids), batch


def decode(model, tokenizer, dataset, indices, tensors, setting, steps, seed, deadline, gsm, maze):
    import torch
    from utils import maze_solution_validity

    prefix, lengths, offsets, batch = tensors
    generated, initial = sample(model, prefix, lengths, setting, steps, seed, deadline)
    generated = generated.cpu()
    prefix = prefix.cpu()
    prior_hash = hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()
    records = []
    for row, (index, offset) in enumerate(zip(indices, offsets)):
        if not torch.equal(generated[row, :offset], prefix[row, :offset]):
            raise RuntimeError(f"Prompt changed for problem {index}")
        tokens = generated[row, offset:]
        if gsm:
            example = dataset[index]
            record = {
                "index": index,
                "response": tokenizer.decode(tokens.tolist(), skip_special_tokens=True),
                "ground_truth": example["response_ground_truth"],
            }
        else:
            reference = batch[row, offset:]
            answer, truth = tokenizer.decode(tokens), tokenizer.decode(reference)
            exact = torch.equal(tokens, reference)
            valid_path, correct = (None, exact)
            if maze:
                valid_path, correct = maze_solution_validity(answer, truth)
            record = {"index": index, "response": answer, "ground_truth": truth,
                      "correct": correct, "exact": exact, "valid_path": valid_path}
        records.append(record)
    return records, prior_hash


def score_files(paths, workers):
    from law_refinement.common.record_trajectories import Gsm8kTask

    def score(record):
        result = Gsm8kTask._score_one(record["response"], record["ground_truth"], 5)
        return {"index": record["index"], **result}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path in paths:
            output = path.with_suffix(".scored.json")
            if not output.exists():
                raw = json.loads(path.read_text())
                write_json(output, list(pool.map(score, raw["records"])))


def run(args):
    start = time.monotonic()
    deadline = start + args.seconds
    out = args.output.resolve()
    if args.score_existing:
        score_files(sorted(out.glob("t-*/batch-[0-9][0-9][0-9].json")), args.score_workers)
        return

    gsm = args.model == "gsm8k-ft50k"
    maze = args.model == "maze-hard"
    steps = 3 if args.preflight else STEPS
    settings = sweep_settings(gsm)
    focused = args.time_schedule is not None or args.linear_end is not None
    if args.time_schedule is not None:
        settings = [Setting(args.time_schedule, temperature)
                    for temperature in (args.endpoint_temperature or TEMPERATURES)]
    elif args.linear_end is not None:
        reference = GSM_CONTROL if gsm else BASELINE
        endpoint = f"linear-to-{args.linear_end}"
        settings = ([Setting(endpoint, temperature) for temperature in args.endpoint_temperature]
                    if args.endpoint_temperature else [reference, Setting(endpoint, reference.temperature)])
    elif args.preflight:
        settings = [settings[0], Setting("const0", "const0"), Setting("log", "linear4")]
    batch_size = 2 if args.preflight else 64 if gsm else 100
    dataset_size = SIZES[args.model]
    indices = range(2 if args.preflight else dataset_size)
    batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
    target_count = len(indices)
    previous_batches = set()
    prior_hashes = {}
    source_metadata = None
    continuation = args.complete_from or args.equalize_from
    if continuation is not None:
        source = continuation.resolve()
        if out == source or source in out.parents:
            raise ValueError("Use a separate output directory for the new batches")
        source_metadata, previous_batches, prior_hashes, work, target_count = continuation_plan(
            source, settings, batches, full=args.complete_from is not None,
        )
        work = work[args.shard_index::args.shards]
        print(json.dumps({
            "target_problems_per_setting": target_count,
            "missing_evaluations": sum(len(batches[i]) for _, i in work),
            "missing_batches": [{"setting": name(s), "batch": i} for s, i in work],
        }), flush=True)
        if args.plan_only or not work:
            return
    elif focused:
        batch_numbers = range(len(batches))[args.shard_index::args.shards]
        target_count = sum(len(batches[i]) for i in batch_numbers)
        work = ((s, i) for i in batch_numbers for s in settings)
    elif gsm:
        work = ((s, i) for i in range(len(batches)) for s in settings)
    else:
        work = ((s, i) for s in settings for i in range(len(batches)))

    import torch

    out.mkdir(parents=True, exist_ok=True)
    if source_metadata is not None and torch.cuda.get_device_name() != source_metadata["cuda_device"]:
        raise RuntimeError("Resume on the same GPU model as the original sweep")

    with torch.no_grad(), ThreadPoolExecutor(max_workers=1) as score_pool:
        model, tokenizer, dataset, _, training_max = load_environment(
            args.model, args.preflight, out, steps=steps,
        )
        if len(dataset) != SIZES[args.model]:
            raise RuntimeError(f"Expected {SIZES[args.model]} problems, got {len(dataset)}")
        write_json(out / "metadata.json", {
            "model": args.model, "checkpoint": registry.get(args.model).source(), "steps": steps,
            "dataset_size": len(dataset), "batch_size": batch_size,
            "target_problems_per_setting": target_count,
            "continued_from": str(source) if source_metadata is not None else None,
            "shard_index": args.shard_index, "shards": args.shards,
            "training_temperature_range": [1 / training_max, training_max],
            "cuda_device": torch.cuda.get_device_name() if model.device.type == "cuda" else None,
            "settings": {name(s): {
                "time": s.time, "temperature": s.temperature,
                "time_values": time_values(s.time, steps),
                "temperature_values": [temperature_at(s.temperature, 1 - k / (steps - 1))
                                       for k in range(steps)],
            } for s in settings},
        })
        (out / "ready").touch()
        print(f"Ready: {args.model}, {len(dataset)} problems and {len(settings)} settings; {steps} passes",
              flush=True)

        rows = {
            name(s): {
                "generated": sum(len(batches[i]) for previous, i in previous_batches if previous == s),
                "correct": None if gsm else 0,
                "seconds": 0.0,
            }
            for s in settings
        }
        pending_scores = None
        to_score = []
        completed_here = 0
        prepared_batch, tensors = None, None
        for setting, batch_number in work:
            if time.monotonic() >= deadline:
                break
            batch_indices = batches[batch_number]
            destination = out / name(setting) / f"batch-{batch_number:03}.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            tick = time.monotonic()
            if prepared_batch != batch_number:
                tensors = prepare_batch(dataset, batch_indices, tokenizer, model.device, gsm)
                prepared_batch = batch_number
            try:
                records, prior_hash = decode(
                    model, tokenizer, dataset, batch_indices, tensors, setting, steps,
                    1 + batch_number, deadline, gsm, maze,
                )
            except TimeoutError:
                print("Inference time limit reached; completed batches were saved.", flush=True)
                break
            if prior_hashes.setdefault(batch_number, prior_hash) != prior_hash:
                raise RuntimeError(f"Initial noise differed for batch {batch_number}")
            elapsed = time.monotonic() - tick
            write_json(destination, {"setting": name(setting), "batch": batch_number,
                                      "seconds": elapsed, "prior_sha256": prior_hash,
                                      "records": records})
            completed_here += 1
            row = rows[name(setting)]
            row["generated"] += len(records)
            row["seconds"] += elapsed
            if gsm:
                to_score.append(destination)
                if pending_scores is None or pending_scores.done():
                    if pending_scores is not None:
                        pending_scores.result()
                    pending_scores = score_pool.submit(score_files, to_score[:2], args.score_workers)
                    to_score = to_score[2:]
            else:
                row["correct"] += sum(r["correct"] for r in records)
            write_json(out / "progress.json", rows)
            print(f"{name(setting)} batch {batch_number:03}: {len(records)} in {elapsed:.1f}s "
                  f"({row['generated']}/{target_count})", flush=True)
        if pending_scores is not None and (pending_scores.done() or source_metadata is not None or focused):
            pending_scores.result()
        if gsm and (source_metadata is not None or focused):
            score_files(to_score, args.score_workers)
        complete = completed_here == len(work) if source_metadata is not None else all(
            r["generated"] == target_count for r in rows.values()
        )
        write_json(out / "finished.json", {"complete": complete, "new_batches": completed_here})
        if source_metadata is not None and not complete:
            raise SystemExit("Continuation shard stopped before all its batches were saved")
        if focused and not complete:
            raise SystemExit("Single-schedule sweep stopped before all its batches were saved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SIZES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, default=7150)
    parser.add_argument("--score-workers", type=int, default=8)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--score-existing", action="store_true")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--linear-end", type=float, help="compare a linear time endpoint to the task's baseline")
    schedule.add_argument("--time-schedule", choices=TIME_SCHEDULES, help="evaluate just the selected time schedule")
    parser.add_argument("--temperature", "--endpoint-temperature", dest="endpoint_temperature",
                        choices=(*TEMPERATURES, GSM_CONTROL.temperature), action="append",
                        help="evaluate the selected time schedule only at these temperatures")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--equalize-from", type=Path, help="fill missing GSM8K batches up to the existing maximum")
    resume.add_argument("--complete-from", type=Path, help="fill all missing GSM8K batches in the test set")
    parser.add_argument("--plan-only", action="store_true", help="show missing batches without loading a model")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    focused = args.time_schedule is not None or args.linear_end is not None
    if args.endpoint_temperature and (not focused or len(set(args.endpoint_temperature)) != len(args.endpoint_temperature)):
        parser.error("--temperature requires an explicit time schedule and distinct temperatures")
    continuation = args.complete_from or args.equalize_from
    if continuation is not None and (args.model != "gsm8k-ft50k" or args.preflight or args.score_existing):
        parser.error("Continuation is for production GSM8K inference")
    if not 0 <= args.shard_index < args.shards:
        parser.error("--shard-index must be between 0 and --shards minus one")
    if args.linear_end is not None and not 0 <= args.linear_end <= 1:
        parser.error("--linear-end must be in [0, 1]")
    if focused and (continuation or args.score_existing or (args.preflight and args.shards > 1)):
        parser.error("An explicit time schedule is incompatible with continuation, scoring-only and sharded preflight")
    if continuation is None and (args.plan_only or (args.shards > 1 and not focused)):
        parser.error("--plan-only requires a source sweep; --shards requires a source sweep or explicit time schedule")
    run(args)


if __name__ == "__main__":
    main()
