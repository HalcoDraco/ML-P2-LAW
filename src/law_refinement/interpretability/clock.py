"""Match TinyGSM middle-block activations across pass budgets by clock and pass index."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from law_refinement.interpretability import DATA_DIR, PROTOCOLS, RESULTS_DIR


CASES = DATA_DIR / "clock_report" / "math.jsonl"
ARCHIVE = DATA_DIR / "clock_report" / "focused_alignment.csv"
PROTOCOL = PROTOCOLS / "clock_report.json"


def distances(a, b):
    """Clock-pair distances across all retained positions and coordinates."""
    x = np.asarray(a, dtype=np.float64).reshape(len(a), -1)
    y = np.asarray(b, dtype=np.float64).reshape(len(b), -1)
    xx = np.einsum('ij,ij->i', x, x)
    yy = np.einsum('ij,ij->i', y, y)
    dot = x @ y.T
    squared = np.maximum(xx[:, None] + yy[None, :] - 2*dot, 0)
    # Recompute near-equal pairs directly to avoid cancellation.
    close = squared < 1e-10*np.maximum(xx[:, None] + yy[None, :], 1e-30)
    for i in np.flatnonzero(close.any(1)):
        indices = np.flatnonzero(close[i])
        squared[i, indices] = np.square(y[indices] - x[i]).sum(1)
    euclidean = np.sqrt(squared) / np.maximum((np.sqrt(xx[:, None])+np.sqrt(yy[None, :]))/2, 1e-30)
    cosine = 1-np.clip(dot/np.maximum(np.sqrt(xx[:, None]*yy[None, :]), 1e-30), -1, 1)
    cosine[close] = np.clip(squared[close]/np.maximum(
        2*np.sqrt((xx[:, None]*yy[None, :])[close]), 1e-30) -
        ((np.sqrt(xx)[:, None]-np.sqrt(yy)[None, :])**2)[close]/np.maximum(
        2*np.sqrt((xx[:, None]*yy[None, :])[close]), 1e-30), 0, 2)
    return {'relative_l2': euclidean, 'cosine': cosine}


def clock_window(times, target_times, window):
    low = max(window[0], times.min(), target_times.min())
    high = min(window[1], times.max(), target_times.max())
    indices = np.flatnonzero((times >= low) & (times <= high))
    if not len(indices):
        raise ValueError("No shared primary clock window")
    return indices


def alignment_costs(matrix, indices, target_times, targets):
    """Interpolate distances on the descending target clock grid and average per rule."""
    ascending = target_times[::-1]
    right = np.clip(np.searchsorted(ascending, targets, side="right"), 1, len(ascending)-1)
    left = right - 1
    weights = np.clip((targets - ascending[left]) / (ascending[right] - ascending[left]), 0, 1)
    reversed_matrix = matrix[:, ::-1]
    values = reversed_matrix[indices[None, :], left] * (1 - weights)
    values += reversed_matrix[indices[None, :], right] * weights
    return values.mean(1)


def group_split(row, salt):
    group = row.get("numeric_template_group", row["id"])
    value = hashlib.sha256((salt + str(group)).encode()).digest()[0]
    return "discovery" if value < 128 else "confirmation"


def select_positions(task, rows, protocol):
    positions, lengths = [], []
    for row in rows:
        prefix = len(task.prompt(row))
        lengths.append(prefix)
        if task.task == "math":
            eligible = np.arange(prefix, min(task.length, prefix + protocol["math_output_window"]))
        else:
            eligible = prefix + np.flatnonzero(np.asarray(row["grid"]) == (0 if task.task == "sudoku" else 2))
        if len(eligible) < protocol["positions"]:
            raise ValueError("Too few input-selected output positions")
        positions.append(eligible[np.linspace(0, len(eligible)-1, protocol["positions"]).round().astype(int)])
    return np.stack(positions), np.asarray(lengths)


def cohort(protocol):
    cases = CASES.read_text().splitlines()[:protocol["count_per_task"]]
    if len(cases) != protocol["count_per_task"]:
        raise ValueError("Incomplete clock-alignment cohort")
    return [json.loads(row) for row in cases]


def archived_result():
    with ARCHIVE.open(newline="") as source:
        row, = csv.DictReader(source)
    short = int(row["a"].split("_")[0][1:])
    long = int(row["b"].split("_")[0][1:])
    temperature = float(row["a"].split("_t")[1])
    return dict(short_passes=short, long_passes=long, temperature=temperature, problems=int(row["n"]),
                same_pass_mean=float(row["cost"]), same_clock_mean=float(row["same_clock"]),
                final_tokens_agree_fraction=float(row["final_tokens_agree"]))


def write_summary(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)


def report_asset():
    write_summary(RESULTS_DIR / "tables" / "clock_alignment.csv", archived_result())


def trace_middle(task, rows, positions, steps, seed):
    import torch

    state, _ = task.initial(rows, steps, seed)
    initial = state.xt.clone()
    indices = torch.as_tensor(positions, device=task.device)[..., None].expand(-1, -1, task.width)
    trace = []

    def capture(_module, _args, output):
        trace.append(output.detach().float().gather(1, indices).cpu().numpy())

    hook = task.net.blocks[task.middle - 1].register_forward_hook(capture)
    try:
        for _ in range(steps):
            task.sampler.step(task.model, state)
    finally:
        hook.remove()
    return np.stack(trace, axis=1), state.timesteps[:-1].cpu().numpy(), initial, state.xt


def collect(args):
    import torch
    from law_refinement.interpretability.runtime import Task

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this collection")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    protocol = json.loads(args.protocol.read_text())
    rows = cohort(protocol)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    task = Task("math", "cuda", args.checkpoint, protocol["temperature"])
    short, long = protocol["steps"]
    results = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            positions, _ = select_positions(task, batch, protocol)
            a, times, prior_a, tokens_a = trace_middle(task, batch, positions, short, protocol["seed"])
            b, target_times, prior_b, tokens_b = trace_middle(task, batch, positions, long, protocol["seed"])
            if not torch.equal(prior_a, prior_b):
                raise RuntimeError("Compared runs have different initial tokens")
            indices = clock_window(times, target_times, protocol["primary_window"])
            targets = np.stack([times[indices], target_times[np.minimum(indices, len(target_times) - 1)]])
            agreements = (tokens_a == tokens_b).all(dim=1).tolist()
            for i, row in enumerate(batch):
                if group_split(row, protocol["split_seed"]) != "confirmation":
                    continue
                matrix = distances(a[i], b[i])["relative_l2"]
                same_clock, same_pass = alignment_costs(matrix, indices, target_times, targets)
                results.append(dict(id=row["id"], same_pass=float(same_pass), same_clock=float(same_clock),
                                    final_tokens_agree=agreements[i]))
    summary = dict(short_passes=short, long_passes=long, temperature=protocol["temperature"], problems=len(results),
                   same_pass_mean=float(np.mean([r["same_pass"] for r in results])),
                   same_clock_mean=float(np.mean([r["same_clock"] for r in results])),
                   final_tokens_agree_fraction=float(np.mean([r["final_tokens_agree"] for r in results])))
    write_summary(args.output / "clock_alignment.csv", summary)
    with (args.output / "clock_alignment_by_problem.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(dict(summary, checkpoint_sha256=task.checkpoint_hash), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--batch-size", type=int, default=4)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
