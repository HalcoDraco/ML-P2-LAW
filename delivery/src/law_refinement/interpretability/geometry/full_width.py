"""Exact full-width movement graphs, accumulated online without storing trajectories."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from law_refinement.interpretability import PROTOCOLS
from law_refinement.interpretability.runtime import Task, atomic_json, fingerprint
from law_refinement.interpretability.geometry.structural_analysis import contrast, geodesics, graphs, math_positions

METRICS = ("raw_motion", "vector_global_removed", "vector_fluctuation")


class MotionGram:
    """Gram of displacements and stable temporal-centered Gram; all coordinates retained."""
    def __init__(self):
        self.previous = None
        self.changes = 0

    def add(self, state):
        state = state.detach().float()
        if self.previous is None:
            self.previous = state.clone()
            self.energy = state.double().square().sum(-1)
            n, width = state.shape
            self.raw = torch.zeros((n, n), dtype=torch.float64, device=state.device)
            self.temporal = torch.zeros_like(self.raw)
            self.mean = torch.zeros((n, width), dtype=torch.float64, device=state.device)
            return
        delta = (state - self.previous).double()
        self.changes += 1
        self.raw.add_(delta @ delta.T)
        residual = delta - self.mean
        if self.changes > 1:
            self.temporal.add_(residual @ residual.T, alpha=(self.changes-1)/self.changes)
        self.mean.add_(residual, alpha=1/self.changes)
        self.energy.add_(state.double().square().sum(-1))
        self.previous.copy_(state)

    def arrays(self):
        if self.changes < 2:
            raise ValueError("At least three retained states are required")
        return {"raw": self.raw.cpu().numpy(), "temporal": self.temporal.cpu().numpy(),
                "energy": self.energy.cpu().numpy()}


def cosine(data, positions, metric):
    positions = np.asarray(positions, dtype=int)
    key = "temporal" if metric == "vector_fluctuation" else "raw"
    gram = data[key][np.ix_(positions, positions)].copy()
    if metric != "raw_motion":
        gram -= gram.mean(0, keepdims=True) + gram.mean(1, keepdims=True) - gram.mean()
    gram = (gram + gram.T) / 2
    norm = np.sqrt(np.maximum(np.diag(gram), 0))
    valid = norm > np.maximum(np.sqrt(data["energy"][positions])*1e-7, 1e-12)
    result = gram / np.maximum(norm[:, None]*norm[None, :], 1e-30)
    result[~valid, :] = np.nan
    result[:, ~valid] = np.nan
    return result


def relations(task, row, relative, tokens, vocabulary, identifiers=None, lines=None):
    a, b = np.triu_indices(len(relative), 1)
    distance = relative[b] - relative[a]
    pair = np.minimum(tokens[a], tokens[b])*vocabulary + np.maximum(tokens[a], tokens[b])
    if task == "sudoku":
        rr, cc = relative//10, relative%10
        same_row, col = rr[a] == rr[b], cc[a] == cc[b]
        box = (rr[a]//3 == rr[b]//3) & (cc[a]//3 == cc[b]//3)
        control = ~(same_row | col | box)
        strata = distance*vocabulary**2 + pair
        return {"row_exact_distance_token_pair": (same_row & ~box, control, strata),
                "box_exact_distance_token_pair": (box & ~same_row & ~col, control, strata),
                "column_exact_distance_token_pair": (col & ~box, control, strata)}
    if task == "maze":
        side = int(np.sqrt(len(row["grid"])))
        rr, cc = relative//side, relative%side
        manhattan = np.abs(rr[a]-rr[b]) + np.abs(cc[a]-cc[b])
        path = geodesics(row["grid"])[relative[a], relative[b]]
        near = (manhattan >= 2) & (manhattan <= 6)
        strata = (manhattan*1000 + distance)*vocabulary**2 + pair
        return {"direct_vs_detour_exact_token_pair":
                (near & (path == manhattan), near & (path >= manhattan+4) & np.isfinite(path), strata),
                "connected_vs_disconnected_exact_token_pair":
                (near & np.isfinite(path), near & ~np.isfinite(path), strata)}
    same = (identifiers[a] == identifiers[b]) & (lines[a] != lines[b])
    other = (identifiers[a] != identifiers[b]) & (lines[a] != lines[b])
    strata = np.floor(np.log2(np.maximum(distance, 1))).astype(np.int64)*vocabulary**2 + pair
    return {"same_identifier_exact_token_pair": (same, other, strata)}


def offsets(matrix, relative, side):
    rr, cc = relative//side, relative%side
    a, b = np.indices(matrix.shape)
    dr, dc = rr[b]-rr[a], cc[b]-cc[a]
    keep = (a != b) & np.isfinite(matrix) & (np.abs(dr) <= 8) & (np.abs(dc) <= 8)
    key = (dr[keep]+8)*17 + dc[keep]+8
    sums = np.bincount(key, weights=matrix[keep], minlength=289)
    counts = np.bincount(key, minlength=289)
    means = np.divide(sums, counts, out=np.full(289, np.nan), where=counts > 0)
    return means.reshape(17, 17), counts.reshape(17, 17)


def csv_write(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def batch_run(task, rows, protocol, ordinal, output, scratch):
    steps = protocol["steps"]
    state, prefixes = task.initial(rows, steps, protocol["seed"])
    initial = state.xt.clone()
    prefix_mask = torch.arange(task.length, device=task.device)[None] < prefixes[:, None]
    expected = task.net.vocab_embed.renormalize(task.net.vocab_embed(initial))
    points = [len(task.net.blocks)//2, len(task.net.blocks)]
    accumulators = {p: [MotionGram() for _ in rows] for p in points}
    dense = {p: [] for p in points}
    probe = np.linspace(0, task.length-int(prefixes[0])-1, 16).round().astype(int)
    captured, handles = {}, []
    step = 0
    def observe(point, hidden):
        if step < steps//8:
            return
        # Hooks run within the backbone's autocast context. Measurement must not.
        with torch.autocast(device_type=task.device.type, enabled=False):
            for i, prefix in enumerate(prefixes.tolist()):
                x = hidden[i, prefix:].detach().float()
                accumulators[point][i].add(x)
                if i == 0:
                    dense[point].append(x[probe].cpu().numpy())
    for point in points:
        handles.append(task.net.blocks[point-1].register_forward_hook(
            lambda module, arguments, result, point=point: observe(point, result)))
    handles.append(task.net.output_layer.register_forward_hook(
        lambda module, arguments, logits: captured.update(ids=logits.argmax(-1))))
    started = time.monotonic()
    try:
        for step in range(steps):
            task.sampler.step(task.model, state)
            if not state.done and not torch.equal(state.trajectory.carry[prefix_mask], expected[prefix_mask]):
                raise RuntimeError("Native prompt projection changed")
    finally:
        for handle in handles:
            handle.remove()
    final = torch.where(prefix_mask, initial, captured["ids"]).cpu()
    structural, spatial, records, checks = [], [], [], []
    for i, row in enumerate(rows):
        prefix = int(prefixes[i])
        all_tokens = final[i, prefix:].numpy()
        score = task.evaluate(final[i], row, prefix)
        if task.task == "math":
            end = np.flatnonzero(all_tokens == task.eos)
            keep = np.arange(int(end[0]) if len(end) else len(all_tokens))
            parsed, parsed_status = math_positions(score["code"], all_tokens[keep].tolist(), task.tokenizer)
        else:
            keep = np.flatnonzero(np.asarray(row["grid"]) == (0 if task.task == "sudoku" else 2))
            parsed, parsed_status = None, "not_applicable"
        source_index = ordinal + i
        split = "replication" if source_index < 128 else "confirmation_new"
        definitions = None
        if task.task != "math":
            definitions = relations(task.task, row, keep, all_tokens[keep], task.model.vocab_size)
        elif parsed is not None:
            identifier_positions, names, lines = parsed
            definitions = relations("math", row, identifier_positions, all_tokens[identifier_positions],
                                    task.model.vocab_size, names, lines)
        matrices = {}
        for point in points:
            data = accumulators[point][i].arrays()
            point_name = f"block_{point:02d}"
            if i == 0:
                for metric, reference in graphs(np.stack(dense[point])).items():
                    measured = cosine(data, probe, metric)
                    np.testing.assert_allclose(measured, reference, atol=5e-7, rtol=5e-7, equal_nan=True)
                    finite = np.isfinite(reference) & np.isfinite(measured)
                    checks.append(dict(point=point_name, metric=metric, positions=len(probe),
                        max_absolute_error=float(np.max(np.abs(measured[finite]-reference[finite]))) if finite.any() else 0.))
            for metric in METRICS:
                matrix = cosine(data, keep, metric)
                if metric == "vector_fluctuation":
                    a, b = np.triu_indices(len(keep), 1)
                    matrices[point_name] = matrix[a, b].astype(np.float32)
                if task.task != "math":
                    mean, count = offsets(matrix, keep, 10 if task.task == "sudoku" else 20)
                    spatial.append(dict(point=point_name, metric=metric, mean=mean, count=count, id=row["id"], split=split))
                if definitions is not None:
                    selected = identifier_positions if task.task == "math" else keep
                    structural_matrix = cosine(data, selected, metric) if task.task == "math" else matrix
                    a, b = np.triu_indices(len(selected), 1)
                    for relation, (treatment, control, strata) in definitions.items():
                        effect, pairs = contrast(structural_matrix[a, b], treatment, control, strata)
                        structural.append(dict(task=task.task, id=row["id"], point=point_name,
                            source="full_width", metric=metric, relation=relation,
                            effect=effect, matched_pairs=pairs, split=split, correct=score["correct"]))
        np.savez_compressed(scratch / (row["id"] + ".npz"), relative_positions=keep,
                            final_tokens=all_tokens, **matrices)
        records.append(dict(id=row["id"], source_index=row["source_index"], split=split,
                            correct=score["correct"], positions=len(keep), identifier_status=parsed_status))
    output.mkdir()
    csv_write(output / "structural.csv", structural)
    atomic_json(output / "records.json", records)
    atomic_json(output / "dense_checks.json", checks)
    if spatial:
        np.savez_compressed(output / "spatial.npz", means=np.stack([r["mean"] for r in spatial]),
            counts=np.stack([r["count"] for r in spatial]), ids=np.array([r["id"] for r in spatial]),
            points=np.array([r["point"] for r in spatial]), metrics=np.array([r["metric"] for r in spatial]),
            splits=np.array([r["split"] for r in spatial]))
    seconds = time.monotonic() - started
    files = {p.name: fingerprint(p) for p in output.iterdir() if p.is_file()}
    atomic_json(output / "complete.json", dict(count=len(rows), seconds=seconds, files=files))
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["math", "sudoku", "maze"], required=True)
    for name in ["checkpoint", "cases", "output", "scratch"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    old = json.loads((PROTOCOLS / f"geometry_{args.task}.json").read_text())
    expected_data = json.loads((PROTOCOLS / f"geometry_{args.task}_dataset.json").read_text())
    assert fingerprint(args.cases) == expected_data["sha256"]
    assert fingerprint(args.checkpoint) == old["checkpoint_sha256"]
    rows = [json.loads(line) for line in args.cases.read_text().splitlines()][:args.count]
    assert len(rows) == args.count and len({r["id"] for r in rows}) == args.count
    args.output.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(old["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    protocol = dict(schema=1, task=args.task, count=args.count, steps=old["steps"], seed=old["seed"],
        batch_size=args.batch_size, temperature=1., checkpoint_sha256=fingerprint(args.checkpoint),
        cases_sha256=fingerprint(args.cases), width=old["hidden_width"],
        points=["middle", "last"], coordinate_projection=None, initial_eighth_excluded=True,
        centering_controls=list(METRICS), replication_count=128,
        selection="First 1000 frozen geometry inputs; no outcome filtering", worker_sha256=fingerprint(__file__),
        torch=torch.__version__, cuda=torch.version.cuda)
    path = args.output / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == protocol, "Resume identity differs"
    atomic_json(path, protocol)
    task = Task(args.task, args.device, args.checkpoint, 1.)
    started = time.monotonic()
    for start in range(0, len(rows), args.batch_size):
        target = args.output / f"batch_{start:06d}"
        if (target / "complete.json").exists():
            for name, sha in json.loads((target / "complete.json").read_text())["files"].items():
                assert fingerprint(target/name) == sha
            continue
        partial = target.with_suffix(".partial")
        if partial.exists():
            import shutil
            shutil.rmtree(partial)
        seconds = batch_run(task, rows[start:start+args.batch_size], protocol, start, partial, args.scratch)
        partial.rename(target)
        completed = min(start+args.batch_size, len(rows))
        elapsed = time.monotonic()-started
        status = dict(completed=completed, total=len(rows), elapsed_seconds=elapsed,
                      remaining_seconds=elapsed*(len(rows)-completed)/completed, last_batch_seconds=seconds)
        atomic_json(args.output / "status.json", status)
        print(json.dumps(dict(event="full_width_batch", task=args.task, **status)), flush=True)
    atomic_json(args.output / "done.json", dict(completed=len(rows), elapsed_seconds=time.monotonic()-started))
    print("FULL_WIDTH_COMPLETE", args.task, len(rows), flush=True)


if __name__ == "__main__":
    main()
