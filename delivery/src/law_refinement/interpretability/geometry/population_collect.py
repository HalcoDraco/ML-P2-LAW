"""Balanced full-width final-pass representations on the frozen 1,000-input cohorts."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from law_refinement.interpretability import PROTOCOLS


def positions_for_problem(eligible, source_index, count=8, seed=20261210):
    eligible = np.asarray(eligible, dtype=np.int64)
    if len(eligible) < count:
        raise ValueError(f"Input {source_index} has {len(eligible)} eligible positions, needs {count}")
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(source_index)]))
    return rng.choice(eligible, count, replace=False)


def collect_batch(task, rows, protocol, reference):
    import torch
    from law_refinement.interpretability.geometry.extract_core import masks
    names = protocol["points"]
    captured, handles = {}, []
    state, prefixes = task.initial(rows, protocol["steps"], protocol["seed"])
    initial = state.xt.clone()
    final_pass = False

    def observe(name, hidden):
        if final_pass:
            captured[name] = hidden.detach().float().clone()

    handles.append(task.net.blocks[0].register_forward_pre_hook(lambda m, args: observe("input", args[0])))
    for index, block in enumerate(task.net.blocks):
        handles.append(block.register_forward_hook(
            lambda m, args, result, name=f"block_{index+1:02d}": observe(name, result)))
    def logits_hook(module, args, logits):
        if final_pass:
            captured["logits"] = logits.detach()
    handles.append(task.net.output_layer.register_forward_hook(logits_hook))
    try:
        with torch.inference_mode():
            for step in range(protocol["steps"]):
                final_pass = step == protocol["steps"]-1
                task.sampler.step(task.model, state)
            logits = captured.pop("logits")
            ids = logits.argmax(-1)
            valid = torch.arange(task.length, device=task.device)[None] >= prefixes[:, None]
            captured["outgoing_carry"] = task.net._build_carry(
                logits, None, initial, carry_representation="expected_embedding", temperature=1.,
                detach=True, x0=initial, valid_tokens=valid).detach().float()
            del logits
            tokens = ids.cpu().numpy()
            selected, records = [], []
            for i, row in enumerate(rows):
                prefix = int(prefixes[i])
                with np.load(reference / (row["id"] + ".npz"), allow_pickle=False) as saved:
                    expected = saved["final_tokens"]
                np.testing.assert_array_equal(tokens[i, prefix:], expected,
                    err_msg=f"Frozen trajectory changed for {row['id']}")
                _, eligible = masks(task.task, row, tokens[i][None], prefix, task.eos)
                positions = positions_for_problem(np.flatnonzero(eligible), row["source_index"],
                                                  protocol["positions_per_problem"], protocol["position_seed"])
                selected.append(positions)
                records.append(dict(id=row["id"], source_index=row["source_index"],
                                    eligible_positions=int(eligible.sum()), positions=positions.tolist(),
                                    final_token_sha256=hashlib.sha256(tokens[i, prefix:].astype("<i8").tobytes()).hexdigest()))
            indices = torch.as_tensor(np.stack(selected), device=task.device)
            values = torch.stack([captured[name].gather(1, indices[..., None].expand(-1, -1, task.width))
                                  for name in names], dim=1).cpu().numpy()
            return values, records
    finally:
        for handle in handles:
            handle.remove()


def main():
    import torch
    from law_refinement.interpretability.runtime import Task, atomic_json, fingerprint
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["math", "sudoku", "maze"], required=True)
    for name in ["checkpoint", "cases", "output", "scratch", "reference-graphs"]:
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--positions", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    old = json.loads((PROTOCOLS / f"geometry_{args.task}.json").read_text())
    data = json.loads((PROTOCOLS / f"geometry_{args.task}_dataset.json").read_text())
    assert fingerprint(args.cases) == data["sha256"]
    assert fingerprint(args.checkpoint) == old["checkpoint_sha256"]
    rows = [json.loads(line) for line in args.cases.read_text().splitlines()][:args.count]
    assert len(rows) == args.count and len({r["id"] for r in rows}) == args.count
    for row in rows:
        assert (args.reference_graphs/(row["id"]+".npz")).is_file(), row["id"]
    protocol = dict(schema=1, task=args.task, count=args.count, steps=old["steps"],
                    seed=old["seed"], position_seed=20261210, positions_per_problem=args.positions,
                    batch_size=args.batch_size, temperature=1., decoder="argmax", width=old["hidden_width"],
                    points=old["points"], checkpoint_sha256=fingerprint(args.checkpoint),
                    cases_sha256=fingerprint(args.cases), collector_sha256=fingerprint(__file__),
                    selection="First 1000 frozen geometry inputs, no outcome filtering; equal positions per problem",
                    precision="Frozen FP32 EMA, native backbone autocast, measurements FP32 without projection",
                    reference_graphs=str(args.reference_graphs), scratch=str(args.scratch),
                    torch=torch.__version__, cuda=torch.version.cuda)
    args.output.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    if (args.output/"protocol.json").exists():
        assert json.loads((args.output/"protocol.json").read_text()) == protocol, "Resume identity differs"
    atomic_json(args.output/"protocol.json", protocol)
    torch.set_num_threads(2)
    torch.manual_seed(old["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    task = Task(args.task, "cuda", args.checkpoint, 1.)
    started = time.monotonic()
    for start in range(0, len(rows), args.batch_size):
        target = args.scratch/f"batch_{start:06d}.npz"
        marker = args.scratch/f"batch_{start:06d}.json"
        current = rows[start:start+args.batch_size]
        if marker.exists():
            saved = json.loads(marker.read_text())
            assert saved["sha256"] == fingerprint(target)
            assert [r["id"] for r in saved["records"]] == [r["id"] for r in current]
        else:
            values, records = collect_batch(task, current, protocol, args.reference_graphs)
            temporary = target.with_suffix(".partial.npz")
            np.savez_compressed(temporary, vectors=values)
            temporary.replace(target)
            atomic_json(marker, dict(sha256=fingerprint(target), records=records))
        completed = start+len(current)
        elapsed = time.monotonic()-started
        status = dict(completed=completed, total=len(rows), elapsed_seconds=elapsed,
                      remaining_seconds=elapsed*(len(rows)-completed)/completed)
        atomic_json(args.output/"status.json", status)
        print(json.dumps(dict(event="dimension_batch", task=args.task, **status)), flush=True)
    atomic_json(args.output/"done.json", dict(completed=len(rows), elapsed_seconds=time.monotonic()-started,
                                              reference_decodes_verified=len(rows)))


if __name__ == "__main__":
    main()
