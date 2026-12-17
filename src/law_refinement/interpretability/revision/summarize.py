"""Compact paired tables; the unrelated-control pair is the resampling block."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


def csv_file(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(records, field, replicates, seed=20261208):
    blocks = defaultdict(list)
    for r in records:
        blocks[r["block"]].append(r[field])
    sums = np.array([sum(v) for v in blocks.values()], dtype=float)
    counts = np.array([len(v) for v in blocks.values()])
    if not len(sums):
        return [None, None]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(sums), size=(replicates, len(sums)))
    values = sums[indices].sum(1) / counts[indices].sum(1)
    return np.quantile(values, [.025, .975]).tolist()


def summarize(output, scratch, protocol):
    from law_refinement.interpretability.revision.collect import read_compressed
    from law_refinement.interpretability.revision.data import digest, write
    entries = json.loads((output / "branch_index.json").read_text())
    endpoints, curve = [], defaultdict(lambda: [0, 0])
    for entry in entries:
        path = scratch / "branches" / entry["file"]
        if digest(path) != entry["sha256"]:
            raise RuntimeError("Branch checksum mismatch: " + str(path))
        data = read_compressed(path)
        readings = protocol["budgets"] if data["clock"] == "hold" else [data["budget"]]
        for record in data["records"]:
            trace = record["trace"]
            for r in trace:
                key = (data["kind"], data["clock"], data["budget"], data["arm"], r["step"])
                curve[key][0] += int(r["correct"])
                curve[key][1] += 1
            for reading in readings:
                prefix = trace[:reading]
                final = prefix[-1]
                hits = [r["step"] for r in prefix if r["correct"]]
                errors = [r["step"] for r in prefix if not r["correct"]]
                endpoints.append(dict(id=record["id"], block=record["block"],
                    previous_pilot=record["previous_pilot"], kind=data["kind"], clock=data["clock"],
                    run_budget=data["budget"], reading=reading, arm=data["arm"],
                    correct=int(final["correct"]), status=final["status"],
                    ever_correct=int(bool(hits)), lost_correct=int(bool(hits) and not final["correct"]),
                    first_correct=min(hits) if hits else "",
                    persistent_correct_from=(max(errors, default=0) + 1) if final["correct"] else "",
                    same_original_output=int(final["same_original_output"]),
                    old_answer_retained=final.get("old_answer_retained", ""),
                    prompt_delta=record["prompt_delta"]))
    csv_file(output / "endpoints.csv", endpoints)
    csv_file(output / "curves.csv", [dict(kind=k[0], clock=k[1], run_budget=k[2], arm=k[3],
             step=k[4], correct=v[0], n=v[1], accuracy=v[0] / v[1]) for k, v in sorted(curve.items())])
    aggregate = []
    for subset in ["all", "new_sources"]:
        grouped = defaultdict(list)
        for r in endpoints:
            if subset == "new_sources" and r["previous_pilot"]:
                continue
            grouped[(r["kind"], r["clock"], r["reading"], r["arm"])].append(r)
        for key, values in sorted(grouped.items()):
            low, high = interval(values, "correct", protocol["bootstrap_replicates"])
            aggregate.append(dict(subset=subset, kind=key[0], clock=key[1], budget=key[2], arm=key[3],
                n=len(values), correct=sum(r["correct"] for r in values),
                accuracy=np.mean([r["correct"] for r in values]), ci95_low=low, ci95_high=high,
                ungradable=sum(r["status"] not in ["ok", "bfs_valid_shortest_path"] for r in values),
                ever_correct=sum(r["ever_correct"] for r in values),
                finally_lost=sum(r["lost_correct"] for r in values)))
    csv_file(output / "accuracy.csv", aggregate)
    differences, interaction = [], []
    lookup = {(r["id"], r["kind"], r["clock"], r["reading"], r["arm"]): r for r in endpoints}
    paired = defaultdict(list)
    for key, warm in lookup.items():
        if key[-1] != "reuse":
            continue
        cold = lookup.get((*key[:-1], "fresh"))
        if cold:
            paired[key[1:4]].append(dict(block=warm["block"],
                delta=warm["correct"] - cold["correct"], previous_pilot=warm["previous_pilot"]))
    for key, values in sorted(paired.items()):
        for subset in ["all", "new_sources"]:
            rows = [r for r in values if subset == "all" or not r["previous_pilot"]]
            if not rows:
                continue
            low, high = interval(rows, "delta", protocol["bootstrap_replicates"])
            differences.append(dict(subset=subset, kind=key[0], clock=key[1], budget=key[2], n=len(rows),
                reuse_minus_fresh_pp=100 * np.mean([r["delta"] for r in rows]),
                ci95_low_pp=100 * low, ci95_high_pp=100 * high))
    csv_file(output / "paired_differences.csv", differences)
    for kind in sorted({r["kind"] for r in endpoints}):
        for budget in protocol["budgets"]:
            values = []
            for source in sorted({r["id"] for r in endpoints}):
                keys = [(source, kind, clock, budget, arm)
                        for clock in ["restart", "hold"] for arm in ["reuse", "fresh"]]
                if all(k in lookup for k in keys):
                    a, b, c, d = [lookup[k] for k in keys]
                    values.append(dict(block=a["block"], delta=a["correct"] - b["correct"]
                                       - c["correct"] + d["correct"]))
            if values:
                low, high = interval(values, "delta", protocol["bootstrap_replicates"])
                interaction.append(dict(kind=kind, budget=budget, n=len(values),
                    restart_gap_minus_hold_gap_pp=100 * np.mean([r["delta"] for r in values]),
                    ci95_low_pp=100 * low, ci95_high_pp=100 * high))
    csv_file(output / "clock_interaction.csv", interaction)
    write(output / "summary.json", dict(
        cohort={k: v for k, v in json.loads((output / "cohort.json").read_text()).items() if k != "cases"},
        endpoint_records=len(endpoints), branch_files=len(entries),
        uncertainty="95% paired block bootstrap; disjoint unrelated-source pairs/triples, including all edits and clocks. Exploratory, unadjusted intervals; one model checkpoint per task.",
        budget_definition="restart readings are complete native runs; hold readings are prefixes of one constant-clock run. Curves retain run_budget explicitly.",
        scope=protocol["scope"]))
