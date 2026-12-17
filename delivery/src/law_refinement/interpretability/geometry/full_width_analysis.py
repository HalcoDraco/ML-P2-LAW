"""Problem-level uncertainty and aggregate maps for completed exact-width runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PRIMARY_CONTRASTS = (
    ("sudoku", "block_04", "row_exact_distance_token_pair", "Sudoku", "Same row vs.\\ other"),
    ("maze", "block_04", "direct_vs_detour_exact_token_pair", "Maze", "Direct route vs.\\ detour"),
    ("maze", "block_04", "connected_vs_disconnected_exact_token_pair", "Maze", "Connected vs.\\ disconnected"),
    ("math", "block_06", "same_identifier_exact_token_pair", "TinyGSM", "Same identifier vs.\\ other"),
)


def interval(values, repeats=5000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(20261208)
    estimates = []
    for start in range(0, repeats, 100):
        draw = rng.integers(0, len(values), size=(min(100, repeats-start), len(values)))
        estimates.extend(values[draw].mean(1))
    return np.quantile(estimates, [.025, .975])


def signflip(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan
    rng = np.random.default_rng(20261208)
    extreme = 0
    for _ in range(40):
        signs = rng.integers(0, 2, size=(250, len(values)))*2-1
        extreme += int((np.abs((signs*values).mean(1)) >= abs(values.mean())).sum())
    return (extreme+1)/10001


def holm(rows):
    ordered = sorted([i for i in range(len(rows)) if np.isfinite(rows[i]["p"])], key=lambda i: rows[i]["p"])
    adjusted = 0.
    for rank, i in enumerate(ordered):
        adjusted = max(adjusted, min(1., (len(ordered)-rank)*rows[i]["p"]))
        rows[i]["holm_p"] = adjusted
        rows[i]["family_size"] = len(ordered)
    return rows


def summarize_structure(frame):
    """Bootstrap matched effects by problem and test the four middle-block contrasts."""
    keys = ["task", "point", "source", "metric", "relation", "split"]
    primary_keys = {
        (task, point, "full_width", "vector_fluctuation", relation, "confirmation_new")
        for task, point, relation, *_ in PRIMARY_CONTRASTS
    }
    summary, primary = [], []
    for key, group in frame.groupby(keys):
        values = group.effect.dropna().to_numpy()
        low, high = interval(values)
        row = dict(zip(keys, key), n=len(values), mean=values.mean() if len(values) else np.nan,
                   ci_low=low, ci_high=high, matched_pairs=int(group.matched_pairs.sum()))
        summary.append(row)
        if key in primary_keys:
            primary.append(dict(row, p=signflip(values)))
    return pd.DataFrame(summary), pd.DataFrame(holm(primary))


def support_checks(frame, output):
    """Exploratory full-grid correction and within-problem layer comparisons."""
    frame = frame[frame.split == "confirmation_new"]
    controls = []
    for keys, group in frame.groupby(["task", "point", "metric", "relation"]):
        values = group.effect.dropna()
        if not len(values):
            continue
        low, high = interval(values)
        controls.append(dict(zip(["task", "point", "metric", "relation"], keys), n=len(values),
                             mean=values.mean(), ci_low=low, ci_high=high, p=signflip(values)))
    pd.DataFrame(holm(controls)).to_csv(output/"centering_layer_tests.csv", index=False)
    changes = []
    for task, relation, middle, last in [
        ("sudoku", "row_exact_distance_token_pair", "block_04", "block_08"),
        ("maze", "direct_vs_detour_exact_token_pair", "block_04", "block_08"),
        ("math", "same_identifier_exact_token_pair", "block_06", "block_12"),
    ]:
        selected = frame[(frame.task == task) & (frame.relation == relation) & (frame.metric == "vector_fluctuation")]
        paired = selected.pivot(index="id", columns="point", values="effect").dropna()
        delta = (paired[last]-paired[middle]).to_numpy()
        low, high = interval(delta)
        changes.append(dict(task=task, relation=relation, n=len(paired), middle=paired[middle].mean(),
                            last=paired[last].mean(), last_minus_middle=delta.mean(),
                            ci_low=low, ci_high=high, p=signflip(delta)))
    pd.DataFrame(holm(changes)).to_csv(output/"layer_changes.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frames, offset_rows, cohorts, checks = [], [], [], {}
    for task in ["math", "sudoku", "maze"]:
        root = args.results/task
        protocol = json.loads((root/"protocol.json").read_text())
        assert protocol["count"] == 1000 and protocol["coordinate_projection"] is None
        assert json.loads((root/"done.json").read_text())["completed"] == 1000
        records, spatial_parts, errors = [], [], []
        for batch in sorted(root.glob("batch_*")):
            if not (batch/"complete.json").exists():
                continue
            records.extend(json.loads((batch/"records.json").read_text()))
            errors.extend(json.loads((batch/"dense_checks.json").read_text()))
            if (batch/"structural.csv").exists():
                frames.append(pd.read_csv(batch/"structural.csv"))
            if (batch/"spatial.npz").exists():
                with np.load(batch/"spatial.npz") as source:
                    spatial_parts.append({key: source[key] for key in source.files})
        assert len(records) == len({r["id"] for r in records}) == 1000
        frame = pd.DataFrame(records)
        cohorts.append(dict(task=task, inputs=len(frame), confirmation_new=int(frame.split.eq("confirmation_new").sum()),
                            correct=int(frame.correct.eq(True).sum()), width=protocol["width"], steps=protocol["steps"],
                            parsed_identifiers=int(frame.identifier_status.eq("ok").sum()),
                            checkpoint_sha256=protocol["checkpoint_sha256"]))
        assert errors and max(r["max_absolute_error"] for r in errors) < 5e-7
        checks[task] = dict(count=1000, checks=len(errors),
                            online_vs_dense_max_error=max(r["max_absolute_error"] for r in errors))
        if spatial_parts:
            joined = {key: np.concatenate([p[key] for p in spatial_parts]) for key in spatial_parts[0]}
            np.savez_compressed(args.output/(task+"_spatial.npz"), **joined)
            for point in sorted(set(joined["points"])):
                for metric in sorted(set(joined["metrics"])):
                    for split in ["all", "replication", "confirmation_new"]:
                        keep = (joined["points"] == point) & (joined["metrics"] == metric)
                        if split != "all":
                            keep &= joined["splits"] == split
                        values = joined["means"][keep]
                        finite = np.isfinite(values)
                        counts = finite.sum(0)
                        means = np.divide(np.where(finite, values, 0).sum(0), counts,
                                          out=np.full((17, 17), np.nan), where=counts > 0)
                        for rr, cc in np.argwhere(counts > 0):
                            offset_rows.append(dict(task=task, point=point, metric=metric, split=split,
                                dr=int(rr-8), dc=int(cc-8), mean=means[rr, cc], count=int(counts[rr, cc])))
    all_data = pd.concat(frames, ignore_index=True)
    all_data = pd.concat([all_data, all_data.assign(split="all")], ignore_index=True)
    all_data.to_csv(args.output/"structural_by_problem.csv", index=False)
    summary, primary = summarize_structure(all_data)
    summary.to_csv(args.output/"structural_summary.csv", index=False)
    primary.to_csv(args.output/"primary_contrasts.csv", index=False)
    pd.DataFrame(offset_rows).to_csv(args.output/"spatial_summary.csv", index=False)
    pd.DataFrame(cohorts).to_csv(args.output/"cohorts.csv", index=False)
    checks["scope"] = "Exact coordinates, no random projection; primary middle block; new confirmation excludes original 128 inputs"
    (args.output/"checks.json").write_text(json.dumps(checks, indent=2)+"\n")
    print(primary.to_string(index=False))
    print("FULL_WIDTH_ANALYSIS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
