"""Recompute paired training comparisons from per-problem correctness."""

import argparse
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest


DRAWS = 200_000
SEED = 20261216
TASK_SIZES = {"sudoku": 2000, "maze": 1000}
CURRICULUM_ARRAYS = {"sudoku": 36588817, "maze": 36588826}
OUTCOMES = Path(__file__).resolve().parent / "results/paired-outcomes.json.gz"


def paired_counts(reference, model):
    if reference.shape != model.shape:
        raise ValueError("Paired outcome vectors must have the same size")
    return np.bincount(2 * reference + model, minlength=4)


def resample(counts, rng):
    # Resampling the four joint outcomes preserves the pairing by problem.
    return rng.multinomial(counts.sum(), counts / counts.sum(), size=DRAWS)


def interval(samples, alpha):
    return (np.quantile(samples, [alpha / 2, 1 - alpha / 2]) * 100).tolist()


def scratch_rows(outcome_file):
    with gzip.open(outcome_file, "rt") as source:
        outcomes = json.load(source)
    rng = np.random.default_rng(SEED)
    rows = []
    for task, grids in outcomes.items():
        for grid, runs in grids.items():
            if grid == "ground_truth_sha256":
                continue
            vectors = {}
            for name, bits in runs.items():
                if set(bits) - {"0", "1"} or len(bits) != TASK_SIZES[task]:
                    raise ValueError(f"Invalid correctness vector for {task}/{grid}/{name}")
                vectors[name] = np.fromiter(map(int, bits), dtype=np.int8)
            for reference, model in combinations(vectors, 2):
                a, b = vectors[reference], vectors[model]
                counts = paired_counts(a, b)
                wins, losses = map(int, counts[1:3])
                samples = resample(counts, rng)
                low, high = interval((samples[:, 1] - samples[:, 2]) / len(a), .05)
                p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
                rows.append(dict(
                    task=task, grid=grid, reference=reference, model=model, n=len(a),
                    ref_correct=int(a.sum()), model_correct=int(b.sum()), wins=wins,
                    losses=losses, delta_pp=round(100 * (wins - losses) / len(a), 10),
                    ci95_low_pp=round(low, 10), ci95_high_pp=round(high, 10), p_exact=p,
                ))
    adjusted = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda item: item["p_exact"])):
        adjusted = min(1.0, max(adjusted, (len(rows) - rank) * row["p_exact"]))
        row["p_holm"] = adjusted
    return rows


def load_lab_results(path, task):
    records = json.loads(path.read_text())["records"]
    field = "correct" if task == "sudoku" else "valid_solution"
    pairs = {}
    for record in records:
        key = record["ground_truth"]
        if key in pairs:
            raise ValueError(f"Duplicate validation problem in {path}")
        value = record[field]
        if value not in (0, 1):
            raise ValueError(f"Invalid correctness value in {path}")
        pairs[key] = int(value)
    if len(pairs) != TASK_SIZES[task]:
        raise ValueError(f"Unexpected number of validation problems in {path}: {len(pairs)}")
    return pairs


def curriculum_rows(root):
    rng = np.random.default_rng(SEED)
    rows = []
    for task, array in CURRICULUM_ARRAYS.items():
        control = load_lab_results(root / f"pilot-36584371/{task}/released-control/results.json", task)
        a = np.array(list(control.values()), dtype=np.int8)
        paths = {
            f"V{variant}": root / f"{task}-v{variant}-seed1-{array}/eval/results.json"
            for variant in range(1, 5)
        }
        paths["Replication"] = root / f"replication-controls-36920064/{task}/results.json"
        low, high = interval(rng.binomial(len(a), a.mean(), DRAWS) / len(a), .05)
        rows.append(dict(task=task, checkpoint="Released", n=len(a), correct=int(a.sum()),
                         accuracy_pct=100 * a.mean(), ci95_low_pct=low, ci95_high_pct=high))
        for model, path in paths.items():
            scores = load_lab_results(path, task)
            if scores.keys() != control.keys():
                raise ValueError(f"Validation problems differ from the {task} control in {path}")
            b = np.array([scores[key] for key in control], dtype=np.int8)
            counts = paired_counts(a, b)
            samples = resample(counts, rng)
            low, high = interval((samples[:, 1] + samples[:, 3]) / len(a), .05)
            difference = (samples[:, 1] - samples[:, 2]) / len(a)
            diff_low, diff_high = interval(difference, .05)
            adjusted_low, adjusted_high = interval(difference, .05 / 10)
            rows.append(dict(
                task=task, checkpoint=model, n=len(b), correct=int(b.sum()),
                accuracy_pct=100 * b.mean(), ci95_low_pct=low, ci95_high_pct=high,
                delta_pp=100 * (int(b.sum()) - int(a.sum())) / len(a),
                paired_low_pp=diff_low, paired_high_pp=diff_high,
                bonferroni_low_pp=adjusted_low, bonferroni_high_pp=adjusted_high,
            ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    scratch = modes.add_parser("scratch", help="Replay the 54 from-scratch comparisons")
    scratch.add_argument("--outcomes", type=Path, default=OUTCOMES)
    curriculum = modes.add_parser("curriculum", help="Replay the curriculum accuracy comparison")
    curriculum.add_argument("results_root", type=Path, help="Path to .cache/pass_curriculum")
    args = parser.parse_args()
    rows = scratch_rows(args.outcomes) if args.mode == "scratch" else curriculum_rows(args.results_root)
    columns = list(dict.fromkeys(column for row in rows for column in row))
    writer = csv.DictWriter(sys.stdout, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
