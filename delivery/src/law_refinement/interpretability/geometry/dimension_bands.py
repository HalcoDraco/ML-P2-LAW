"""Conditional resampling sensitivity of dimension along fixed empirical PCA axes.

This is not a confidence interval for refitted population PCA rank. Refit bootstrap
duplicates clusters, which can strongly reduce sample rank. We instead keep each
readout's original ordered axes and bootstrap whole problems when measuring the
variance explained along those axes. No model inference is needed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def measure(path, replicates=5000):
    with np.load(path, allow_pickle=False) as data:
        vectors = data["vectors"]
        ids, inverse = np.unique(data["ids"], return_inverse=True)
        points = data["points"].tolist()
    groups, counts = len(ids), np.bincount(inverse)
    rng = np.random.default_rng(20261209)
    weights = rng.multinomial(groups, np.full(groups, 1 / groups), size=replicates)
    sample_sizes = weights @ counts
    rows = []
    for index, point in enumerate(points):
        values = vectors[:, index].astype(np.float64)
        values -= values.mean(0)
        eigenvalues, axes = np.linalg.eigh(values @ values.T)
        eigenvalues = np.maximum(eigenvalues[::-1], 0.)
        scores = axes[:, ::-1] * np.sqrt(eigenvalues)[None, :]
        score_sums = np.zeros((groups, len(values)))
        square_sums = np.zeros_like(score_sums)
        np.add.at(score_sums, inverse, scores)
        np.add.at(square_sums, inverse, scores ** 2)
        for w in weights[:8]:
            selected = np.repeat(np.arange(len(values)), w[inverse])
            dense = scores[selected]
            dense_variance = ((dense - dense.mean(0)) ** 2).sum(0)
            grouped = np.maximum(w @ square_sums - (w @ score_sums) ** 2 / len(selected), 0.)
            np.testing.assert_allclose(grouped / grouped.sum(), dense_variance / dense_variance.sum(),
                                       atol=1e-11, rtol=1e-7)
        ranks = []
        for start in range(0, replicates, 250):
            w = weights[start:start + 250]
            # Recenter each resampled population, while retaining the original axes.
            sums = w @ score_sums
            variances = np.maximum(w @ square_sums - sums ** 2 / sample_sizes[start:start + 250, None], 0.)
            cumulative = np.cumsum(variances, axis=1)
            ranks.extend(1 + (cumulative < .9 * cumulative[:, -1, None]).sum(axis=1))
        low, high = np.quantile(ranks, [.025, .975])
        original = int(1 + (np.cumsum(eigenvalues) < .9 * eigenvalues.sum()).sum())
        rows.append(dict(point=point, d90=original, low=low, high=high,
                         n_rows=len(values), n_problems=groups, replicates=replicates))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True,
                        help="Archived TASK_final_layer_cka_inputs.npz files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, files = [], {}
    for task in ["math", "sudoku", "maze"]:
        path = args.inputs / f"{task}_final_layer_cka_inputs.npz"
        files[path.name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
        rows.extend(dict(task=task, **row) for row in measure(path))
        print("FIXED_AXIS_BANDS", task, flush=True)
    pd.DataFrame(rows).to_csv(args.output / "population_dimension_bands.csv", index=False)
    metadata = dict(method="Problem-cluster bootstrap with each readout's original PCA axes held fixed",
                    interpretation="Pointwise 95% resampling ranges, not population-rank confidence intervals",
                    seed=20261209, replicates=5000, normalization="raw",
                    sampling="All sampled positions of a problem share a bootstrap weight; recenter each replicate",
                    axes="Keep the empirical descending PCA order; do not refit or reorder in replicates",
                    dense_checks=8 * len(rows),
                    source_files=files)
    (args.output / "population_dimension_bands.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
