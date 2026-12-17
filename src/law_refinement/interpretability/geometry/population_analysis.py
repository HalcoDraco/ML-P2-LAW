"""Population PCA and problem-bootstrap sensitivity from balanced final-pass samples."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch


def dimensions(eigenvalues):
    total = eigenvalues.sum()
    if total <= 1.e-20:
        return 0, 0.
    count = int((eigenvalues.cumsum(0) < .9*total).sum())+1
    ratio = float(total.square()/eigenvalues.square().sum())
    return count, ratio


def pca(values):
    centered = values-values.mean(0)
    covariance = centered.T @ centered / len(centered)
    eigenvalues, axes = torch.linalg.eigh(covariance)
    return eigenvalues.flip(0).clamp_min(0), axes.flip(1), centered


def fixed_axis_ranges(scores, weights):
    # Each problem contributes the same number of positions and one bootstrap weight.
    n, k, width = scores.shape
    means, squares = scores.mean(1), scores.square().mean(1)
    ranks, max_error = [], 0.
    for start in range(0, len(weights), 250):
        w = weights[start:start+250]
        variance = ((w @ squares)/n - ((w @ means)/n).square()).clamp_min(0)
        cumulative = variance.cumsum(1)
        rank = 1+(cumulative < .9*cumulative[:, -1, None]).sum(1)
        rank = torch.where(cumulative[:, -1] <= 1.e-20, 0, rank)
        ranks.extend(rank.cpu().tolist())
        if start == 0:
            for j in range(8):
                indices = torch.repeat_interleave(torch.arange(n, device=scores.device), w[j].long())
                dense = scores[indices].reshape(-1, width)
                direct = (dense-dense.mean(0)).square().mean(0)
                error = float((direct/direct.sum().clamp_min(1.e-30)
                               - variance[j]/variance[j].sum().clamp_min(1.e-30)).abs().max())
                max_error = max(max_error, error)
                assert error < 1.e-10, error
    return np.quantile(ranks, [.025, .975]), max_error


def main():
    from law_refinement.interpretability.runtime import atomic_json, fingerprint
    from law_refinement.interpretability.geometry.extract_core import write_csv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--replicates", type=int, default=5000)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    protocol = json.loads((args.input/"protocol.json").read_text())
    assert json.loads((args.input/"done.json").read_text())["completed"] == protocol["count"]
    scratch = Path(protocol["scratch"])
    arrays, records, hashes = [], [], {}
    for marker in sorted(scratch.glob("batch_*.json")):
        info = json.loads(marker.read_text())
        path = marker.with_suffix(".npz")
        assert fingerprint(path) == info["sha256"], path
        hashes[path.name] = info["sha256"]
        records.extend(info["records"])
        with np.load(path, allow_pickle=False) as data:
            arrays.append(data["vectors"])
    values = np.concatenate(arrays)
    del arrays
    n, points, k, width = values.shape
    assert (n, points, k, width) == (protocol["count"], len(protocol["points"]),
                                    protocol["positions_per_problem"], protocol["width"])
    assert len({r["id"] for r in records}) == n
    assert all(len(set(r["positions"])) == k for r in records)
    rng = np.random.default_rng(20261210)
    weights = torch.as_tensor(rng.multinomial(n, np.full(n, 1/n), size=args.replicates),
                              device=args.device, dtype=torch.float64)
    results, ranges, sensitivity, spectra = [], [], [], {}
    cpu_checks, max_error = 0, 0.
    started = time.monotonic()
    for index, point in enumerate(protocol["points"]):
        x = torch.as_tensor(np.ascontiguousarray(values[:, index]), device=args.device, dtype=torch.float64)
        for normalization in ["raw", "unit_norm"]:
            y = x if normalization == "raw" else x/x.norm(dim=-1, keepdim=True).clamp_min(1.e-12)
            eigenvalues, axes, centered = pca(y.reshape(-1, width))
            rank, ratio = dimensions(eigenvalues)
            results.append(dict(task=protocol["task"], point=point, normalization=normalization,
                                n_rows=n*k, n_problems=n, participation_ratio=ratio, d90=rank))
            spectra[point+"_"+normalization] = eigenvalues.cpu().numpy()
            if normalization == "raw":
                scores = (centered @ axes).reshape(n, k, width)
                (low, high), error = fixed_axis_ranges(scores, weights)
                max_error = max(max_error, error)
                ranges.append(dict(task=protocol["task"], point=point, d90=rank,
                                   low=low, high=high, n_rows=n*k, n_problems=n, replicates=args.replicates))
                for count in [128, 256, 512, n]:
                    if count > n:
                        continue
                    eig, _, _ = pca(y[:count].reshape(-1, width)) if count != n else (eigenvalues, None, None)
                    d90, pr = dimensions(eig)
                    sensitivity.append(dict(task=protocol["task"], point=point, n_problems=count,
                                            n_rows=count*k, d90=d90, participation_ratio=pr))
                if point in [protocol["points"][len(protocol["points"])//2], "outgoing_carry"]:
                    covariance = (centered.T @ centered / len(centered)).cpu().numpy()
                    direct = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0)
                    np.testing.assert_allclose(direct, eigenvalues.cpu().numpy(), atol=1.e-10, rtol=1.e-7)
                    cpu_checks += 1
        print(json.dumps(dict(event="dimension_analyzed", task=protocol["task"], point=point,
                              d90=results[-2]["d90"], elapsed_seconds=time.monotonic()-started)), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/"population_representation_dimensions.csv", results)
    write_csv(args.output/"population_dimension_bands.csv", ranges)
    write_csv(args.output/"sample_size_sensitivity.csv", sensitivity)
    np.savez_compressed(args.output/"spectra.npz", **spectra)
    atomic_json(args.output/"sample.json", dict(protocol=protocol, records=records,
                input_shards=hashes, total_positions=n*k, min_eligible=min(r["eligible_positions"] for r in records)))
    atomic_json(args.output/"checks.json", dict(inputs=n, positions_per_input=k, rows=n*k,
                reference_decodes_verified=n, bootstrap_dense_checks=8*points,
                bootstrap_max_error=max_error, numpy_spectrum_checks=cpu_checks,
                analysis_sha256=fingerprint(__file__), elapsed_seconds=time.monotonic()-started,
                bootstrap="5000 problem bootstrap replicates along fixed original PCA axes",
                range_interpretation="Conditional sensitivity ranges, not population-rank confidence intervals"))
    print("POPULATION_DIMENSIONS_COMPLETE", protocol["task"], flush=True)


if __name__ == "__main__":
    main()
