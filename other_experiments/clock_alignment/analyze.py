"""Compare clock timing and plotting resolution in paired grid-task recordings."""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "maze-hard": ("Maze-Hard", 16, 16, 2, 0, (16, 64, 256, 2048)),
    "sudoku-hard": ("Sudoku-Hard", 32, 64, 0, 28, (64, 128, 256, 512)),
}
REPEATS = {"repeat4": "Four passes per clock", "early192": "192 extra passes at high clock"}


def read_run(folder, content_id):
    records = [json.loads(line) for line in (folder / "problems.jsonl").read_text().splitlines()]
    mask = np.array([r["puzzle_tokens"] for r in records]) == content_id
    with np.load(folder / "step0.npz") as prior, np.load(folder / "metrics.npz") as m:
        assert np.all(m["gen_mask"][mask])
        return {
            "folder": folder,
            "meta": json.loads((folder / "meta.json").read_text()),
            "ids": [r["dataset_index"] for r in records],
            "mask": mask,
            "prior": prior["top1_id"],
            "t": m["t"],
            "correct": m["correct_argmax"].astype(bool),
            "top1": m["top1_id"],
            "entropy": m["entropy"].transpose(1, 0, 2)[:, mask].mean(1, dtype=np.float64),
            "tv_prev": m["tv_prev"].transpose(1, 0, 2)[:, mask].mean(1, dtype=np.float64),
            "js_prev": m["js_prev"].transpose(1, 0, 2)[:, mask].mean(1, dtype=np.float64),
        }


def matched_endpoints(run, coarse_t):
    indices = np.flatnonzero(np.r_[np.diff(run["t"]) != 0, True])
    if len(indices) > len(coarse_t):
        indices = indices[::len(indices) // len(coarse_t)]
    np.testing.assert_allclose(run["t"][indices], coarse_t, atol=1e-7, rtol=0)
    return indices


def saved_log_probs(run, indices):
    with np.load(run["folder"] / "topk.npz") as f:
        raw_ids = f["topk_id"][:, indices].transpose(1, 0, 2, 3)[:, run["mask"]]
        raw_values = f["topk_logp"][:, indices].transpose(1, 0, 2, 3)[:, run["mask"]]
    ordered = np.empty(raw_values.shape, dtype=np.float64)
    np.put_along_axis(ordered, raw_ids, raw_values, axis=-1)
    np.testing.assert_allclose(np.exp(ordered).sum(-1), 1, atol=1e-6, rtol=0)
    return ordered


def check_pair(run, baseline):
    assert run["ids"] == baseline["ids"]
    for field in ("checkpoint", "seed", "batch_size", "temperature"):
        assert run["meta"][field] == baseline["meta"][field], field
    for field, default in (("state_update", "law"), ("init", "tokens")):
        assert run["meta"].get(field, default) == baseline["meta"].get(field, default), field
    assert run["meta"]["versions"]["gpu"] == baseline["meta"]["versions"]["gpu"]
    for field in ("prior", "mask"):
        np.testing.assert_array_equal(run[field], baseline[field])
    np.testing.assert_array_equal(run["top1"][:, 0], baseline["top1"][:, 0])


def endpoint_change(run, indices):
    logp = saved_log_probs(run, indices)
    a, b = logp[:-1], logp[1:]
    p, q = np.exp(a), np.exp(b)
    midpoint = np.logaddexp(a, b) - np.log(2)
    tv = 0.5 * np.abs(p - q).sum(-1).mean(-1)
    js = 0.5 * (p * (a - midpoint) + q * (b - midpoint)).sum(-1).mean(-1)
    return tv, np.maximum(js, 0)


def settled_indices(correct):
    return np.where(correct != correct[:, -1:], np.arange(1, correct.shape[1] + 1), 0).max(1)


def compare(task, settings, axes):
    title, count, batch, content_id, landmark, budgets = settings
    root = ROOT / "raw_data" / task
    lab = {
        n: read_run(next(root.glob(f"steps{n}_T1_n{count}_bs{batch}_seed1_20*")), content_id)
        for n in budgets
    }
    extra = {
        key: read_run(root / f"clock_alignment_20261214_{key}", content_id)
        for key in REPEATS if (root / f"clock_alignment_20261214_{key}" / "meta.json").is_file()
    }
    coarse = lab[64]
    clock = coarse["t"]
    fine = lab[256]
    landmark_row = coarse["ids"].index(landmark)
    assert coarse["mask"].any()
    print(f"\n{title} | landmark #{landmark}")
    print("run, pass/t of landmark's stable solution, final argmax total")
    hold_folder = root / "clock_alignment_20261214_hold32"
    all_runs = {**lab, **extra}
    if (hold_folder / "meta.json").is_file():
        hold = read_run(hold_folder, content_id)
        repeated = np.flatnonzero(np.diff(hold["t"]) == 0)
        first = repeated[0]
        np.testing.assert_array_equal(repeated, np.arange(first, first + 32))
        matched_endpoints(hold, clock)
        np.testing.assert_array_equal(hold["top1"][:, :first + 1], coarse["top1"][:, :first + 1])
        all_runs["hold32"] = hold
        first_correct = np.flatnonzero(hold["correct"][landmark_row, first:first + 33])
        print(f"Fixed-clock check at t={hold['t'][first]:.6f}, correct within the hold at",
              first_correct[0] + 1 if first_correct.size else "no pass")
    for key, run in all_runs.items():
        check_pair(run, coarse)
        s = settled_indices(run["correct"])[landmark_row]
        end = run["correct"][:, -1]
        result = f"{s+1}/{run['t'][s]:.6f}" if end[landmark_row] else "ends wrong"
        print(key, result, int(end.sum()))
        if s > 0 and end[landmark_row]:
            print("  changing slots", np.flatnonzero(run["top1"][landmark_row, s] != run["top1"][landmark_row, s-1]).tolist())

    low_tv, low_js = endpoint_change(coarse, np.arange(len(clock)))
    np.testing.assert_allclose(low_tv, coarse["tv_prev"][1:], atol=5e-8, rtol=3e-5)
    np.testing.assert_allclose(low_js, coarse["js_prev"][1:], atol=5e-8, rtol=3e-5)
    fine_on_coarse = matched_endpoints(fine, clock)
    coarse_correct = fine["correct"][:, fine_on_coarse]
    stable = settled_indices(coarse_correct)[landmark_row]
    if coarse_correct[landmark_row, -1]:
        print("256 lab viewed on 64 clock grid, first stable landmark t", clock[stable])
    late_band = (clock[1:] <= 0.75) & (clock[1:] >= 0.25)
    for key, run in {"64 lab": coarse, "256 lab": fine, **extra}.items():
        indices = matched_endpoints(run, clock)
        tv, js = endpoint_change(run, indices)
        print(f"{key}, median matched-clock TV / JS on t in [0.25, 0.75]: "
              f"{np.median(tv[late_band]):.6g} / {np.median(js[late_band]):.6g}")
    fine_adjacent = fine_on_coarse[1:]
    print("256 lab, median *adjacent-pass* TV / JS on the same plotted clocks:",
          np.median(fine["tv_prev"][fine_adjacent][late_band]),
          np.median(fine["js_prev"][fine_adjacent][late_band]))

    if axes is None:
        return
    entropy_ax, tv_ax = axes
    colors = {64: "#a04e16", 256: "#205a98", "repeat4": "#117557", "early192": "#7e4d9e"}
    styles = {64: "-", 256: "-", "repeat4": "--", "early192": ":"}
    labels = {64: "64 lab", 256: "256 lab", **REPEATS}
    for key, run in {64: coarse, 256: fine, **extra}.items():
        indices = matched_endpoints(run, clock)
        values, _ = endpoint_change(run, indices)
        kwargs = {"color": colors[key], "linestyle": styles[key], "linewidth": 1.65}
        tv_ax.plot(1-clock[1:], values, label=labels[key], **kwargs)
        plotted = np.arange(len(run["t"])) if key == 256 else indices
        entropy_ax.plot(1-run["t"][plotted], run["entropy"][plotted], label=labels[key], **kwargs)
        s = settled_indices(run["correct"])[landmark_row]
        if run["correct"][landmark_row, -1]:
            entropy_ax.scatter(1-run["t"][s], run["entropy"][s], s=36, color=colors[key],
                               edgecolors="white", linewidths=.65, zorder=4)
    entropy_ax.plot(1-clock, fine["entropy"][fine_on_coarse], linestyle="none",
                    marker=".", markersize=3, color=colors[256], label="256 lab sampled at 64 clocks")
    entropy_ax.set_title(f"{title} · entropy")
    tv_ax.set_title(f"{title} · TV over the same clock intervals")
    for ax in axes:
        ax.set_xlim(.07, .91)
        ax.set_yscale("log")
        ax.grid(axis="both", linewidth=.5, alpha=.3)
        ax.spines[["right", "top"]].set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="Write the comparison as a vector PDF")
    args = parser.parse_args()
    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
        fig.subplots_adjust(left=.085, right=.99, top=.88, bottom=.233, wspace=.23, hspace=.28)
        fig.suptitle("LAW refinement at matched clock values", x=.085, ha="left", fontsize=15)
    else:
        axes = [None] * len(TASKS)
    for (task, settings), row in zip(TASKS.items(), axes):
        compare(task, settings, row)
    if args.figure:
        axes[0, 0].set_ylabel("Mean entropy (nats)")
        axes[1, 0].set_ylabel("Mean entropy (nats)")
        for ax in axes[-1]:
            ax.set_xlabel("Clock progress 1 − t")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .072),
                   ncol=3, frameon=False, fontsize=8)
        fig.text(.085, .03, "Markers on entropy curves show when maze #0 or Sudoku #28 stays correct. "
                 "Metrics average open or blank cells.", fontsize=8)
        fig.savefig(args.figure)


if __name__ == "__main__":
    main()
