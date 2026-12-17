"""Draw the shortest-path schematic and paired gains in the Maze appendix."""

import argparse
import csv
from pathlib import Path

import matplotlib

from law_refinement.paths import RESULTS


RESULT_DIR = RESULTS / "training" / "post_training"
INPUT = RESULT_DIR / "maze_test_5000.csv"
BLUE = "#146C8C"
RED = "#A3444C"
INK = "#223144"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.65,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def draw_objectives(plt, source, destination):
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    fig, ax = plt.subplots(figsize=(3.3, 1.86), layout="constrained")
    for variant, label, color, marker, offset in (
        ("nearest", "Closest valid path", BLUE, "o", -0.10),
        ("semantic", "All valid paths", RED, "s", 0.10),
    ):
        values = sorted(
            (row for row in rows if row["variant"] == variant), key=lambda row: int(row["nfe"])
        )
        budgets = [int(row["nfe"]) for row in values]
        if budgets != [4, 16, 128]:
            raise ValueError(f"Expected paired gains at 4, 16 and 128 passes for {variant}, got {budgets}")
        means = [float(row["reference_delta_pp"]) for row in values]
        lower = [mean - float(row["reference_ci_low"]) for row, mean in zip(values, means, strict=True)]
        upper = [float(row["reference_ci_high"]) - mean for row, mean in zip(values, means, strict=True)]
        ax.errorbar(
            [index + offset for index in range(len(budgets))], means, yerr=[lower, upper],
            label=label, color=color, fmt=marker, elinewidth=0.9, markersize=3.9, capsize=2.2,
        )
    ax.axhline(0, linewidth=0.7, color=INK, alpha=0.65, linestyle=(0, (3, 3)))
    ax.set_xticks([0, 1, 2], ["4", "16", "128"])
    ax.set(xlabel="Model passes", ylabel="Accuracy gain (pp)", xlim=(-0.42, 2.42), ylim=(-0.15, 3.75))
    ax.legend(loc="upper center", frameon=False, ncols=2, handletextpad=0.4, columnspacing=1.05)
    fig.savefig(destination)
    plt.close(fig)


def draw_paths(plt, destination):
    from matplotlib.patches import Rectangle

    panels = (
        ("Draft", "One gap", BLUE, 0, {(3, 0)}),
        ("Annotation", "13 edits", "#CA6534", 4, set()),
        ("Closest path", "1 edit", "#008071", 0, set()),
    )
    fig, axes = plt.subplots(1, 3, figsize=(3.28, 1.18))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.83, bottom=0.188, wspace=0.10)
    for ax, (title, subtitle, color, path_y, gaps) in zip(axes, panels, strict=True):
        ax.set(xlim=(-0.5, 6.5), ylim=(-0.5, 4.5), aspect="equal")
        ax.axis("off")
        path = {(x, path_y) for x in range(1, 6)}
        path.update((x, y) for x in (1, 5) for y in range(min(2, path_y), max(2, path_y) + 1))
        path.difference_update(gaps)
        for x in range(7):
            for y in range(5):
                wall = (2 <= x <= 4 and 1 <= y <= 3) or (x in (0, 6) and y != 2)
                fill = color if (x, y) in path else ("#26384A" if wall else "#E1EBF1")
                ax.add_patch(Rectangle((x - 0.48, y - 0.48), 0.96, 0.96, color=fill, lw=0))
        for x, label in ((0, "S"), (6, "G")):
            ax.text(x, 2, label, ha="center", va="center", fontsize=7)
        ax.set_title(title, fontsize=7.9, pad=3)
        ax.text(3, -0.93, subtitle, ha="center", va="top", color=color, fontsize=7.4)
    fig.savefig(destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT, help="CSV with the matched gains and intervals")
    parser.add_argument("--output", type=Path, default=RESULT_DIR / "figures", help="PDF output directory")
    args = parser.parse_args()

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(STYLE):
        draw_objectives(plt, args.input, args.output / "maze_objectives.pdf")
        draw_paths(plt, args.output / "paths.pdf")


if __name__ == "__main__":
    main()
