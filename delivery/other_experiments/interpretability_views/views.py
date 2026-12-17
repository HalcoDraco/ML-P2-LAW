"""Other views of the two interpretability experiments: the math budget curves, Figure A2(c) alone, an offline explorer.

Run from the repository root: `python other_experiments/interpretability_views/views.py` (CPU, seconds).
It reads the evidence in data/interpretability/ and the tables of `python -m law_refinement.interpretability.run assets`.
"""
import json

import matplotlib.pyplot as plt
import pandas as pd

from law_refinement.interpretability.figures import dimension_axis, read, style
from law_refinement.interpretability.revision_assets import EDITS, TASKS, observations
from law_refinement.paths import ROOT

HERE = ROOT / "other_experiments" / "interpretability_views"
FIGURES = HERE / "results" / "figures"


def math_figure(accuracy):
    blue, coral = "#315E86", "#BC6258"
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.985, top=.82, bottom=.13, hspace=.50, wspace=.22)
    edits = [("numbers", "Change numbers"), ("operation", "Add an operation"),
             ("paraphrase", "Reword the question"), ("unrelated", "Use a different problem")]
    for ax, (kind, label) in zip(axes.flat, edits):
        local = accuracy[(accuracy.task == "math") & (accuracy.kind == kind) &
                         (accuracy.clock == "restart")]
        for arm, name, color, marker, style in [
            ("reuse", "Keep previous state", blue, "o", "-"),
            ("fresh", "Start fresh", coral, "s", (0, (4, 2))),
        ]:
            series = local[local.arm == arm].sort_values("budget")
            x = series.budget.to_numpy()
            ax.fill_between(x, series.low.to_numpy(), series.high.to_numpy(), color=color, alpha=.14, lw=0)
            ax.plot(x, series.accuracy.to_numpy(), color=color, marker=marker, ms=3.6,
                    markeredgecolor="white", markeredgewidth=.55, lw=1.7, ls=style, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
        ax.set_xlim(7, 75)
        ax.set_ylim(-2, 104)
        ax.set_yticks([0, 50, 100])
        ax.grid(axis="y", color="#E7ECF1", lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2, pad=3, labelsize=7.8, labelbottom=True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0, 1.10, label, transform=ax.transAxes, fontsize=8.5, color="#263849")
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy (%)", labelpad=5, fontsize=8.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.53, .995), ncol=2,
               frameon=False, fontsize=8.5, handlelength=2.5, columnspacing=2.5)
    fig.supxlabel("Additional passes", y=.015, fontsize=8.5)
    for extension, kwargs in [("pdf", {}), ("png", {"dpi": 300})]:
        fig.savefig(FIGURES / ("math_revision_budgets." + extension), **kwargs)
    plt.close(fig)


def dimension_figure():
    """Figure A2(c) on its own: d90 by layer of the final pass."""
    fig, ax = plt.subplots(figsize=(3.55, 1.85))
    fig.subplots_adjust(left=.13, right=.98, bottom=.25, top=.79)
    dimension_axis(ax)
    for extension, kwargs in [("pdf", {}), ("png", {"dpi": 250})]:
        fig.savefig(FIGURES / ("effective_dimension." + extension), **kwargs)
    plt.close(fig)


def interactive(accuracy, comparisons):
    from plotly.offline import get_plotlyjs
    template = (HERE / "explorer.html").read_text()
    payload = dict(accuracy=accuracy.to_dict("records"), comparisons=comparisons.to_dict("records"),
                   edits=EDITS, tasks=TASKS)
    output = template.replace("__PLOTLY_JS__", get_plotlyjs()).replace(
        "__REVISION_DATA__", json.dumps(payload, allow_nan=False).replace("</", "<\\/"))
    (FIGURES / "revision_explorer.html").write_text(output)


def check():
    """The explorer embeds the whole accuracy grid and every comparison (moved from validate.py)."""
    explorer = (FIGURES / "revision_explorer.html").read_text()
    payload = explorer.split('<script id="revision-data" type="application/json">', 1)[1].split('</script>', 1)[0]
    embedded = json.loads(payload)
    assert len(embedded["accuracy"]) == 208 and len(embedded["comparisons"]) == 52
    assert "__PLOTLY_JS__" not in explorer and "__REVISION_DATA__" not in explorer


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    style()
    accuracy, comparisons = observations(read("contrasts"), write=False)
    math_figure(accuracy)
    dimension_figure()
    interactive(accuracy, comparisons)
    check()


if __name__ == "__main__":
    main()
