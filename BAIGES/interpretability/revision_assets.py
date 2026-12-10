"""Revision curves, a complete comparison table and an offline interactive view."""
import json

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import seaborn as sns

from BAIGES.interpretability import HERE
from BAIGES.interpretability.analysis import choose
from BAIGES.interpretability.formatting import tex_interval

EDITS = {
    "math": [("unchanged", "Unchanged"), ("numbers", "Numbers"),
             ("operation", "Added operation"), ("paraphrase", "Rewording"),
             ("unrelated", "New problem")],
    "sudoku": [("unchanged", "Unchanged"), ("local_clues", "Local clues"),
               ("symmetry", "Digit swap"), ("unrelated", "New puzzle")],
    "maze": [("unchanged", "Unchanged"), ("goal_relocation", "Moved goal"),
             ("path_obstruction", "New obstacle"), ("unrelated", "New maze")],
}
TASKS = {"math": "Math", "sudoku": "Sudoku", "maze": "Maze"}
TABLES = HERE / "results/tables"
FIGURES = HERE / "results/figures"


def observations(contrasts):
    records, comparisons = [], []
    for task, edits in EDITS.items():
        accuracy = pd.read_csv(HERE / "data/revisions" / task / "accuracy.csv")
        accuracy = accuracy[accuracy.subset == "all"]
        assert len(accuracy) == len(edits) * 16 and accuracy.n.eq(500).all()
        for kind, label in edits:
            for budget in [8, 16, 32, 64]:
                row = dict(task=task, task_label=TASKS[task], kind=kind, edit=label, budget=budget)
                for clock in ["restart", "hold"]:
                    for arm in ["reuse", "fresh"]:
                        value = choose(accuracy, kind=kind, clock=clock, arm=arm, budget=budget)
                        row[f"{clock}_{arm}"] = 100 * value.accuracy
                        records.append(dict(task=task, kind=kind, clock=clock, arm=arm,
                                            budget=budget, n=int(value.n), correct=int(value.correct),
                                            accuracy=100 * value.accuracy,
                                            low=100 * value.ci95_low, high=100 * value.ci95_high))
                test = choose(contrasts, task=task, kind=kind, budget=budget,
                              comparison="reuse_minus_fresh", clock="restart")
                row.update(gain=test.effect_pp, low=test.low_pp, high=test.high_pp,
                           holm_p=test.holm_p)
                comparisons.append(row)
    accuracy, comparisons = pd.DataFrame(records), pd.DataFrame(comparisons)
    accuracy.to_csv(TABLES / "revision_accuracy_grid.csv", index=False)
    comparisons.to_csv(TABLES / "revision_comparisons.csv", index=False)
    return accuracy, comparisons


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


def main_revision_figure(accuracy):
    """Exact accuracy readouts in three small matrices with one shared scale."""
    # Five anchors from the accuracy scale in the supplied Jacobo report.
    palette = LinearSegmentedColormap.from_list("jacobo_accuracy", [
        "#E57878", "#F6B890", "#F9EDB7", "#BCE6A5", "#48B16C",
    ])
    fig = plt.figure(figsize=(3.35, 2.28))
    grid = fig.add_gridspec(3, 1, left=.24, right=.98, bottom=.18, top=.90, hspace=.72)
    edits = [("numbers", "Change numbers (GSM-Plus)"),
             ("paraphrase", "Reword, same answer (GSM-Plus)"),
             ("unrelated", "New question (GSM8K)")]
    for index, (kind, label) in enumerate(edits):
        ax = fig.add_subplot(grid[index])
        local = accuracy[(accuracy.task == "math") & (accuracy.kind == kind) &
                         (accuracy.clock == "restart")]
        values = local.pivot(index="arm", columns="budget", values="accuracy").loc[
            ["reuse", "fresh"], [8, 16, 32, 64]]
        sns.heatmap(values, ax=ax, cmap=palette, vmin=0, vmax=100,
                    annot=True, fmt=".1f", annot_kws={"fontsize": 8.3, "color": "black"},
                    cbar=False, linewidths=1.5, linecolor="white",
                    xticklabels=index == 2, yticklabels=["Keep state", "Reset state"])
        ax.set_xlabel("Additional passes" if index == 2 else "", fontsize=8.2, labelpad=4)
        ax.set_ylabel("")
        ax.tick_params(length=0, labelsize=8, pad=4)
        ax.set_yticklabels(["Keep state", "Reset state"], rotation=0)
        ax.text(0, 1.08, label, transform=ax.transAxes, fontsize=8.5, va="bottom")
    for extension, kwargs in [("pdf", {}), ("png", {"dpi": 300})]:
        fig.savefig(FIGURES / ("revision_main." + extension), **kwargs)
    plt.close(fig)


def comparison_table(comparisons):
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}",
             r"\toprule",
             r" & \multicolumn{2}{c}{Clock restarted} & \multicolumn{2}{c}{Clock held} & Kept $-$ reset\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Edit & State kept & State reset & State kept & State reset & Points\\", r"\midrule"]
    for task in TASKS:
        lines.append(r"\multicolumn{6}{@{}l}{\textbf{" + TASKS[task] + r"}}\\[2pt]")
        edits = [e for e in EDITS[task] if e[0] != "unchanged"] + [("unchanged", "No change")]
        for kind, label in edits:
            row = choose(comparisons, task=task, kind=kind, budget=64)
            values = []
            for value, other in [(row.restart_reuse, row.restart_fresh),
                                 (row.restart_fresh, row.restart_reuse)]:
                text = f"{value:.1f}"
                supported = row.holm_p < .05 and kind != "unchanged" and value > other
                values.append(r"\textbf{" + text + "}" if supported else text)
            delta = tex_interval(row.gain, row.low, row.high)
            lines.append(f"{label} & " + " & ".join(values) +
                         f" & {row.hold_reuse:.1f} & {row.hold_fresh:.1f} & {delta} " + chr(92)*2)
        if task != "maze":
            lines.append(r"\addlinespace[3pt]\midrule\addlinespace[3pt]")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (HERE / "paper/revision_full_table.tex").write_text("\n".join(lines) + "\n")


def math_budget_table(comparisons):
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrr@{}}",
             r"\toprule", r"Math edit & 8 passes & 16 passes & 32 passes & 64 passes\\",
             r"\midrule"]
    for kind, label in EDITS["math"]:
        if kind == "unchanged":
            continue
        values = []
        for budget in [8, 16, 32, 64]:
            row = choose(comparisons, task="math", kind=kind, budget=budget)
            values.append(tex_interval(row.gain, row.low, row.high))
        lines.append(label + " & " + " & ".join(values) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (HERE / "paper/math_budget_table.tex").write_text("\n".join(lines) + "\n")


def interactive(accuracy, comparisons):
    from plotly.offline import get_plotlyjs
    template = (HERE / "revision/explorer.html").read_text()
    payload = dict(accuracy=accuracy.to_dict("records"), comparisons=comparisons.to_dict("records"),
                   edits=EDITS, tasks=TASKS)
    output = template.replace("__PLOTLY_JS__", get_plotlyjs()).replace(
        "__REVISION_DATA__", json.dumps(payload, allow_nan=False).replace("</", "<\\/"))
    (FIGURES / "revision_explorer.html").write_text(output)


def build(contrasts):
    accuracy, comparisons = observations(contrasts)
    math_figure(accuracy)
    main_revision_figure(accuracy)
    comparison_table(comparisons)
    math_budget_table(comparisons)
    interactive(accuracy, comparisons)
