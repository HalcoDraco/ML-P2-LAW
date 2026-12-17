"""Report figures and tables for accuracy after prompt edits with state kept or reset."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import seaborn as sns

from law_refinement.interpretability import DATA_DIR, LATEX, RESULTS_DIR
from law_refinement.interpretability.analysis import choose
from law_refinement.interpretability.formatting import tex_interval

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
TABLES = RESULTS_DIR / "tables"
FIGURES = RESULTS_DIR / "figures"


def observations(contrasts, write=True):
    records, comparisons = [], []
    for task, edits in EDITS.items():
        accuracy = pd.read_csv(DATA_DIR / "revisions" / task / "accuracy.csv")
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
    if write:
        accuracy.to_csv(TABLES / "revision_accuracy_grid.csv", index=False)
        comparisons.to_csv(TABLES / "revision_comparisons.csv", index=False)
    return accuracy, comparisons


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


def revision_effect_figure(comparisons):
    """Plot the paired gains and their intervals for the two GSM-Plus edits."""
    blue, red, ink = "#146C8C", "#A3444C", "#223144"
    with plt.rc_context():
        plt.rcdefaults()
        plt.rcParams.update({
            "font.family": "DejaVu Sans", "font.size": 8,
            "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": ink,
            "axes.linewidth": 0.65, "xtick.color": ink, "ytick.color": ink,
            "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        })
        fig, ax = plt.subplots(figsize=(3.3, 2.15), layout="constrained")
        edits = [("numbers", "Number change", blue, "o", 9),
                 ("paraphrase", "Same-answer rewording", red, "s", -12)]
        for kind, label, color, marker, label_offset in edits:
            rows = comparisons[(comparisons.task == "math") & (comparisons.kind == kind)].sort_values("budget")
            ax.fill_between(rows.budget, rows.low, rows.high, color=color, alpha=0.14, linewidth=0)
            ax.plot(rows.budget, rows.gain, color=color, marker=marker, markersize=3.8, linewidth=1.35)
            anchor = choose(rows, budget=16)
            ax.annotate(label, xy=(anchor.budget, anchor.gain), xytext=(7, label_offset),
                        textcoords="offset points", color=color, fontsize=7.5)
        ax.axhline(0, color=ink, linewidth=0.7, linestyle=(0, (3, 3)), alpha=0.65)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
        ax.minorticks_off()
        ax.set(xlabel="Additional passes", ylabel="Gain from reusing state (pp)",
               ylim=(-50, 45), xlim=(7.25, 72))
        fig.savefig(FIGURES / "revision_effect.pdf")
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
    (LATEX / "revision_full_table.tex").write_text("\n".join(lines) + "\n")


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
    (LATEX / "math_budget_table.tex").write_text("\n".join(lines) + "\n")


def build(contrasts):
    accuracy, comparisons = observations(contrasts)
    main_revision_figure(accuracy)
    revision_effect_figure(comparisons)
    comparison_table(comparisons)
    math_budget_table(comparisons)
