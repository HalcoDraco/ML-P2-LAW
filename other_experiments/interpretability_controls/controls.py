"""Controls of the structure experiment: layer and centering controls, dimension controls, older trajectory measurements.

Run from the repository root: `python other_experiments/interpretability_controls/controls.py` (CPU, seconds).
It reads the evidence in data/interpretability/ (and its own data/) and the tables of
`python -m law_refinement.interpretability.run assets`.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from law_refinement.interpretability import DATA_DIR
from law_refinement.interpretability.analysis import choose
from law_refinement.interpretability.figures import read, style
from law_refinement.interpretability.formatting import tex_interval
from law_refinement.interpretability.geometry.full_width_analysis import support_checks
from law_refinement.interpretability.population import load_population
from law_refinement.interpretability.support_assets import table
from law_refinement.paths import ROOT

HERE = ROOT / "other_experiments" / "interpretability_controls"
OWN_DATA = HERE / "data"
TABLES = HERE / "results" / "tables"
FIGURES = HERE / "results" / "figures"
PAPER = HERE / "results" / "latex"


def supporting_tables():
    temporal = pd.read_csv(OWN_DATA / "dimension_summary.csv")
    alignment = pd.read_csv(OWN_DATA / "clock_alignment_by_problem.csv")
    geometry_records = []
    for task, middle in [("math", "block_06"), ("sudoku", "block_04"), ("maze", "block_04")]:
        rank = choose(temporal, task=task, condition="baseline", point=middle,
                      window="final_half", metric="mean_pr")
        group = alignment[(alignment.task == task) & (alignment.condition == "double_budget") &
                          (alignment.point == middle)]
        paired = group.pivot(index="id", columns="alignment", values="mean_relative_distance")
        a, b = paired.same_pass.to_numpy(), paired.same_clock.to_numpy()
        rng = np.random.default_rng(20261208)
        draws = rng.integers(0, len(a), size=(5000, len(a)))
        low, high = np.quantile(np.median(a[draws], axis=1) / np.median(b[draws], axis=1), [.025, .975])
        gain = np.median(a) / np.median(b)
        geometry_records.append(dict(task=task, n=len(a), temporal_pr=rank['median'],
                                     temporal_low=rank.ci_low, temporal_high=rank.ci_high,
                                     clock_ratio=gain, clock_low=low, clock_high=high))
    pd.DataFrame(geometry_records).to_csv(TABLES / "supporting_geometry.csv", index=False)


def effect(row):
    if not row.n:
        return "---"
    return tex_interval(row['mean'], row.ci_low, row.ci_high, digits=4)


def layer_figure(structure):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.92), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.99, bottom=.35, top=.85, wspace=.18)
    metrics = [("raw_motion", "Raw motion", "#89939b", "s", -.17),
               ("vector_global_removed", "Global mean removed", "#be7835", "^", 0),
               ("vector_fluctuation", "Global + temporal means removed", "#087f8c", "o", .17)]
    for index, (ax, task, relation, label) in enumerate(zip(axes,
        ["sudoku", "maze", "math"],
        ["row_exact_distance_token_pair", "direct_vs_detour_exact_token_pair", "same_identifier_exact_token_pair"],
        ["Sudoku: same row", "Maze: direct route", "TinyGSM: identifier"])):
        middle, last = ("block_06", "block_12") if task == "math" else ("block_04", "block_08")
        ax.axvline(0, color="#a4adb3", lw=.7, zorder=0)
        for metric, name, color, marker, offset in metrics:
            for point, y in [(middle, 1), (last, 0)]:
                row = choose(structure, task=task, point=point, relation=relation,
                             metric=metric, split="confirmation_new", source="full_width")
                ax.errorbar(row['mean'], y+offset,
                            xerr=[[row['mean']-row.ci_low], [row.ci_high-row['mean']]],
                            fmt=marker, ms=3.6, color=color, capsize=2, lw=1,
                            label=name if point == middle and index == 0 else None)
        ax.set_xlim(-.05, .18)
        ax.set_xticks([0, .05, .10, .15])
        ax.set_yticks([1, 0], ["Middle", "Last"])
        ax.set_ylim(-.4, 1.4)
        ax.set_xlabel("Matched cosine excess", labelpad=3)
        ax.tick_params(length=2, pad=2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.text(0, 1.13, f"({chr(97+index)})", transform=ax.transAxes, fontweight="bold", va="bottom")
        ax.text(.52, 1.13, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, -.005), ncol=3,
               frameon=False, fontsize=8, handlelength=1.5, columnspacing=1.4)
    for extension, kwargs in [("pdf", {}), ("png", {"dpi": 250})]:
        fig.savefig(FIGURES/("layer_and_centering_controls."+extension), **kwargs)
    plt.close(fig)


def controls_tables(structure):
    frame = pd.read_csv(DATA_DIR / "geometry_full_width/structural_by_problem.csv", low_memory=False)
    support_checks(frame, TABLES)
    layer_figure(structure)
    rows = []
    for task, relation, task_label, label in [
        ("sudoku", "row_exact_distance_token_pair", r"\textbf{Sudoku}", "Same row"),
        ("sudoku", "box_exact_distance_token_pair", "", "Same box"),
        ("maze", "direct_vs_detour_exact_token_pair", r"\textbf{Maze}", "Direct vs. detour"),
        ("maze", "connected_vs_disconnected_exact_token_pair", "", "Connected vs. disconnected"),
        ("math", "same_identifier_exact_token_pair", r"\textbf{TinyGSM}", "Same identifier"),
    ]:
        middle, last = ("block_06", "block_12") if task == "math" else ("block_04", "block_08")
        a = choose(structure, task=task, relation=relation, point=middle, source="full_width",
                   metric="vector_fluctuation", split="confirmation_new")
        b = choose(structure, task=task, relation=relation, point=last, source="full_width",
                   metric="vector_fluctuation", split="confirmation_new")
        rows.append([task_label, label, str(int(a.n)), effect(a), effect(b)])
    table(PAPER/"structure_controls_table.tex", ["Task", "Relation", "$n$", "Middle block", "Last block"], rows, "llrrr")

    population, bands = load_population()  # noqa: F841 (bands unused here)
    support = pd.read_csv(TABLES/"supporting_geometry.csv")
    rows = []
    for task, middle, label in [("math", "block_06", "TinyGSM"), ("sudoku", "block_04", "Sudoku"), ("maze", "block_04", "Maze")]:
        raw = [int(choose(population, task=task, point=p, normalization="raw").d90) for p in [middle, "outgoing_carry"]]
        unit = [int(choose(population, task=task, point=p, normalization="unit_norm").d90) for p in [middle, "outgoing_carry"]]
        r = choose(support, task=task)
        rows.append([r"\textbf{"+label+"}", f"${raw[0]} \\to \\mathbf{{{raw[1]}}}$", f"${unit[0]} \\to {unit[1]}$",
                     tex_interval(r.temporal_pr, r.temporal_low, r.temporal_high, digits=3, signed=False)])
    table(PAPER/"dimension_controls_table.tex", ["Task", "Raw $d_{90}$", "Unit-norm $d_{90}$", "Late trajectory PR"], rows, "lrrr")



def check():
    """Checks on these controls (moved from validate.py)."""
    support = pd.read_csv(TABLES / "supporting_geometry.csv")
    assert support.n.eq(128).all()
    assert ((support.clock_low < support.clock_ratio) & (support.clock_ratio < support.clock_high)).all()
    changes = pd.read_csv(TABLES / "layer_changes.csv")
    assert choose(changes, task="sudoku").ci_high < 0
    assert choose(changes, task="math").ci_low > 0
    tests = pd.read_csv(TABLES / "centering_layer_tests.csv")
    last_math = choose(tests, task="math", point="block_12", metric="vector_fluctuation",
                       relation="same_identifier_exact_token_pair")
    assert last_math.family_size == 30 and last_math.holm_p < .05


def main():
    for folder in (TABLES, FIGURES, PAPER):
        folder.mkdir(parents=True, exist_ok=True)
    style()
    supporting_tables()
    controls_tables(read("structural_summary"))
    check()


if __name__ == "__main__":
    main()
