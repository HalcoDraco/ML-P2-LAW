"""Paper assets from bundled observations; no schematic spatial masks."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import seaborn as sns

from BAIGES.interpretability import HERE
from BAIGES.interpretability.analysis import choose
from BAIGES.interpretability.formatting import tex_interval
from BAIGES.interpretability.geometry.full_width_analysis import interval
from BAIGES.interpretability.population import balanced_available, load_population, write_scaling_tables

TABLES = HERE / "results/tables"
FIGURES = HERE / "results/figures"
PAPER = HERE / "paper"
FULL = HERE / "data/geometry_full_width"
LABELS = {"math": "Math", "sudoku": "Sudoku", "maze": "Maze"}


def read(name):
    return pd.read_csv(TABLES / (name + ".csv"))


def structural_summary():
    """Recalculate the full-width replacement study's problem-level intervals."""
    frame = pd.read_csv(FULL / "structural_by_problem.csv", low_memory=False)
    keys = ["task", "point", "source", "metric", "relation", "split"]
    rows = []
    for group_key, group in frame.groupby(keys):
        values = group.effect.dropna().to_numpy()
        if not len(values):
            continue
        low, high = interval(values)
        rows.append(dict(zip(keys, group_key), n=len(values), mean=values.mean(),
                         ci_low=low, ci_high=high, matched_pairs=group.matched_pairs.sum()))
    result = pd.DataFrame(rows)
    result.to_csv(TABLES / "structural_summary.csv", index=False)
    return result


def main_figure():
    # Every square comes from observed mean displacement cosines at that offset.
    offsets = pd.read_csv(FULL / "spatial_summary.csv")
    offsets = offsets[(offsets.point == "block_04") & (offsets.metric == "vector_fluctuation") & (offsets.split == "all")]
    offsets.to_csv(TABLES / "spatial_offset_summary.csv", index=False)
    fig = plt.figure(figsize=(7.1, 2.06))
    grid = fig.add_gridspec(1, 4, width_ratios=[2.02, .046, .55, 2.07],
                           left=.055, right=.98, bottom=.23, top=.80, wspace=.18)
    maps = grid[0, 0].subgridspec(1, 2, wspace=.055)
    norm = Normalize(vmin=-.075, vmax=.30)
    assert offsets["mean"].between(norm.vmin, norm.vmax).all()
    cmap = sns.color_palette("Blues", as_cmap=True).copy()
    cmap.set_bad("white")
    for index, task in enumerate(["sudoku", "maze"]):
        ax = fig.add_subplot(maps[0, index])
        rows = offsets[offsets.task == task]
        matrix = rows.pivot(index="dr", columns="dc", values="mean").reindex(
            index=range(-8, 9), columns=range(-8, 9)).to_numpy()
        assert np.isnan(matrix[8, 8]), "Self-pairs must remain excluded"
        mesh = ax.pcolormesh(np.arange(-8.5, 9.5), np.arange(-8.5, 9.5),
                             matrix, cmap=cmap, norm=norm, rasterized=False)
        ax.set_aspect("equal")
        ax.set_xticks([-8, 0, 8])
        ax.set_yticks([-8, 0, 8])
        ax.set_xlabel("Column offset", labelpad=4)
        ax.set_ylabel("Row offset" if index == 0 else "", labelpad=4)
        if index:
            ax.tick_params(axis="y", which="both", left=False, right=False, labelleft=False)
        ax.text(0, 1.07, f"({chr(97 + index)})", transform=ax.transAxes,
                fontweight="bold", va="bottom")
        ax.text(.5, 1.07, LABELS[task], transform=ax.transAxes, ha="center", va="bottom", fontsize=9)
        ax.tick_params(length=2, pad=2)
    color_ax = fig.add_subplot(grid[0, 1])
    colorbar = fig.colorbar(mesh, cax=color_ax, ticks=[-.05, 0, .15, .30])
    colorbar.ax.tick_params(length=2, pad=2, labelsize=7)
    colorbar.outline.set_visible(False)
    colorbar.ax.set_ylabel("Update similarity", fontsize=7.8, labelpad=4)

    ax = fig.add_subplot(grid[0, 3])
    dimension_axis(ax)
    ax.text(0, 1.07, "(c)", transform=ax.transAxes, fontweight="bold", va="bottom")
    FIGURES.mkdir(parents=True, exist_ok=True)
    for extension, kwargs in [("pdf", {}), ("png", {"dpi": 250})]:
        fig.savefig(FIGURES / ("latent_geometry." + extension), **kwargs)
    plt.close(fig)


def dimension_axis(ax):
    frame, bands = load_population()
    styles = [("math", "TinyGSM", "#34688E", "o"),
              ("sudoku", "Sudoku", "#4C956C", "s"),
              ("maze", "Maze", "#C56A65", "^")]
    for task, label, color, marker in styles:
        group = frame[(frame.task == task) & (frame.normalization == "raw")]
        blocks = group[group.point.str.startswith("block_")].sort_values("point")
        depth = len(blocks)
        points = [choose(group, point="input").d90, *blocks.d90.tolist()]
        positions = np.arange(depth + 1) / depth
        uncertainty = [choose(bands, task=task, point=p) for p in ["input", *blocks.point]]
        ax.fill_between(positions, [r.low for r in uncertainty], [r.high for r in uncertainty],
                        color=color, alpha=.40, lw=0)
        ax.plot(positions, points, color=color, lw=1.45, marker=marker, ms=3.5,
                markeredgecolor="white", markeredgewidth=.45,
                markevery=[0, depth // 2, depth], label=label)
        state = choose(group, point="outgoing_carry").d90
        limits = choose(bands, task=task, point="outgoing_carry")
        ax.plot([1, 1.25], [points[-1], state], color=color, lw=1.05, ls=(0, (2.5, 2)))
        ax.errorbar(1.25, state, yerr=[[state-limits.low], [limits.high-state]],
                    fmt=marker, color=color, ms=4, capsize=2.5, lw=1.1,
                    markeredgecolor="white", markeredgewidth=.45)
    ax.set_xticks([0, .5, 1, 1.25], ["Input", "Middle", "Last", "Next\nstate"])
    maximum = float(bands.high.max())
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, integer=True))
    ax.set_ylim(-.025*maximum, 1.08*maximum)
    ax.set_xlim(-.025, 1.31)
    ax.set_ylabel(r"Effective dimension $d_{90}$", labelpad=4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False, axis="both")
    ax.tick_params(length=2, pad=2, labelsize=7.5, left=True)
    ax.legend(loc="lower center", bbox_to_anchor=(.56, 1.045), ncol=3,
              frameon=False, fontsize=8, handlelength=1.25, columnspacing=1.0)


def dimension_figure():
    fig, ax = plt.subplots(figsize=(3.55, 1.85))
    fig.subplots_adjust(left=.13, right=.98, bottom=.25, top=.79)
    dimension_axis(ax)
    for extension, kwargs in [("pdf", {}), ("png", {"dpi": 250})]:
        fig.savefig(FIGURES / ("effective_dimension." + extension), **kwargs)
    plt.close(fig)
    population, _ = load_population()
    population.to_csv(TABLES / "population_dimensions.csv", index=False)


def supporting_tables():
    temporal = pd.read_csv(HERE / "data/geometry/dimension_summary.csv")
    alignment = pd.read_csv(HERE / "data/geometry/clock_alignment_by_problem.csv")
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


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    write_scaling_tables()
    sns.set_theme(context="paper", style="ticks", font="DejaVu Sans")
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "font.size": 8, "axes.labelsize": 8.1, "axes.linewidth": .55, "axes.edgecolor": "black",
                         "axes.labelcolor": "black", "text.color": "black",
                         "xtick.color": "black", "ytick.color": "black",
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})
    contrasts = read("contrasts")
    clocks = contrasts[(contrasts.kind == "unrelated") & (contrasts.budget == 64) &
                       (contrasts.comparison == "restart_minus_hold_reuse")]
    clocks = clocks.set_index("task").loc[["math", "sudoku", "maze"]].reset_index()
    clocks.to_csv(TABLES / "main_clock_effects.csv", index=False)
    clock_rows = []
    for row in clocks.itertuples():
        clock_rows.append(f"{LABELS[row.task]} & ${row.b_correct/5:.1f} \\to \\mathbf{{{row.a_correct/5:.1f}}}$ & "
                          + tex_interval(row.effect_pp, row.low_pp, row.high_pp) + " " + chr(92) * 2)
    header = (r"\begin{tabular}{@{}lrr@{}}" + "\n" + r"\toprule" + "\n"
              + r"Task & Clock held $\to$ restarted & Gain [95\% CI]" + chr(92) * 2 + "\n"
              + r"\midrule" + "\n")
    (PAPER / "clock_table.tex").write_text(header + "\n".join(clock_rows) + "\n"
                                         + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
    main_figure()
    dimension_figure()
    supporting_tables()
    structure = structural_summary()
    from BAIGES.interpretability.support_assets import build as support_assets
    support_assets(structure)
    from BAIGES.interpretability.revision_assets import build as revision_assets
    revision_assets(contrasts)
    effects = {}
    for key, task, relation in [
        ("Row", "sudoku", "row_exact_distance_token_pair"),
        ("Maze", "maze", "direct_vs_detour_exact_token_pair"),
    ]:
        row = choose(structure, task=task, source="full_width", point="block_04", metric="vector_fluctuation",
                     relation=relation, split="confirmation_new")
        effects[key] = row

    lines = []
    def macro(name, value):
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    for name, row in effects.items():
        precision = 3 if name == "Row" else 4
        macro(name + "Effect", f"{row['mean']:+.{precision}f}")
        macro(name + "Interval", f"[{row.ci_low:.{precision}f}, {row.ci_high:.{precision}f}]")
    last_row = choose(structure, task="sudoku", point="block_08", source="full_width", metric="vector_fluctuation",
                      relation="row_exact_distance_token_pair", split="confirmation_new")
    macro("RowLast", f"{last_row['mean']:+.3f}")
    math_last = choose(structure, task="math", point="block_12", source="full_width", metric="vector_fluctuation",
                       relation="same_identifier_exact_token_pair", split="confirmation_new")
    macro("IdentifierLast", f"{math_last['mean']:+.3f}")
    macro("SpatialInputs", "1,000")
    macro("StructuralConfirmationInputs", "872")
    population, _ = load_population()
    for task, prefix, middle in [("math", "Math", "block_06"),
                                 ("sudoku", "Sudoku", "block_04"),
                                 ("maze", "Maze", "block_04")]:
        for suffix, point in [("InputDim", "input"), ("MiddleDim", middle), ("CarryDim", "outgoing_carry")]:
            value = choose(population, task=task, point=point, normalization="raw").d90
            macro(prefix + suffix, str(int(value)))
        blocks = population[(population.task == task) & (population.normalization == "raw") &
                            population.point.str.startswith("block_")]
        macro(prefix + "PeakDim", str(int(blocks.d90.max())))
        macro(prefix + "MinDim", str(int(blocks.d90.min())))
    for row in clocks.itertuples():
        prefix = {"math": "Math", "sudoku": "Sudoku", "maze": "Maze"}[row.task]
        macro(prefix + "ClockGain", f"{row.effect_pp:.1f}")
        macro(prefix + "ClockInterval", f"[{row.low_pp:.1f}, {row.high_pp:.1f}]")

    data = []
    for kind, budget in [("numbers", 8), ("paraphrase", 64), ("unrelated", 64)]:
        row = choose(contrasts, task="math", kind=kind, budget=budget,
                     comparison="reuse_minus_fresh", clock="restart")
        assert row.holm_p < .05
        data.append(dict(edit=kind, passes=budget, reuse_accuracy=row.a_correct/5,
                         fresh_accuracy=row.b_correct/5, gain_pp=row.effect_pp,
                         low_pp=row.low_pp, high_pp=row.high_pp))
    pd.DataFrame(data).to_csv(TABLES / "main_reuse_effects.csv", index=False)
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")

    # Keep numerical audit data beside the assets, including absolute accuracies.
    audit = dict(figure="latent_geometry", spatial_pairs="all offsets, not a selected central token",
                 normalization=dict(min=-.075, max=.30, palette="Blues", shared_scale=True),
                 sources=["data/geometry_full_width/spatial_summary.csv",
                          "data/population_dimensions" if balanced_available() else "data/geometry/population_representation_dimensions.csv"],
                 chart_titles=False, coordinate_projection=None,
                 confidence="1000 inputs per spatial map; 872 new confirmation inputs; dimension bands are fixed-axis problem-bootstrap sensitivity ranges, not population-rank confidence intervals")
    (FIGURES / "provenance.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
