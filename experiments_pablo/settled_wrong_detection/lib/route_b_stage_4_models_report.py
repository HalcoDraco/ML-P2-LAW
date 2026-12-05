"""The figures of route_b_stage_4_models_report.ipynb, the report of stage 4's per-slot models (Route B).

The notebook calls setup() once, then one public function per figure, in the order below. setup() scores the
sampled block outputs of the 32 first recordings of A: each problem with the saved stage 4 fit of the fold that
held it out (data/route_b_models/), and stops unless every task and horizon reproduces the held-out log-loss,
positive class rate and weight in training.json. It streams the memory-mapped block outputs: about 4.5 min on
one login CPU. The scores are cached, so they are computed once per kernel.
"""

import json
from functools import cache

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import Markdown, display
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter
from sklearn.metrics import (
    auc, average_precision_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve,
)
from torch.nn import functional as F

from .features import SLOT_NAMES, slot_signals
from .hidden_states import HORIZONS, LAYER_NORM_EPS, ROUTE_B_MODELS, RouteB
from .run_recordings import DATA, recordings
from .train_route_b import BATCH_SIZE, METRICS, read_sample, slot_labels, slot_weights


MODELS = DATA / "route_b_models"
TASKS = {"sudoku": "Sudoku", "maze": "Maze", "gsm8k": "GSM8K"}
HORIZON_LABELS = ("1 pass", "4 passes", "16 passes", "Ever")
N_FOLDS = len(ROUTE_B_MODELS) - 1
N_HORIZONS = len(HORIZONS)
STYLE = {
    "figure.dpi": 125, "font.size": 10, "text.color": "#21324a",
    "axes.labelcolor": "#21324a", "axes.titleweight": "bold",
    "axes.edgecolor": "#a6b1bf", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": "#485a70", "ytick.color": "#485a70", "axes.axisbelow": True,
}
# The marker of each operating point, in the ROC and precision–recall curves.
OPERATING_POINT_STYLES = {
    "0.5": {"marker": "o", "s": 29, "color": "#d35429", "label": "0.5 probability threshold"},
    "best": {"marker": "D", "s": 22, "color": "#009e73", "label": "Best threshold (highest F1)"},
}
SUDOKU_CELLS = 10 * np.arange(9)[:, None] + np.arange(9)  # the board's 81 cells among Sudoku's generated slots
SLOT_CMAP = mpl.colormaps["viridis"].with_extremes(bad="#d5dae1")


# Scoring the held-out folds of A.

def setup():
    """Apply the figures' style, then score every task on one CPU thread (about 4.5 min)."""
    mpl.rcParams.update(STYLE)
    torch.set_num_threads(1)
    scores()


@torch.inference_mode()
def recording_predictions(recording, fold_by_problem, model_path, checksum):
    """Score the packed hidden-state samples from one first recording."""
    sample = read_sample(recording)
    n_layers, n_slots, hidden_dim = sample.blocks.shape
    model = RouteB(model_path, n_layers, hidden_dim, recording.N, recording.T, "cpu")
    if model.sha256 != checksum:
        raise ValueError(f"{model_path}: bundle differs from the Stage 4 training manifest")

    with (np.load(recording.first / "metrics.npz", allow_pickle=False) as metrics_file,
          np.load(recording.first / "step0.npz", allow_pickle=False) as step0_file):
        metrics = {key: metrics_file[key] for key in METRICS}
        step0 = {key: step0_file[key] for key in ("top1_id", "js_step1", "tv_step1")}
    lengths = metrics["gen_len"]
    if (not np.array_equal(np.diff(sample.offsets), np.repeat(lengths, sample.passes.shape[1]))
            or not np.array_equal(metrics["gen_mask"], np.arange(lengths.max()) < lengths[:, None])):
        raise ValueError(f"{recording.first}: sampled states and generated slots are misaligned")

    signals = np.empty((n_slots, len(SLOT_NAMES)), dtype=np.float32)
    target = np.empty((n_slots, N_HORIZONS), dtype=bool)
    weight = np.empty(target.shape, dtype=np.float32)
    position = np.empty(n_slots, dtype=np.int16)
    fold = np.empty(n_slots, dtype=np.int64)
    n_passes = sample.passes.shape[1]
    for row, (problem, passes, length) in enumerate(zip(recording.ids, sample.passes, lengths)):
        outcomes, valid = slot_labels(metrics["top1_id"][row, :, :length], passes)
        weights = slot_weights(valid, length)
        for j, s in enumerate(passes):
            start = row * n_passes + j
            slots = slice(sample.offsets[start], sample.offsets[start + 1])
            signals[slots] = slot_signals(metrics, step0, row, s)[:length]
            target[slots] = outcomes[j]
            weight[slots] = weights[j]
            position[slots] = np.arange(length)
            fold[slots] = fold_by_problem[problem]
    del metrics, step0

    # Reuse the recorder's linear projection. Process one block at a time to stream the mmap.
    n_outputs = N_FOLDS * N_HORIZONS
    logits = F.linear(torch.from_numpy(signals), model.signal_weight[:n_outputs], model.bias[:n_outputs])
    for block, projection in zip(sample.blocks, model.hidden_weight):
        for start in range(0, n_slots, BATCH_SIZE):
            slots = slice(start, min(start + BATCH_SIZE, n_slots))
            h = torch.from_numpy(block[slots].astype(np.float32))
            h = F.layer_norm(h, (hidden_dim,), eps=LAYER_NORM_EPS)
            logits[slots] += F.linear(h, projection[:n_outputs])
    held_out = logits.reshape(n_slots, N_FOLDS, N_HORIZONS)[torch.arange(n_slots), torch.from_numpy(fold)]
    return held_out.numpy(), target, weight, position, int(lengths.min())


def score_task(task):
    """One task's held-out results by horizon, and the shortest generated length of its runs."""
    manifest = json.loads((MODELS / "folds.json").read_text())[task]
    fold_by_problem = dict(zip(manifest["problem_ids"], manifest["fold"], strict=True))
    if set(fold_by_problem.values()) != set(range(N_FOLDS)):
        raise ValueError(f"{task}: invalid Stage 4 fold assignments")
    reference = json.loads((MODELS / "training.json").read_text())["tasks"][task]
    bundle = MODELS / reference["bundle"]
    rows = [recording_predictions(r, fold_by_problem, bundle, reference["sha256"])
            for r in recordings() if r.chunk.startswith("A") and r.task == task]
    logits, target, weight, position = (np.concatenate(column) for column in zip(*(row[:4] for row in rows)))
    common_length = min(row[4] for row in rows)
    del rows

    order = np.argsort(position, kind="stable")
    bounds = np.r_[0, np.bincount(position).cumsum()]
    by_horizon = {}
    for i, horizon in enumerate(HORIZONS):
        observed = weight[:, i] > 0
        y, scores, w = target[observed, i], logits[observed, i], weight[observed, i].astype(np.float64)
        fpr, tpr, _ = roc_curve(y, scores, sample_weight=w)
        precision, recall, _ = precision_recall_curve(y, scores, sample_weight=w, drop_intermediate=True)
        positive = np.average(y, weights=w)
        loss = np.average(np.logaddexp(0.0, np.where(y, -scores, scores)), weights=w)
        expected = reference["out_of_fold"]["horizons"][horizon]
        np.testing.assert_allclose([loss, positive, w.sum()],
                                   [expected["log_loss"], expected["positive_rate"], expected["weight"]],
                                   rtol=1e-6, atol=1e-6, err_msg=f"{task}, horizon {horizon}")

        # The threshold with the highest F1. precision_recall_curve takes each distinct score as a
        # threshold, in increasing order; its last point, at recall 0, has none.
        all_precision, all_recall, thresholds = precision_recall_curve(y, scores, sample_weight=w)
        all_f1 = np.divide(2 * all_precision * all_recall, all_precision + all_recall,
                           out=np.zeros_like(all_precision), where=all_precision + all_recall > 0)
        best = thresholds[np.argmax(all_f1[:-1])]

        # By generated slot: the positive class rate wherever a target is observed, and the other
        # metrics only where both classes are, with F1 at the threshold above.
        slot_metrics = {key: np.full(len(bounds) - 1, np.nan)
                        for key in ("slot_positive_rate", "slot_auprc", "slot_f1", "slot_auroc")}
        for slot, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            idx = order[lo:hi]
            idx = idx[observed[idx]]
            if not idx.size:
                continue
            outcomes, slot_scores = target[idx, i], logits[idx, i]
            slot_weight = weight[idx, i].astype(np.float64)
            slot_metrics["slot_positive_rate"][slot] = np.average(outcomes, weights=slot_weight)
            if outcomes.any() and not outcomes.all():
                slot_metrics["slot_auprc"][slot] = average_precision_score(
                    outcomes, slot_scores, sample_weight=slot_weight)
                slot_metrics["slot_f1"][slot] = f1_score(outcomes, slot_scores >= best, sample_weight=slot_weight)
                slot_metrics["slot_auroc"][slot] = roc_auc_score(outcomes, slot_scores, sample_weight=slot_weight)

        # Operating points at a probability of 0.5 (a score of 0) and at the threshold above.
        operating_points = {}
        for name, cut in (("0.5", 0.0), ("best", best)):
            predicted = scores >= cut
            operating_points[name] = {
                "f1": f1_score(y, predicted, sample_weight=w),
                "fpr": np.average(predicted[~y], weights=w[~y]),
                "recall": np.average(predicted[y], weights=w[y]),
                "precision": np.average(y[predicted], weights=w[predicted]),
            }
        by_horizon[horizon] = {
            "f1": operating_points["best"]["f1"],
            "threshold": 1 / (1 + np.exp(-float(best))),  # as a probability
            "operating_points": operating_points,
            "positive_rate": positive,
            "fpr": fpr, "tpr": tpr, "auroc": auc(fpr, tpr),
            "precision": precision, "recall": recall,
            "auprc": average_precision_score(y, scores, sample_weight=w),
            **slot_metrics,
        }
    return by_horizon, common_length


@cache
def scores():
    """score_task for every task: ({task: {horizon: results}}, {task: shortest generated length})."""
    results, common_lengths = {}, {}
    for task in TASKS:
        results[task], common_lengths[task] = score_task(task)
    return results, common_lengths


# Helpers of the figures.

def heatmap(ax, values, vmin, vmax, text_format, ticks, tick_format=None, label=None, notes=None):
    """One value per horizon and task, in the style of this report, with an optional note under each."""
    image = ax.imshow(values, vmin=vmin, vmax=vmax, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(TASKS)), TASKS.values())
    ax.set_yticks(range(N_HORIZONS), HORIZON_LABELS)
    ax.tick_params(axis="both", which="both", length=0, pad=8)
    ax.tick_params(axis="x", labeltop=True, labelbottom=False)
    ax.set_ylabel("Horizon", labelpad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(len(TASKS) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(N_HORIZONS + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.set_axisbelow(False)
    for (row, col), value in np.ndenumerate(values):
        color = "white" if image.norm(value) > 0.61 else "#21324a"
        ax.text(col, row if notes is None else row - 0.12, format(value, text_format), ha="center",
                va="center", color=color, weight="bold", fontsize=12)
        if notes is not None:
            ax.text(col, row + 0.25, notes[row][col], ha="center", va="center", color=color, fontsize=8.5)
    ax.figure.colorbar(image, ax=ax, label=label, ticks=ticks, format=tick_format)


def plot_by_slot(key, metric, norm, ticks, tick_format=None, bar_ticks=(0, 0.5, 1), gray="No observed change"):
    """Draw one metric per generated slot: the Sudoku and Maze boards, and GSM8K's slots after the prompt.

    Gray marks the values the color scale cannot place: undefined, or 0 on a log scale. The GSM8K
    bars use a linear axis with ticks `bar_ticks`.
    """
    results, common_lengths = scores()
    fig, axes = plt.subplots(N_HORIZONS, len(TASKS), figsize=(11.0, 10.2), layout="constrained",
                             gridspec_kw={"width_ratios": (1, 1, 2.2)})
    missing = False
    for row, (horizon, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        for col, (task, name) in enumerate(TASKS.items()):
            ax = axes[row, col]
            by_slot = results[task][horizon][key]
            if task in ("sudoku", "maze"):
                board = by_slot[SUDOKU_CELLS] if task == "sudoku" else by_slot.reshape(20, 20)
                missing |= not np.isfinite(norm(board).filled(np.nan)).all()
                ax.imshow(board, cmap=SLOT_CMAP, norm=norm, interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                edges = np.arange(1, len(board)) - 0.5
                ax.vlines(edges, -0.5, len(board) - 0.5, color="white", alpha=0.35, linewidth=0.38)
                ax.hlines(edges, -0.5, len(board) - 0.5, color="white", alpha=0.35, linewidth=0.38)
                if task == "sudoku":
                    ax.vlines(edges[2::3], -0.5, 8.5, color="white", alpha=0.85, linewidth=0.9)
                    ax.hlines(edges[2::3], -0.5, 8.5, color="white", alpha=0.85, linewidth=0.9)
            else:
                positions = np.arange(1, len(by_slot) + 1)
                valid = np.isfinite(norm(by_slot).filled(np.nan))
                missing |= not valid.all()
                ax.bar(positions[valid], by_slot[valid], width=1, color=SLOT_CMAP(norm(by_slot[valid])), linewidth=0)
                ax.bar(positions[~valid], bar_ticks[-1], width=1, color=SLOT_CMAP.get_bad(), linewidth=0, zorder=1)
                ax.axvline(common_lengths[task] + 0.5, color="#21324a", linewidth=1.0, linestyle="--", zorder=3)
                ax.set(xlim=(0.5, len(by_slot) + 0.5), ylim=(bar_ticks[0], 1.01 * bar_ticks[-1]), yticks=bar_ticks)
                if tick_format is not None:
                    ax.yaxis.set_major_formatter(tick_format)
                ax.set_xticks([1, *range(100, len(by_slot), 100), len(by_slot)])
                ax.grid(axis="y", color="#e3e9ef", linewidth=0.65)
                ax.set_ylabel(metric)
                if row == N_HORIZONS - 1:
                    ax.set_xlabel("Slot after the prompt")
                else:
                    ax.tick_params(axis="x", labelbottom=False)
            if row == 0:
                ax.set_title(name)
            if col == 0:
                ax.set_ylabel(label)

    scale = mpl.cm.ScalarMappable(norm=norm, cmap=SLOT_CMAP)
    fig.colorbar(scale, ax=axes, label=metric, ticks=ticks, format=tick_format, shrink=0.72)
    if missing:
        patch = mpl.patches.Patch(facecolor=SLOT_CMAP.get_bad(), edgecolor="none", label=gray)
        fig.legend(handles=[patch], loc="outside lower center", frameon=False)
    plt.show()


# The report's figures, in its order.

def metrics_over_all_slots():
    """Section 1: F1 at the best threshold, positive class rate, AUPRC and AUROC over all generated slots."""
    results, _ = scores()
    pooled = {key: np.array([[results[task][h][key] for task in TASKS] for h in HORIZONS])
              for key in ("f1", "threshold", "positive_rate", "auprc", "auroc")}
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.4), layout="constrained")
    heatmap(axes[0, 0], pooled["f1"], 0, 1, ".3f", MultipleLocator(0.2),
            notes=[[f"threshold {p:.3f}" for p in row] for row in pooled["threshold"]])
    heatmap(axes[0, 1], pooled["positive_rate"], 0, np.ceil(100 * pooled["positive_rate"].max()) / 100, ".2%",
            MultipleLocator(0.01), PercentFormatter(1))
    heatmap(axes[1, 0], pooled["auprc"], 0, 1, ".4f", MultipleLocator(0.2))
    heatmap(axes[1, 1], pooled["auroc"], np.floor(100 * pooled["auroc"].min()) / 100, 1, ".4f",
            MultipleLocator(0.01))
    for ax, title in zip(axes.flat, ("F1 score at the best threshold", "Positive class rate", "AUPRC", "AUROC")):
        ax.set_title(title)
    for ax in axes[:, 1]:
        ax.set_ylabel(None)
        ax.tick_params(axis="y", labelleft=False)
    plt.show()


def roc_curves():
    """Section 2: ROC curves by horizon and task, with the 0.5 and best thresholds marked."""
    results, _ = scores()
    fig = plt.figure(figsize=(8.4, 9.7), layout="constrained")
    panels = fig.subfigures(1, 1)
    axes = panels.subplots(N_HORIZONS, len(TASKS), sharex=True, sharey=True)
    for row, (horizon, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        for col, (task, name) in enumerate(TASKS.items()):
            ax = axes[row, col]
            result = results[task][horizon]
            ax.plot([0, 1], [0, 1], color="#9ba7b5", linewidth=1, linestyle="--")
            ax.plot(result["fpr"], result["tpr"], color="#146789", linewidth=1.6)
            for key, style in OPERATING_POINT_STYLES.items():
                point = result["operating_points"][key]
                ax.scatter(point["fpr"], point["recall"], edgecolor="white", linewidth=0.5, zorder=3, **style)
            ax.text(0.96, 0.08, f"AUROC {result['auroc']:.4f}", ha="right", va="bottom", transform=ax.transAxes,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
            ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
            ax.grid(color="#e3e9ef", linewidth=0.65)
            if row == 0:
                ax.set_title(name)
            if col == 0:
                ax.set_ylabel(label)
    panels.supxlabel("False positive rate")
    panels.supylabel("True positive rate")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    plt.show()


def precision_recall_curves():
    """Section 3: precision–recall curves by horizon and task, with the 0.5 and best thresholds marked."""
    results, _ = scores()
    fig = plt.figure(figsize=(8.4, 9.7), layout="constrained")
    panels = fig.subfigures(1, 1)
    axes = panels.subplots(N_HORIZONS, len(TASKS), sharex=True, sharey=True)
    for row, (horizon, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        for col, (task, name) in enumerate(TASKS.items()):
            ax = axes[row, col]
            result = results[task][horizon]
            ax.plot([0, 1], [result["positive_rate"]] * 2, color="#9ba7b5", linewidth=1, linestyle="--",
                    label="Positive rate (precision of a random ranking)")
            ax.plot(result["recall"], result["precision"], color="#146789", linewidth=1.6, drawstyle="steps-post")
            for key, style in OPERATING_POINT_STYLES.items():
                point = result["operating_points"][key]
                ax.scatter(point["recall"], point["precision"], edgecolor="white", linewidth=0.5, zorder=3, **style)
            ax.text(0.04, 0.08, f"AUPRC {result['auprc']:.4f}", ha="left", va="bottom", transform=ax.transAxes,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
            ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
            ax.grid(color="#e3e9ef", linewidth=0.65)
            if row == 0:
                ax.set_title(name)
            if col == 0:
                ax.set_ylabel(label)
    panels.supxlabel("Recall")
    panels.supylabel("Precision")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="outside lower center", ncols=3,
               frameon=False)
    plt.show()


def slot_positive_rate():
    """Section 4: the positive class rate by generated slot, in log colors, and GSM8K's slot counts.

    Stops unless the gray slots are the same in all four figures of the section: a slot has both classes
    whenever it has a change.
    """
    results, common_lengths = scores()
    for task in TASKS:
        for horizon in HORIZONS:
            result = results[task][horizon]
            if not np.array_equal(result["slot_positive_rate"] > 0, np.isfinite(result["slot_auroc"])):
                raise ValueError(f"{task}, horizon {horizon}: a slot changes at every observed target")

    percent = FuncFormatter(lambda x, _: f"{100 * x:g}%")
    plot_by_slot("slot_positive_rate", "Positive class rate", mpl.colors.LogNorm(vmin=1e-4, vmax=0.2),
                 [1e-4, 1e-3, 1e-2, 1e-1], percent, bar_ticks=(0, 0.1, 0.2), gray="No observed change (rate 0)")

    gsm_rate = np.stack([results["gsm8k"][h]["slot_positive_rate"] for h in HORIZONS])
    last_change = np.flatnonzero((gsm_rate > 0).any(axis=0))[-1] + 1
    display(Markdown(
        f"GSM8K runs have **{common_lengths['gsm8k']}–{gsm_rate.shape[1]} generated slots**. "
        f"The last slot with an observed change at any horizon is **{last_change}**."
    ))


def slot_auprc():
    """Section 4: AUPRC by generated slot."""
    plot_by_slot("slot_auprc", "AUPRC", mpl.colors.Normalize(vmin=0, vmax=1), [0, 0.25, 0.5, 0.75, 1])


def slot_f1():
    """Section 4: F1 by generated slot, at the best threshold of section 1."""
    plot_by_slot("slot_f1", "F1 score", mpl.colors.Normalize(vmin=0, vmax=1), [0, 0.25, 0.5, 0.75, 1])


def slot_auroc():
    """Section 4: AUROC by generated slot, with a color scale that expands differences above 0.98."""
    plot_by_slot("slot_auroc", "AUROC", mpl.colors.TwoSlopeNorm(vmin=0, vcenter=0.98, vmax=1),
                 [0, 0.5, 0.9, 0.98, 0.99, 1])
