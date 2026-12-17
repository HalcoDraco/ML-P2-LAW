"""The figures of route_b_perslot_models_report.ipynb, the report of Route B's per-slot models, from the study's
first run on the lab's released checkpoints.

It shows the per-slot model kept at stage 11 for stage 12 and later: B+s (the mixed hidden state, the clock and the
8 per-slot signals) with log-loss and a weight decay chosen in each fit, in <output_dir>/p2/route_b_models/ (its loss
is recorded in loss.json, its version in hidden_states.P2_ROUTE_B_VERSIONS). Its first figure compares it with the
other per-slot models tested, on the same slots: the rest of stage 11's comparison, B+s and B-s with focal loss and
log-loss (<output_dir>/p2/route_b_comparison/), and the stage 4 model of the study's first design, part 1
(<output_dir>/route_b_models/). <output_dir> is the one of configs/adaptive_stopping.toml, or of the file that
ADAPTIVE_STOPPING_CONFIG names.

The notebook calls setup() once, then one public function per figure, in the order below. setup() scores the sampled
block outputs of the 32 first recordings of A with the six sets of fits, each problem with the fit of the fold that
held it out, streaming the memory-mapped block outputs once for all six (slot_scores), and stops unless every set
reproduces the held-out results saved when it was fitted (check_saved):
- part 2's fits: the AUPRC and AUROC per horizon in their training.json; for the kept fits also the positive class
  rate and weight per horizon and each fold's held-out log-loss;
- part 1's fits: the out-of-fold log-loss, positive class rate and weight per horizon in <output_dir>/route_b_models/
  training.json, and the AUPRC per horizon in <output_dir>/p2/stage11_check.json.
It takes about 7 min on one CPU. The scores are cached, so they are computed once per kernel.

AUPRC is sklearn's average precision with the training weights, the positive class being a slot whose top-1 token
changes within the horizon; a random ranking scores the positive class rate.
"""

import hashlib
import json
import math
from functools import cache

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import Markdown, display
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter
from sklearn.metrics import (
    auc, average_precision_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve,
)
from torch.nn import functional as F

from law_refinement.adaptive_stopping.features import SLOT_NAMES, slot_signals, transform_slot_signals
from law_refinement.adaptive_stopping.hidden_states import HORIZONS, LAYER_NORM_EPS, P2_ROUTE_B_VERSIONS, ROUTE_B_MODELS, RouteB, RouteBV2
from law_refinement.adaptive_stopping.report import MIN_PROBLEMS, REPLICATES, SEED, auprc, clock_axis, pass_axis, precision_sums, table, two_groups
from law_refinement.adaptive_stopping.run_recordings import DATA, recordings
from law_refinement.adaptive_stopping.train_route_b import BATCH_SIZE, METRICS, read_sample, slot_labels, slot_weights


KEPT = DATA / "p2" / "route_b_models"  # stage 11's kept fits, used from stage 12 on
COMPARISON = DATA / "p2" / "route_b_comparison"  # stage 11's comparison of versions and losses
PART1 = DATA / "route_b_models"  # stage 4's fits, and the folds of A's problems that all fits share
STAGE11_CHECK = DATA / "p2" / "stage11_check.json"  # part 1's held-out AUPRC per horizon, from stage 11's check
TASKS = {"sudoku": "Sudoku", "maze": "Maze", "gsm8k": "GSM8K"}
HORIZON_LABELS = ("1 pass", "4 passes", "16 passes", "Ever")
N_FOLDS = len(ROUTE_B_MODELS) - 1
N_HORIZONS = len(HORIZONS)
# The six sets of fits, in the order of the bars: the kept one, the rest of stage 11's comparison, then stage 4's.
MODELS = {
    "kept": "B+s, log-loss, weight decay (kept)",
    "plus_logloss": "B+s, log-loss",
    "plus_focal": "B+s, focal loss",
    "minus_logloss": "B−s, log-loss",
    "minus_focal": "B−s, focal loss",
    "part1": "Stage 4 model (part 1)",
}
KEPT_NAME = "plus_logloss"  # the version and loss MODELS["kept"] names, checked against loss.json
SLOT_COLUMNS = ("logits", "target", "weight", "position", "passes", "clock", "fold", "problem")
CLOCK_BIN = 0.05  # the width of the clock's bins in section 4
PASS_TICKS = (1, 4, 16, 64, 256)  # section 4's pass axis: report.pass_axis's powers of 2 crowd its narrow panels
OVER_TIME = {"positive_rate": "Positive class rate", "auprc": "AUPRC", "f1": "F1 score", "auroc": "AUROC"}

STYLE = {
    "figure.dpi": 125, "font.size": 10, "text.color": "#21324a",
    "axes.labelcolor": "#21324a", "axes.titleweight": "bold",
    "axes.edgecolor": "#a6b1bf", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": "#485a70", "ytick.color": "#485a70", "axes.axisbelow": True,
}
CURVE = "#146789"
CHANCE_LINE = {"color": "#9ba7b5", "linewidth": 1, "linestyle": "--"}
GRID = {"color": "#e3e9ef", "linewidth": 0.65}
# The marker of each operating point, in the ROC and precision–recall curves.
OPERATING_POINT_STYLES = {
    "0.5": {"marker": "o", "s": 29, "color": "#d35429", "label": "0.5 probability threshold"},
    "best": {"marker": "D", "s": 22, "color": "#009e73", "label": "Best threshold (highest F1)"},
}
# Bars: the hue gives the version (blue B+s, orange B-s, gray part 1's model), darker for the kept fits. Blue steps
# 600, 400 and 200 of the reference ramp; the palette's orange and a lighter tint of it; its muted gray.
MODEL_COLORS = {"kept": "#184f95", "plus_logloss": "#3987e5", "plus_focal": "#9ec5f4",
                "minus_logloss": "#eb6834", "minus_focal": "#f4ac8f", "part1": "#898781"}
# The horizons, in their order: the reference blue ramp's steps 250, 400, 550 and 700 (an ordinal ramp).
HORIZON_COLORS = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
SUDOKU_CELLS = 10 * np.arange(9)[:, None] + np.arange(9)  # the board's 81 cells among Sudoku's generated slots
SLOT_CMAP = mpl.colormaps["viridis"].with_extremes(bad="#d5dae1")


# Scoring the held-out folds of A.

def setup():
    """Apply the figures' style, then score every task on one CPU thread and check every set of fits (about 7 min)."""
    mpl.rcParams.update(STYLE)
    torch.set_num_threads(1)
    _, _, comparison = scores()
    slots = sum(c["slots"] for c in comparison.values())
    print(f"Scored {slots:,} sampled slots of A with the {len(MODELS)} sets of per-slot fits; "
          "every set reproduces its saved held-out results.")


@cache
def saved(path):
    """A JSON file written when its fits were made."""
    return json.loads(path.read_text())


def fits(task):
    """Each set of fits of one task, in the order of MODELS: (bundle path, its sha256, its saved training manifest)."""
    choice = saved(KEPT / "loss.json")
    if P2_ROUTE_B_VERSIONS != ("plus",) or f"plus_{choice['loss']}" != KEPT_NAME:
        raise ValueError(f"the per-slot model kept for stage 12 is no longer {KEPT_NAME}: update MODELS")
    if hashlib.sha256((KEPT / "training.json").read_bytes()).hexdigest() != choice["training_sha256"]:
        raise ValueError("loss.json records the choice of the loss for another training.json")
    out = {}
    for key, (folder, name) in {"kept": (KEPT, KEPT_NAME), **{k: (COMPARISON, k) for k in MODELS
                                                              if k not in ("kept", "part1")}}.items():
        manifest = saved(folder / "training.json")["tasks"][task][name]
        out[key] = (folder / manifest["bundle"], manifest["sha256"], manifest)
    manifest = saved(PART1 / "training.json")["tasks"][task]
    out["part1"] = (PART1 / manifest["bundle"], manifest["sha256"], manifest)
    return out


@torch.inference_mode()
def recording_predictions(recording, problems, task_fits):
    """The held-out logits of every set of fits for the sampled slots of one first recording, (slot, set, horizon),
    with each slot's targets, weights, generated position, pass, clock, fold and problem (SLOT_COLUMNS); and the
    shortest generated length of the recording's runs."""
    sample = read_sample(recording)
    n_layers, n_slots, hidden_dim = sample.blocks.shape
    bundles = []
    for key, (path, checksum, _) in task_fits.items():
        bundle = (RouteB if key == "part1" else RouteBV2)(path, n_layers, hidden_dim, recording.N, recording.T, "cpu")
        if bundle.sha256 != checksum:
            raise ValueError(f"{path}: bundle differs from its training manifest")
        bundles.append(bundle)

    with (np.load(recording.first / "metrics.npz", allow_pickle=False) as metrics_file,
          np.load(recording.first / "step0.npz", allow_pickle=False) as step0_file):
        metrics = {key: metrics_file[key] for key in (*METRICS, "t")}
        step0 = {key: step0_file[key] for key in ("top1_id", "js_step1", "tv_step1")}
    lengths = metrics["gen_len"]
    n_passes = sample.passes.shape[1]
    if (not np.array_equal(np.diff(sample.offsets), np.repeat(lengths, n_passes))
            or not np.array_equal(metrics["gen_mask"], np.arange(lengths.max()) < lengths[:, None])
            or metrics["t"].shape != (recording.N,)):
        raise ValueError(f"{recording.first}: sampled states, generated slots or clock are misaligned")

    signals = np.empty((n_slots, len(SLOT_NAMES)), dtype=np.float32)
    clock = np.empty((n_slots, 2), dtype=np.float32)  # ln s and t_s, the clock inputs of part 2's fits
    target = np.empty((n_slots, N_HORIZONS), dtype=bool)
    weight = np.empty(target.shape, dtype=np.float32)
    position = np.empty(n_slots, dtype=np.int16)
    passes = np.empty(n_slots, dtype=np.int16)
    fold = np.empty(n_slots, dtype=np.int64)
    problem = np.empty(n_slots, dtype=np.int64)
    for row, (problem_id, sampled, length) in enumerate(zip(recording.ids, sample.passes, lengths)):
        outcomes, valid = slot_labels(metrics["top1_id"][row, :, :length], sampled)
        weights = slot_weights(valid, length)
        for j, s in enumerate(sampled):
            start = row * n_passes + j
            slots = slice(sample.offsets[start], sample.offsets[start + 1])
            signals[slots] = slot_signals(metrics, step0, row, s)[:length]
            clock[slots] = (math.log(s), metrics["t"][s - 1])
            target[slots] = outcomes[j]
            weight[slots] = weights[j]
            position[slots] = np.arange(length)
            passes[slots] = s
            fold[slots], problem[slots] = problems[problem_id]
    del metrics, step0

    # Each set's side inputs (part 2: the clock and transformed signals; part 1: the raw signals), then the hidden
    # state of all sets at once, one block at a time to stream the mmap.
    n_outputs = N_FOLDS * N_HORIZONS
    transformed, clock_inputs = torch.from_numpy(transform_slot_signals(signals)), torch.from_numpy(clock)
    side = []
    for bundle in bundles:
        if isinstance(bundle, RouteBV2):
            z = bundle.static_bias[:n_outputs] + clock_inputs @ bundle.pass_weight[:n_outputs].T
            if bundle.signal_weight is not None:
                z = z + transformed @ bundle.signal_weight[:n_outputs].T
        else:
            z = F.linear(torch.from_numpy(signals), bundle.signal_weight[:n_outputs], bundle.bias[:n_outputs])
        side.append(z)
    logits = torch.cat(side, dim=1)
    hidden = torch.cat([bundle.hidden_weight[:, :n_outputs] for bundle in bundles], dim=1)
    for block, projection in zip(sample.blocks, hidden):
        for start in range(0, n_slots, BATCH_SIZE):
            slots = slice(start, min(start + BATCH_SIZE, n_slots))
            h = F.layer_norm(torch.from_numpy(block[slots].astype(np.float32)), (hidden_dim,), eps=LAYER_NORM_EPS)
            logits[slots] += F.linear(h, projection)
    logits = logits.reshape(n_slots, len(bundles), N_FOLDS, N_HORIZONS).permute(0, 2, 1, 3)
    held_out = logits[torch.arange(n_slots), torch.from_numpy(fold)]  # (slot, set, horizon)
    columns = (held_out.numpy(), target, weight, position, passes, clock[:, 1].copy(), fold, problem)
    return columns, int(lengths.min())


def slot_scores(task):
    """Every sampled slot of one task's first recordings of A, as {SLOT_COLUMNS: array}: the held-out logits of the
    six sets of fits (slot, set, horizon), the targets and weights (slot, horizon), and each slot's generated position,
    pass, clock t, fold and problem; with the number of problems and the shortest generated length of the runs."""
    manifest = saved(PART1 / "folds.json")[task]
    problems = {p: (f, i) for i, (p, f) in enumerate(zip(manifest["problem_ids"], manifest["fold"], strict=True))}
    if {f for f, _ in problems.values()} != set(range(N_FOLDS)):
        raise ValueError(f"{task}: invalid fold assignments")
    task_fits = fits(task)
    rows = [recording_predictions(r, problems, task_fits)
            for r in recordings() if r.chunk.startswith("A") and r.task == task]
    slots = {name: np.concatenate(column) for name, column in zip(SLOT_COLUMNS, zip(*(row[0] for row in rows)))}
    return slots, len(problems), min(row[1] for row in rows)


def compare_models(slots, n_problems):
    """Each set's held-out AUPRC by horizon (set, horizon), its mean over the horizons, the positive class rate by
    horizon, and each set's mean minus the kept set's with its 95% interval over REPLICATES resamples of the problems
    (report.py's seed), as in stage 11's check."""
    logits, target, weight, problem = (slots[k] for k in ("logits", "target", "weight", "problem"))
    draws = np.random.default_rng(SEED).multinomial(n_problems, np.full(n_problems, 1 / n_problems),
                                                    size=REPLICATES).astype(float)
    point = np.empty((len(MODELS), N_HORIZONS))
    resampled = np.empty((len(MODELS), N_HORIZONS, REPLICATES))
    positive = np.empty(N_HORIZONS)
    for h in range(N_HORIZONS):
        observed = weight[:, h] > 0
        y, w, group = target[observed, h], weight[observed, h].astype(np.float64), problem[observed]
        positive[h] = np.average(y, weights=w)
        for m in range(len(MODELS)):
            changed, every = precision_sums(y, logits[observed, m, h], w, group, n_problems)
            point[m, h], resampled[m, h] = auprc(changed, every), auprc(changed, every, draws)
    mean, resampled_mean = point.mean(axis=1), resampled.mean(axis=1)
    interval = np.nanpercentile(resampled_mean - resampled_mean[0], [2.5, 97.5], axis=1).T
    return dict(auprc=point, mean=mean, positive_rate=positive, difference=mean - mean[0], interval=interval)


def check_saved(task, slots, comparison):
    """Stop unless every set of fits reproduces the held-out results saved when it was fitted (the module's doc)."""
    logits, target, weight, fold = (slots[k] for k in ("logits", "target", "weight", "fold"))
    task_fits = fits(task)
    part1_auprc = saved(STAGE11_CHECK)["tasks"][task]["auprc"]["part1"]
    for m, (key, (_, _, manifest)) in enumerate(task_fits.items()):
        for h, horizon in enumerate(HORIZONS):
            observed = weight[:, h] > 0
            y, z, w = target[observed, h], logits[observed, m, h], weight[observed, h].astype(np.float64)
            message = f"{task}, {MODELS[key]}, horizon {horizon}"
            if key == "part1":
                expected = manifest["out_of_fold"]["horizons"][horizon]
                loss = np.average(np.logaddexp(0.0, np.where(y, -z, z)), weights=w)
                np.testing.assert_allclose([loss, np.average(y, weights=w), w.sum()],
                                           [expected["log_loss"], expected["positive_rate"], expected["weight"]],
                                           rtol=1e-6, atol=1e-6, err_msg=message)
                np.testing.assert_allclose(comparison["auprc"][m, h], part1_auprc[horizon], rtol=0, atol=1e-5,
                                           err_msg=message)
                continue
            expected = manifest["held_out"]["horizons"][horizon]
            np.testing.assert_allclose([comparison["auprc"][m, h], roc_auc_score(y, z, sample_weight=w)],
                                       [expected["auprc"], expected["auroc"]], rtol=0, atol=1e-5, err_msg=message)
            if key == "kept":
                np.testing.assert_allclose([np.average(y, weights=w), w.sum()],
                                           [expected["positive_rate"], expected["weight"]], rtol=1e-6,
                                           err_msg=message)
    kept = task_fits["kept"][2]
    terms = np.logaddexp(0.0, np.where(target, -logits[:, 0], logits[:, 0])) * weight
    for i in range(N_FOLDS):
        rows = fold == i
        np.testing.assert_allclose(terms[rows].sum(dtype=np.float64) / weight[rows].sum(dtype=np.float64),
                                   kept["fits"][f"fold{i}"]["held_out"]["loss"], rtol=1e-5,
                                   err_msg=f"{task}, {MODELS['kept']}, fold {i}")


def metrics_by(groups, y, scores, weight, problem, threshold):
    """The positive class rate, AUPRC, F1 at the threshold and AUROC of the slots at each value of `groups` (in "x").
    NaN where the slots come from fewer than MIN_PROBLEMS problems, and, but for the positive class rate, where
    either class does."""
    order = np.argsort(groups, kind="stable")
    values, counts = np.unique(groups[order], return_counts=True)
    out = {"x": values, **{key: np.full(len(values), np.nan) for key in OVER_TIME}}
    for k, idx in enumerate(np.split(order, counts.cumsum()[:-1])):
        outcomes, slot_scores, slot_weight, problems = y[idx], scores[idx], weight[idx], problem[idx]
        if len(np.unique(problems)) < MIN_PROBLEMS:
            continue
        out["positive_rate"][k] = np.average(outcomes, weights=slot_weight)
        if min(len(np.unique(problems[outcomes])), len(np.unique(problems[~outcomes]))) < MIN_PROBLEMS:
            continue
        out["auprc"][k] = average_precision_score(outcomes, slot_scores, sample_weight=slot_weight)
        out["f1"][k] = f1_score(outcomes, slot_scores >= threshold, sample_weight=slot_weight)
        out["auroc"][k] = roc_auc_score(outcomes, slot_scores, sample_weight=slot_weight)
    return out


def kept_results(slots):
    """The kept fits' held-out results by horizon: curves, operating points, F1 at the best threshold, and the metrics
    by generated slot, by pass and along the clock."""
    logits = slots["logits"][:, 0]
    target, weight, position, passes, problem = (slots[k] for k in ("target", "weight", "position", "passes",
                                                                    "problem"))
    n_bins = round(1 / CLOCK_BIN)
    clock_bin = np.minimum(((1 - slots["clock"].astype(np.float64)) / CLOCK_BIN).astype(int), n_bins - 1)
    order = np.argsort(position, kind="stable")
    bounds = np.r_[0, np.bincount(position).cumsum()]
    by_horizon = {}
    for i, horizon in enumerate(HORIZONS):
        observed = weight[:, i] > 0
        y, scores, w = target[observed, i], logits[observed, i], weight[observed, i].astype(np.float64)
        fpr, tpr, _ = roc_curve(y, scores, sample_weight=w)
        precision, recall, _ = precision_recall_curve(y, scores, sample_weight=w, drop_intermediate=True)
        positive = np.average(y, weights=w)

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

        # By pass and along the clock, in bins of CLOCK_BIN from t = 1, each bin at its center.
        by_clock = metrics_by(clock_bin[observed], y, scores, w, problem[observed], best)
        by_clock["x"] = 1 - CLOCK_BIN * (by_clock["x"] + 0.5)
        by_horizon[horizon] = {
            "f1": operating_points["best"]["f1"],
            "threshold": 1 / (1 + np.exp(-float(best))),  # as a probability
            "operating_points": operating_points,
            "positive_rate": positive,
            "fpr": fpr, "tpr": tpr, "auroc": auc(fpr, tpr),
            "precision": precision, "recall": recall,
            "auprc": average_precision_score(y, scores, sample_weight=w),
            "by_pass": metrics_by(passes[observed], y, scores, w, problem[observed], best),
            "by_clock": by_clock,
            **slot_metrics,
        }
    return by_horizon


def score_task(task):
    """One task's kept results by horizon, the shortest generated length of its runs, and the comparison of the six
    sets of fits, after checking every set against its saved results."""
    slots, n_problems, common_length = slot_scores(task)
    comparison = compare_models(slots, n_problems)
    check_saved(task, slots, comparison)
    comparison["slots"] = len(slots["target"])
    return kept_results(slots), common_length, comparison


@cache
def scores():
    """score_task for every task: ({task: {horizon: kept results}}, {task: shortest generated length},
    {task: comparison of the six sets})."""
    results, common_lengths, comparison = {}, {}, {}
    for task in TASKS:
        results[task], common_lengths[task], comparison[task] = score_task(task)
    return results, common_lengths, comparison


# Helpers of the figures.

def signed(value, digits=3):
    """A signed number with a typographic minus."""
    return f"{value:+.{digits}f}".replace("-", "−")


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
    results, common_lengths, _ = scores()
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
                ax.grid(axis="y", **GRID)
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

def models_compared():
    """Section 1: the held-out AUPRC of the six sets of per-slot fits by horizon and its mean over the four, then
    the table of the means with each set's difference from the kept fits."""
    _, _, comparison = scores()
    groups = (*HORIZON_LABELS, "Mean")
    x = np.arange(len(groups))
    width = 0.84 / len(MODELS)
    fig, axes = plt.subplots(1, len(TASKS), figsize=(15.5, 4.9), layout="constrained")
    for ax, (task, name) in zip(axes, TASKS.items()):
        c = comparison[task]
        values = np.column_stack([c["auprc"], c["mean"]])
        for m, (key, label) in enumerate(MODELS.items()):
            ax.bar(x + (m - (len(MODELS) - 1) / 2) * width, values[m], width=width, color=MODEL_COLORS[key],
                   edgecolor="white", linewidth=0.8, label=label, zorder=2)
        chance = np.r_[c["positive_rate"], c["positive_rate"].mean()]
        ax.hlines(chance, x - 0.45, x + 0.45, color="#21324a", linewidth=1.1, linestyle=":", zorder=3,
                  label="Positive class rate (a random ranking)")
        ax.axvline(len(groups) - 1.5, color="#a6b1bf", linewidth=0.9)
        ax.set_xticks(x, groups)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 1.12 * values.max())
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        ax.grid(axis="y", **GRID)
        ax.set_title(name)
    axes[0].set_ylabel("Held-out AUPRC")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(label) for label in MODELS.values()] + [labels.index(label) for label in labels
                                                                    if label not in MODELS.values()]
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="outside upper center",
               ncols=len(order), frameon=False)
    plt.show()

    rows = []
    for m, label in enumerate(MODELS.values()):
        row = [label]
        for task in TASKS:
            c = comparison[task]
            if m == 0:
                row.append(f"**{c['mean'][0]:.3f}**")
                continue
            lo, hi = c["interval"][m]
            difference = f"{signed(c['difference'][m])} ({signed(lo)}, {signed(hi)})"
            row.append(f"{c['mean'][m]:.3f} · " + (f"**{difference}**" if lo > 0 or hi < 0 else difference))
        rows.append(row)
    display(Markdown(table(["Fits", *(f"{name}: mean AUPRC · minus the kept fits (95% interval)"
                                      for name in TASKS.values())], rows)))


def metrics_over_all_slots():
    """Section 2: F1 at the best threshold, positive class rate, AUPRC and AUROC over all generated slots."""
    results, _, _ = scores()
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


def pr_and_roc_curves():
    """Section 3: precision–recall (left) and ROC (right) curves by horizon (rows) and task, with the 0.5 and best
    thresholds marked."""
    results, _, _ = scores()
    fig, groups, (left, right) = two_groups(("Precision–recall curves", "ROC curves"), (15.5, 11.6),
                                            (N_HORIZONS, len(TASKS)))
    for row, (horizon, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        for col, (task, name) in enumerate(TASKS.items()):
            result = results[task][horizon]
            ax_pr, ax_roc = left[row, col], right[row, col]
            ax_pr.plot([0, 1], [result["positive_rate"]] * 2, **CHANCE_LINE)
            ax_pr.plot(result["recall"], result["precision"], color=CURVE, linewidth=1.6, drawstyle="steps-post")
            ax_roc.plot([0, 1], [0, 1], **CHANCE_LINE)
            ax_roc.plot(result["fpr"], result["tpr"], color=CURVE, linewidth=1.6)
            for key, style in OPERATING_POINT_STYLES.items():
                point = result["operating_points"][key]
                ax_pr.scatter(point["recall"], point["precision"], edgecolor="white", linewidth=0.5, zorder=3,
                              **style)
                ax_roc.scatter(point["fpr"], point["recall"], edgecolor="white", linewidth=0.5, zorder=3, **style)
            ax_pr.text(0.04, 0.08, f"AUPRC {result['auprc']:.4f}", ha="left", va="bottom", transform=ax_pr.transAxes,
                       bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
            ax_roc.text(0.96, 0.08, f"AUROC {result['auroc']:.4f}", ha="right", va="bottom",
                        transform=ax_roc.transAxes, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
            for ax in (ax_pr, ax_roc):
                ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
                ax.grid(**GRID)
                if row == 0:
                    ax.set_title(name)
                if col == 0:
                    ax.set_ylabel(label)
    groups[0].supxlabel("Recall")
    groups[0].supylabel("Precision")
    groups[1].supxlabel("False positive rate")
    groups[1].supylabel("True positive rate")
    handles = [Line2D([], [], linestyle="none", markeredgecolor="white", markeredgewidth=0.5,
                      marker=style["marker"], markersize=6 if style["marker"] == "o" else 5,
                      markerfacecolor=style["color"], label=style["label"])
               for style in OPERATING_POINT_STYLES.values()]
    handles.append(Line2D([], [], label="A random ranking: the positive class rate (left), the diagonal (right)",
                          **CHANCE_LINE))
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    plt.show()


def metrics_by_pass_and_clock():
    """Section 4: the four metrics of section 2 by pass (left) and along the clock t (right), one line per horizon."""
    results, _, _ = scores()
    fig, groups, (left, right) = two_groups(("By pass", "Along the clock $t$"), (15.5, 11.6),
                                            (len(OVER_TIME), len(TASKS)), sharey="row")
    for row, (key, metric) in enumerate(OVER_TIME.items()):
        for col, (task, name) in enumerate(TASKS.items()):
            for side, axes in (("by_pass", left), ("by_clock", right)):
                ax = axes[row, col]
                for horizon, color, label in zip(HORIZONS, HORIZON_COLORS, HORIZON_LABELS):
                    values = results[task][horizon][side]
                    y = values[key]
                    if key == "positive_rate":  # a rate of 0 has no place on the log scale: a gap
                        y = np.where(y > 0, y, np.nan)
                    ax.plot(values["x"], y, color=color, linewidth=1.6, marker="o", markersize=2.8, label=label)
                if side == "by_pass":
                    pass_axis(ax)
                    ax.set_xticks(PASS_TICKS, labels=[str(s) for s in PASS_TICKS])
                else:
                    clock_axis(ax)
                ax.grid(**GRID)
                if row == 0:
                    ax.set_title(name)
                if col == 0:
                    ax.set_ylabel(metric)
    for axes in (left, right):
        axes[0, 0].set_yscale("log")
        axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:g}%"))
        for row in (1, 2):
            axes[row, 0].set(ylim=(-0.03, 1.03), yticks=[0, 0.25, 0.5, 0.75, 1])
    floor = min(np.nanmin(results[task][h][side]["auroc"]) for task in TASKS for h in HORIZONS
                for side in ("by_pass", "by_clock"))
    for axes in (left, right):
        axes[3, 0].set_ylim(np.floor(20 * floor) / 20, 1.005)
    rates = np.concatenate([results[task][h][side]["positive_rate"] for task in TASKS for h in HORIZONS
                            for side in ("by_pass", "by_clock")])
    rates = rates[rates > 0]
    for axes in (left, right):
        axes[0, 0].set_ylim(10 ** np.floor(np.log10(rates.min())), 10 ** np.ceil(np.log10(rates.max())))
    groups[0].supxlabel("Pass")
    groups[1].supxlabel(f"Clock $t$, in bins of {CLOCK_BIN:g}: 1 at the first pass, about $1/N$ at the last")
    handles, labels = left[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=N_HORIZONS, frameon=False, title="Horizon")
    plt.show()


def slot_positive_rate():
    """Section 5: the positive class rate by generated slot, in log colors, and GSM8K's slot counts.

    Stops unless the gray slots are the same in all four figures of the section: a slot has both classes
    whenever it has a change.
    """
    results, common_lengths, _ = scores()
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
    """Section 5: AUPRC by generated slot."""
    plot_by_slot("slot_auprc", "AUPRC", mpl.colors.Normalize(vmin=0, vmax=1), [0, 0.25, 0.5, 0.75, 1])


def slot_f1():
    """Section 5: F1 by generated slot, at the best threshold of section 2."""
    plot_by_slot("slot_f1", "F1 score", mpl.colors.Normalize(vmin=0, vmax=1), [0, 0.25, 0.5, 0.75, 1])


def slot_auroc():
    """Section 5: AUROC by generated slot, with a color scale that expands differences above 0.98."""
    plot_by_slot("slot_auroc", "AUROC", mpl.colors.TwoSlopeNorm(vmin=0, vcenter=0.98, vmax=1),
                 [0, 0.5, 0.9, 0.98, 0.99, 1])
