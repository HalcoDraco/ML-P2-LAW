"""Stages 7 and 8 (part 1): freeze thresholds on A, then score B and the extra GSM8K test C (chunk B4, absent from
the delivered splits). Kept for the functions that p2_evaluate and report.py import."""

import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
import numpy as np
from scipy.special import expit
from sklearn.metrics import auc, roc_curve

from .replay_rules import choose_thresholds, group_runs, replay
from .run_recordings import CHUNKS, DATA, recordings
from .train_heads import HEADS, ROUTE_B_MODELS, linear_design, load_rows, log_loss


INDEX = ('recording', 'problem_id', 'pass_s', 'N', 'T')
REFITS = DATA / 'stage6'
THRESHOLDS = DATA / 'stage7' / 'thresholds.json'
TEST = DATA / 'stage8'
TASK_NAMES = {'sudoku': 'Sudoku', 'maze': 'Maze', 'gsm8k': 'GSM8K'}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)


def selected_logits(logits, routes, selected):
    return np.column_stack([logits[:, routes.index(selected[head]), h] for h, head in enumerate(HEADS)])


def freeze_thresholds():
    frozen = {}
    for task in CHUNKS:
        source = REFITS / task
        cv = json.loads((source / 'cv.json').read_text())
        with np.load(source / 'oof.npz', allow_pickle=False) as data:
            if tuple(data['heads']) != HEADS or len(data['weight']) != cv['rows']:
                raise ValueError(f'{task}: stage 6 predictions do not match its fit summary')
            index = {key: data[key] for key in INDEX}
            y = np.column_stack([data[head] for head in HEADS])
            z = selected_logits(data['logits'], data['routes'].tolist(), cv['selected'])
            grids = list(group_runs(index, y, z, data['weight']))
        if sum(g.runs for g in grids) != cv['runs']:
            raise ValueError(f'{task}: stage 6 predictions are missing runs')
        cuts, settings = choose_thresholds(grids)
        frozen[task] = dict(selected=cv['selected'], score_cutoffs=[c if np.isfinite(c) else None for c in cuts],
                            tau_W=float(expit(-cuts[0])), tau_D=float(expit(-cuts[1])), settings=settings,
                            stage6_sha256={name: sha256(source / name)
                                           for name in ('cv.json', 'oof.npz', 'models.joblib')})
        print(f'{task} A: tau_W = {expit(-cuts[0]):.8g}, tau_D = {expit(-cuts[1]):.8g}, '
              f'{sum(r["passes_saved"] for r in settings):,} passes saved', flush=True)
    THRESHOLDS.parent.mkdir(parents=True, exist_ok=True)
    write_json(THRESHOLDS, frozen)
    print(f'Frozen thresholds: {THRESHOLDS} ({sha256(THRESHOLDS)})', flush=True)


def score_routes(rows, refits, routes):
    """Use the transforms and heads refitted on A, with the all-A Route B features."""
    if tuple(refits['heads']) != HEADS or refits['signal_names'] != rows.signal_names:
        raise ValueError('refit inputs do not match the recording features')
    candidates = refits['candidates']
    sources = {candidates[route]['source'] for route in routes if 'source' in candidates[route]}
    scores = {}

    def score(fit, x):
        return np.column_stack([model.decision_function(x) for model in fit['models']])

    for route in dict.fromkeys((*routes, *sorted(sources))):
        fit = candidates[route]
        if 'source' in fit:
            continue
        x = rows.signals
        if 'scaler' in fit:
            vectors = rows.slot_logits[:, ROUTE_B_MODELS.index('all')] if route == 'route_b' else rows.hidden
            x = fit['scaler'].transform(linear_design(vectors, rows.clock, fit['pcas']))
        scores[route] = score(fit, x)
    for route in routes:
        fit = candidates[route]
        if 'source' in fit:
            scores[route] = score(fit, np.column_stack((rows.signals, scores[fit['source']])))
    return np.stack([scores[route] for route in routes], axis=1)


def score_split(path, runs, refit_path, routes, threshold_hash):
    if not runs or any(r.status() != 'done' for r in runs):
        raise ValueError(f'{path.stem}: missing matching held-out recordings')
    rows = load_rows(runs, {p: -1 for r in runs for p in r.ids})
    logits = score_routes(rows, joblib.load(refit_path), routes)
    with TemporaryDirectory(dir=path.parent) as folder:
        saved = Path(folder) / path.name
        np.savez_compressed(saved, **rows.index, recordings=rows.recordings, y=rows.y,
                            weight=rows.weight, logits=logits, heads=HEADS, routes=routes,
                            stage7_sha256=threshold_hash)
        saved.rename(path)
    print(f'{path.stem}: scored {len(runs)} recordings, {len(rows.y):,} rows', flush=True)


def head_roc(y, z, weight, head, cuts):
    fpr, tpr, _ = roc_curve(y, z, sample_weight=weight)
    points = {'Doomed': z > cuts[1]}
    if head == 'W':
        points['Done'] = z >= -cuts[0]
    points = {label: (float(np.average(flag[~y], weights=weight[~y])),
                      float(np.average(flag[y], weights=weight[y]))) for label, flag in points.items()}
    return fpr, tpr, dict(auroc=float(auc(fpr, tpr)), operating_points=points)


def summarize_split(path, frozen, cv, threshold_hash):
    with np.load(path, allow_pickle=False) as data:
        if data['stage7_sha256'].item() != threshold_hash or tuple(data['heads']) != HEADS:
            raise ValueError(f'{path} does not match the frozen evaluation')
        routes = data['routes'].tolist()
        index = {key: data[key] for key in INDEX}
        y, weight, logits = data['y'].astype(bool), data['weight'], data['logits']
    selected = frozen['selected']
    z = selected_logits(logits, routes, selected)
    cuts = [np.inf if c is None else c for c in frozen['score_cutoffs']]
    curves = {head: head_roc(y[:, h], z[:, h], weight, head, cuts) for h, head in enumerate(HEADS)}
    is_B = path.stem.endswith('_B')
    losses = {head: {route: dict(cv_A=cv['routes'][route][head]['selected']['mean'],
                                test=log_loss(logits[:, routes.index(route), h], y[:, h], weight))
                     for route in (routes if is_B else [selected[head]])}
              for h, head in enumerate(HEADS)}
    return dict(rows=len(y), heads={head: curve[2] for head, curve in curves.items()}, loss=losses,
                settings=[replay(g, *cuts) for g in group_runs(index, y, z, weight)]), curves


def plot_roc(curves, path):
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {'B': '#08678c', 'C': '#a44819'}
    markers = {'Doomed': '^', 'Done': 'o'}
    fig, axes = plt.subplots(len(TASK_NAMES), len(HEADS), figsize=(8.2, 10), layout='constrained',
                             sharex=True, sharey=True)
    for task, plots in zip(TASK_NAMES, axes, strict=True):
        for ax, head in zip(plots, HEADS, strict=True):
            ax.plot([0, 1], [0, 1], color='#a1aab3', linestyle=':', linewidth=1)
            for split, split_curves in curves[task].items():
                x, y, stats = split_curves[head]
                color = colors[split]
                ax.plot(x, y, color=color, linestyle='-' if split == 'B' else '--',
                        label=f'{split}  AUROC {stats["auroc"]:.3f}')
                for label, (fpr, tpr) in stats['operating_points'].items():
                    ax.scatter(fpr, tpr, marker=markers[label], facecolor='white', edgecolor=color,
                               linewidth=1.5, s=44, zorder=3)
            title = 'Wrong now' if head == 'W' else 'Ends wrong'
            ax.set_title(f'{TASK_NAMES[task]} · {title} ({head})', loc='left', fontweight='semibold')
            ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect='equal')
            ax.grid(color='#e7ebef', linewidth=0.7)
            ax.legend(loc='lower right', frameon=False)
    fig.supxlabel('False positive rate per pass')
    fig.supylabel('True positive rate per pass')
    fig.suptitle('Wrong-answer predictions on held-out runs', fontsize=15, fontweight='semibold')
    axes[0, 0].legend(handles=[*axes[0, 0].get_legend_handles_labels()[0],
                              Line2D([], [], marker='o', ls='', mfc='white', color='#273849', label='Done cutoff'),
                              Line2D([], [], marker='^', ls='', mfc='white', color='#273849', label='Doomed cutoff')],
                      loc='lower right', frameon=False)
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)


def test_frozen_rules():
    frozen = json.loads(THRESHOLDS.read_text())
    threshold_hash = sha256(THRESHOLDS)
    runs = recordings(models_dir=DATA / 'route_b_models')
    TEST.mkdir(parents=True, exist_ok=True)
    summaries, all_curves = {}, {}
    for task, choices in frozen.items():
        source = REFITS / task
        if any(sha256(source / name) != digest for name, digest in choices['stage6_sha256'].items()):
            raise ValueError(f'{task}: stage 6 outputs changed after freezing thresholds')
        cv = json.loads((source / 'cv.json').read_text())
        summaries[task], all_curves[task] = {}, {}
        for split in ('B', 'C') if task == 'gsm8k' else ('B',):
            path = TEST / f'{task}_{split}.npz'
            if not path.exists():
                held_out = [r for r in runs if r.task == task and r.chunk.startswith('B')
                            and (r.chunk == 'B4') == (split == 'C')]
                routes = list(cv['routes']) if split == 'B' else list(dict.fromkeys(choices['selected'].values()))
                score_split(path, held_out, source / 'models.joblib', routes, threshold_hash)
            summaries[task][split], all_curves[task][split] = summarize_split(path, choices, cv, threshold_hash)
    write_json(TEST / 'results.json', dict(stage7_sha256=threshold_hash, tasks=summaries))
    plot_roc(all_curves, TEST / 'head_rocs.png')
    print(f'Test results and ROC curves: {TEST}', flush=True)


def main():
    with (DATA / 'stopping_evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not THRESHOLDS.exists():
            freeze_thresholds()
        test_frozen_rules()


if __name__ == '__main__':
    main()
