"""Stage 16 (part 2): test once on B and C.

PLAN_P2.md §5.13. Everything chosen on A is frozen before this runs: the configurations' refits (stage 14), the
ways' cutoffs (stage 15) and the baselines (p2_baselines, run with --test separately).
- Scores B (Sudoku and Maze B0-B3, GSM8K B0-B1) and C (GSM8K) with every one of the 80 refitted configurations
  per task: data/p2/stage16/<task>_<split>.npz (row index, labels, weights, binary logits (row, route, option, head),
  the 3 cases' log-probabilities (row, route, option, class), the hash of stage 15's thresholds.json).
- Replays every way and argmax at their frozen cutoffs, by setting, as part 1's stage 8 did, counting each run's
  action by its case at the stop (p2_cutoffs.replay_actions: the per-action false decisions of 2026-12-07, and the
  cases from which part 1's are summed).
- Part 1's reference: part 1's chosen heads (data/stage6/ refits) and AND rule (data/stage7/ cutoffs), not refitted,
  on all of B and C: part 1's 33 signals (part 2's 29 pooled and history columns and the clock), Route A from part 1's
  four of the nine vectors, and part 1's Route B features of its per-slot model fitted on all of A (stage 5's replays
  for part 1's chunks, route_b_part1.npz for the new ones). On part 1's chunks (B0, B1 and C of GSM8K) the logits must
  equal stage 8's saved ones, which checks part 2's rows against part 1's. Replayed like the ways.
- The heads on B and C: run-weighted log-loss, AUPRC and AUROC next to CV log-loss and overfitting on A.
  The 3-case head uses macro one-vs-rest areas. The conditional head uses the rows wrong now.
data/p2/stage16/results.json holds the replays and the metrics, B1-B3 also alone for Sudoku and Maze (B0 was read in
part 1). The aligned part 1 logits are in <task>_<split>_part1.npz. Both reports read these saved scores.

Run from the repo root in an approved CPU job (Sudoku's B has 240,000 rows; Route A takes 4.4 GB):
    .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_evaluate
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .evaluate_stopping import score_routes, selected_logits
from .hidden_states import ROUTE_A_NAMES, ROUTE_A_NAMES_V2, ROUTE_B_MODELS, ROUTE_B_NAMES
from .p2_cutoffs import replay_actions
from .p2_decisions import THRESHOLDS, WAYS, argmax_scores, cutoffs, grids_of, way_scores
from .p2_heads import BINARY_HEADS, OPTIONS, ROUTES, STAGE13, STAGE14, classes, score_configs
from .p2_models import log_loss_of
from .p2_recordings import chosen_loss
from .p2_rows import HEADS, P2, load_rows, sha256, sources, write_json
from .replay_rules import group_runs
from .run_recordings import CHUNKS, DATA
from .train_heads import HEADS as PART1_HEADS, Rows


STAGE16 = P2 / 'stage16'
SPLITS = {'sudoku': ('B',), 'maze': ('B',), 'gsm8k': ('B', 'C') if 'B4' in CHUNKS['gsm8k'] else ('B',)}
PART1_SIGNALS = 29  # part 1's pooled and history columns, which part 2 keeps first


def save_split(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)


def score_split(task, split, models, threshold_hash, loss):
    """Every configuration's outputs on a test split, saved once."""
    path = STAGE16 / f'{task}_{split}.npz'
    if path.exists():
        return path
    rows = load_rows(task, split, loss)
    outputs = score_configs(rows, models)
    n = len(rows)
    binary = np.full((n, len(ROUTES), len(OPTIONS), len(BINARY_HEADS)), np.nan)
    cases = np.full((n, len(ROUTES), len(OPTIONS), 3), np.nan)
    for (route, option, head), values in outputs.items():
        r, o = ROUTES.index(route), OPTIONS.index(option)
        if head == 'cases':
            cases[:, r, o] = values
        else:
            binary[:, r, o, BINARY_HEADS.index(head)] = values[:, 0]
    if np.isnan(binary).any() or np.isnan(cases).any():
        raise RuntimeError(f'{task} {split}: a configuration has no output')
    save_split(path, **rows.index, recordings=np.array(rows.recordings), W=rows.W, F=rows.F,
               cases_label=rows.labels('cases'), weight=rows.weight, routes=np.array(ROUTES),
               options=np.array(OPTIONS), binary_heads=np.array(BINARY_HEADS), binary=binary, cases=cases,
               stage15_sha256=np.array(threshold_hash))
    print(f'{task} {split}: scored {len(rows.recordings)} recordings, {n:,} rows', flush=True)
    return path


def read_split(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def outputs_of(scored, route, option, head):
    r, o = ROUTES.index(route), OPTIONS.index(option)
    if head == 'cases':
        return scored['cases'][:, r, o]
    return scored['binary'][:, r, o, BINARY_HEADS.index(head)][:, None]


def labels_of(scored, head):
    return scored['cases_label'] if head == 'cases' else (scored['W'] if head == 'W' else scored['F'])


def mask_of(scored, head):
    return scored['W'].astype(bool) if head == 'F_given_W' else np.ones(len(scored['W']), dtype=bool)


def new_chunk_rows(scored):
    """Rows from Sudoku and Maze B1–B3, the problems first tested in part 2."""
    new_recordings = [name.startswith(('B1_', 'B2_', 'B3_')) for name in scored['recordings']]
    return np.asarray(new_recordings)[scored['recording']]


def chosen_outputs(scored, selected):
    return {head: outputs_of(scored, selected[head]['route'], selected[head]['option'], head) for head in HEADS}


def areas(y, scores, weight):
    """Average precision and AUROC, macro one-vs-rest for the 3-case head."""
    if scores.shape[1] == 1:
        labels, values = (y,), (scores[:, 0],)
    else:
        labels = tuple(y == k for k in range(scores.shape[1]))
        values = scores.T
    if any(np.all(label) or not np.any(label) for label in labels):
        return {}
    return dict(auprc=float(np.mean([average_precision_score(label, value, sample_weight=weight)
                                     for label, value in zip(labels, values, strict=True)])),
                auroc=float(np.mean([roc_auc_score(label, value, sample_weight=weight)
                                     for label, value in zip(labels, values, strict=True)])))


def head_metrics(scored, cv, rows_subset=None):
    """Every configuration on a split: log-loss, AUPRC and AUROC beside CV on A."""
    keep = np.ones(len(scored['W']), dtype=bool) if rows_subset is None else rows_subset
    out = {}
    for head in HEADS:
        mask = mask_of(scored, head) & keep
        y, w = labels_of(scored, head)[mask], scored['weight'][mask]
        for route in ROUTES:
            for option in OPTIONS:
                z = outputs_of(scored, route, option, head)[mask]
                entry = dict(log_loss=log_loss_of(z[:, 0] if z.shape[1] == 1 else z, y, w, classes(head)))
                entry.update(areas(y, z, w))
                if head != 'cases':
                    entry['positive_rate'] = float(np.average(y, weights=w))
                config = cv['configs'][route][option][head]['selected']
                entry.update(cv_A=config['mean'], overfitting_A=config['overfitting'])
                out.setdefault(head, {}).setdefault(route, {})[option] = entry
    return out


def replay_ways(scored, ways, selected, rows_subset=slice(None)):
    """Each way and argmax at the frozen cutoffs, by setting."""
    outputs = chosen_outputs(scored, selected)
    index = {key: scored[key][rows_subset] for key in ('problem_id', 'pass_s', 'N', 'T')}
    W, F, weight = (scored[key][rows_subset] for key in ('W', 'F', 'weight'))
    results = {}
    for way in (*WAYS, 'argmax'):
        done, doomed = argmax_scores(outputs) if way == 'argmax' else way_scores(outputs, way)
        grids = grids_of(index, W, F, weight, done[rows_subset], doomed[rows_subset])
        results[way] = dict(settings=[replay_actions(g, *cutoffs(ways[way])) for g in grids])
    return results


def part1_rows(task, split, loss):
    """Part 1's feature rows (train_heads.Rows) of a test split, from part 2's recordings."""
    rows = load_rows(task, split, loss, route_b=False)
    names = rows.signal_names[:PART1_SIGNALS] + rows.signal_names[-4:]
    signals = np.concatenate((rows.signals[:, :PART1_SIGNALS], rows.clock), axis=1)
    hidden = rows.route_a[:, [ROUTE_A_NAMES_V2.index(name) for name in ROUTE_A_NAMES]]
    slot_logits = np.empty((len(rows), len(ROUTE_B_MODELS), len(ROUTE_B_NAMES)), dtype=np.float32)
    start = 0
    for source in sources(task, split, loss):
        with np.load(source.part1_route_b, allow_pickle=False) as data:
            values = data['vectors']
            if (tuple(data['models']) != ROUTE_B_MODELS or tuple(data['names']) != ROUTE_B_NAMES
                    or values.shape[:2] != (len(source.ids), len(data['passes']))):
                raise ValueError(f'{source.part1_route_b}: invalid part 1 Route B features')
        size = values.shape[0] * values.shape[1]
        slot_logits[start:start + size] = values.reshape(size, *values.shape[2:])
        start += size
    if start != len(rows):
        raise ValueError(f'{task} {split}: part 1 Route B features do not cover the rows')
    y = np.column_stack((rows.W, rows.F))
    index = {key: rows.index[key] for key in ('recording', 'problem_id', 'pass_s', 'N', 'T')}
    return Rows(signals, names, hidden, slot_logits, y, rows.weight, rows.fold, index, rows.recordings)


def part1_logits(task, split, loss, scored, frozen, stage7_hash):
    """Save part 1's frozen logits, checked against stage 8 and aligned with the part 2 score archive."""
    path = STAGE16 / f'{task}_{split}_part1.npz'
    if path.exists():
        data = read_split(path)
        if (data['stage7_sha256'].item() != stage7_hash
                or data['stage15_sha256'].item() != scored['stage15_sha256'].item()
                or data['logits'].shape != (len(scored['W']), len(PART1_HEADS))):
            raise ValueError(f'{path}: does not match the frozen reference or part 2 score archive')
        return data['logits'], int(data['recordings_checked'])
    refit_path = DATA / 'stage6' / task / 'models.joblib'
    if sha256(refit_path) != frozen['stage6_sha256']['models.joblib']:
        raise ValueError(f'{task}: part 1 refits changed after its thresholds were frozen')
    refits = joblib.load(refit_path)
    rows = part1_rows(task, split, loss)
    if (rows.recordings != scored['recordings'].tolist()
            or any(not np.array_equal(value, scored[key]) for key, value in rows.index.items())
            or not np.array_equal(rows.y, np.column_stack((scored['W'], scored['F'])))):
        raise ValueError(f'{task} {split}: part 1 and part 2 rows differ')
    routes = list(dict.fromkeys(frozen['selected'].values()))
    logits = score_routes(rows, refits, routes)
    z = selected_logits(logits, routes, frozen['selected'])
    with np.load(DATA / 'stage8' / f'{task}_{split}.npz', allow_pickle=False) as data:
        saved_routes = data['routes'].tolist()
        saved = selected_logits(data['logits'], saved_routes, frozen['selected'])
        saved_names = data['recordings'].tolist()
        saved_index = {key: data[key] for key in ('recording', 'problem_id', 'pass_s')}
    checked = 0
    for i, name in enumerate(rows.recordings):
        if name in saved_names:
            here = rows.index['recording'] == i
            there = saved_index['recording'] == saved_names.index(name)
            if (any(not np.array_equal(rows.index[key][here], saved_index[key][there])
                    for key in ('problem_id', 'pass_s'))
                    or not np.array_equal(z[here], saved[there])):
                raise ValueError(f'{name}: part 1 logits from part 2 rows differ from stage 8')
            checked += 1
    if checked != len(saved_names):
        raise ValueError(f'{task} {split}: some stage 8 recordings are missing from part 2')
    save_split(path, logits=z, recordings_checked=np.array(checked), stage7_sha256=np.array(stage7_hash),
               stage15_sha256=scored['stage15_sha256'])
    return z, checked


def replay_part1(scored, logits, frozen, rows_subset=slice(None)):
    index = {key: scored[key][rows_subset] for key in ('problem_id', 'pass_s', 'N', 'T')}
    y = np.column_stack((scored['W'][rows_subset], scored['F'][rows_subset]))
    grids = group_runs(index, y, logits[rows_subset], scored['weight'][rows_subset])
    return dict(selected=frozen['selected'], settings=[replay_actions(g, *cutoffs(frozen)) for g in grids])


def main():
    loss = chosen_loss()
    if loss is None:
        raise SystemExit('the per-slot loss is chosen at stage 11 (data/p2/route_b_models/loss.json)')
    thresholds = json.loads(THRESHOLDS.read_text())
    threshold_hash = sha256(THRESHOLDS)
    stage7 = DATA / 'stage7' / 'thresholds.json'
    part1 = json.loads(stage7.read_text())
    stage7_hash = sha256(stage7)
    results = dict(stage15_sha256=threshold_hash, tasks={})
    for task in CHUNKS:
        frozen = thresholds[task]
        if frozen['part1_reference']['stage7_sha256'] != stage7_hash:
            raise ValueError(f'{task}: part 1 thresholds changed after stage 15')
        for name, digest in frozen['stage14_sha256'].items():
            if sha256(STAGE14 / task / name) != digest:
                raise ValueError(f'{task}: stage 14 changed after stage 15')
        cv_path = STAGE13 / task / 'cv.json'
        if sha256(cv_path) != frozen['stage13_sha256']['cv.json']:
            raise ValueError(f'{task}: stage 13 complexity choices changed after stage 15')
        cv = json.loads(cv_path.read_text())
        selected = json.loads((STAGE14 / task / 'selected.json').read_text())['heads']
        models = joblib.load(STAGE14 / task / 'models.joblib')['models']
        results['tasks'][task] = {}
        for split in SPLITS[task]:
            scored = read_split(score_split(task, split, models, threshold_hash, loss))
            if scored['stage15_sha256'].item() != threshold_hash:
                raise ValueError(f'{task} {split}: scored with other frozen choices')
            entry = dict(ways=replay_ways(scored, frozen['ways'], selected), heads=head_metrics(scored, cv))
            logits, checked = part1_logits(task, split, loss, scored, part1[task], stage7_hash)
            entry['part1_reference'] = replay_part1(scored, logits, part1[task])
            entry['part1_reference']['recordings_checked_against_stage8'] = checked
            if task in ('sudoku', 'maze') and split == 'B':
                new = new_chunk_rows(scored)
                entry['heads_B1_B3'] = head_metrics(scored, cv, new)
                entry['ways_B1_B3'] = replay_ways(scored, frozen['ways'], selected, new)
                entry['part1_reference_B1_B3'] = replay_part1(scored, logits, part1[task], new)
            results['tasks'][task][split] = entry
            saved = {way: sum(s['passes_saved'] for s in v['settings']) / sum(s['budgeted_passes'] for s in v['settings'])
                     for way, v in entry['ways'].items()}
            print(f'{task} {split}: passes saved ' + ', '.join(f'{k} {v:.1%}' for k, v in saved.items()), flush=True)
    write_json(STAGE16 / 'results.json', results)
    print(f'Wrote {STAGE16 / "results.json"}')


if __name__ == '__main__':
    main()
