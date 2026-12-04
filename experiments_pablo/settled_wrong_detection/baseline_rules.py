"""Single-threshold baseline: the old rules' form, refitted on this study's runs.

Pablo's request of 2026-12-04. The rules of learned_detection/old/ (settle detection, O14, and wrong
detection, O12) put a threshold on one per-pass signal. Here they get this study's runs, labels and
false-positive criterion, so that only the predictor differs from the heads:

- Signals: the old studies' 15 (scripts/stopping_rules.py: 7 metrics at the worst slot or the mean,
  and the share of changed tokens), over all generated slots of the argmax decode, at the pass grid.
  No task regions and no sampled decode.
- Done stops when its signal is on the settled side of a constant threshold, the settle rule's form.
  Doomed fires when its signal is on the unsettled side of another constant threshold, the wrong
  detector's form. Done wins a simultaneous hit, as in replay_rules.replay.
- Each setting (N, T) gets its own pair, as each old rule was fitted at its one setting. On A, each
  rule takes the signal whose rule alone saves the most passes with at most 1% false positives. Then
  replay_rules.choose_thresholds sets both thresholds together, as stage 7 did for the heads.
- For the ROC curves, each head gets the signal with the highest run-weighted AUROC on A, pooled over
  settings like the heads' curves, with "unsettled" as the prediction of "wrong".
- data/baseline/choices.json is written before B and C are read. B and C are then tested once with
  the replay of stage 8. The labels are checked against the rows of stages 6 and 8.
"""

import fcntl
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import roc_auc_score

from .features import labels, pass_grid
from .replay_rules import RunGrid, choose_thresholds, replay
from .run_recordings import DATA, ROOT, recordings

sys.path.insert(0, str(ROOT / 'scripts'))
import build_dashboard as bd  # noqa: E402  (METRICS)
import stopping_rules as sr   # noqa: E402  (load, signal: the old rules' signals)


OUT = DATA / 'baseline'
SIGNALS = OUT / 'signals'
CHOICES = OUT / 'choices.json'
RESULTS = OUT / 'results.json'
HEADS = ('W', 'F')
METRIC_KEYS = tuple(k for k, v in bd.METRICS.items() if v.get('settled'))
SPECS = tuple(f'{m}:{agg}' for m in METRIC_KEYS for agg in ('worst', 'mean')) + ('change',)
OFF = -np.inf  # a disabled rule's score: no cutoff fires on it


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)


def held_out(recording):
    """'A', 'B' or 'C' (GSM8K's extra test, chunk B4)."""
    return 'C' if recording.chunk == 'B4' else recording.chunk[0]


def recording_signals(recording):
    """The 15 signals at the pass grid, (spec, problem, grid pass), and W, for one first recording.

    Cached in data/baseline/signals/<model>/<recording>.npz, keyed by the recording's meta.json.
    """
    path = SIGNALS / recording.spec['model'] / f'{recording.name}.npz'
    meta_hash = sha256(recording.first / 'meta.json')
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            if data['meta_sha256'].item() == meta_hash and tuple(data['specs']) == SPECS:
                return {key: data[key] for key in data.files}
    d = sr.load(recording.first, 'argmax')
    passes = pass_grid(recording.N)
    meta_ids = d['meta'].get('problem_ids')
    if d['N'] != recording.N or meta_ids != recording.ids:
        raise ValueError(f'{recording.first}: steps or problems differ from the queue')
    values, settled = [], []
    for spec in SPECS:
        x, direction = sr.signal(d, 'all', spec)
        values.append(x[:, passes - 1])
        settled.append(direction)
    W, _ = labels(d['correct'], passes)
    out = dict(X=np.stack(values).astype(np.float32), settled=np.array(settled), W=W, passes=passes,
               ids=np.array(recording.ids), specs=np.array(SPECS), meta_sha256=np.array(meta_hash))
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        np.savez_compressed(temporary, **out)
        temporary.replace(path)
    return out


def scores(signals):
    """q = +log10 x for a signal whose low values mean settled, -log10 x otherwise, as in settle.py:
    high q looks unsettled, and a NaN counts as +inf. Clipped to finite values in the same order."""
    sign = np.where(signals['settled'] == 'high', -1.0, 1.0)[:, None, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        q = sign * np.log10(signals['X'].astype(np.float64))
    return np.clip(np.where(np.isnan(q), np.inf, q), -1e300, 1e300)


def setting_groups(runs):
    """{(N, T): (q, W, ids)} with the problems of every recording at that setting, in run order."""
    parts = {}
    for run in runs:
        signals = recording_signals(run)
        parts.setdefault((run.N, run.T), []).append((scores(signals), signals['W'], signals['ids']))
    return {key: (np.concatenate([p[0] for p in group], axis=1), np.concatenate([p[1] for p in group]),
                  np.concatenate([p[2] for p in group])) for key, group in sorted(parts.items())}


def grid(N, T, W, done_q, doomed_q):
    """Done fires when -q > its cutoff (settled side), doomed when q > its cutoff (unsettled side)."""
    off = np.full(W.shape, OFF)
    return RunGrid(N, T, pass_grid(N), W, off if done_q is None else -done_q,
                   off if doomed_q is None else doomed_q)


def best_signal(q, N, T, W, rule):
    """The signal whose rule alone saves the most passes on A within 1% false positives;
    ties go to fewer false positives, then to the order of SPECS."""
    ranked = []
    for k in range(len(SPECS)):
        g = grid(N, T, W, q[k], None) if rule == 'done' else grid(N, T, W, None, q[k])
        _, (result,) = choose_thresholds([g])
        ranked.append((-result['passes_saved'], result[rule]['false_positives'], k))
    return min(ranked)[2]


def signal_label(spec):
    """The old reports' name of a signal (settle.py), e.g. 'max TV distance to step s−1'."""
    if spec == 'change':
        return 'share of changed tokens'
    metric, agg = spec.split(':')
    how = 'mean' if agg == 'mean' else ('max' if bd.METRICS[metric]['settled'] == 'low' else 'min')
    label = bd.METRICS[metric]['label']
    if not label[:2].isupper():  # keep acronyms (JS, TV)
        label = label[0].lower() + label[1:]
    return f'{how} {label}'


def threshold_text(spec, settled, cut, rule):
    """The rule in the signal's own units: done fires on the settled side, doomed on the other.

    A rule fires when its score exceeds the cutoff, which sits just below a recorded score, so it
    fires at that score or beyond: the bound shown is inclusive.
    """
    if not np.isfinite(cut):
        return 'never'
    first = np.nextafter(np.float64(cut), np.inf)  # the smallest score that fires
    # done: q <= -first; doomed: q >= first; with q = +log10 x (low settled) or -log10 x (high settled).
    bound = -first if rule == 'done' else first
    below = (rule == 'done') == (settled == 'low')
    with np.errstate(over='ignore', under='ignore'):
        tau = np.power(10.0, bound if settled == 'low' else -bound)
    if tau == 0:  # the clipped score of x = 0: the rule fires only on an exact zero
        return '= 0'
    if np.isinf(tau):  # the clipped score of a NaN: the rule fires only where the signal is undefined
        return 'NaN only'
    return f"{'≤' if below else '≥'} {tau:.4g}"


def choose_on_A(runs):
    choices = {}
    for task in dict.fromkeys(r.task for r in runs):
        task_runs = [r for r in runs if r.task == task]
        settings, pooled = [], []
        for (N, T), (q, W, ids) in setting_groups(task_runs).items():
            k_done, k_doomed = best_signal(q, N, T, W, 'done'), best_signal(q, N, T, W, 'doomed')
            cuts, (result,) = choose_thresholds([grid(N, T, W, q[k_done], q[k_doomed])])
            settled = recording_signals(task_runs[0])['settled']
            settings.append(dict(
                N=N, T=T, runs=len(ids), done_signal=SPECS[k_done], doomed_signal=SPECS[k_doomed],
                score_cutoffs=[c if np.isfinite(c) else None for c in cuts],
                done_threshold=threshold_text(SPECS[k_done], settled[k_done], cuts[0], 'done'),
                doomed_threshold=threshold_text(SPECS[k_doomed], settled[k_doomed], cuts[1], 'doomed'),
                replay_A=result))
            pooled.append((q, W, len(pass_grid(N))))
            print(f'{task} N={N} T={T:g}: done {SPECS[k_done]} {settings[-1]["done_threshold"]}, '
                  f'doomed {SPECS[k_doomed]} {settings[-1]["doomed_threshold"]}, '
                  f'{result["passes_saved"]:,} of {result["budgeted_passes"]:,} passes saved on A', flush=True)
        roc = {}
        for h, head in enumerate(HEADS):
            q = np.concatenate([p[0].reshape(len(SPECS), -1) for p in pooled], axis=1)
            y = np.concatenate([(p[1] if head == 'W' else np.repeat(p[1][:, -1:], p[2], axis=1)).ravel()
                                for p in pooled])
            weight = np.concatenate([np.full(p[1].size, 1 / p[2]) for p in pooled])
            auc = [roc_auc_score(y, q[k], sample_weight=weight) for k in range(len(SPECS))]
            k = int(np.argmax(auc))
            roc[head] = dict(signal=SPECS[k], auroc_A=float(auc[k]))
        choices[task] = dict(settings=settings, roc=roc,
                             signals_sha256={r.name: sha256(SIGNALS / r.spec['model'] / f'{r.name}.npz')
                                             for r in task_runs})
    return choices


def check_labels(runs, saved, split):
    """Our W and F rows equal those the heads were fitted (A) or tested (B, C) on."""
    with np.load(saved, allow_pickle=False) as data:
        names = data['recordings'].tolist()
        y = np.column_stack((data['W'], data['F'])) if 'W' in data.files else data['y']
        index = {key: data[key] for key in ('recording', 'problem_id', 'pass_s')}
    if sorted(names) != sorted(r.name for r in runs):
        raise ValueError(f'{saved}: other recordings than the baseline {split} runs')
    for run in runs:
        signals = recording_signals(run)
        rows = index['recording'] == names.index(run.name)
        W = signals['W']
        if (not np.array_equal(index['problem_id'][rows], np.repeat(signals['ids'], W.shape[1]))
                or not np.array_equal(index['pass_s'][rows], np.tile(signals['passes'], len(W)))
                or not np.array_equal(y[rows], np.column_stack((W.ravel(), np.repeat(W[:, -1], W.shape[1]))))):
            raise ValueError(f'{run.name}: labels differ from {saved}')


def test_frozen(runs, choices):
    results = {}
    for task, choice in choices.items():
        for name, digest in choice['signals_sha256'].items():
            model = next(r.spec['model'] for r in runs if r.task == task)
            if sha256(SIGNALS / model / f'{name}.npz') != digest:
                raise ValueError(f'{name}: signals of A changed after the choices were frozen')
        results[task] = {}
        for split in ('B', 'C') if task == 'gsm8k' else ('B',):
            split_runs = [r for r in runs if r.task == task and held_out(r) == split]
            check_labels(split_runs, DATA / 'stage8' / f'{task}_{split}.npz', split)
            frozen = {(s['N'], s['T']): s for s in choice['settings']}
            settings = []
            for (N, T), (q, W, _) in setting_groups(split_runs).items():
                s = frozen[N, T]
                cuts = [np.inf if c is None else c for c in s['score_cutoffs']]
                g = grid(N, T, W, q[SPECS.index(s['done_signal'])], q[SPECS.index(s['doomed_signal'])])
                settings.append(replay(g, *cuts))
            results[task][split] = dict(settings=settings)
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'baseline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runs = recordings()
        if not CHOICES.exists():
            train = [r for r in runs if held_out(r) == 'A']
            for task in dict.fromkeys(r.task for r in train):
                check_labels([r for r in train if r.task == task], DATA / 'stage6' / task / 'oof.npz', 'A')
            write_json(CHOICES, choose_on_A(train))
            print(f'Frozen choices: {CHOICES} ({sha256(CHOICES)})', flush=True)
        choices = json.loads(CHOICES.read_text())
        results = test_frozen(runs, choices)
        write_json(RESULTS, dict(choices_sha256=sha256(CHOICES), tasks=results))
        print(f'Test results: {RESULTS}', flush=True)


if __name__ == '__main__':
    main()
