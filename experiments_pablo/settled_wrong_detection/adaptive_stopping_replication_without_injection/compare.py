"""Compare this replication with the first one and the original checkpoints. Writes COMPARISON_SUMMARY.md.

Each replication is read in its own process, because setup_study binds the library's paths on import.
The original checkpoints' rows are those of the first replication's COMPARISON_SUMMARY.md.
"""
import importlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = 'experiments_pablo.settled_wrong_detection'
STUDIES = {'with': 'adaptive_stopping_replication', 'without': HERE.name}
TASKS = {'sudoku': 'Sudoku', 'maze': 'Maze', 'gsm8k': 'GSM8K'}
POLICIES = ('reset_done', 'resets_up_to_2', 'resets_up_to_3', 'resets_up_to_4', 'resets_up_to_5')
TARGETS = (100, 99, 98, 95)


def numbers(study):
    importlib.import_module(f'{PKG}.{study}.setup_study')
    from experiments_pablo.settled_wrong_detection.lib import reset_best_accuracy as best, settled_detection as sd
    assert sd.TARGETS == TARGETS
    out = {}
    for task, row in best.best_results()['tasks'].items():
        assert row['test'] == 'B'
        accuracy = {(way, p): v[p]['accuracy'] for way, v in row['ways'].items() for p in POLICIES}
        (way, policy), top = max(accuracy.items(), key=lambda kv: kv[1])
        chain, baseline = sd.summary(task, 'B', 'chain_risk'), sd.summary(task, 'B', 'baseline_setting')
        out[task] = dict(full=row['full_run_accuracy'], best=top, best_rule=way, best_policy=policy,
                         saved=[float(x) for x in chain['saved']], kept=[float(x) for x in chain['kept']],
                         area=float(chain['area']), baseline_area=float(baseline['area']))
    return out


def paired_sudoku(replicates=2000, seed=20261220):
    """Sudoku's full-run accuracy on B, without minus with carry injection, paired by puzzle: the last pass's
    argmax correctness of the same puzzles, settings and seeds in both replications, resampling the puzzles."""
    import numpy as np
    roots = {key: HERE.parent / study / 'data' / 'p2' / 'recordings' for key, study in STUDIES.items()}
    models = {'with': 'sudoku-persistent-8-injection', 'without': 'sudoku-persistent-8-without-injection'}
    names = sorted(p.name for p in (roots['with'] / models['with']).glob('B*'))
    assert names == sorted(p.name for p in (roots['without'] / models['without']).glob('B*')) and len(names) == 44
    correct, problems, settings = {k: [] for k in models}, [], []
    for name in names:
        ids = None
        for key, model in models.items():
            folder = roots[key] / model / name
            with np.load(folder / 'metrics.npz') as z:
                correct[key].append(z['correct_argmax'][:, -1].astype(float))
            rows = [json.loads(line)['dataset_index'] for line in (folder / 'problems.jsonl').read_text().splitlines()]
            assert ids is None or rows == ids, name
            ids = rows
        problems += ids
        settings += [name.split('_', 1)[1].rsplit('_n', 1)[0]] * len(ids)
    a, b = (np.concatenate(correct[k]) for k in models)
    problems, settings = np.asarray(problems), np.asarray(settings)
    unique, index = np.unique(problems, return_inverse=True)
    assert len(unique) == 1000 and len(a) == 11000
    gap = np.bincount(index, weights=b - a, minlength=len(unique))   # per puzzle, summed over its 11 settings
    draws = np.random.default_rng(seed).integers(0, len(unique), size=(replicates, len(unique)))
    boot = 100 * gap[draws].sum(1) / (len(unique) * 11)
    by_setting = {s: (100 * a[settings == s].mean(), 100 * b[settings == s].mean()) for s in dict.fromkeys(settings)}
    return dict(with_=100 * a.mean(), without=100 * b.mean(), diff=100 * (b - a).mean(),
                interval=[float(x) for x in np.percentile(boot, [2.5, 97.5])], by_setting=by_setting,
                lower_everywhere=all(w > o for w, o in by_setting.values()), replicates=replicates, seed=seed)


def original():
    """The original checkpoints' rows, as the first replication's summary gives them."""
    lines = (HERE.parent / STUDIES['with'] / 'COMPARISON_SUMMARY.md').read_text().splitlines()
    rows, inside = {}, False
    for line in lines:
        if line.startswith('| Task (old checkpoints, B)'):
            inside = True
        elif inside and line.startswith('| ') and not line.startswith('| ---'):
            cells = [c.strip().rstrip('%') for c in line.strip('|').split('|')]
            task = {v: k for k, v in TASKS.items()}[cells[0]]
            rows[task] = dict(full=float(cells[1]) / 100, best=float(cells[2]) / 100,
                              saved=[float(c) for c in cells[3:7]])
        elif inside and not line.strip():
            break
    return rows


def table(title, rows, extra=False):
    head = ['Task', 'Full-run accuracy', 'Best accuracy (reset policies 1–5)',
            *[f'Chain passes saved ({t}% target on A)' for t in TARGETS]]
    if extra:
        head += ['Chain accuracy kept (100% target)', 'Chain area above 95%']
    out = [f'| {title} | ' + ' | '.join(head[1:]) + ' |', '| --- | ' + ' | '.join('---:' for _ in head[1:]) + ' |']
    for task, r in rows.items():
        cells = [f"{100 * r['full']:.2f}%", f"{100 * r['best']:.2f}%", *[f'{s:.1f}%' for s in r['saved']]]
        if extra:
            cells += [f"{r['kept'][0]:.2f}%", f"{r['area']:.2f}"]
        out.append(f'| {TASKS[task]} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def deltas(title, new, old):
    out = [f'| {title} | Full-run accuracy | Best accuracy (reset policies 1–5) | '
           + ' | '.join(f'Chain passes saved ({t}% target on A)' for t in TARGETS) + ' |',
           '| --- | ' + ' | '.join('---:' for _ in range(2 + len(TARGETS))) + ' |']
    for task in new:
        a, b = new[task], old[task]
        cells = [f"{100 * (a['full'] - b['full']):+.2f} pp", f"{100 * (a['best'] - b['best']):+.2f} pp",
                 *[f'{x - y:+.1f} pp' for x, y in zip(a['saved'], b['saved'])]]
        out.append(f'| {TASKS[task]} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def main():
    data = HERE / 'data' / 'comparison.json'
    results = {}
    for key, study in STUDIES.items():
        text = subprocess.run([sys.executable, '-m', f'{PKG}.{HERE.name}.compare', '--study', study],
                              check=True, capture_output=True, text=True).stdout
        results[key] = json.loads(text.splitlines()[-1])
    paired = paired_sudoku()
    results['sudoku_paired_full_run'] = paired
    data.write_text(json.dumps(results, indent=2) + '\n')
    old, with_, without = original(), results['with'], results['without']
    lo, hi = paired['interval']
    settings = ' · '.join(f'{s.replace("steps", "N=").replace("_T", ", T=")}: {w:.1f} → {o:.1f}'
                          for s, (w, o) in paired['by_setting'].items())
    parts = [
        '# Adaptive stopping: Sudoku checkpoint without carry injection',
        'All numbers are on B. Accuracy is the full run\'s at $N$. The best accuracy is the highest over the four '
        'learned rules and reset policies 1–5, each at its most accurate cutoffs on A. The Chain columns give '
        'the passes saved on B at the cutoffs chosen on A for 100, 99, 98 and 95% of A\'s correct answers. '
        'Maze and GSM8K use the same checkpoints and recordings in both replications, and every saved score '
        'matches, so only Sudoku changes. The original rows are those of the '
        f'[first replication\'s summary](../{STUDIES["with"]}/COMPARISON_SUMMARY.md).',
        table('Task (original checkpoints, B)', old),
        table('Task (team checkpoints, Sudoku with carry injection, B)', with_, extra=True),
        table('Task (team checkpoints, Sudoku without carry injection, B)', without, extra=True),
        deltas('Task (without − with carry injection)', without, with_),
        f"**Sudoku's full-run accuracy, paired by puzzle.** Without minus with carry injection: "
        f"{paired['diff']:+.2f} pp, 95% interval [{lo:+.2f}, {hi:+.2f}] over {paired['replicates']:,} resamples of "
        f"B's 1,000 puzzles (each in all 11 settings; seed {paired['seed']}), so the drop is resolved. "
        f"Lower at {'every one' if paired['lower_everywhere'] else 'not every one'} of the 11 settings "
        f"(accuracy %, with → without): {settings}.",
        deltas('Task (without carry injection − original)', without, old),
        'Most accurate rule and policy on B, without carry injection: ' + '; '.join(
            f"{TASKS[t]} {r['best_rule']}, {r['best_policy']}" for t, r in without.items()) + '.',
    ]
    (HERE / 'COMPARISON_SUMMARY.md').write_text('\n\n'.join(parts) + '\n')
    print((HERE / 'COMPARISON_SUMMARY.md').read_text())


if __name__ == '__main__':
    if sys.argv[1:2] == ['--study']:
        print(json.dumps(numbers(sys.argv[2])))
    else:
        main()
