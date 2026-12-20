"""Cross-check rendered reports, training and reset coverage. Publish a machine-readable completion record."""
import json
import nbformat
import numpy as np
from scripts.registry import checkpoint_identity
from .setup_study import DATA, HERE, P2, TASKS, MODELS, REUSED
from . import reports, evaluate, replication
from experiments_pablo.settled_wrong_detection.lib.p2_rows import sha256, write_json


def read(path):
    return json.loads(path.read_text())


def main():
    models = read(DATA / 'compatibility.json')
    checks = read(P2 / 'stage12_verification.json')
    assert checks['recordings'] == 196 and checks['runs'] == 34280
    one, five = read(replication.one.VERIFICATION), read(replication.five.VERIFICATION)
    assert one['fresh_runs'] == 17140 and one['fresh_runs'] + five['fresh_runs'] == 171400
    assert five['distinct_starts_per_run'] == {'5': 34280}
    reused = read(DATA / 'reused.json')
    training = read(P2 / 'route_b_models' / 'training.json')['tasks']
    for task in REUSED:
        assert training[task]['plus_logloss']['sha256'] == reused['tasks'][task]['bundle_sha256']
        assert models[task]['sha256'] == reused['tasks'][task]['checkpoint']['sha256']
    for run in replication.originals() + replication.fresh():
        meta = read(run.out / 'meta.json')
        assert meta['model'] == MODELS[run.task]
        settings = meta['settled_wrong_detection']['settings']
        assert checkpoint_identity(settings['checkpoint_source']) == checkpoint_identity(models[run.task]['source'])
        assert settings['gpu'] == 'NVIDIA A100-SXM4-40GB' and settings['ema']
    assert {f.name for f in evaluate.evaluation.STAGE16.glob('*.npz')} == {t + '_B.npz' for t in TASKS}
    evaluate.freeze()
    frontier = evaluate.frontier.frontier_results()
    best = evaluate.best.best_results()
    _, choices = evaluate.settled.choices()
    results = {}
    for task, n in zip(TASKS, (11000, 5500, 640), strict=True):
        cv = read(P2 / 'stage13' / task / 'cv.json')
        configs = sum(len(option) for route in cv['configs'].values() for option in route.values())
        assert configs == 80 and cv['runs'] == n
        fold = read(P2 / 'reset_frontier' / 'fold_models' / (task + '_check.json'))
        assert fold['largest_difference'] <= fold['tolerance']
        splits = frontier['tasks'][task]['splits']
        assert set(splits) == {'A', 'B'} and all(s['runs'] == n for s in splits.values())
        assert choices[f'{task}/signals'].shape == (15, cv['rows'])
        for rule, heads in evaluate.settled.LEARNED.items():
            areas = choices[f'{task}/{rule}/cv_areas']
            assert len(areas) == 20 ** len(heads) and np.isfinite(areas).all()
        test = best['tasks'][task]
        assert test['test'] == 'B' and len(test['ways']) == 4
        np.testing.assert_allclose(test['full_run_accuracy'], splits['B']['full_run_accuracy'])
        results[task] = dict(runs_per_split=n, configs=configs, logistic_warnings=len(cv['logistic_not_converged']),
                             max_fold_difference=fold['largest_difference'], B_accuracy=test['full_run_accuracy'])
    rendered = {}
    for name in reports.EXPECTED:
        path = HERE / (name + '.ipynb')
        book = nbformat.read(path, as_version=4)
        assert reports.INIT in book.cells[1].source
        rendered[name] = dict(outputs=reports.validate(name, book), sha256=sha256(path))
    result = dict(models=models, checks=checks, fresh_runs=171400, tasks=results, notebooks=rendered,
                  reused=dict(tasks=list(REUSED), manifest=sha256(DATA / 'reused.json')),
                  thresholds=sha256(evaluate.decisions.THRESHOLDS), choices=sha256(evaluate.settled.CHOICES),
                  best=sha256(evaluate.best.RESULTS), frontier=sha256(evaluate.frontier.RESULTS))
    write_json(DATA / 'verified.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
