"""Stage 12's check (part 2): verify the replays and the new recordings, then refresh the dashboard.

PLAN_P2.md §5.3, in the form of part 1's data/stage3_postflight.py (new recordings, without the sample of block
outputs) and data/stage5_postflight.py (replays).
- Replays (mode third): the queue's status (trajectory hashes equal to the first recording's, bundle hashes), Route
  A's nine vectors with part 1's four equal to part 1's route_a.npz bit for bit, and Route B's features.
- New recordings (mode first_v2): settings, problems, scored decodes of every pass and of step 0, the generated
  slots, the untempered entropy, part 2's 42 signals and labels, Route A's nine vectors, Route B's features, part 1's
  Route B features (route_b_part1.npz), no sample of block outputs, and the same initial tokens in every setting
  of a chunk.
Writes data/p2/stage12_verification.json and refreshes dashboard/data/ with part 1's pilot and full recordings and
the new ones (the replays have no trajectory files of their own). --pilot checks data/p2/pilot/ only.

Run from the repo root in an approved CPU job after the recording job:
    .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_postflight
"""

import argparse
import json
import subprocess
import sys
from collections import Counter

import numpy as np

from . import features
from .hidden_states import (ROUTE_A_NAMES, ROUTE_A_NAMES_V2, ROUTE_B_MODELS, ROUTE_B_NAMES, ROUTE_B_NAMES_V2,
                            VERSION_2)
from .p2_recordings import PART1_REFERENCE, P2, chosen_loss, recordings_p2
from .run_recordings import DATA, ROOT, recordings


WIDTHS = {'sudoku': 512, 'maze': 256, 'gsm8k': 768}
DECODERS = ('sample', 'argmax')
GPU = 'NVIDIA A100-SXM4-40GB'


def check_decodes(path, correct, first_pass):
    seen = np.zeros_like(correct, dtype=bool)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            index = (DECODERS.index(row['decoder']), row['problem'], row['step'] - first_pass)
            assert all(0 <= i < n for i, n in zip(index, seen.shape)), (path, index)
            assert not seen[index] and row['correct'] == correct[index], (path, index)
            seen[index] = True
    assert seen.all(), f'{path}: missing scored decodes'


def check_routes(run, n, passes):
    shape = (n, len(passes))
    with np.load(run.out / 'route_a.npz', allow_pickle=False) as data:
        vectors = data['vectors']
        assert tuple(data['names']) == ROUTE_A_NAMES_V2 and np.array_equal(data['passes'], passes)
        assert vectors.shape == (*shape, len(ROUTE_A_NAMES_V2), WIDTHS[run.task]) and vectors.dtype == np.float32
        assert np.isfinite(vectors).all(), 'nonfinite Route A vectors'
    with np.load(run.out / 'route_b.npz', allow_pickle=False) as data:
        b = data['vectors']
        assert tuple(data['versions']) == tuple(run.bundles()), 'unexpected Route B versions'
        assert tuple(data['models']) == ROUTE_B_MODELS and tuple(data['names']) == ROUTE_B_NAMES_V2
        assert np.array_equal(data['passes'], passes)
        assert b.shape == (*shape, len(run.bundles()), len(ROUTE_B_MODELS), len(ROUTE_B_NAMES_V2))
        assert b.dtype == np.float32 and np.isfinite(b).all(), 'nonfinite Route B features'
    return vectors


def verify_replay(run):
    assert run.status() == 'done', 'missing or mismatched replay'
    n, passes = len(run.ids), features.pass_grid(run.N)
    vectors = check_routes(run, n, passes)
    with np.load(run.first / 'route_a.npz', allow_pickle=False) as data:
        part1 = data['vectors']
        assert tuple(data['names']) == ROUTE_A_NAMES
    same = vectors[:, :, [ROUTE_A_NAMES_V2.index(name) for name in ROUTE_A_NAMES]]
    assert np.array_equal(same, part1), "part 1's four Route A vectors differ from part 1's route_a.npz"
    return json.loads((run.out / 'meta.json').read_text())


def verify_new(run):
    assert run.status() == 'done', 'missing or incomplete recording'
    folder = run.out
    meta = json.loads((folder / 'meta.json').read_text())
    study = meta['settled_wrong_detection']
    n, N = len(run.ids), run.N
    passes = features.pass_grid(N)
    assert study['version'] == VERSION_2 and study['mode'] == 'first_v2' and not study['sample_hidden']
    assert meta['num_problems'] == n and meta['model'] == run.spec['model'] and meta['versions']['gpu'] == GPU
    assert study['passes'] == passes.tolist()
    assert (folder / 'config.yaml').stat().st_size > 0 and (folder / 'run.log').stat().st_size > 0
    assert not (folder / 'hidden.npy').exists() and not (folder / 'hidden_index.npz').exists()
    with (folder / 'problems.jsonl').open() as stream:
        problems = [json.loads(line) for line in stream]
    assert [row['problem'] for row in problems] == list(range(n))
    key = 'gsm8k_test_index' if run.task == 'gsm8k' else 'dataset_index'  # the recorder's key of the problem's id
    assert [row[key] for row in problems] == run.ids
    with np.load(folder / 'metrics.npz') as metrics, np.load(folder / 'step0.npz') as initial:
        gen_len = metrics['gen_len']
        assert gen_len.shape == (n,) and (gen_len > 0).all()
        assert np.array_equal(metrics['prompt_len'] + gen_len, np.full(n, meta['context_length']))
        gen_mask = np.arange(int(gen_len.max())) < gen_len[:, None]
        assert np.array_equal(metrics['gen_mask'], gen_mask)
        correct = np.stack([metrics[f'correct_{name}'] for name in DECODERS])
        correct0 = np.stack([initial[f'correct_{name}'] for name in DECODERS])
        assert correct.shape == (2, n, N) and correct0.shape == (2, n)
        assert np.isin(correct, (0, 1)).all() and np.isin(correct0, (0, 1)).all()
        entropy = metrics['entropy_untempered']
        assert entropy.shape == (n, N, gen_mask.shape[1])
        assert np.all(np.isfinite(entropy), where=gen_mask[:, None, :])
    check_decodes(folder / 'decodes.jsonl', correct, 1)
    check_decodes(folder / 'decodes_step0.jsonl', correct0[..., None], 0)
    rows = features.read_rows_v2(folder)
    assert rows['X'].shape == (n, len(passes), 42) and np.isfinite(rows['X']).all()
    assert np.allclose(rows['weights'].sum(axis=1), 1)
    assert np.array_equal(rows['W'], correct[1][:, passes - 1] == 0)
    assert np.array_equal(rows['F'], correct[1, :, -1] == 0)
    check_routes(run, n, passes)
    if PART1_REFERENCE:
        with np.load(folder / 'route_b_part1.npz', allow_pickle=False) as data:
            b = data['vectors']
            assert tuple(data['models']) == ROUTE_B_MODELS and tuple(data['names']) == ROUTE_B_NAMES
            assert np.array_equal(data['passes'], passes)
            assert b.shape == (n, len(passes), len(ROUTE_B_MODELS), len(ROUTE_B_NAMES)) and np.isfinite(b).all()
    hashes = study['trajectory_hashes']
    return meta, tuple(hashes[key] for key in ('prompt_ids', 'topk_id0', 'sample_id0'))


def refresh_dashboard(new_runs):
    """Part 1's dashboard links (pilot and full first recordings) and the new recordings, then the builder."""
    source = DATA / 'dashboard_recordings'
    links = [(r.spec['model'], r.name, r.first) for r in recordings(pilot=True) + recordings()]
    links += [(r.spec['model'], r.name, r.out) for r in new_runs]
    for model, name, target in links:
        link = source / model / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            assert link.resolve() == target.resolve(), f'{link}: unexpected target'
        else:
            link.symlink_to(target, target_is_directory=True)
    subprocess.run([sys.executable, '-u', 'scripts/build_dashboard.py', '--raw-dir', str(source), '--offline'],
                   cwd=ROOT, check=True)
    index = (ROOT / 'dashboard/data/index.js').read_text().strip()
    payload = json.loads(index.removeprefix('LAWDash.addIndex(').removesuffix(');'))
    assert {e['path'] for e in payload['experiments']} == {f'{model}/{name}' for model, name, _ in links}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    loss = chosen_loss()
    if loss is None:
        raise SystemExit('the per-slot loss is chosen at stage 11 (data/p2/route_b_models/loss.json)')
    runs = recordings_p2((loss,), pilot=args.pilot)
    counts, sizes, hosts, jobs = Counter(), Counter(), Counter(), Counter()
    starts = {}
    for run in runs:
        try:
            if run.mode == 'third':
                meta = verify_replay(run)
            else:
                meta, starter = verify_new(run)
                assert starts.setdefault((run.task, run.chunk), starter) == starter, 'initial tokens differ'
        except (AssertionError, OSError, ValueError, KeyError) as exc:
            raise RuntimeError(f'{run.out}: {exc}') from exc
        counts[run.mode, run.task] += 1
        hosts[meta['machine']['host']] += 1
        jobs[meta['machine']['slurm_job_id']] += 1
        sizes[run.mode] += sum(f.stat().st_size for f in run.out.iterdir() if f.is_file())
        print(f'Verified {sum(counts.values())}/{len(runs)} {run.mode} {run.task}/{run.name}', flush=True)
    summary = dict(recordings={f'{mode} {task}': count for (mode, task), count in counts.items()},
                   runs=sum(len(r.ids) for r in runs), problem_passes=sum(len(r.ids) * r.N for r in runs),
                   matching_starts=sum(r.mode == 'first_v2' for r in runs) - len(starts), bytes=sizes, hosts=hosts,
                   jobs=jobs, loss=loss)
    print(json.dumps(summary, indent=2), flush=True)
    if not args.pilot:
        (P2 / 'stage12_verification.json').write_text(json.dumps(summary, indent=2) + '\n')
        refresh_dashboard([r for r in runs if r.mode == 'first_v2'])


if __name__ == '__main__':
    main()
