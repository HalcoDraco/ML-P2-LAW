"""Stage 12's check (part 2): verify the replays and the new recordings.

- Replays (mode third): the queue's status (trajectory hashes equal to the first recording's, bundle hashes), Route
  A's nine vectors with part 1's four equal to the first recording's route_a.npz bit for bit, and Route B's features.
- New recordings (mode first_v2): settings, problems, scored decodes of every pass and of step 0, the generated
  slots, the untempered entropy, part 2's 42 signals and labels, Route A's nine vectors, Route B's features (and
  part 1's, route_b_part1.npz, only with PART1_REFERENCE), no sample of block outputs, and the same initial tokens
  in every setting of a chunk.
Writes <output>/p2/stage12_verification.json. --pilot checks <output>/p2/pilot/ only.

Run from the repo root in a CPU job after the recordings:
    python -m law_refinement.adaptive_stopping.p2_postflight
On the cluster, pipeline.recordings (originals) runs verify_replay and verify_new on every recording.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter

import numpy as np

from . import config, features
from .hidden_states import (ROUTE_A_NAMES, ROUTE_A_NAMES_V2, ROUTE_B_MODELS, ROUTE_B_NAMES, ROUTE_B_NAMES_V2,
                            VERSION_2)
from .p2_recordings import PART1_REFERENCE, P2, chosen_loss, recordings_p2
from .run_recordings import DATA, ROOT, recordings


WIDTHS = {'sudoku': 512, 'maze': 256, 'gsm8k': 768}
DECODERS = ('sample', 'argmax')
GPU = config.GPU  # every recording comes from this GPU model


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    loss = chosen_loss()
    if loss is None:
        raise SystemExit('the per-slot loss is chosen at stage 11 (p2/route_b_models/loss.json in the output folder)')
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


if __name__ == '__main__':
    main()
