"""CPU checks of stage 12's queue and of part 2's rows and folds (stage 10), with generated recordings."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from law_refinement.adaptive_stopping import features, p2_recordings as q, p2_rows
from law_refinement.adaptive_stopping.hidden_states import ROUTE_A_NAMES_V2, ROUTE_B_MODELS, ROUTE_B_NAMES_V2, VERSION_2
from law_refinement.adaptive_stopping.run_recordings import recordings
from .test_p2_recorder import random_metrics
from .test_stage1 import CACHE


class QueueTests(unittest.TestCase):
    def test_recordings(self):
        runs = q.recordings_p2(('focal',))
        self.assertEqual(len(runs), 196)
        self.assertEqual(len({r.out for r in runs}), 196)
        third = [r for r in runs if r.mode == 'third']
        new = [r for r in runs if r.mode == 'first_v2']
        part1 = recordings()
        # Without part 1's per-slot models (PART1_REFERENCE is False), only part 1's A chunks are replayed: its B
        # chunks are recorded anew, with the same settings and seeds. Then come the 132 new chunks.
        self.assertFalse(q.PART1_REFERENCE)
        key = lambda r: (r.task, r.chunk, r.N, r.T, r.ids, r.seed, r.batch_size, r.name)  # noqa: E731
        self.assertEqual([key(r) for r in runs[:len(part1)]], [key(r) for r in part1])
        self.assertEqual([r.mode for r in runs[:len(part1)]],
                         ['third' if r.chunk.startswith('A') else 'first_v2' for r in part1])
        self.assertTrue(all(r.first == p.first for r, p in zip(runs, part1) if r.mode == 'third'))
        self.assertEqual(len(third), 32)
        self.assertEqual(len(new), 32 + 132)
        grid = {(N, 1.0) for N in (32, 64, 128, 256, 512)} | {(N, T) for N in (32, 128) for T in (0.1, 0.5, 2.0)}
        splits = q.queue.load_splits()
        for task in ('sudoku', 'maze'):
            used = {p for r in part1 if r.task == task for p in r.ids}
            for chunk in ('A1', 'A2', 'A3', 'B1', 'B2', 'B3'):
                entries = [r for r in new if r.task == task and r.chunk == chunk]
                self.assertEqual({(r.N, r.T) for r in entries}, grid)
                self.assertEqual({r.seed for r in entries}, {(100 if chunk[0] == 'A' else 200) + int(chunk[1])})
                ids = q.queue.chunk_ids(splits, task, chunk)
                self.assertTrue(all(r.ids == ids and r.batch_size == len(ids) for r in entries))
                self.assertTrue(used.isdisjoint(ids))
                used.update(ids)
        for r in third:
            cmd = r.command(2)
            self.assertIn('--repeat-from', cmd)
            self.assertEqual(cmd[cmd.index('--repeat-from') + 1], str(r.first))
            self.assertNotIn('--p2-part1-route-b', cmd)
            self.assertTrue(r.out.is_relative_to(q.P2 / 'replays'))
        for r in new:
            cmd = r.command(2)
            self.assertNotIn('--repeat-from', cmd)
            self.assertNotIn('--p2-part1-route-b', cmd)
            self.assertTrue(r.out.is_relative_to(q.P2 / 'recordings'))
            versions = cmd[cmd.index('--p2-route-b') + 1:]
            self.assertEqual([v.split('=')[0] for v in versions], ['plus_focal'])
            self.assertFalse({'--route-a', '--sample-hidden', '--route-b'} & set(cmd))
        both = q.recordings_p2(('logloss', 'focal'))[0]
        self.assertEqual(list(both.bundles()), ['plus_logloss', 'plus_focal'])
        pilot = q.recordings_p2(('focal',), pilot=True)
        self.assertEqual(len(pilot), 196)
        self.assertTrue(all(r.N == 8 and len(r.ids) == 8 and r.name.endswith(f'_fromN{r.planned_steps}')
                            and r.out.is_relative_to(q.P2 / 'pilot') for r in pilot))

    def test_status(self):
        third, new = (next(r for r in q.recordings_p2(('focal',), pilot=True) if r.mode == mode)
                      for mode in ('third', 'first_v2'))
        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            root = Path(directory)
            with (patch.object(q, 'P2', root), patch.object(q, 'MODELS_P2', root / 'models'),
                  patch.object(q, 'MODELS_P1', root / 'part1')):
                (root / 'models').mkdir()
                (root / 'part1').mkdir()
                for path in [*third.bundles().values(), *new.bundles().values(), new.part1_bundle]:
                    path.write_bytes(path.name.encode())
                hashes = {'prompt_ids': 'a'}
                for run in (third, new):
                    self.assertEqual(run.status(), 'pending')
                    run.out.mkdir(parents=True)
                    self.assertEqual(run.status(), 'incomplete')
                    (run.out / 'route_a.npz').touch()
                    (run.out / 'route_b.npz').touch()
                    study = dict(version=VERSION_2, mode=run.mode, trajectory_hashes=hashes,
                                 settings=dict(metrics=run.spec['metrics']),
                                 route_b_bundles={k: {'sha256': q.sha256(p)} for k, p in run.bundles().items()})
                    if run.mode == 'first_v2':
                        study['route_b_part1'] = {'sha256': q.sha256(run.part1_bundle)}
                        for name in (*q.FIRST_FILES, 'route_b_part1.npz'):
                            if name != 'meta.json':
                                (run.out / name).touch()
                    meta = dict(problem_ids=run.ids, steps=run.N, temperature=run.T, batch_size=run.batch_size,
                                seed=run.seed, settled_wrong_detection=study)
                    (run.out / 'meta.json').write_text(json.dumps(meta))
                with patch.object(q.part1.Recording, 'first_metadata', lambda self: {'trajectory_hashes': hashes}):
                    self.assertEqual(third.status(), 'done')
                with patch.object(q.part1.Recording, 'first_metadata', lambda self: {'trajectory_hashes': {}}):
                    self.assertEqual(third.status(), 'incomplete')
                self.assertEqual(new.status(), 'done')
                next(iter(new.bundles().values())).write_bytes(b'changed')
                self.assertEqual(new.status(), 'incomplete')


def write_recording(folder, ids, N, T, seed, d=4, versions=('plus_focal', 'minus_focal', 'plus_logloss')):
    """A first recording's metrics, step 0, meta.json and part 2's route files, with generated values."""
    folder.mkdir(parents=True)
    metrics, step0 = random_metrics(n_problems=len(ids), N=N, seed=seed)
    rng = np.random.default_rng(seed)
    metrics['correct_argmax'] = rng.random((len(ids), N)) < 0.6
    metrics['correct_argmax'][:, -1] = np.arange(len(ids)) % 2 == 0  # half of the problems end wrong
    np.savez(folder / 'metrics.npz', **metrics)
    np.savez(folder / 'step0.npz', **step0)
    (folder / 'meta.json').write_text(json.dumps(dict(steps=N, temperature=T, problem_ids=ids)))
    passes = features.pass_grid(N)
    a = rng.normal(size=(len(ids), len(passes), len(ROUTE_A_NAMES_V2), d)).astype(np.float32)
    b = rng.normal(size=(len(ids), len(passes), len(versions), len(ROUTE_B_MODELS),
                         len(ROUTE_B_NAMES_V2))).astype(np.float32)
    np.savez(folder / 'route_a.npz', passes=passes, names=ROUTE_A_NAMES_V2, vectors=a)
    np.savez(folder / 'route_b.npz', passes=passes, versions=np.array(versions), models=ROUTE_B_MODELS,
             names=ROUTE_B_NAMES_V2, vectors=b)
    return metrics, a, b


class RowsTests(unittest.TestCase):
    def test_rows_and_folds(self):
        with tempfile.TemporaryDirectory(dir=CACHE) as directory:
            root = Path(directory)
            sources = []
            truth = {}
            for k, (chunk, N, T, ids, new) in enumerate([('A0', 16, 1.0, [5, 6, 7], False),
                                                         ('A0', 8, 0.5, [5, 6, 7], False),
                                                         ('A1', 16, 1.0, [20, 21, 22, 23, 24, 25], True)]):
                folder = root / f'rec{k}'
                truth[k] = write_recording(folder, ids, N, T, seed=k)
                sources.append(p2_rows.Source('toy', chunk, N, T, ids, f'rec{k}', folder, folder,
                                              folder / 'part1.npz', new))
            part1 = dict(toy=dict(base=dict(N=16, T=1.0), seed=0, problem_ids=[5, 6, 7], fold=[0, 3, 1]))
            (root / 'part1.json').write_text(json.dumps(part1))
            with (patch.object(p2_rows, 'sources', lambda task, split, loss=None: sources),
                  patch.object(p2_rows, 'PART1_FOLDS', root / 'part1.json'),
                  patch.object(p2_rows, 'FOLDS', root / 'folds.json'),
                  patch.object(p2_rows, 'base_setting', lambda task: (16, 1.0)),
                  patch.object(p2_rows, 'N_FOLDS', 3)):
                manifest = p2_rows.fold_manifest()
                self.assertEqual(manifest['toy']['problem_ids'], [5, 6, 7, 20, 21, 22, 23, 24, 25])
                self.assertEqual(manifest['toy']['fold'][:3], [0, 3, 1])
                self.assertEqual(sorted(manifest['toy']['new']['fold']), [0, 0, 1, 1, 2, 2])
                self.assertEqual(manifest['toy']['new']['wrong_at_base'],
                                 [bool(v) for v in ~truth[2][0]['correct_argmax'][:, -1]])
                self.assertEqual(p2_rows.fold_manifest(), manifest)
                rows = p2_rows.load_rows('toy', 'A', 'focal')
                bad = json.loads((root / 'folds.json').read_text())
                bad['toy']['fold'][0] = 2
                (root / 'folds.json').write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, 'changed'):
                    p2_rows.fold_manifest()
            expected_rows = [features.read_rows_v2(source.trajectory) for source in sources]
        start = 0
        for k, source in enumerate(sources):
            expected = expected_rows[k]
            size = expected['X'].size // expected['X'].shape[-1]
            here = slice(start, start + size)
            np.testing.assert_array_equal(rows.signals[here], expected['X'].reshape(size, -1))
            np.testing.assert_array_equal(rows.W[here], expected['W'].ravel())
            np.testing.assert_array_equal(rows.F[here], np.repeat(expected['F'], len(expected['passes'])))
            np.testing.assert_array_equal(rows.route_a[here], truth[k][1].reshape(size, *truth[k][1].shape[2:]))
            np.testing.assert_array_equal(rows.route_b['plus'][here], truth[k][2][:, :, 0].reshape(size, 6, 12))
            self.assertNotIn('minus', rows.route_b)
            np.testing.assert_array_equal(rows.index['recording'][here], k)
            start += size
        self.assertEqual(len(rows), start)
        self.assertEqual(rows.base_F, {p: bool(~truth[k][0]['correct_argmax'][i, -1])
                                       for k in (0, 2) for i, p in enumerate(sources[k].ids)})
        np.testing.assert_array_equal(rows.fold[rows.index['problem_id'] == 6], 3)
        np.testing.assert_allclose(np.bincount(rows.run, weights=rows.weight), 1)
        np.testing.assert_array_equal(rows.labels('cases'), np.where(~rows.W, 0, np.where(rows.F, 1, 2)))
        np.testing.assert_array_equal(p2_rows.route_b_features(rows, 'plus', 'own'),
                                      rows.route_b['plus'][np.arange(len(rows)), rows.fold])


if __name__ == '__main__':
    unittest.main()
