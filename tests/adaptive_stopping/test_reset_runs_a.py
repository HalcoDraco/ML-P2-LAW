"""CPU tests of the fresh runs of A (reset_runs_a.py) and of the statistics of the reset report's first two figures
(reset_policies.py).

    OMP_NUM_THREADS=1 python -m unittest -v tests.adaptive_stopping.test_reset_runs_a   # from the repository root
"""

import json
import sys
import tempfile
import threading
import unittest
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from law_refinement.adaptive_stopping import reset_policies as rp
from law_refinement.adaptive_stopping import reset_runs_a as ra
from law_refinement.adaptive_stopping.p2_recordings import queue


@dataclass(eq=False)
class FakeRecording:
    """A recording whose command sleeps, then writes its meta.json and its name to `made` (or exits 1)."""
    name: str
    out: Path
    made: Path
    fail: bool = False
    task: str = 'sudoku'
    N: int = 8
    T: float = 1.0
    ids: list = field(default_factory=lambda: [0, 1])
    spec: dict = field(default_factory=lambda: {'model': 'fake'})

    def status(self):
        if (self.out / 'meta.json').is_file():
            return 'done'
        return 'incomplete' if self.out.exists() else 'pending'

    def mem_gib(self):
        return 4.0

    def command(self, workers):
        script = ('import json, pathlib, sys, time; time.sleep(0.3); out = pathlib.Path(sys.argv[1]); '
                  'out.mkdir(parents=True, exist_ok=True); open(sys.argv[2], "a").write(out.name + "\\n"); '
                  'sys.exit(1) if sys.argv[3] == "1" else (out / "meta.json").write_text(json.dumps('
                  'dict(gpu_stage_s=1.0, accuracy_final=0.5, num_problems=2)))')
        return [sys.executable, '-c', script, str(self.out), str(self.made), '1' if self.fail else '0']


class SharedQueueTests(unittest.TestCase):
    def recordings(self, folder, count, fail=()):
        return [FakeRecording(f'r{k}', folder / 'recordings' / f'r{k}', folder / 'made.txt', k in fail)
                for k in range(count)]

    def test_two_jobs_make_every_recording_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            status = {}

            def job(name):
                status[name] = ra.run_shared(self.recordings(folder, 9), ['0'], 2, 1, 0.0, data=folder)

            jobs = [threading.Thread(target=job, args=(name,)) for name in ('a', 'b')]
            for thread in jobs:
                thread.start()
            for thread in jobs:
                thread.join(60)
            made = (folder / 'made.txt').read_text().split()
            self.assertEqual(status, {'a': 0, 'b': 0})
            self.assertEqual(sorted(made), sorted(f'r{k}' for k in range(9)))
            self.assertEqual(len(list((folder / 'claims').iterdir())), 9)
            self.assertTrue(all(r.status() == 'done' for r in self.recordings(folder, 9)))
            # a job started after the others finds nothing left
            self.assertEqual(ra.run_shared(self.recordings(folder, 9), ['0'], 2, 1, 0.0, data=folder), 0)
            self.assertEqual(len((folder / 'made.txt').read_text().split()), 9)

    def test_a_failure_stops_the_job_and_keeps_its_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(ra.run_shared(self.recordings(folder, 4, fail={0}), ['0'], 1, 1, 0.0, data=folder), 1)
            self.assertEqual((folder / 'made.txt').read_text().split(), ['r0'])
            self.assertEqual([p.name for p in (folder / 'claims').iterdir()], ['fake__r0'])
            self.assertFalse(ra.claim(self.recordings(folder, 1)[0], folder / 'claims'))


class FreshRecordingTests(unittest.TestCase):
    def test_one_fresh_recording_per_recording_of_a(self):
        pairs = ra.fresh_recordings()
        self.assertEqual(len(pairs), 98)
        self.assertEqual(sorted({r.task for r, _ in pairs}), sorted(ra.TASKS))
        runs = {(r.task, r.N, r.T, p) for r, _ in pairs for p in r.ids}
        self.assertEqual(len(runs), sum(len(r.ids) for r, _ in pairs))
        self.assertEqual(len(runs), 17_140)
        self.assertEqual(len({r.out for r, _ in pairs}), len(pairs))
        for run, source in pairs:
            k = int(source.chunk[1:])
            self.assertEqual((run.task, run.chunk, run.N, run.T, run.ids),
                             (source.task, source.chunk, source.N, source.T, list(source.ids)))
            self.assertEqual(run.seed, ra.SEED_BASE + k)
            self.assertEqual(run.name, source.name.replace(f'_seed{queue.SEED_BASE["A"] + k}', f'_seed{run.seed}'))
            self.assertTrue(run.out.is_relative_to(ra.RESETS_A / 'recordings'))
            command = run.command(4)
            for option, value in (('--seed', run.seed), ('--steps', run.N), ('--temperature', run.T),
                                  ('--batch-size', run.batch_size), ('--out-dir', run.out)):
                self.assertEqual(command[command.index(option) + 1], str(value))
            self.assertEqual(command[command.index('--problems') + 1], ','.join(map(str, source.ids)))


class RightPassTests(unittest.TestCase):
    def test_first_right_pass_and_the_end(self):
        right = np.array([[0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 0, 1]], dtype=np.int8)
        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder) / 'metrics.npz', correct_argmax=right)
            first, ends = ra.right_passes(folder, 5, 4)
            with self.assertRaises(ValueError):
                ra.right_passes(folder, 5, 5)
        np.testing.assert_array_equal(first, [3, 1, 0, 1, 2])
        np.testing.assert_array_equal(ends, [True, False, False, True, True])


class FigureStatisticTests(unittest.TestCase):
    def test_bins_of_the_first_right_pass(self):
        bins, bounds = rp.first_right_bins(np.array([1 / 512, 1 / 256, 1.0, 0.5, 0.75]), min_runs=1)
        np.testing.assert_array_equal(bins, [0, 1, 3, 2, 3])
        self.assertEqual(bounds, [(0.0, 1 / 512), (1 / 512, 1 / 256), (0.25, 0.5), (0.5, 1.0)])
        for outside in (0.0, 1.5):
            with self.assertRaises(ValueError):
                rp.first_right_bins(np.array([outside]))

    def test_sparse_bins_join_their_sparser_neighbour(self):
        counts = {1 / 128: 5, 1 / 64: 30, 1 / 32: 3, 1 / 16: 40, 1 / 8: 25, 1 / 4: 2}
        share = np.repeat(list(counts), list(counts.values()))
        bins, bounds = rp.first_right_bins(share, min_runs=20)
        # 2 joins 25, then 3 joins 30 (sparser than 40), then 5 joins 33
        np.testing.assert_array_equal(np.bincount(bins), [38, 40, 27])
        self.assertEqual(bounds, [(1 / 256, 1 / 32), (1 / 32, 1 / 16), (1 / 16, 1 / 4)])
        self.assertTrue(np.all(np.diff(bins[np.argsort(share, kind='stable')]) >= 0))
        bins, bounds = rp.first_right_bins(np.full(7, 0.3), min_runs=20)  # too few for any bin: one bin
        self.assertEqual((bins.tolist(), bounds), ([0] * 7, [(0.25, 0.5)]))

    def test_share_ending_right_and_its_interval(self):
        rng = np.random.default_rng(5)
        problems = rng.integers(0, 40, size=600)
        group = rng.integers(0, 3, size=600)
        right = rng.random(600) < np.array([0.9, 0.5, 0.1])[group]
        runs, share, low, high = rp.share_ending_right(right, group, problems, 3)
        for g in range(3):
            self.assertEqual(runs[g], (group == g).sum())
            self.assertAlmostEqual(share[g], right[group == g].mean())
            self.assertTrue(low[g] < share[g] < high[g])
        # a single problem: every resample is the data itself
        runs, share, low, high = rp.share_ending_right(np.array([1, 0, 1]), np.zeros(3, int), np.zeros(3, int), 1)
        np.testing.assert_allclose([runs[0], share[0], low[0], high[0]], [3, 2 / 3, 2 / 3, 2 / 3])


if __name__ == '__main__':
    unittest.main()
