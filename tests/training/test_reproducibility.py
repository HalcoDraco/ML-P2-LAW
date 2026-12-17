"""Tests of the paired training comparisons (Table 1) and of the Persistent States pilots' timing callback."""
import gzip
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hydra
import numpy as np
import torch
from transformers import AutoTokenizer

from law_refinement.paths import RESULTS
from law_refinement.training import paired_accuracy, run
from law_refinement.training.persistent_timing import PersistentTiming
from tests.training.test_strategies import dataloader, tiny_config

TIMING_RECIPES = ['training/maze/law-maze-persistent/35297622', 'training/sudoku/law-sudoku-persistent/35154443',
                  'training/sudoku/law-sudoku-persistent/35154445', 'training/sudoku/law-sudoku-persistent/35154447']


class PairedAccuracyTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rows = paired_accuracy.scratch_rows(paired_accuracy.OUTCOMES)

    def row(self, task, grid, model, reference='Baseline'):
        [row] = [r for r in self.rows if (r['task'], r['grid'], r['reference'], r['model'])
                 == (task, grid, reference, model)]
        return row

    def test_table_1_comparisons(self):
        self.assertEqual(len(self.rows), 54)
        # Report, Results: Sudoku Persistent 75/25 -1.55 [-2.55, -0.55], p = 0.0776; Maze +3.50 [1.30, 5.70], p = 0.0491.
        sudoku = self.row('sudoku', 'official-180', 'Persistente sin')
        maze = self.row('maze', 'official-800', 'Persistente sin')
        self.assertEqual((sudoku['delta_pp'], sudoku['ci95_low_pp'], sudoku['ci95_high_pp']), (-1.55, -2.55, -0.55))
        self.assertEqual((maze['delta_pp'], maze['ci95_low_pp'], maze['ci95_high_pp']), (3.5, 1.3, 5.7))
        self.assertEqual((round(sudoku['p_holm'], 4), round(maze['p_holm'], 4)), (0.0776, 0.0491))
        # Table 1's accuracies and asterisks (Holm-adjusted p < 0.05) of the 75/25 rows.
        expected = {('sudoku', 'official-180', 'On-policy sin'): (1883, True),
                    ('sudoku', 'official-180', 'Persistente sin'): (1888, False),
                    ('maze', 'official-800', 'On-policy sin'): (886, False),
                    ('maze', 'official-800', 'Persistente sin'): (899, True)}
        for (task, grid, model), (correct, significant) in expected.items():
            row = self.row(task, grid, model)
            self.assertEqual((row['model_correct'], row['p_holm'] < 0.05), (correct, significant))
            self.assertEqual(row['ref_correct'], {'sudoku': 1919, 'maze': 864}[task])

    def test_holm_adjustment_is_monotone(self):
        ordered = sorted(self.rows, key=lambda row: row['p_exact'])
        adjusted = [row['p_holm'] for row in ordered]
        self.assertEqual(adjusted, sorted(adjusted))
        self.assertTrue(all(row['p_exact'] <= row['p_holm'] <= 1 for row in self.rows))

    def test_shipped_csv_is_current(self):
        shipped = (RESULTS / 'training' / 'from_scratch_comparisons.csv').read_bytes()
        written = io.StringIO(newline='')
        paired_accuracy.write_csv(self.rows, written)
        self.assertEqual(written.getvalue().encode(), shipped)

    def test_vectors_are_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'outcomes.json.gz'
            with gzip.open(path, 'wt') as target:
                json.dump({'maze': {'official-800': {'A': '1' * 999, 'B': '0' * 1000}}}, target)
            with self.assertRaises(ValueError):
                paired_accuracy.scratch_rows(path)

    def test_curriculum_on_synthetic_evaluations(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = {}
            for task, array in paired_accuracy.CURRICULUM_ARRAYS.items():
                field = 'correct' if task == 'sudoku' else 'valid_solution'
                size = paired_accuracy.TASK_SIZES[task]
                names = [f'pilot-36584371/{task}/released-control', f'replication-controls-36920064/{task}']
                names += [f'{task}-v{variant}-seed1-{array}/eval' for variant in range(1, 5)]
                for name in names:
                    if task == 'maze' and name.startswith('replication-controls-'):
                        scores = files[task, names[0]]
                    else:
                        scores = rng.integers(0, 2, size)
                    files[task, name] = scores
                    records = [{'ground_truth': f'problem-{i}', field: int(s)} for i, s in enumerate(scores)]
                    (root / name).mkdir(parents=True)
                    rng.shuffle(records)
                    (root / name / 'results.json').write_text(json.dumps({'records': records}))
            rows = paired_accuracy.curriculum_rows(root)
        self.assertEqual([row['checkpoint'] for row in rows],
                         ['Released', 'V1', 'V2', 'V3', 'V4', 'Replication'] * 2)
        control = files['maze', 'pilot-36584371/maze/released-control']
        model = files['maze', 'replication-controls-36920064/maze']
        replication = rows[-1]
        self.assertEqual(replication['correct'], model.sum())
        self.assertAlmostEqual(replication['delta_pp'], 100 * (model.sum() - control.sum()) / 1000)
        self.assertLessEqual(replication['bonferroni_low_pp'], replication['paired_low_pp'])
        self.assertLessEqual(replication['paired_low_pp'], replication['delta_pp'])
        self.assertLessEqual(replication['delta_pp'], replication['paired_high_pp'])
        self.assertEqual((replication['paired_low_pp'], replication['paired_high_pp']), (0.0, 0.0))


class PersistentTimingTest(unittest.TestCase):

    def test_recipes_instantiate_the_callback(self):
        run.register_callback_modules()
        for key in TIMING_RECIPES:
            with self.subTest(recipe=key):
                cfg, _ = run.recipe(key)
                self.assertIsInstance(hydra.utils.instantiate(cfg['callbacks']['persistent_timing']),
                                      PersistentTiming)

    def test_hooks_on_a_tiny_persistent_run(self):
        """Seeded CPU updates of a tiny Persistent States model, with the callback's hooks around each one."""
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            config, model_class = tiny_config('training/sudoku/law-sudoku-persistent/35154443')
            torch.manual_seed(1)
            tokenizer = dataloader.get_tokenizer(config)
            with patch.object(AutoTokenizer, 'from_pretrained', return_value=SimpleNamespace(pad_token='pad')):
                model = model_class(config, tokenizer)
            trainer = SimpleNamespace(accumulate_grad_batches=1, world_size=1, num_nodes=1, node_rank=0,
                                      num_devices=1, local_rank=0, global_step=0, barebones=False)
            model._trainer = trainer
            model.log = lambda *args, **kwargs: None
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.optim.lr)
            batch = {'input_ids': torch.randint(1, len(tokenizer), (4, 16)),
                     'attention_mask': torch.ones(4, 16, dtype=torch.long)}
            callback = PersistentTiming()
            with patch.object(torch.cuda, 'synchronize'):  # the pilots timed GPU batches; this runs on the CPU
                for step in range(30, 36):  # timing starts at update 32
                    trainer.global_step = step
                    callback.on_train_batch_start(trainer, model, batch, step)
                    optimizer.zero_grad()
                    loss = model.training_step(batch, step)
                    loss.backward()
                    optimizer.step()
                    callback.on_train_batch_end(trainer, model, {'loss': loss.detach()}, batch, step)
            self.assertEqual(len(callback.times), 4)
            # The pilots required more than 256 started trajectories; a tiny run starts far fewer.
            with self.assertRaises(AssertionError):
                callback.on_train_end(trainer, model)
            model.pool['age'][0] = model.pool['lifetime'][0] + 1
            with self.assertRaises(AssertionError):
                callback.on_train_batch_end(trainer, model, {'loss': loss.detach()}, batch, 36)
        finally:
            torch.set_num_threads(threads)

    def test_report(self):
        callback = PersistentTiming()
        callback.times = [0.5, 1.5]
        summary = {}
        trainer = SimpleNamespace(logger=SimpleNamespace(experiment=SimpleNamespace(summary=summary)))
        module = SimpleNamespace(refinements=8, pool={'trajectories_started': torch.tensor(300)})
        directory = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                with redirect_stdout(io.StringIO()):
                    callback.on_train_end(trainer, module)
                report = json.loads(Path('timing.json').read_text())
            finally:
                os.chdir(directory)
        self.assertEqual(report, summary)
        self.assertEqual((report['refinements'], report['measured_steps'], report['trajectories_started']),
                         (8, 2, 300))
        self.assertAlmostEqual(report['projected_gpu_hours'], 1.0 * 20_000 / 3600)
        self.assertAlmostEqual(report['projected_chf'], report['projected_gpu_hours'] * 0.2)


if __name__ == '__main__':
    unittest.main()
