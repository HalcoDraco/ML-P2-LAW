"""CPU checks for the sweep schedules, launch recipes, report figure and paired comparisons."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from law_refinement.schedule_sweep import figure, full, paired_tests, pilot, run, summarize
from law_refinement.schedule_sweep.schedules import (
    BASELINE, FIGURE_TASKS, FIGURE_TEMPERATURES, FIGURE_TIMES, TEMPERATURES, Setting, temperature_at,
    temperature_values, time_values)

STEPS = 256

# Figure A7 as printed. Rows: Lab, Linear, Log, t=1, t=0. Columns: 2, 1, 0, 4→0, 3→0, 2→0, 1→0.
REPORT = {
    'sudoku-hard': ['97.5 96.1 88.5 95.7 97.0 97.5 95.8', '97.5 96.1 88.3 95.7 97.0 97.5 95.9',
                    '97.3 95.8 88.1 95.2 96.8 97.2 95.8', '95.7 96.0 87.3 96.4 97.2 97.3 96.1',
                    '85.2 78.8 67.7 83.4 84.3 85.5 79.4'],
    'maze-hard': ['86.0 87.5 87.5 87.0 87.6 87.5 87.5', '85.9 87.4 87.5 86.9 87.7 87.5 87.5',
                  '86.1 87.5 87.4 86.8 87.6 87.7 87.4', '63.8 84.7 85.0 85.7 86.1 85.9 85.6',
                  '83.8 85.5 85.6 85.6 86.2 85.8 85.9'],
    'gsm8k-ft50k': ['23.2 45.6 42.5 57.7 58.5 60.5 60.4', '23.7 45.9 42.6 58.4 59.4 61.1 60.4',
                    '25.2 48.1 40.0 55.6 57.1 60.6 60.6', '0.0 1.1 36.3 43.2 46.4 48.4 49.0',
                    '0.0 0.2 0.1 0.1 0.1 0.1 0.1'],
}


class TimeSchedules(unittest.TestCase):
    def test_lab_keeps_the_lab_grid(self):
        self.assertIsNone(time_values('lab', STEPS))

    def test_values_at_each_pass(self):
        for j in range(STEPS):
            u = j / (STEPS - 1)
            expected = {'const1': 1.0, 'const0': 0.0, 'linear': 1 - u, 'linear-to-0.5': 1 - 0.5 * u,
                        'log': 1 - math.log(1 + 9 * u) / math.log(10), 'cosine': (1 + math.cos(math.pi * u)) / 2}
            for spec, value in expected.items():
                self.assertAlmostEqual(time_values(spec, STEPS)[j], value, places=12, msg=(spec, j))

    def test_endpoints_and_order(self):
        for spec in ('linear', 'log', 'cosine'):
            values = time_values(spec, STEPS)
            self.assertEqual(len(values), STEPS)
            self.assertEqual(values[0], 1.0)
            self.assertAlmostEqual(values[-1], 0.0, places=12)
            self.assertTrue(all(a > b for a, b in zip(values, values[1:])), spec)

    def test_rejects_unknown_schedules(self):
        for spec in ('quadratic', 'linear-to-1.5'):
            with self.assertRaises(ValueError):
                time_values(spec, STEPS)


class TemperatureSchedules(unittest.TestCase):
    def test_constant_and_annealed(self):
        for remaining in (1.0, 0.5, 0.0):
            self.assertEqual(temperature_at('const2', remaining), 2.0)
            self.assertEqual(temperature_at('const0', remaining), 0.0)
            self.assertEqual(temperature_at('const0.1', remaining), 0.1)
            self.assertEqual(temperature_at('linear4', remaining), 4 * remaining)

    def test_values_at_each_pass(self):
        for spec in TEMPERATURES:
            values = temperature_values(spec, STEPS)
            self.assertEqual(len(values), STEPS)
            amplitude = float(spec[-1])
            self.assertEqual(values[0], amplitude)
            self.assertEqual(values[-1], 0.0 if spec.startswith('linear') else amplitude)
            for j in (1, 100, 254):
                expected = amplitude * (1 - j / (STEPS - 1)) if spec.startswith('linear') else amplitude
                self.assertAlmostEqual(values[j], expected, places=12)


class Grid(unittest.TestCase):
    def test_full_sweep_settings(self):
        settings = full.sweep_settings(gsm=False)
        self.assertEqual(len(settings), 5 * 7)
        self.assertEqual(len(set(settings)), len(settings))
        self.assertEqual(settings[0], BASELINE)
        self.assertEqual({s.time for s in settings}, {'lab', 'const1', 'const0', 'linear', 'log'})
        self.assertEqual({s.temperature for s in settings}, set(TEMPERATURES))
        gsm = full.sweep_settings(gsm=True)
        self.assertEqual(gsm[0], Setting('lab', 'const0.1'))
        self.assertEqual(gsm[1:], settings)

    def test_names_and_sizes(self):
        self.assertEqual(full.name(Setting('cosine', 'linear4')), 't-cosine_T-linear4')
        self.assertEqual(full.SIZES, {'sudoku-hard': 2000, 'maze-hard': 1000, 'gsm8k-ft50k': 1319})
        self.assertEqual(full.STEPS, 256)
        self.assertEqual(pilot.TIMES, ('const1', 'const0', 'linear', 'log', 'cosine'))
        self.assertEqual(set(full.TIME_SCHEDULES), set(FIGURE_TIMES) | {'cosine'})

    def test_figure_grid_is_in_the_sweeps(self):
        self.assertEqual(set(FIGURE_TEMPERATURES), set(TEMPERATURES))
        self.assertLessEqual(set(FIGURE_TIMES), set(full.TIME_SCHEDULES))


class Recipes(unittest.TestCase):
    def test_catalog_and_hashes(self):
        self.assertEqual(len(run.CATALOG), 48)
        self.assertTrue(all(item['method'] == 'sweep' for item in run.CATALOG.values()))
        run.verify()

    def test_commands(self):
        out = Path('OUT')
        line = run.command('evaluation/maze/schedule-sweeps/cosine-const2', out)
        self.assertEqual(line[1:6], ['-m', 'law_refinement.schedule_sweep.full', 'maze-hard', 'OUT',
                                     '--time-schedule'])
        self.assertEqual(line[6:9], ['cosine', '--temperature', 'const2'])
        for kind, module in (('small', 'pilot'), ('full', 'full')):
            line = run.command(f'evaluation/sudoku/schedule-sweeps/{kind}', out)
            self.assertEqual(line[:4], ['bash', str(run.WATCH), kind, 'OUT'])
            self.assertEqual(line[5:], ['-m', f'law_refinement.schedule_sweep.{module}', 'sudoku-hard', 'OUT'])
        self.assertTrue(run.WATCH.is_file())


class ScheduleFigure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = figure.load()

    def test_table_holds_the_105_cells(self):
        with open(figure.ACCURACY_CSV, newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 105)
        self.assertEqual(set(self.table), {(task, t, T) for task in FIGURE_TASKS for t in FIGURE_TIMES
                                           for T in FIGURE_TEMPERATURES})
        for row in rows:
            from_counts = 100 * int(row['correct']) / int(row['total'])
            self.assertLessEqual(abs(float(row['accuracy']) - from_counts), 0.005001)

    def test_values_match_the_report(self):
        for task, lines in REPORT.items():
            printed = [[f'{value:.1f}' for value in row] for row in figure.grid(self.table, task)]
            self.assertEqual(printed, [line.split() for line in lines], task)

    def test_draw(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'schedules.pdf'
            figure.draw(self.table, output)
            self.assertTrue(output.read_bytes().startswith(b'%PDF-'))


class ScheduleComparisons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = paired_tests.replay(paired_tests.COUNTS_CSV)

    def test_varying_clocks(self):
        variable_times = {'lab', 'linear', 'log'}
        contrasts = [row for row in self.rows if row['family'] == 'matched_temperature'
                     and {row['time_a'], row['time_b']} <= variable_times]
        self.assertEqual(len(contrasts), 63)
        self.assertAlmostEqual(min(row['p_holm'] for row in contrasts), .1286, places=4)

    def test_gsm8k_against_lab_baseline(self):
        comparison = next(row for row in self.rows if row['family'] == 'baseline'
                          and row['task'] == 'gsm8k-ft50k' and row['time_b'] == 'linear'
                          and row['temperature_b'] == 'linear2')
        self.assertEqual((comparison['correct_a'], comparison['correct_b']), ('705', '806'))
        self.assertAlmostEqual(comparison['delta_pp'], 7.66, places=2)
        self.assertAlmostEqual(comparison['p_holm'], 2.30e-8, places=10)


class SummarizeSweeps(unittest.TestCase):
    def test_full_grid_from_batches_and_gsm8k_continuation(self):
        sizes = dict.fromkeys(FIGURE_TASKS, 2)
        with tempfile.TemporaryDirectory() as folder, patch.dict(full.SIZES, sizes):
            root = Path(folder)
            sources = {}
            for task in FIGURE_TASKS:
                gsm = task == 'gsm8k-ft50k'
                task_sources = [root / task]
                if gsm:
                    task_sources.append(root / 'gsm8k-continuation')
                for source in task_sources:
                    source.mkdir()
                    metadata = dict(model=task, steps=STEPS, dataset_size=2, checkpoint='weights',
                                    cuda_device='A100', batch_size=2)
                    (source / 'metadata.json').write_text(json.dumps(metadata))
                sources[task] = task_sources

                for setting in full.sweep_settings(gsm):
                    control = setting == (full.GSM_CONTROL if gsm else BASELINE)
                    destination = task_sources[-1] if gsm and not control else task_sources[0]
                    label = full.name(setting)
                    batch_path = destination / label / 'batch-000.json'
                    batch_path.parent.mkdir()
                    records = [dict(index=i, ground_truth=f'truth-{i}') for i in range(2)]
                    scores = [dict(index=i, correct=i == 0 or not control) for i in range(2)]
                    if gsm:
                        batch_path.with_suffix('.scored.json').write_text(json.dumps(scores))
                    else:
                        for record, score in zip(records, scores, strict=True):
                            record['exact'] = score['correct']
                            record['correct'] = False if task == 'sudoku-hard' else score['correct']
                    batch_path.write_text(json.dumps(dict(batch=0, setting=label, records=records, prior_sha256='prior')))

            accuracy, counts = summarize.summarize(sources)
            self.assertEqual(len(accuracy), 105)
            self.assertEqual(len(counts), 313)
            self.assertEqual((accuracy[0]['task'], accuracy[0]['correct']), ('sudoku-hard', 2))
            self.assertEqual((counts[0]['correct_a'], counts[0]['correct_b'], counts[0]['b_only']), (1, 2, 1))
            counts_path = root / 'paired_counts.csv'
            summarize.write(counts_path, counts)
            self.assertEqual(len(paired_tests.replay(counts_path)), len(counts))


if __name__ == '__main__':
    unittest.main()
