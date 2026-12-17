"""Build the accuracy and comparison tables from complete full-sweep batch outputs."""

import argparse
import csv
from itertools import combinations, product
import json
from pathlib import Path

from law_refinement.paths import OUTPUTS
from law_refinement.schedule_sweep.full import GSM_CONTROL, SIZES, STEPS, TIMES, name, sweep_settings
from law_refinement.schedule_sweep.schedules import BASELINE, FIGURE_TASKS, FIGURE_TEMPERATURES, FIGURE_TIMES, Setting


def read_json(path):
    return json.loads(path.read_text())


def outcomes(task, folders):
    """Align correctness by problem index while checking dataset coverage and shared initial tokens."""
    gsm = task == 'gsm8k-ft50k'
    score_field = 'exact' if task == 'sudoku-hard' else 'correct'
    settings = sweep_settings(gsm)
    scores = {setting: {} for setting in settings}
    prior_hashes, answers = {}, {}
    reference_protocol = None
    size = SIZES[task]
    for folder in folders:
        metadata = read_json(folder / 'metadata.json')
        if (metadata['model'], metadata['steps'], metadata['dataset_size']) != (task, STEPS, size):
            raise ValueError(f'Unexpected sweep protocol: {folder}')
        batch_size = metadata['batch_size']
        protocol = (metadata['checkpoint'], metadata['cuda_device'], batch_size)
        if reference_protocol is None:
            reference_protocol = protocol
        if protocol != reference_protocol:
            raise ValueError(f'Checkpoint, GPU or batch size differs across {task} folders: {folder}')

        for setting in settings:
            for path in sorted((folder / name(setting)).glob('batch-[0-9][0-9][0-9].json')):
                batch = read_json(path)
                number = batch['batch']
                indices = list(range(number * batch_size, min((number + 1) * batch_size, size)))
                records = batch['records']
                if (batch['setting'] != name(setting) or path.stem != f'batch-{number:03}' or number < 0
                        or not indices or [r['index'] for r in records] != indices):
                    raise ValueError(f'Unexpected setting or problem indices: {path}')
                if prior_hashes.setdefault(number, batch['prior_sha256']) != batch['prior_sha256']:
                    raise ValueError(f'Initial tokens differ for {task} batch {number}')
                if any(answers.setdefault(r['index'], r['ground_truth']) != r['ground_truth'] for r in records):
                    raise ValueError(f'Reference answers differ for {task} batch {number}')
                if gsm:
                    records = read_json(path.with_suffix('.scored.json'))
                    if [r['index'] for r in records] != indices:
                        raise ValueError(f'Scored problem indices differ from raw records: {path}')
                for record in records:
                    index, correct = record['index'], record[score_field]
                    if index in scores[setting] or correct not in (False, True):
                        raise ValueError(f'Duplicate index or invalid score in {path}: {index}')
                    scores[setting][index] = bool(correct)

    for setting, values in scores.items():
        if len(values) != size:
            raise ValueError(f'{task} {name(setting)} has {len(values)} of {size} scores')
    return {setting: [values[index] for index in range(size)] for setting, values in scores.items()}


def comparison(task, family, first, second, scores):
    left, right = scores[first], scores[second]
    return dict(family=family, task=task, time_a=first.time, temperature_a=first.temperature,
                time_b=second.time, temperature_b=second.temperature, n=len(left),
                correct_a=sum(left), correct_b=sum(right),
                b_only=sum(b and not a for a, b in zip(left, right, strict=True)),
                a_only=sum(a and not b for a, b in zip(left, right, strict=True)))


def summarize(folders):
    accuracy, baseline, matched = [], [], []
    for task in FIGURE_TASKS:
        scores = outcomes(task, folders[task])
        control = GSM_CONTROL if task == 'gsm8k-ft50k' else BASELINE
        grid = [Setting(time, temperature) for time, temperature in product(FIGURE_TIMES, FIGURE_TEMPERATURES)]
        for setting in grid:
            size = len(scores[setting])
            correct = sum(scores[setting])
            accuracy.append(dict(task=task, time_schedule=setting.time, temperature_schedule=setting.temperature,
                                 correct=correct, total=size, accuracy=f'{100 * correct / size:.2f}',
                                 source='full_sweep'))
        baseline.extend(comparison(task, 'baseline', control, setting, scores)
                        for setting in scores if setting != control)
        for temperature, (time_a, time_b) in product(FIGURE_TEMPERATURES, combinations(TIMES, 2)):
            matched.append(comparison(task, 'matched_temperature', Setting(time_a, temperature),
                                      Setting(time_b, temperature), scores))
    return accuracy, baseline + matched


def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sudoku', type=Path, nargs='+', required=True, help='Sudoku-Hard full sweep folders')
    parser.add_argument('--maze', type=Path, nargs='+', required=True, help='Maze-Hard full sweep folders')
    parser.add_argument('--gsm8k', type=Path, nargs='+', required=True, help='GSM8K sweep and continuation folders')
    parser.add_argument('--output-dir', type=Path, default=OUTPUTS / 'schedule_sweep' / 'summary')
    args = parser.parse_args()
    accuracy, counts = summarize({'sudoku-hard': args.sudoku, 'maze-hard': args.maze, 'gsm8k-ft50k': args.gsm8k})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write(args.output_dir / 'accuracy.csv', accuracy)
    write(args.output_dir / 'paired_counts.csv', counts)


if __name__ == '__main__':
    main()
