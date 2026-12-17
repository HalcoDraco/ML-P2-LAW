"""Replay the exact paired tests for the full-grid schedule comparisons."""

import argparse
import csv
from pathlib import Path
import sys

from scipy.stats import binomtest

from law_refinement.paths import RESULTS


COUNTS_CSV = RESULTS / 'schedule_sweep' / 'paired_counts.csv'
FAMILY_SIZES = {'baseline': 103, 'matched_temperature': 210}
COUNT_COLUMNS = ('n', 'correct_a', 'correct_b', 'b_only', 'a_only')


def replay(counts_file):
    """Compute exact two-sided McNemar p-values and apply Holm within each family."""
    with counts_file.open(newline='') as source:
        rows = list(csv.DictReader(source))
    families = {family: [] for family in FAMILY_SIZES}
    seen = set()
    for row in rows:
        comparison = tuple(row[key] for key in ('family', 'task', 'time_a', 'temperature_a', 'time_b', 'temperature_b'))
        if comparison in seen:
            raise ValueError(f'Duplicate comparison: {comparison}')
        seen.add(comparison)
        n, correct_a, correct_b, wins, losses = (int(row[key]) for key in COUNT_COLUMNS)
        joint_correct = correct_a - losses
        joint_wrong = n - correct_a - wins
        if n <= 0 or min(wins, losses, joint_correct, joint_wrong) < 0 or joint_correct != correct_b - wins:
            raise ValueError(f'Inconsistent paired counts: {comparison}')
        row['delta_pp'] = 100 * (wins - losses) / n
        row['p_exact'] = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        families[row['family']].append(row)

    for family, comparisons in families.items():
        if len(comparisons) != FAMILY_SIZES[family]:
            raise ValueError(f'Expected {FAMILY_SIZES[family]} comparisons for {family}, got {len(comparisons)}')
        ordered = sorted(comparisons, key=lambda row: row['p_exact'])
        adjusted = 0.0
        for rank, row in enumerate(ordered):
            adjusted = min(1.0, max(adjusted, (len(ordered) - rank) * row['p_exact']))
            row['p_holm'] = adjusted
    return rows


def write(rows, stream):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', type=Path, default=COUNTS_CSV, help='paired comparison counts')
    parser.add_argument('--output', type=Path, help='CSV file to write instead of standard output')
    args = parser.parse_args()
    rows = replay(args.counts)
    if args.output is None:
        write(rows, sys.stdout)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', newline='') as stream:
            write(rows, stream)


if __name__ == '__main__':
    main()
