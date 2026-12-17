"""Draw the report's schedule heatmap from the shipped sweep accuracy table."""

import argparse
import csv
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure

from law_refinement.paths import RESULTS
from law_refinement.schedule_sweep.schedules import FIGURE_TASKS, FIGURE_TEMPERATURES, FIGURE_TIMES


RESULTS_DIR = RESULTS / 'schedule_sweep'
ACCURACY_CSV = RESULTS_DIR / 'accuracy.csv'
FIGURE = RESULTS_DIR / 'schedules.pdf'
INK = '#223144'
STYLE = {
    'font.family': 'DejaVu Sans',
    'font.size': 8,
    'text.color': INK,
    'axes.labelcolor': INK,
    'axes.edgecolor': INK,
    'axes.linewidth': 0.65,
    'xtick.color': INK,
    'ytick.color': INK,
    'pdf.fonttype': 42,
    'axes.spines.top': False,
    'axes.spines.right': False,
}


def load(path=ACCURACY_CSV):
    """Return accuracy percentages in the precision used to build the report."""
    with path.open(newline='') as source:
        return {
            (row['task'], row['time_schedule'], row['temperature_schedule']): float(row['accuracy'])
            for row in csv.DictReader(source)
        }


def grid(table, task):
    """Return rows of time schedules and columns of temperature schedules."""
    return [[table[task, time, temperature] for temperature in FIGURE_TEMPERATURES] for time in FIGURE_TIMES]


def draw(table, output=FIGURE):
    """Render the three task panels to the output path."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with rc_context(STYLE):
        fig = Figure(figsize=(6.65, 1.64))
        axes = fig.subplots(1, 3, sharey=True)
        fig.subplots_adjust(left=.106, right=.99, bottom=.19, top=.81, wspace=.065)
        for ax, (task, title) in zip(axes, FIGURE_TASKS.items()):
            values = grid(table, task)
            ax.imshow(values, cmap='GnBu', vmin=0, vmax=109, aspect='auto')
            for row_index, row in enumerate(values):
                for column_index, value in enumerate(row):
                    ax.text(column_index, row_index, f'{value:.1f}', color='white' if value > 76 else INK,
                            ha='center', va='center', fontsize=6.2)
            ax.set_xticks(range(len(FIGURE_TEMPERATURES)), list(FIGURE_TEMPERATURES.values()))
            ax.set_yticks(range(len(FIGURE_TIMES)), list(FIGURE_TIMES.values()))
            ax.tick_params(labelsize=6.8, length=0, pad=2.4)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(title, fontsize=8.2, pad=4)
        fig.savefig(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=ACCURACY_CSV, help='accuracy table')
    parser.add_argument('--output', type=Path, default=FIGURE, help='output figure path')
    args = parser.parse_args()
    draw(load(args.csv), args.output)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
