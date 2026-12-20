"""Rebuild the paper's figures and tables from the new checkpoint study."""

import argparse
import json
from math import ceil
from pathlib import Path

from experiments_pablo.settled_wrong_detection.lib import paper_assets, paper_figures

PAPER = Path(__file__).resolve().parent
STUDY = PAPER.parent
FIGURES = PAPER / 'figures'
DATA = FIGURES / 'data.json'


def export_head_losses():
    """Archive the CV log-loss of the heads chosen on A for the reset part."""
    data = json.loads(DATA.read_text())
    losses = {'W': [], 'F': [], 'F|W': [], '3 cases': []}
    for task in paper_figures.TASKS:
        path = STUDY / 'data' / 'p2' / 'stage14' / task / 'selected.json'
        heads = json.loads(path.read_text())['heads']
        for label, key in zip(losses, ('W', 'F', 'F_given_W', 'cases'), strict=True):
            losses[label].append(heads[key]['mean'])
        data['sources'][str(path.relative_to(paper_figures.STUDY))] = paper_figures.sha256(path)
    data['reset_head_cv_log_loss'] = losses
    DATA.write_text(json.dumps(data, separators=(',', ':')) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', action='store_true', help='refresh figures/data.json from the study data')
    args = parser.parse_args()
    if args.export:
        from experiments_pablo.settled_wrong_detection.adaptive_stopping_replication_without_injection import setup_study

        assert setup_study.HERE == STUDY
        FIGURES.mkdir(parents=True, exist_ok=True)
        paper_figures.export(DATA)
        export_head_losses()
    data = json.loads(DATA.read_text())
    losses = {key: [f'{value:.3g}' for value in values]
              for key, values in data['reset_head_cv_log_loss'].items()}
    paper_assets.STUDY = STUDY
    paper_assets.PAPER = PAPER
    paper_assets.write_figures()
    paper_assets.write_tables(losses, 'stage 14 selected.json, archived in figures/data.json')
    # Keep the pass scale shared across tasks, including intervals above the old limit.
    upper = 100 * max(entry['passes_95'][1] for task in data['best'].values()
                      for rule in task['ways'].values() for entry in rule.values())
    pass_limit = max(paper_figures.TOP, 5 * ceil(upper / 5))
    paper_figures.draw(DATA, FIGURES, reset_pass_limit=pass_limit)


if __name__ == '__main__':
    main()
