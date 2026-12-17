"""Draw the report's adaptive-stopping figures and tables into results/adaptive_stopping/.

    python -m law_refinement.adaptive_stopping.pipeline.figures            # anywhere, from the shipped files
    python -m law_refinement.adaptive_stopping.pipeline.figures --export   # first refresh figure_data.json

- figures/settled_detection.pdf, reset_frontier.pdf, reset_accuracy_and_passes.pdf: drawn by paper_figures.py from
  results/adaptive_stopping/figure_data.json (needs LaTeX with the newtx fonts).
- figures/reset_by_ending.png: drawn by paper_figures.draw_reset_by_ending() from figure_data.json.
- figures/reset_by_first_right.png, cases_policy_1.png and tables/*.tex: taken by paper_assets.py from the executed
  notebooks in notebooks/adaptive_stopping/ (pipeline/reports.py executes them).
--export first rebuilds figure_data.json from the study's outputs (`output_dir` of configs/adaptive_stopping.toml),
so it runs only where those are.
"""
import argparse
import json
from math import ceil

from .. import paper_assets, paper_figures
from ..config import DATA as OUTPUTS

DATA = paper_figures.DATA  # results/adaptive_stopping/figure_data.json
CV_SOURCE = 'stage 14 selected.json, archived in figure_data.json'  # named in tables/reset_heads.tex


def export_head_losses():
    """Archive in figure_data.json the mean CV log-loss on A of the heads stage 14 chose, which the notebooks do not
    print and tables/reset_heads.tex shows."""
    data = json.loads(DATA.read_text())
    losses = {'W': [], 'F': [], 'F|W': [], '3 cases': []}
    for task in paper_figures.TASKS:
        path = OUTPUTS / 'p2' / 'stage14' / task / 'selected.json'
        heads = json.loads(path.read_text())['heads']
        for label, key in zip(losses, ('W', 'F', 'F_given_W', 'cases'), strict=True):
            losses[label].append(heads[key]['mean'])
        data['sources'][paper_figures.source_name(path)] = paper_figures.sha256(path)
    data['reset_head_cv_log_loss'] = losses
    DATA.write_text(json.dumps(data, separators=(',', ':')) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--export', action='store_true',
                        help="refresh figure_data.json from the study's outputs first")
    args = parser.parse_args()
    if args.export:
        DATA.parent.mkdir(parents=True, exist_ok=True)
        paper_figures.export(DATA)
        export_head_losses()
    data = json.loads(DATA.read_text())
    losses = {key: [f'{value:.3g}' for value in values]
              for key, values in data['reset_head_cv_log_loss'].items()}
    paper_assets.write_figures()
    paper_assets.write_tables(losses, CV_SOURCE)
    # One scale of passes for all tasks, wide enough for every interval.
    upper = 100 * max(entry['passes_95'][1] for task in data['best'].values()
                      for rule in task['ways'].values() for entry in rule.values())
    pass_limit = max(paper_figures.TOP, 5 * ceil(upper / 5))
    paper_figures.FIGURES.mkdir(parents=True, exist_ok=True)
    paper_figures.draw(DATA, paper_figures.FIGURES, reset_pass_limit=pass_limit)
    paper_figures.draw_reset_by_ending(DATA, paper_figures.FIGURES)


if __name__ == '__main__':
    main()
