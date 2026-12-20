"""Build the three reports from the parent notebooks, publishing only validated runs."""
from collections import Counter
from pathlib import Path
import os
import sys
import nbformat as nb
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
EXPECTED = {'models_report': (7, 2, 1), 'reset_policies': (5, 5, 0), 'settled_detection': (1, 4, 0)}
PARAGRAPHS = {'models_report': {9: 'flags', 16: 'macro'}, 'reset_policies': {6: 'policies', 10: 'rescue'},
              'settled_detection': {3: 'areas', 4: 'heads'}}
LINKS = {
    'models_report': '[Cutoffs](data/p2/reset_best_accuracy/results.json) · [Saved scores](data/p2/stage16/)',
    'reset_policies': '[Frontier](data/p2/reset_frontier/results.json) · [Most accurate cutoffs]'
                      '(data/p2/reset_best_accuracy/results.json) · [One reset on A](data/p2/resets_a/runs.npz)',
    'settled_detection': '[Heads and cutoffs chosen on A](data/p2/settled_detection/choices.npz)'}
PACKAGE = 'experiments_pablo.settled_wrong_detection.adaptive_stopping_replication_without_injection'
INIT = f'from {PACKAGE} import setup_study'
RESET_SETUP = '''from experiments_pablo.settled_wrong_detection.lib import report as rp
import matplotlib.pyplot as plt
plt.rcParams.update(rp.STYLE)
_ = reset_best_accuracy.best_results(), reset_frontier.frontier_results(), reset_policies.runs_of_a()
for task in rp.TASKS:
    reset_best_accuracy.check_replay_path(task)'''


def template(name):
    book = nb.read(HERE.parent / (name + '.ipynb'), as_version=4)
    cells = book.cells
    for cell in cells:
        if cell.cell_type == 'code':
            cell.execution_count, cell.outputs = None, []
            cell.metadata.pop('execution', None)
    cells[0].source = cells[0].source.replace('B and C pooled (192 questions)', 'B (128 questions)')
    cells[0].source += ('\n\n*Team checkpoints · Sudoku persistent 8 without carry injection · Maze persistent 8 · '
                        'GSM8K correction (Maze and GSM8K recordings shared with the '
                        '[first replication](../adaptive_stopping_replication/AGENTS.md)) · '
                        '[Checkpoint verification](data/compatibility.json)*')
    preamble = cells[1].source
    where = preamble.index('from experiments_pablo.')
    cells[1].source = ('# Run with the repository’s .venv kernel.\n' + preamble[preamble.index('import sys'):where]
                       + INIT + f'\nfrom {PACKAGE} import summaries\n'
                       'from IPython.display import Markdown, display\n' + preamble[where:])
    if name == 'reset_policies':
        cells[1].source = cells[1].source.replace('reset_policies.setup()', RESET_SETUP)
        legend = cells[11].source
        legend = '## Legend\n\n' + legend[legend.index('| | |'):]
        legend = '\n'.join(x for x in legend.splitlines() if 'Names until' not in x)
        cells[11].source = (legend.replace('A, B and C', 'A and B').replace('B and C pooled (960)', 'B (640)')
                            .replace(' (sciCORE jobs 36241331, 36473822–36473825 and 36475818–36475833)', '')
                            .replace(' (A was recorded on `sga03`, the same A100 40 GB)', '')
                            .replace(': 40,000–64,000 pairs per rule (tied quantiles merge)', ' (tied quantiles merge)')
                            .replace(", so Sudoku's and Maze's 95% marks fall outside it", ''))
    if name == 'settled_detection':
        cells[6].source = cells[6].source.replace('B and C apply', 'B applies')
    for i, fn in PARAGRAPHS[name].items():
        cells[i] = nb.v4.new_code_cell(f'display(Markdown(summaries.{fn}()))', id=cells[i].id)
    cells[-1].source = ' · '.join([LINKS[name], f'[Code](../lib/{name}.py)', '[Method](AGENTS.md)'] +
                                 [f'[{n.replace("_", " ").capitalize()}]({n}.ipynb)' for n in EXPECTED if n != name])
    book.metadata.pop('widgets', None)
    nb.validate(book)
    return book


def validate(name, book):
    nb.validate(book)
    kinds = Counter()
    for cell in book.cells:
        if cell.cell_type == 'code':
            assert cell.execution_count is not None
        content = [cell.source]
        for out in cell.get('outputs', []):
            assert out.output_type != 'error'
            for mime, value in out.get('data', {}).items():
                kinds[mime] += 1
                if mime.startswith('text/'):
                    content.append(value)
        for bad in ('B and C', 'GSM8K C', 'GSM8K B+C', '192 questions', '960 runs'):
            assert not any(bad in part for part in content), (bad, cell.id)
    assert tuple(kinds[t] for t in ('image/png', 'text/html', 'text/markdown')) == EXPECTED[name], kinds
    print(name, dict(kinds), flush=True)
    return dict(kinds)


def execute(name, book, directory=HERE):
    os.environ['PATH'] = str(Path(sys.executable).parent) + ':' + os.environ['PATH']
    NotebookClient(book, timeout=3600, kernel_name='python3', record_timing=False,
                   resources={'metadata': {'path': str(directory)}}).execute()
    for i in PARAGRAPHS[name]:
        cell = book.cells[i]
        md, = [out.data['text/markdown'] for out in cell.outputs if 'text/markdown' in out.get('data', {})]
        book.cells[i] = nb.v4.new_markdown_cell(md, id=cell.id)
    validate(name, book)
    dest = directory / (name + '.ipynb')
    tmp = dest.with_suffix('.ipynb.tmp')
    nb.write(book, tmp)
    tmp.replace(dest)


if __name__ == '__main__':
    if sys.argv[1] == 'templates':
        for name in EXPECTED:
            with (HERE / (name + '.ipynb')).open('x') as handle:
                nb.write(template(name), handle)
    else:
        name = sys.argv[1]
        execute(name, template(name))
