"""Execute a report notebook of notebooks/adaptive_stopping/ again, check it and save it with its outputs.

    python -m law_refinement.adaptive_stopping.pipeline.reports settled_detection   # or reset_policies, models_report

The notebook runs in a fresh kernel, in its own folder, and reads the study's outputs (`output_dir` of
configs/adaptive_stopping.toml), so this runs only where those are. Its result paragraphs are code cells,
`display(Markdown(summaries.<fn>()))`, computed by pipeline/summaries.py from the same arrays as the figures. The
notebook is written back, atomically, only if validate() accepts it.
"""
from collections import Counter
import os
import sys
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

from law_refinement.paths import NOTEBOOKS

FOLDER = NOTEBOOKS / 'adaptive_stopping'
# Outputs of each executed notebook: (image/png, text/html, text/markdown), the result paragraphs included.
EXPECTED = {'models_report': (7, 2, 3), 'reset_policies': (5, 5, 2), 'settled_detection': (1, 4, 2)}
# The cells of the result paragraphs: cell index -> function of pipeline/summaries.py.
PARAGRAPHS = {'models_report': {9: 'flags', 16: 'macro'}, 'reset_policies': {6: 'policies', 10: 'rescue'},
              'settled_detection': {3: 'areas', 4: 'heads'}}
INIT = 'from law_refinement.adaptive_stopping.pipeline import summaries'  # in each notebook's setup cell
# Names of test sets this study does not have (A and B only; GSM8K without a C set).
FORBIDDEN = ('B and C', 'GSM8K C', 'GSM8K B+C', '192 questions', '960 runs')


def validate(name, book):
    """Check an executed notebook and return its count of outputs by MIME type."""
    nb.validate(book)
    assert INIT in book.cells[1].source, 'the setup cell does not import pipeline.summaries'
    for i, fn in PARAGRAPHS[name].items():
        cell = book.cells[i]
        assert cell.cell_type == 'code' and cell.source == f'display(Markdown(summaries.{fn}()))', (name, i)
        assert sum('text/markdown' in out.get('data', {}) for out in cell.outputs) == 1, (name, i)
    kinds = Counter()
    for cell in book.cells:
        if cell.cell_type == 'code':
            assert cell.execution_count is not None, (name, cell.id)
        content = [cell.source]
        for out in cell.get('outputs', []):
            assert out.output_type != 'error', (name, cell.id)
            for mime, value in out.get('data', {}).items():
                kinds[mime] += 1
                if mime.startswith('text/'):
                    content.append(value)
        for bad in FORBIDDEN:
            assert not any(bad in part for part in content), (bad, cell.id)
    assert tuple(kinds[t] for t in ('image/png', 'text/html', 'text/markdown')) == EXPECTED[name], kinds
    print(name, dict(kinds), flush=True)
    return dict(kinds)


def execute(name):
    """Execute notebooks/adaptive_stopping/<name>.ipynb in a fresh kernel and save it once it validates."""
    path = FOLDER / f'{name}.ipynb'
    book = nb.read(path, as_version=4)
    # The kernel 'python3' must be this interpreter's: its folder goes first on PATH.
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
    NotebookClient(book, timeout=3600, kernel_name='python3', record_timing=False,
                   resources={'metadata': {'path': str(FOLDER)}}).execute()
    validate(name, book)
    tmp = path.with_suffix('.ipynb.tmp')
    nb.write(book, tmp)
    tmp.replace(path)


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in EXPECTED:
        sys.exit(f'usage: python -m law_refinement.adaptive_stopping.pipeline.reports {{{",".join(EXPECTED)}}}')
    execute(sys.argv[1])
