r"""The report's adaptive-stopping figures in PNG and its tables, taken from the executed notebooks.

Reads only notebooks/adaptive_stopping/*.ipynb, which keep their outputs, so it needs neither the study's outputs nor
a GPU: the standard library, numpy and Pillow. pipeline/figures.py runs it after a notebook has been executed again:

    python -m law_refinement.adaptive_stopping.pipeline.figures

- Figures (results/adaptive_stopping/figures/*.png): reset_by_first_right and cases_policy_1, each a
  cell's PNG output with its title cropped (the report's caption replaces it) and the notebooks' off-white background
  made white, at the notebooks' pixel sizes. The PDF figures and reset_by_ending.png are drawn by paper_figures.py instead.
- Tables (results/adaptive_stopping/tables/*.tex): a cell's HTML table (a pandas Styler) or Markdown table, rewritten
  as a LaTeX tabular for the report to \input. Each file names its source on its first line: change this module, not
  the files. They need booktabs, xcolor and these macros of the report's main.tex:
      \newcommand{\ci}[2]{{\fontsize{6.3}{7}\selectfont$[#1,\,#2]$}}               % a 95% interval
      \newcommand{\B}[1]{{\boldmath$#1$}}                                           % a number in bold
      \newcommand{\two}[2]{\begin{tabular}[b]{@{}c@{}}#1\\#2\end{tabular}}          % a heading on two lines
      \newcommand{\lossnote}[1]{{\color{black!55}\fontsize{6.3}{7}\selectfont #1}}  % a head's CV log-loss
"""

import base64
import io
import json
import re
from html.parser import HTMLParser

import numpy as np
from PIL import Image

from law_refinement import paths

STUDY = paths.NOTEBOOKS / 'adaptive_stopping'           # the executed notebooks
PAPER = paths.RESULTS / 'adaptive_stopping'             # figures/ and tables/ are written here
TASKS = ('Sudoku', 'Maze', 'GSM8K')

# Output name: (notebook, the one-line call of its cell). The figures paper_figures.py does not draw.
FIGURES = {
    'reset_by_first_right': ('reset_policies', 'reset_policies.reset_by_first_right()'),
    'cases_policy_1': ('models_report', "models_report.confusion_at_the_first_flag('reset_done')"),
}

STOPS_WHEN = {
    'p(W)·(1 − p(F|W)) <': r'$p(W)\,\bigl(1-p(F\mid W)\bigr)<c$',
    'p(wrong now, ends right) <': r'$p(\text{on its way})<c$',
    'p(W) <': r'$p(W)<c_1$',
    'or p(W)·p(F) >': r'or $p(W)\,p(F)>c_2$',
}
# The report's names of the cases, for the notebooks' names.
CASE_NAMES = {'Wrong now, ends wrong': 'Doomed'}
HEAD_NAMES = {'W': '$W$', 'F': '$F$', 'F|W': r'$F\mid W$', '3 cases': '3 cases'}
NUMBER = r'[+\-−]?\d[\d,]*(?:\.\d+)?'


def notebook(name, _cache={}):
    path = STUDY / f'{name}.ipynb'
    if path not in _cache:
        _cache[path] = json.loads(path.read_text())
    return _cache[path]


def outputs(name, call):
    """The outputs of the notebook's one code cell whose source is exactly the call."""
    cells = [cell for cell in notebook(name)['cells']
             if cell['cell_type'] == 'code' and ''.join(cell['source']).strip() == call]
    if len(cells) != 1:
        raise ValueError(f'{name}.ipynb has {len(cells)} cells calling {call}')
    if not cells[0].get('outputs'):
        raise ValueError(f'{name}.ipynb: {call} has no output; execute the notebook first')
    return cells[0]['outputs']


def output_data(name, call, kind):
    found = [o['data'][kind] for o in outputs(name, call) if kind in o.get('data', {})]
    if len(found) != 1:
        raise ValueError(f'{name}.ipynb: {call} has {len(found)} outputs of type {kind}')
    return found[0] if isinstance(found[0], str) else ''.join(found[0])


# Figures

def ink_bands(rgb, background):
    """(start, end) of each run of rows that differ from the background."""
    ink = (np.abs(rgb - background).sum(axis=2) > 30).any(axis=1)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], ink.astype(np.int8), [0]))))
    return list(zip(edges[::2], edges[1::2]))


def tidy(png):
    """Crop the title, the figure's first band of ink, halfway to the next band; make the background white."""
    image = Image.open(io.BytesIO(png))
    dpi = image.info.get('dpi', (110, 110))
    rgb = np.asarray(image.convert('RGB')).astype(np.int16)
    background = rgb[2, 2].copy()
    bands = ink_bands(rgb, background)
    (start, end), (following, _) = bands[0], bands[1]
    if start > 40 or end - start > 40:
        raise ValueError(f'the first band of ink, rows {start}-{end}, does not look like a one-line title')
    rgb = rgb[(end + following) // 2:]
    rgb[(np.abs(rgb - background).max(axis=2) <= 3)] = 255
    out = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(out, format='PNG', dpi=dpi, optimize=True)
    return out.getvalue()


def write_figures():
    folder = PAPER / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    for name, (source, call) in FIGURES.items():
        png = base64.b64decode(output_data(source, call, 'image/png'))
        (folder / f'{name}.png').write_bytes(tidy(png))
        print(f'figures/{name}.png  <-  {source}.ipynb: {call}')


# Tables

class Styler(HTMLParser):
    """A pandas Styler table: data cells by (row, column), row headings by (row, level), column headings by
    (level, column), and the bold data cells."""

    def __init__(self, text):
        super().__init__()
        self.data, self.rows, self.columns, self.bold = {}, {}, {}, set()
        self._cell, self._text = None, []
        style = re.search(r'<style[^>]*>(.*?)</style>', text, flags=re.S)
        for selectors, body in re.findall(r'([^{}]+)\{([^}]*)\}', style.group(1) if style else ''):
            if re.search(r'font-weight:\s*bold', body):
                self.bold |= {(int(r), int(c)) for r, c in re.findall(r'_row(\d+)_col(\d+)', selectors)}
        self.feed(re.sub(r'<style.*?</style>', '', text, flags=re.S))
        self.n_rows = 1 + max(r for r, _ in self.data)
        self.n_cols = 1 + max(c for _, c in self.data)

    def handle_starttag(self, tag, attrs):
        if tag in ('th', 'td'):
            self._cell, self._text = dict(attrs), []
        elif tag == 'br' and self._cell is not None:
            self._text.append(' ')

    def handle_endtag(self, tag):
        if tag not in ('th', 'td') or self._cell is None:
            return
        text = ' '.join(''.join(self._text).split())
        classes = self._cell.get('class', '').split()

        def number(prefix):
            return int(next(c[len(prefix):] for c in classes if re.fullmatch(prefix + r'\d+', c)))

        if 'data' in classes:
            self.data[number('row'), number('col')] = text
        elif 'row_heading' in classes:
            for k in range(int(self._cell.get('rowspan', 1))):
                self.rows[number('row') + k, number('level')] = text
        elif 'col_heading' in classes:
            for k in range(int(self._cell.get('colspan', 1))):
                self.columns[number('level'), number('col') + k] = text
        self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._text.append(data)


def styler(name, call):
    return Styler(output_data(name, call, 'text/html'))


def escape(text):
    return re.sub(r'([%&#_$])', r'\\\1', text).replace('−', '--').replace('–', '--')


def math_number(text):
    return '$' + text.replace('−', '-').replace(',', '{,}') + '$'


def cell(text, bold=False, interval=True):
    """A number with its interval, '92.9 [91.8, 94.0]' or '+1.24 (+0.93, +1.58)', as $92.9$ \\ci{91.8}{94.0}."""
    match = re.fullmatch(rf'({NUMBER})\s*[\[(]({NUMBER}),\s*({NUMBER})[\])]', text)
    value = match.group(1) if match else text
    if re.fullmatch(NUMBER, value):
        out = (r'\B{' + math_number(value)[1:-1] + '}') if bold else math_number(value)
    else:
        out = escape(value)
    if match and interval:
        low, high = (x.replace('−', '-') for x in match.groups()[1:])
        out += rf'\,\ci{{{low}}}{{{high}}}'
    return out


GENERATOR = 'src/law_refinement/adaptive_stopping/paper_assets.py'  # named on each table's first line


def header(source):
    return f'% Generated by {GENERATOR} from {source}. Do not edit: change the script and run it again.\n'


def group_row(text, columns):
    return rf'\multicolumn{{{columns}}}{{@{{}}l}}{{\textbf{{{escape(text)}}}}}\\[1pt]' + '\n'


def settled_heads():
    """Appendix: each settled-detection rule's stop condition, heads (route, loss) and cutoffs at the 100% target."""
    heads = styler('settled_detection', 'settled_detection.chosen_heads()')
    cutoffs = styler('settled_detection', 'settled_detection.cutoffs_at_targets()')
    tasks = [heads.columns[0, c] for c in range(heads.n_cols)]
    if tasks != list(TASKS) or cutoffs.columns[1, 0] != '100%':
        raise ValueError('unexpected columns in the settled detection tables')
    at_100 = {}  # (task, rule) -> [cutoff, ...]
    stops = {}
    for r in range(cutoffs.n_rows):
        task, rule, when = (cutoffs.rows[r, level] for level in range(3))
        at_100.setdefault((task, rule), []).append(cutoffs.data[r, 0])
        stops.setdefault(rule, []).append(STOPS_WHEN[when])
    lines = [header('settled_detection.ipynb: chosen_heads() and cutoffs_at_targets(), target 100%'),
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llllll@{}}', r'\toprule',
             r'Rule & Stops when & Head & Sudoku & Maze & GSM8K\\', r'\midrule']
    rules = list(dict.fromkeys(heads.rows[r, 0] for r in range(heads.n_rows)))
    for i, rule in enumerate(rules):
        when = list(dict.fromkeys(stops[rule]))
        rows = [r for r in range(heads.n_rows) if heads.rows[r, 0] == rule]
        for j, r in enumerate(rows):
            first = rf'\textbf{{{escape(rule)}}}' if j == 0 else ''
            stop = when[j] if j < len(when) else ''
            routes = ' & '.join(escape(heads.data[r, c]) for c in range(heads.n_cols))
            lines.append(f'{first} & {stop} & {HEAD_NAMES[heads.rows[r, 1]]} & {routes}' + r'\\')
        values = [', '.join(cell(v) for v in at_100[task, rule]) for task in TASKS]
        cutoff = 'Cutoff' if len(at_100[TASKS[0], rule]) == 1 else 'Cutoffs'
        lines.append(rf' & & \textit{{{cutoff}}} & ' + ' & '.join(values) + r'\\')
        if i + 1 < len(rules):
            lines.append(r'\addlinespace[3pt]')
    lines += [r'\bottomrule', r'\end{tabular*}']
    return '\n'.join(lines) + '\n'


def markdown_table(text):
    rows = [[c.strip() for c in line.strip().strip('|').split('|')] for line in text.splitlines()
            if line.strip().startswith('|')]
    return rows[0], [row for row in rows[2:]]


def reset_heads(cv_log_loss, cv_source):
    """Main text: the heads of the decisions and reset reports, by task, with their mean CV log-loss on A
    (cv_log_loss: head -> one formatted value per task; cv_source: where those come from, named in the header)."""
    columns, rows = markdown_table(output_data('models_report', 'models_report.chosen_heads()', 'text/markdown'))
    if columns[2:] != list(TASKS):
        raise ValueError(f'unexpected columns {columns}')
    lines = [header(f'models_report.ipynb: chosen_heads(); CV log-loss from {cv_source}'),
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllll@{}}', r'\toprule',
             r'Head & Read by & Sudoku & Maze & GSM8K\\', r'\midrule']
    for row in rows:
        key = {'$W$': 'W', '$F$': 'F', r'$F \mid W$': 'F|W', '3 cases': '3 cases'}[row[0].split(':')[0]]
        routes = [escape(route) + rf' \lossnote{{{loss}}}' for route, loss in zip(row[2:], cv_log_loss[key], strict=True)]
        lines.append(f'{HEAD_NAMES[key]} & {escape(row[1])} & ' + ' & '.join(routes) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular*}']
    return '\n'.join(lines) + '\n'


def settled_targets():
    """Appendix: passes saved and accuracy preserved at the targets, and the area above 95%, per test set and rule.
    Intervals are kept for the 100% target and the area only, so that the table fits the page."""
    t = styler('settled_detection', 'settled_detection.passes_saved_at_targets()')
    targets = [t.columns[0, c] for c in range(0, 8, 2)]
    lines = [header('settled_detection.ipynb: passes_saved_at_targets()'),
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l' + 'r' * 9 + '@{}}', r'\toprule',
             ' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{escape(x)} target}}' for x in targets)
             + r' & Area\\',
             ''.join(rf'\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}' for k in range(4)),
             r'Rule' + r' & Saved & Preserved' * 4 + r' & above 95\%\\', r'\midrule']
    test_set = None
    for r in range(t.n_rows):
        if t.rows[r, 0] != test_set:
            if test_set is not None:
                lines.append(r'\addlinespace[2pt]')
            test_set = t.rows[r, 0]
            lines.append(group_row(test_set, 10).rstrip())
        values = [cell(t.data[r, c], interval=c in (0, 1, 8)) for c in range(9)]
        lines.append(f'{escape(t.rows[r, 1])} & ' + ' & '.join(values) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular*}']
    return '\n'.join(lines) + '\n'


def stopping_summary():
    """Early stopping appendix: results at the strictest target and mean savings over 95–100% retention."""
    table = styler('settled_detection', 'settled_detection.passes_saved_at_targets()')
    rules = {
        'Oracle': 'Oracle',
        'Chain': 'Chain',
        'One signal per setting': 'Per setting',
        'One signal across settings': 'Shared signal',
        'Fixed truncation': 'Fixed pass',
    }
    rows = {(table.rows[row, 0], table.rows[row, 1]): row for row in range(table.n_rows)}
    lines = [header('settled_detection.ipynb: passes_saved_at_targets(), target 100% and area').rstrip(),
             r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}', r'\toprule',
             r'Task & Rule & Saved (\%) & Retained (\%) & Mean saved (\%)\\', r'\midrule']
    for task in TASKS:
        if task != TASKS[0]:
            lines.append(r'\addlinespace[2pt]')
        for rule, label in rules.items():
            row = rows[f'{task} B', rule]
            first = task if rule == 'Oracle' else ''
            values = [cell(table.data[row, col], bold=rule == 'Chain' and col == 0) for col in (0, 1, 8)]
            lines.append(' & '.join([first, label, *values]) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular*}']
    return '\n'.join(lines) + '\n'


def settled_main():
    """Main text: the passes saved and accuracy preserved on B by the rule ranked first on A (the cross-validated
    area above 95% of chosen_on_A()) at the 100% and 98% targets, one row each, and the oracle's passes saved at
    100%."""
    areas = styler('settled_detection', 'settled_detection.chosen_on_A()')
    if areas.columns[1, 0] != 'Cross-validated':
        raise ValueError('unexpected columns in the areas on A')
    best = {}  # task -> (rule, cross-validated area on A)
    for r in range(areas.n_rows):
        if re.fullmatch(NUMBER, areas.data[r, 0]):
            task, rule, area = areas.rows[r, 0], areas.rows[r, 1], float(areas.data[r, 0])
            if task not in best or area > best[task][1]:
                best[task] = (rule, area)
    rules = {rule for rule, _ in best.values()}
    if list(best) != list(TASKS) or len(rules) != 1:
        raise ValueError(f'the table expects one rule ranked first on A for every task: {best}')
    rule = rules.pop()
    t = styler('settled_detection', 'settled_detection.passes_saved_at_targets()')
    column = {(t.columns[0, c], t.columns[1, c]): c for c in range(t.n_cols)}
    row = {(t.rows[r, 0], t.rows[r, 1]): r for r in range(t.n_rows)}

    def value(task, name, target, kind):
        return cell(t.data[row[f'{task} B', name], column[target, kind]], interval=False)

    lines = [header(f'settled_detection.ipynb: chosen_on_A() ({rule}, ranked first on A) and '
                    'passes_saved_at_targets(), test sets B'),
             r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}', r'\toprule',
             r'Target & & ' + ' & '.join(TASKS) + r'\\', r'\midrule']
    for target in ('100%', '98%'):
        if target != '100%':
            lines.append(r'\addlinespace[2pt]')
        for i, (name, kind, label) in enumerate([(rule, 'Passes saved', 'Passes saved'),
                                                 (rule, 'Accuracy preserved', 'Accuracy preserved'),
                                                 ('Oracle', 'Passes saved', "Oracle's passes saved")]):
            if name == 'Oracle' and target != '100%':
                continue
            values = [value(task, name, target, kind) for task in TASKS]
            lines.append(f"{escape(target) if i == 0 else ''} & {label} & " + ' & '.join(values) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular*}']
    return '\n'.join(lines) + '\n'


def settled_cutoffs():
    """Appendix: the cutoffs chosen on A for each target, as probabilities."""
    t = styler('settled_detection', 'settled_detection.cutoffs_at_targets()')
    targets = [t.columns[1, c] for c in range(t.n_cols)]
    lines = [header('settled_detection.ipynb: cutoffs_at_targets()'),
             r'\begin{tabular}{@{}ll' + 'r' * len(targets) + '@{}}', r'\toprule',
             r'Rule & Stops when & ' + ' & '.join(escape(x) for x in targets) + r'\\', r'\midrule']
    task = None
    for r in range(t.n_rows):
        if t.rows[r, 0] != task:
            if task is not None:
                lines.append(r'\addlinespace[2pt]')
            task = t.rows[r, 0]
            lines.append(group_row(task, 2 + len(targets)).rstrip())
        rule = t.rows[r, 1] if (r == 0 or t.rows[r - 1, 1] != t.rows[r, 1] or t.rows[r - 1, 0] != task) else ''
        values = ' & '.join(cell(t.data[r, c]) for c in range(t.n_cols))
        lines.append(f'{escape(rule)} & {STOPS_WHEN[t.rows[r, 2]]} & {values}' + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def settled_areas_on_a():
    """Appendix: the learned rules' area above 95% on A, cross-validated and in sample, and stage 14's heads' rank
    (the baselines, in sample only, are left out to fit the page)."""
    t = styler('settled_detection', 'settled_detection.chosen_on_A()')
    lines = [header('settled_detection.ipynb: chosen_on_A()'),
             r'\begin{tabular}{@{}lrrr@{}}', r'\toprule',
             r' & \multicolumn{2}{c}{All heads} & Stage 14\textquotesingle s heads\\',
             r'\cmidrule(lr){2-3}\cmidrule(l){4-4}',
             r'Rule & CV & In sample & CV (rank)\\', r'\midrule']
    task = None
    for r in range(t.n_rows):
        if t.rows[r, 0] != task:
            if task is not None:
                lines.append(r'\addlinespace[2pt]')
            task = t.rows[r, 0]
            lines.append(group_row(task, 4).rstrip())
        if not re.fullmatch(NUMBER, t.data[r, 0]):
            continue
        stage14 = t.data[r, 2]
        match = re.fullmatch(r'(\S+) \(rank (\d+) of (\d+)\)', stage14)
        stage14 = f'{math_number(match.group(1))} ({match.group(2)}/{match.group(3)})' if match else cell(stage14)
        lines.append(f'{escape(t.rows[r, 1])} & {cell(t.data[r, 0])} & {cell(t.data[r, 1])} & {stage14}' + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def reset_columns(t, level):
    return [t.columns[level, c] for c in range(t.n_cols)]


# The notebooks' column names, set on two lines (\two) so that the tables fit the page.
STACKED = {'Done alone': ('Done', 'alone'), 'Stop at either flag': ('Stop at', 'either flag'),
           'Policy 1 (full run)': ('Policy 1', '(full run)')}


def stacked(text):
    return r'\two{%s}{%s}' % STACKED[text] if text in STACKED else escape(text)


def reset_accuracy():
    """Appendix: accuracy (%) on the test sets at each policy's and reference's most accurate cutoffs on A."""
    t = styler('reset_policies', 'reset_best_accuracy.accuracy_table()')
    columns = reset_columns(t, 0)
    if columns[0] != 'Full run':
        raise ValueError(f'unexpected columns {columns}')
    keep = range(1, t.n_cols)  # the full run's accuracy is in each test set's row
    lines = [header('reset_policies.ipynb: reset_best_accuracy.accuracy_table()'),
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l' + 'r' * len(keep) + '@{}}', r'\toprule',
             'Rule & ' + ' & '.join(stacked(columns[c]) for c in keep) + r'\\', r'\midrule']
    return '\n'.join(lines + grouped_rows(t, keep, lambda r, c: cell(t.data[r, c]), len(keep) + 1)
                     + [r'\bottomrule', r'\end{tabular*}']) + '\n'


def grouped_rows(t, columns, value, width):
    lines, group = [], None
    for r in range(t.n_rows):
        if t.rows[r, 0] != group:
            if group is not None:
                lines.append(r'\addlinespace[2pt]')
            group = t.rows[r, 0]
            lines.append(group_row(group, width).rstrip())
        lines.append(f'{escape(t.rows[r, 1])} & ' + ' & '.join(value(r, c) for c in columns) + r'\\')
    return lines


def reset_gains():
    """Appendix: accuracy minus the full run's under policies 1 to 5 at their most accurate cutoffs on A, with
    intervals, in bold when resolved (the frontier's 'top' table; its passes are in the passes table)."""
    t = styler('reset_policies', "reset_frontier.frontier_table('top')")
    policies = [t.columns[0, c] for c in range(0, t.n_cols, 2)]
    if [t.columns[1, c] for c in range(0, t.n_cols, 2)] != ['Accuracy − full run'] * len(policies):
        raise ValueError('unexpected columns in the frontier table')
    keep = range(0, t.n_cols, 2)
    lines = [header("reset_policies.ipynb: reset_frontier.frontier_table('top'), accuracy columns"),
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l' + 'r' * len(policies) + '@{}}', r'\toprule',
             'Rule & ' + ' & '.join(policies) + r'\\', r'\midrule']
    return '\n'.join(lines + grouped_rows(t, keep, lambda r, c: cell(t.data[r, c], bold=(r, c) in t.bold),
                                          len(policies) + 1) + [r'\bottomrule', r'\end{tabular*}']) + '\n'


def reset_passes():
    """Appendix: passes taken (share of the full runs') and resets per run reset, at the most accurate cutoffs."""
    t = styler('reset_policies', 'reset_best_accuracy.passes_table()')
    top = reset_columns(t, 0)
    names = reset_columns(t, 1)
    n_passes = top.count(top[0])
    lines = [header('reset_policies.ipynb: reset_best_accuracy.passes_table()'),
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l' + 'r' * t.n_cols + '@{}}', r'\toprule',
             rf' & \multicolumn{{{n_passes}}}{{c}}{{Passes taken (share of the full runs\textquotesingle)}}'
             rf' & \multicolumn{{{t.n_cols - n_passes}}}{{c}}{{Resets per run reset}}\\',
             rf'\cmidrule(lr){{2-{1 + n_passes}}}\cmidrule(l){{{2 + n_passes}-{1 + t.n_cols}}}',
             'Rule & ' + ' & '.join(stacked(x) for x in names) + r'\\', r'\midrule']
    return '\n'.join(lines + grouped_rows(t, range(t.n_cols), lambda r, c: cell(t.data[r, c]), t.n_cols + 1)
                     + [r'\bottomrule', r'\end{tabular*}']) + '\n'


def reset_runs_by_case():
    """Appendix: the runs reset under policies 1 and 5, all of them and the doomed ones (wrong now and ending wrong):
    how many, and the share (%) that ends right had they continued and after the resets (condensed from
    reset_runs_by_case(), with its column names, the cases renamed as in the report; the other cases are the
    difference)."""
    t = styler('reset_policies', 'reset_best_accuracy.reset_runs_by_case()')
    policies = [t.columns[0, c] for c in range(0, t.n_cols, 3)]
    if [t.columns[1, c] for c in range(3)] != ['Runs', 'If continued', 'After']:
        raise ValueError('unexpected columns in the runs reset table')
    kept = ('Policy 1', 'Policy 5')
    counts = {}
    for r in range(t.n_rows):
        test_set, rule, case = (t.rows[r, level] for level in range(3))
        for policy in kept:
            c = 3 * policies.index(policy)
            counts[test_set, rule, case, policy] = [t.data[r, c + k] for k in range(3)]
    cases = ('All runs reset', 'Wrong now, ends wrong')
    lines = [header('reset_policies.ipynb: reset_best_accuracy.reset_runs_by_case(), policies 1 and 5'),
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l' + 'r' * 10 + '@{}}', r'\toprule',
             ' & ' + ' & '.join(rf'\multicolumn{{5}}{{c}}{{{p}}}' for p in kept) + r'\\',
             r'\cmidrule(lr){2-6}\cmidrule(l){7-11}',
             ' & ' + ' & '.join(rf'\multicolumn{{3}}{{c}}{{{cases[0]}}} & \multicolumn{{2}}{{c}}{{{CASE_NAMES[cases[1]]}}}'
                                for _ in kept) + r'\\',
             r'\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}',
             r'Rule' + r' & Runs & If continued & After & Runs & After' * 2 + r'\\',
             r'\midrule']
    group = None
    for test_set, rule in dict.fromkeys((k[0], k[1]) for k in counts):
        if test_set != group:
            if group is not None:
                lines.append(r'\addlinespace[2pt]')
            group = test_set
            lines.append(group_row(test_set, 11).rstrip())
        values = []
        for policy in kept:
            values += [cell(x) for x in counts[test_set, rule, cases[0], policy]]
            runs, _, after = counts[test_set, rule, cases[1], policy]
            values += [cell(runs), cell(after)]
        lines.append(f'{escape(rule)} & ' + ' & '.join(values) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular*}']
    return '\n'.join(lines) + '\n'


def decision_cutoffs():
    """Appendix: the most accurate cutoffs on A, as probabilities, for stopping at either flag, policies 1 and 5."""
    t = styler('models_report', 'models_report.cutoffs()')
    uses = [t.columns[0, c] for c in range(0, t.n_cols, 2)]
    lines = [header('models_report.ipynb: cutoffs()'),
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l' + 'r' * t.n_cols + '@{}}', r'\toprule',
             ' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{escape(u)}}}' for u in uses) + r'\\',
             ''.join(rf'\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}' for k in range(len(uses))),
             'Rule' + r' & Done: $\tau_W$ & Doomed: $\tau_D$ or $\theta$' * len(uses) + r'\\', r'\midrule']
    return '\n'.join(lines + grouped_rows(t, range(t.n_cols), lambda r, c: cell(t.data[r, c]), t.n_cols + 1)
                     + [r'\bottomrule', r'\end{tabular*}']) + '\n'


TABLES = {
    'stopping-summary': stopping_summary,
    'settled_heads': settled_heads,
    'settled_main': settled_main,
    'reset_heads': reset_heads,
    'settled_targets': settled_targets,
    'settled_cutoffs': settled_cutoffs,
    'settled_areas_on_a': settled_areas_on_a,
    'reset_accuracy': reset_accuracy,
    'reset_gains': reset_gains,
    'reset_passes': reset_passes,
    'reset_runs_by_case': reset_runs_by_case,
    'decision_cutoffs': decision_cutoffs,
}


def write_tables(cv_log_loss, cv_source):
    folder = PAPER / 'tables'
    folder.mkdir(parents=True, exist_ok=True)
    for name, build in TABLES.items():
        table = build(cv_log_loss, cv_source) if name == 'reset_heads' else build()
        (folder / f'{name}.tex').write_text(table)
        print(f'tables/{name}.tex')

