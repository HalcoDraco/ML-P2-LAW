#!/usr/bin/env python
"""Build the data files of the trajectory dashboard (dashboard/).

The dashboard, dashboard/index.html, is a static page that reads only the files written
here, so it opens straight from disk with no server. This script reads every recording in
raw_data/ (any folder with meta.json and metrics.npz, as written by
record_trajectories.py) and writes, under dashboard/data/ (not in git):

  index.js              one entry per experiment, plus the display metadata of every
                        metric (METRICS below) and decoder
  <exp id>/summary.js   experiment-level arrays: per-step correctness and answers, the
                        per-step distribution of every metric, per-problem aggregates
                        over slots, settling steps
  <exp id>/p<i>.js      problem i in full: every metric per step and slot, the top-1,
                        sampled and top-K tokens and their strings

Each file is a script that hands one object to the page (window.LAWDash): browsers refuse
fetch() on file:// URLs but do load <script src>. Numeric arrays are little-endian typed
arrays, zlib-compressed and base64-encoded ({"$a": dtype, "s": shape, "z": data}); the
page inflates them with DecompressionStream.

What it derives from the raw arrays (definitions in NOTATION.md §5)
  - step 0: when the recording has step0.npz (the first pass's input, recorded like a step;
    NOTATION.md §5, "Step 0"), every per-step array gets it as its first row, so the page
    shows steps s = 0..N; JS and TV of step 1 against step 0 fill step 1, and step 0 has
    none. Without it the rows are steps 1..N. The summary's dims.s0 is the first step;
  - log_gap = top1_logp - top2_logp, the margin in log space (the margin saturates at
    low T);
  - per decoder (DECODERS: eta_raw = sample_id, eta_max = top1_id), from its own tokens:
    the settling step of every slot; the slot regions 'content' = slots before the first
    EOS or [PAD] of that decoder's final decode, 'tail' = from there on, 'all' = every
    generated slot; and the token changes between steps. Every plot of the page follows
    one decoder (eta_raw by default), so correctness, tokens and regions always agree;
  - for Sudoku (meta task 'sudoku'), the regions come from the puzzle instead, the same for
    both decoders: 'blank' = cells empty in the puzzle, 'clue' = cells given in it, 'all' =
    the 81 cells and 8 row separators. Each problem file also carries the puzzle and the
    solution for the grid view, and the summary the per-step wrong cells and violations;
  - for Maze (meta task 'maze'; GRID_TASKS holds both grid tasks): 'open' = the open cells of
    the maze, 'fixed' = its walls, start and goal, 'path' = the cells marked 'o' in each
    decoder's final decode, 'all' = the 400 cells. Each problem file carries the maze and the
    labelled solution, and the summary the per-step wrong cells (against the label),
    violations and exact match with the label;
  - per decoder, problem and slot, a bit mask of the slot's regions (bit r = region r of the
    summary's `regions`), from which the page reads the slots of a region for any task;
  - per problem, the prompt: its token ids at sequence positions 0..prompt_len-1, which the
    sampler keeps clean at every step (never random, never sampled). They come from
    problems.jsonl prompt_tokens (recordings since 2026-11-17 22:00), else from the puzzle
    tokens of a grid task ([BOS] puzzle [BOS] for Sudoku, the maze for Maze) or, for GSM8K,
    from the question as the lab tokenizes it ([BOS] question separator, with the
    recording's tokenizer and data.separator), checked against prompt_len. The page's slot
    option 'seq' (whole sequence) shows them before the generated slots; the experiment-
    level plots have no data for them and aggregate every generated slot instead;
  - per decoder, step and region: mean, quantiles and a histogram of every metric; per
    problem, step and region: mean, min and max over slots.

Adding data
  A new float array of shape (problems, steps, slots) in metrics.npz is picked up
  automatically, with a generic label; add an entry to METRICS for a proper label, LaTeX
  symbol and axis scale. Other shapes need a plot in dashboard/app.js (see
  AGENT_DOCUMENTATION.md §5.3).

Usage (from the repo root; a few seconds per experiment; unchanged ones are skipped)
  .venv/bin/python scripts/build_dashboard.py
then open dashboard/index.html in a browser.
"""
import argparse
import base64
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import warnings
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the repo root
RAW = ROOT / 'raw_data'
OUT = ROOT / 'dashboard' / 'data'
BUILD_VERSION = 7  # bump when the output format changes: every experiment is rebuilt

# Tokenizers live in our own HF cache (.cache/huggingface). A tokenizer
# missing from it (e.g. on a fresh clone) is downloaded into it once, unless --offline.
os.environ.setdefault('HF_HOME', str(ROOT / '.cache' / 'huggingface'))
os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
sys.pycache_prefix = str(ROOT / '.cache' / 'pycache')
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402

import registry  # noqa: E402  (models.toml: the models and the paper's numbers)

# Display metadata of the slot metrics: float arrays of shape (problems, steps, slots).
#   label, tex   name and LaTeX symbol of the plotted quantity (NOTATION.md §5)
#   tex_def      its definition, shown under the plots
#   unit         axis unit; 'scale': 'log' or 'linear'; 'range': fixed [lo, hi] of a
#                linear axis
#   transform    'neg' plots -x (log-probabilities become surprisals, >= 0)
#   default      whether its plots are shown before the user picks (checkboxes)
#   order        position in lists and menus
#   settled      'low' or 'high': which values of the plotted quantity mean a settled slot. The
#                page's stopping rules stop when the signal crosses a threshold in that
#                direction; a metric without it is not offered as a stopping signal
METRICS = {
  'margin': {
    'label': 'Margin', 'tex': r'm_s^\ell',
    'tex_def': r'm_s^\ell = p_s^\ell(v^{(1)}) - p_s^\ell(v^{(2)})',
    'unit': '', 'scale': 'linear', 'range': [0.0, 1.0], 'default': True, 'order': 10, 'settled': 'high',
    'note': 'Saturates at exactly 1 when p_s is nearly one-hot (most slots at low T); the '
            'log-gap keeps the information (NOTATION.md §5, item 3).'},
  'log_gap': {
    'label': 'Log-gap', 'tex': r'\log p_s^\ell(v^{(1)}) - \log p_s^\ell(v^{(2)})',
    'tex_def': r'\log p_s^\ell(v^{(1)}) - \log p_s^\ell(v^{(2)}) = \big(g^{(1)} - g^{(2)}\big)/T',
    'unit': 'nats', 'scale': 'linear', 'default': True, 'order': 11, 'settled': 'high',
    'note': 'Derived here from top1_logp - top2_logp: the top-1 vs top-2 margin in log '
            'space, which does not saturate. Infinite, so not shown, at step 0 of the lab\'s '
            'start: its input is one-hot.'},
  'entropy': {
    'label': 'Entropy', 'tex': r'H_s^\ell',
    'tex_def': r'H_s^\ell = -\sum_{v \in V} p_s^\ell(v) \log p_s^\ell(v)',
    'unit': 'nats', 'scale': 'log', 'default': True, 'order': 20, 'settled': 'low'},
  'js_prev': {
    'label': 'JS divergence to step s−1', 'tex': r'\mathrm{JS}(p_s^\ell, p_{s-1}^\ell)',
    'tex_def': r'\mathrm{JS}(p_s, p_{s-1}) = \tfrac12 \mathrm{KL}(p_s \Vert m) + '
               r'\tfrac12 \mathrm{KL}(p_{s-1} \Vert m),\ m = \tfrac12 (p_s + p_{s-1})',
    'unit': 'nats', 'scale': 'log', 'default': True, 'order': 30, 'settled': 'low',
    'note': 'Undefined at the first step shown: s = 0, or s = 1 for a recording without step 0.'},
  'tv_prev': {
    'label': 'TV distance to step s−1', 'tex': r'd_{\mathrm{TV}}(p_s^\ell, p_{s-1}^\ell)',
    'tex_def': r'd_{\mathrm{TV}}(p_s, p_{s-1}) = \tfrac12 \sum_{v \in V} '
               r'\lvert p_s(v) - p_{s-1}(v) \rvert',
    'unit': '', 'scale': 'log', 'default': True, 'order': 40, 'settled': 'low',
    'note': 'Undefined at the first step shown: s = 0, or s = 1 for a recording without step 0.'},
  'top1_logp': {
    'label': 'Top-1 surprisal', 'tex': r'-\log p_s^\ell(v^{(1)})',
    'tex_def': r'-\log p_s^\ell(v^{(1)})', 'transform': 'neg',
    'unit': 'nats', 'scale': 'log', 'default': False, 'order': 50, 'settled': 'low'},
  'top2_logp': {
    'label': 'Top-2 surprisal', 'tex': r'-\log p_s^\ell(v^{(2)})',
    'tex_def': r'-\log p_s^\ell(v^{(2)})', 'transform': 'neg',
    'unit': 'nats', 'scale': 'log', 'default': False, 'order': 51, 'settled': 'high',
    'note': 'Infinite, so not shown, at step 0 of the lab\'s start: its input is one-hot.'},
}

# Per-step decoders (NOTATION.md §5, item 1): correctness from correct_<name>, decoded
# tokens from the `tokens` array. The first one in `order` is the page's default.
DECODERS = {
  'sample': {'label': 'η_raw (sampled)', 'tex': r'\eta_{\mathrm{raw}}', 'order': 0,
             'tokens': 'sample_id',
             'desc': 'tokens sampled from p_s; at s = N, the run\'s own decode'},
  'argmax': {'label': 'η_max (argmax)', 'tex': r'\eta_{\max}', 'order': 1,
             'tokens': 'top1_id', 'desc': 'top-1 token of every slot'},
}
TOKEN_NAMES = {'top1_id': 'top1', 'top2_id': 'top2', 'sample_id': 'sample'}  # in p<i>.js

TASKS = {'gsm8k': 'GSM8K', 'sudoku': 'Sudoku', 'maze': 'Maze'}

# Slot regions: which slots the experiment-level plots aggregate. GSM8K splits the
# program from its EOS/[PAD] tail per decoder; Sudoku splits cells by the puzzle; Maze by the
# maze, plus the path cells of each decoder's final decode. `one` is the singular.
REGION_SPECS = {
  'content': {'label': 'Generated content (the program)', 'short': 'content slots', 'one': 'content slot',
              'desc': 'the generated slots before the first EOS of the final decode, i.e. the program'},
  'tail': {'label': 'Tail (EOS, [PAD])', 'short': 'tail slots', 'one': 'tail slot',
           'desc': 'the final EOS and the [PAD] slots after it'},
  'blank': {'label': 'Generated content (blank cells)', 'short': 'blank cells', 'one': 'blank cell',
            'desc': 'the cells left empty in the puzzle: the ones the model has to solve'},
  'clue': {'label': 'Copies of the prompt (clue cells)', 'short': 'clue cells', 'one': 'clue cell',
           'desc': 'the generated cells whose answer is a clue of the puzzle: the solution repeats '
                   'the prompt there'},
  'open': {'label': 'Generated content (open cells)', 'short': 'open cells', 'one': 'open cell',
           'desc': "the open cells of the maze, where the path can go: the model marks each one "
                   "path ('o') or open ('.')"},
  'path': {'label': 'Path cells (final decode)', 'short': 'path cells', 'one': 'path cell',
           'desc': "the cells marked as path ('o') in the final decode of the chosen decoder"},
  'fixed': {'label': 'Copies of the prompt (walls, start, goal)', 'short': 'wall, start and goal cells',
            'one': 'wall, start or goal cell',
            'desc': 'the generated cells whose answer is a wall, the start or the goal of the maze: '
                    'the solution repeats the prompt there'},
  'all': {'label': 'All generated slots', 'short': 'generated slots', 'one': 'generated slot',
          'desc': 'every generated slot'},
  # Not a region of the data: the page's problem views also show the prompt, which the sampler
  # keeps clean at every step; the experiment-level plots aggregate every generated slot.
  'seq': {'label': 'Whole sequence (prompt + generated)', 'short': 'generated slots', 'one': 'generated slot',
          'desc': 'the problem views show the prompt (fixed, clean at every step: no per-step data) '
                  'before every generated slot; plots over all problems use every generated slot'},
}
TASK_REGIONS = {'gsm8k': ('content', 'tail', 'all'), 'sudoku': ('blank', 'clue', 'all'),
                'maze': ('open', 'path', 'fixed', 'all')}
# Per task: what "correct" means, and what the paper's number is computed on.
TASK_INFO = {
  'gsm8k': {'scoring': "scored with the lab's sandbox", 'paper_scope': 'the full test set',
            'dataset': 'GSM8K test'},
  'sudoku': {'scoring': 'exact match with the unique solution', 'paper_scope': 'the 2,000 validation puzzles',
             'dataset': 'Sudoku validation'},
  'maze': {'scoring': 'a valid shortest path from S to G with the maze copied (any shortest path, as in '
                      'the paper)', 'paper_scope': 'the 1,000 validation mazes (valid solution)',
           'dataset': 'Maze validation'},
}
# Sudoku tokens (github/law/dataloader.py, SudokuTokenizer); slot 10 r + c is cell (r, c).
SUDOKU_VOCAB = {0: '_', **{d: str(d) for d in range(1, 10)}, 10: '|', 11: '⟨bos⟩'}
SUDOKU_SEP_ID = 10
# Maze tokens (MazeTokenizer); slot side * r + c is cell (r, c), no separators.
MAZE_VOCAB = {0: '_', 1: '#', 2: '.', 3: 'S', 4: 'G', 5: 'o'}
MAZE_OPEN_ID, MAZE_PATH_ID = 2, 5


# Grid tasks: problems whose prompt and solution are grids aligned with the generated slots
# (problems.jsonl puzzle_tokens and solution_tokens). Per task: its fixed vocabulary; `kind`
# of each slot from the puzzle tokens, for the regions and the page's grid view; the regions
# from that kind (and, for Maze, from the final tokens of each decoder); and per-problem extras.
def _sudoku_regions(kind, final, gen_mask):
  return {'blank': (kind == 2) & gen_mask, 'clue': (kind == 1) & gen_mask}


def _maze_regions(kind, final, gen_mask):
  path = (final == MAZE_PATH_ID) if final is not None else np.zeros_like(gen_mask)
  return {'open': (kind == 2) & gen_mask, 'fixed': (kind == 1) & gen_mask, 'path': path & gen_mask}


GRID_TASKS = {
  'sudoku': {'vocab': SUDOKU_VOCAB,
             'kind': lambda puz: np.where(puz == 0, 2, np.where((puz >= 1) & (puz <= 9), 1, 0)),  # 2 blank, 1 clue, 0 separator
             'regions': _sudoku_regions,
             'extra': lambda kind, info: {'n_clues': int((kind == 1).sum()), 'sep_id': SUDOKU_SEP_ID}},
  'maze': {'vocab': MAZE_VOCAB,
           'kind': lambda puz: np.where(puz == MAZE_OPEN_ID, 2, 1),  # 2 open, 1 wall, start or goal
           'regions': _maze_regions,
           'extra': lambda kind, info: {'side': int(info.get('grid_size') or round(math.sqrt(kind.size))),
                                        'path_id': MAZE_PATH_ID, 'n_open': int((kind == 2).sum()),
                                        'shortest_moves': info.get('shortest_path_moves')}},
}

SUDOKU_BOS_ID = 11


def task_regions(final, gen_mask, eos, pad, grid_task, grids, region_names):
  """Content length (P,) and the slot regions {name: (P, J) bool} of region_names, for the decoded
  tokens `final` (P, J), or None without tokens. GSM8K: content = the slots before the first EOS
  or [PAD] of `final`, tail = from there on. A grid task: its GRID_TASKS regions, from the puzzle
  (and, for Maze's path cells, from `final`). Shared with scripts/stopping_rules.py."""
  gen_len = gen_mask.sum(1)
  if final is not None and (eos is not None or pad is not None):
    stops = np.isin(final, [x for x in (eos, pad) if x is not None]) & gen_mask
    clen = np.where(stops.any(1), stops.argmax(1), gen_len)
  else:
    clen = gen_len.copy()
  content = (np.arange(gen_mask.shape[1])[None, :] < clen[:, None]) & gen_mask
  if grid_task:
    out = {'all': gen_mask}
    if grids is not None:
      out.update(grid_task['regions'](grids['kind'], final, gen_mask))
  else:
    out = {'content': content, 'tail': gen_mask & ~content, 'all': gen_mask}
  return clen, {name: out[name] for name in region_names}


def config_value(d, dotted):
  """A value of a recording's config.yaml (the lab's resolved Hydra config), or None."""
  if not (d / 'config.yaml').is_file():
    return None
  try:
    import yaml
    node = yaml.safe_load((d / 'config.yaml').read_text())
    for part in dotted.split('.'):
      node = node[part]
    return node
  except Exception:  # no yaml, a missing key, ...
    return None


def prompt_tokens(d, task, info, vocab):
  """Problem `info`'s prompt, the token ids at sequence positions 0..prompt_len-1, and the
  positions that hold a [BOS]; (None, None) when they cannot be had or do not match
  prompt_len. The sampler keeps these positions clean at every step."""
  n = info.get('prompt_len')
  ids, bos = info.get('prompt_tokens'), []
  if ids is None and task == 'sudoku' and info.get('puzzle_tokens') is not None:
    ids = [SUDOKU_BOS_ID] + list(info['puzzle_tokens']) + [SUDOKU_BOS_ID]   # [BOS] puzzle [BOS]
  elif ids is None and task == 'maze' and info.get('puzzle_tokens') is not None:
    ids = list(info['puzzle_tokens'])                                       # the maze, no BOS
  elif ids is None and task == 'gsm8k' and info.get('question') is not None:
    # As the lab's dataloader.get_gsm8k_test_dataset: [BOS] question separator.
    tok, sep = vocab.tok if vocab is not None else None, config_value(d, 'data.separator')
    if tok is None or sep is None or tok.bos_token_id is None:
      return None, None
    ids = ([tok.bos_token_id] + tok(info['question'].strip(), add_special_tokens=False).input_ids
           + tok(str(sep), add_special_tokens=False).input_ids)
  if ids is None or n is None or len(ids) != n:
    return None, None
  if task == 'sudoku':
    bos = [k for k, t in enumerate(ids) if t == SUDOKU_BOS_ID]
  elif task == 'gsm8k' and vocab is not None and vocab.tok is not None:
    bos = [0] if ids and ids[0] == vocab.tok.bos_token_id else []
  return [int(t) for t in ids], bos


# The paper's numbers come from the model registry (models.toml, scripts/registry.py):
# a recording's model is its meta 'model', or the model whose checkpoint it used.

REGIONS = ('content', 'tail', 'all')  # GSM8K's; TASK_REGIONS has every task's
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
QUANTILE_KEYS = ('q05', 'q25', 'q50', 'q75', 'q95')
INPUT_FILES = ('meta.json', 'metrics.npz', 'topk.npz', 'decodes.jsonl', 'problems.jsonl',
               'step0.npz', 'decodes_step0.jsonl',
               'config.yaml')
DTYPES = {'f32': '<f4', 'u8': '<u1', 'i8': '<i1', 'u16': '<u2', 'i16': '<i2', 'u32': '<u4',
          'i32': '<i4'}


def parse_args():
  p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('--raw-dir', default=str(RAW), help='recordings to read (default: raw_data/)')
  p.add_argument('--out-dir', default=str(OUT), help='output (default: dashboard/data/)')
  p.add_argument('--topk', type=int, default=8,
                 help='top-K tokens per step and slot kept for the dashboard (default 8)')
  p.add_argument('--only', help='only (re)build experiments whose path contains this text')
  p.add_argument('--force', action='store_true', help='rebuild even if nothing changed')
  p.add_argument('--offline', action='store_true',
                 help='never download a tokenizer missing from the local HF cache')
  return p.parse_args()


def enc(a, dtype):
  """A numpy array as {"$a": dtype, "s": shape, "z": base64(zlib(little-endian bytes))}."""
  a = np.ascontiguousarray(np.asarray(a).astype(DTYPES[dtype]))
  return {'$a': dtype, 's': list(a.shape),
          'z': base64.b64encode(zlib.compress(a.tobytes(), 6)).decode('ascii')}


def js_file(path, call, *args):
  """Write `LAWDash.<call>(<json args>);` to path; returns its size in bytes."""
  body = ','.join(json.dumps(a, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
                  for a in args)
  text = f'LAWDash.{call}({body});\n'
  path.write_text(text, encoding='utf-8')
  return len(text.encode('utf-8'))


def clean(x):
  """JSON-safe copy: NaN/inf floats become None, numpy scalars become Python ones."""
  if isinstance(x, dict):
    return {str(k): clean(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [clean(v) for v in x]
  if isinstance(x, (np.floating, float)):
    return float(x) if math.isfinite(x) else None
  if isinstance(x, np.integer):
    return int(x)
  if isinstance(x, np.bool_):
    return bool(x)
  return x


def nice_step(raw):
  if not raw > 0 or not math.isfinite(raw):
    return 1.0
  e = math.floor(math.log10(raw))
  f = raw / 10 ** e
  for m in (1, 2, 2.5, 5, 10):
    if f <= m + 1e-9:
      return m * 10 ** e
  return 10 ** (e + 1)


def bin_edges(values, spec):
  """Histogram edges for a metric: log10 units on a log scale, values on a linear one."""
  v = values[np.isfinite(values)]
  if spec['scale'] == 'log':
    pos = v[v > 0]
    lo, hi = ((math.floor(np.log10(pos.min())), math.ceil(np.log10(pos.max())))
              if pos.size else (-1, 0))
    hi = max(hi, lo + 1)
    width = max(nice_step((hi - lo) / 48), 0.1)
  else:
    lo, hi = spec.get('range') or ((float(v.min()), float(v.max())) if v.size else (0.0, 1.0))
    hi = hi if hi > lo else lo + 1
    width = nice_step((hi - lo) / 40)
  lo, hi = math.floor(lo / width + 1e-9) * width, math.ceil(hi / width - 1e-9) * width
  n = max(1, int(round((hi - lo) / width)))
  return np.round(lo + width * np.arange(n + 1), 9)


def default_spec(key, values):
  """Display metadata for a metric that METRICS does not know."""
  v = values[np.isfinite(values)]
  pos = v[v > 0]
  log = v.size and v.min() >= 0 and pos.size and pos.max() / pos.min() > 1e3
  return {'label': key, 'tex': None, 'tex_def': None, 'unit': '', 'scale': 'log' if log else 'linear',
          'default': True, 'order': 100, 'note': 'No entry in METRICS (build_dashboard.py): '
                                                 'generic label and scale.'}


def checkpoint_key(meta):
  ckpt = str(meta.get('checkpoint', ''))
  return ckpt[len('checkpoints/'):] if ckpt.startswith('checkpoints/') else ckpt


def paper_accuracy(meta):
  model = registry.find(meta)
  if model is None or meta.get('temperature') is None or meta.get('steps') is None:
    return None
  return model.paper_accuracy(meta['temperature'], meta['steps'])


def task_of(meta):
  if meta.get('task'):
    return meta['task']
  return 'gsm8k' if 'gsm8k_test_indices' in meta or 'gsm8k' in str(meta.get('description', '')).lower() \
    else 'unknown'


def experiment_id(rel):
  tag = re.sub(r'[^A-Za-z0-9_.-]+', '-', rel.name).strip('-') or 'exp'
  return f'{tag}-{hashlib.sha1(str(rel).encode()).hexdigest()[:6]}'


def input_stamp(d, args):
  files = {}
  for name in INPUT_FILES:
    p = d / name
    if p.is_file():
      st = p.stat()
      files[name] = [st.st_size, st.st_mtime_ns]
  specs = json.dumps([METRICS, DECODERS, TASKS, REGION_SPECS, TASK_REGIONS, TASK_INFO,
                      registry.REGISTRY.read_text()], sort_keys=True)
  return {'build_version': BUILD_VERSION, 'topk': args.topk, 'files': files,
          'registry': hashlib.sha1(specs.encode()).hexdigest()[:12]}


def tokenizer_name(d):
  """Tokenizer of a recording, from its config.yaml (None if unknown)."""
  if not (d / 'config.yaml').is_file():
    return None
  m = re.search(r'tokenizer_name_or_path:\s*(\S+)', (d / 'config.yaml').read_text())
  return m.group(1).strip('\'"') if m else None


class Vocab:
  """Token id -> display string (one decode per token), with names for EOS and [PAD].
  `fixed` maps every id of a small vocabulary instead (Sudoku: no HF tokenizer)."""

  _tokenizers = {}
  offline = False  # set from --offline: never download a missing tokenizer

  @staticmethod
  def load(name):
    """The HF tokenizer from the local cache, downloaded into it if missing; None if unavailable."""
    if name not in Vocab._tokenizers:
      tok, err = None, None
      try:
        from transformers import AutoTokenizer
        try:
          tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        except OSError:  # not cached yet
          if Vocab.offline:
            raise
          print(f'[dashboard] tokenizer {name!r} not in {os.environ["HF_HOME"]}; downloading it')
          tok = AutoTokenizer.from_pretrained(name)
      except Exception as e:  # no network, transformers missing, ...
        err = e
      if tok is None:
        print(f'[dashboard] tokenizer {name!r} unavailable ({type(err).__name__}: {err}); '
              'tokens are shown as ids. Re-run the build once it can be downloaded.')
      Vocab._tokenizers[name] = tok
    return Vocab._tokenizers[name]

  def __init__(self, name, specials, fixed=None):
    self.specials, self.cache = specials, {}
    if fixed is not None:
      self.specials, self.tok, self.ok = {**fixed, **specials}, None, True
      return
    self.tok = Vocab.load(name)
    self.ok = self.tok is not None
    # len() of a transformers tokenizer recounts its vocabulary (about 1.6 ms): count it once.
    self.n = len(self.tok) if self.ok else 0

  def __call__(self, i):
    i = int(i)
    if i not in self.cache:
      if i in self.specials:
        s = self.specials[i]
      elif self.tok is None or not 0 <= i < self.n:
        s = f'⟨{i}⟩'
      else:
        s = self.tok.decode([i], clean_up_tokenization_spaces=False)
      self.cache[i] = s
    return self.cache[i]


def read_jsonl(path):
  if not path.is_file():
    return []
  with open(path, encoding='utf-8') as f:
    return [json.loads(line) for line in f if line.strip()]


def dataset_index(info, i):
  """Index of a problem in its dataset (GSM8K test index, Sudoku or Maze validation index)."""
  for key in ('dataset_index', 'gsm8k_test_index'):
    if info.get(key) is not None:
      return info[key]
  return i


def answer_text(a):
  if a is None:
    return None
  if isinstance(a, float):
    return f'{a:g}'
  return str(a)


def settle_steps(tokens):
  """(P, S, J) tokens -> (P, J) settling step: smallest s (1-based) from which the token
  equals its final value at every later step (NOTATION.md §5, item 2)."""
  eq = tokens == tokens[:, -1:, :]
  suffix = np.flip(np.logical_and.accumulate(np.flip(eq, 1), axis=1), 1)
  return (tokens.shape[1] - suffix.sum(1) + 1).astype(np.int16)


def with_step0(arrays, step0, P, N):
  """The arrays of metrics.npz with step 0 (step0.npz) as their first row: rows s = 0..N.

  Every per-step array, (P, N) or (P, N, J), gets the step0.npz array of the same name, of shape
  (P,) or (P, J), in front; one without it gets NaN (or -1) there. js_prev and tv_prev are
  undefined at step 1 in metrics.npz: their step-1 row gets the JS and TV of step 1 against step 0
  (js_step1, tv_step1), and step 0 has none. t gets NaN: step 0 is not a pass."""
  out = dict(arrays)
  for key, src in (('js_prev', 'js_step1'), ('tv_prev', 'tv_step1')):
    if key in out and src in step0 and step0[src].shape == out[key][:, 0].shape:
      out[key] = out[key].copy()
      out[key][:, 0] = step0[src]
  for k, a in arrays.items():
    if k == 'gen_mask' or a.ndim < 2 or a.shape[:2] != (P, N):
      continue
    v = step0.get(k)
    if k in ('js_prev', 'tv_prev') or v is None or v.shape != (P,) + a.shape[2:]:
      v = np.full((P,) + a.shape[2:], np.nan if a.dtype.kind == 'f' else -1)
    out[k] = np.concatenate([v[:, None].astype(a.dtype), out[k]], axis=1)
  if 't' in out:
    out['t'] = np.concatenate([[np.nan], out['t']])
  return out


def metric_summary(disp, regions, spec, edges):
  """Per region: per-step mean, quantiles, share of zeros and histogram of a (P, S, J)
  metric; per problem and step: mean, min and max over the region's slots."""
  _, S, _ = disp.shape
  log = spec['scale'] == 'log'
  out = {}
  for name, mask in regions.items():
    stats = {k: np.full(S, np.nan, np.float32) for k in ('mean', 'zero', *QUANTILE_KEYS)}
    n = np.zeros(S, np.int32)
    hist = np.zeros((S, len(edges) - 1), np.uint32)
    hist_zero = np.zeros(S, np.uint32)
    for s in range(S):
      v = disp[:, s, :][mask]
      v = v[np.isfinite(v)].astype(np.float64)
      n[s] = v.size
      if not v.size:
        continue
      stats['mean'][s] = v.mean()
      stats['zero'][s] = np.mean(v == 0)
      for key, q in zip(QUANTILE_KEYS, np.quantile(v, QUANTILES)):
        stats[key][s] = q
      if log:
        pos = v[v > 0]
        hist[s] = np.histogram(np.log10(pos), bins=edges)[0]
        hist_zero[s] = np.sum(v == 0)
      else:
        hist[s] = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)[0]
    x = np.where(mask[:, None, :], disp, np.nan)
    with warnings.catch_warnings():
      warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN rows: empty region, s = 1
      per_problem = {'pp_mean': np.nanmean(x, 2), 'pp_min': np.nanmin(x, 2),
                     'pp_max': np.nanmax(x, 2)}
    del x
    out[name] = {**{k: enc(v, 'f32') for k, v in stats.items()}, 'n': enc(n, 'i32'),
                 'hist': enc(hist, 'u32'),
                 **({'hist_zero': enc(hist_zero, 'u32')} if log else {}),
                 **{k: enc(v, 'f32') for k, v in per_problem.items()}}
  return out


def token_summary(tokens, settle, regions, s0):
  """Changes of a decoder's tokens between consecutive steps and settling steps, pooled
  and per problem. Row r of `tokens` is step r + s0, and `settle` holds step numbers."""
  P, S, _ = tokens.shape
  changed = np.zeros(tokens.shape, bool)
  changed[:, 1:] = tokens[:, 1:] != tokens[:, :-1]
  out = {}
  for name, mask in regions.items():
    n_slots = mask.sum(1).astype(np.float64)                         # (P,)
    with np.errstate(invalid='ignore', divide='ignore'):
      pp_change = (changed & mask[:, None, :]).sum(2) / n_slots[:, None]
      pp_change[:, 0] = np.nan
      steps = np.arange(s0, s0 + S)
      settled_by = (settle[:, None, :] <= steps[None, :, None]) & mask[:, None, :]
      pp_settled = settled_by.sum(2) / n_slots[:, None]
      total = n_slots.sum()
      change = (changed & mask[:, None, :]).sum((0, 2)) / total
      change[0] = np.nan
      settled = settled_by.sum((0, 2)) / total
    hist = np.bincount(settle[mask].astype(np.int64) - s0, minlength=S)[:S]
    last = np.where(mask, settle, -1).max(1)                         # (P,) -1 if empty
    out[name] = {'change': enc(change, 'f32'), 'settled': enc(settled, 'f32'),
                 'settle_hist': enc(hist, 'i32'), 'pp_change': enc(pp_change, 'f32'),
                 'pp_settled': enc(pp_settled, 'f32'), 'last_settle': enc(last, 'i16')}
  return out


def build_experiment(d, rel, out_root, args):
  t0 = time.perf_counter()
  meta = json.load(open(d / 'meta.json'))
  z = np.load(d / 'metrics.npz')
  arrays = {k: z[k] for k in z.files}
  shapes = {k: list(a.shape) for k, a in sorted(arrays.items())}  # as recorded, for the page
  gen_len = arrays['gen_len'].astype(np.int64)
  P = len(gen_len)
  N = int(arrays['t'].shape[0]) if 't' in arrays else int(meta['steps'])  # passes = steps 1..N
  step0 = None
  if (d / 'step0.npz').is_file():
    with np.load(d / 'step0.npz') as z0:
      step0 = {k: z0[k] for k in z0.files}
    shapes.update({f'step0.npz {k}': list(a.shape) for k, a in sorted(step0.items())})
    arrays = with_step0(arrays, step0, P, N)
  s0 = 0 if step0 is not None else 1   # the step of row 0
  S = N + 1 - s0                       # rows
  J = int(arrays['gen_mask'].shape[1]) if 'gen_mask' in arrays else int(gen_len.max())
  prompt_len = arrays.get('prompt_len', np.zeros(P, np.int64)).astype(np.int64)
  gen_mask = np.arange(J)[None, :] < gen_len[:, None]
  task = task_of(meta)

  # Classify arrays by shape.
  token_keys = [k for k, a in arrays.items() if a.shape == (P, S, J) and a.dtype.kind in 'iu']
  metric_keys = [k for k, a in arrays.items() if a.shape == (P, S, J) and a.dtype.kind == 'f']
  decoders = sorted((k[len('correct_'):] for k, a in arrays.items()
                     if k.startswith('correct_') and a.shape == (P, S)),
                    key=lambda k: (DECODERS.get(k, {}).get('order', 99), k))
  if 'top1_logp' in arrays and 'top2_logp' in arrays and 'log_gap' not in arrays:
    arrays['log_gap'] = arrays['top1_logp'].astype(np.float32) - arrays['top2_logp']
    metric_keys.append('log_gap')

  specs, disp = {}, {}
  for k in metric_keys:
    a = arrays[k].astype(np.float32)
    spec = dict(METRICS.get(k) or default_spec(k, a))
    if spec.get('transform') == 'neg':
      a = -a
    a[~np.broadcast_to(gen_mask[:, None, :], a.shape)] = np.nan
    a[np.isinf(a)] = np.nan  # a one-hot step 0: top-2 log-probability -inf, so log-gap +inf
    specs[k], disp[k] = spec, a
  metric_keys.sort(key=lambda k: (specs[k].get('order', 100), k))

  # Problems (question, gold answer; for a grid task the puzzle and solution tokens).
  problems = {r['problem']: r for r in read_jsonl(d / 'problems.jsonl')}
  grid_task = GRID_TASKS.get(task)
  grids = None
  if grid_task:
    puz = [problems.get(i, {}).get('puzzle_tokens') for i in range(P)]
    sol = [problems.get(i, {}).get('solution_tokens') for i in range(P)]
    if all(x is not None and len(x) == J for x in puz + sol):
      puz, sol = np.array(puz, np.int64), np.array(sol, np.int64)
      grids = {'puzzle': puz, 'solution': sol, 'kind': grid_task['kind'](puz)}
    else:
      print(f'[dashboard] {rel}: {TASKS.get(task, task)} problems without puzzle/solution tokens; '
            'no grid view, region "all" only')

  # Token streams, one per decoder whose tokens were recorded; each defines its own
  # settling steps and regions (content = slots before the first EOS/[PAD] of its final
  # decode). Without any stream, one 'none' stream with content = every slot. For a grid task
  # the regions come from the puzzle (and, for Maze's path cells, from the stream's final
  # decode), and there is no tail.
  eos, pad = meta.get('eos_id'), meta.get('pad_id')
  if grid_task:
    eos = pad = None  # SudokuTokenizer's eos_token_id is the row separator; Maze has none
  region_names = TASK_REGIONS.get(task, TASK_REGIONS['gsm8k'])
  if grid_task and grids is None:
    region_names = ('all',)
  streams = {k: v['tokens'] for k, v in sorted(DECODERS.items(), key=lambda kv: kv[1]['order'])
             if v.get('tokens') in arrays and arrays[v['tokens']].shape == (P, S, J)}
  def regions_from(final):
    return task_regions(final, gen_mask, eos, pad, grid_task, grids, region_names)

  content_len, regions, settle = {}, {}, {}
  for k, key in (streams.items() or [('none', None)]):
    content_len[k], regions[k] = regions_from(arrays[key][:, -1, :] if key else None)
    if key:
      settle[k] = (settle_steps(arrays[key]) + (s0 - 1)).astype(np.int16)  # step numbers

  # Stopping rules (the page's "Stopping rules" group) may use only what is known at step s. A
  # region taken from the final decode (GSM8K's program and tail, Maze's path cells) is therefore
  # recomputed from the decode at each step, with the same code: per stream, every region whose
  # slots change over the steps gets, per problem and step, the mean, min and max of every metric
  # over its slots at that step, and the share of them whose token changed since step s - 1. The
  # other regions do not depend on the decode, and their per-problem aggregates (metric_summary,
  # token_summary) serve as they are. Step 0 is the input, never a place to stop: its row is NaN.
  stop_signals = {}
  for k, key in streams.items():
    toks = arrays[key]
    per_step = [regions_from(toks[:, s])[1] for s in range(S)]
    changed = np.zeros(toks.shape, bool)
    changed[:, 1:] = toks[:, 1:] != toks[:, :-1]
    for name in region_names:
      masks = np.stack([r[name] for r in per_step], 1)                 # (P, S, J)
      if (masks == regions[k][name][:, None, :]).all():
        continue
      sig = {'metrics': {}}
      with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN rows: an empty region at that step
        for m in metric_keys:
          x = np.where(masks, disp[m], np.nan)
          agg = {'pp_mean': np.nanmean(x, 2), 'pp_min': np.nanmin(x, 2), 'pp_max': np.nanmax(x, 2)}
          if s0 == 0:
            for a in agg.values():
              a[:, 0] = np.nan
          sig['metrics'][m] = {a: enc(v.astype(np.float32), 'f32') for a, v in agg.items()}
        change = (changed & masks).sum(2) / masks.sum(2)
      change[:, 0] = np.nan  # step 0 (the input), or step 1 without a step 0: no previous step
      sig['pp_change'] = enc(change.astype(np.float32), 'f32')
      stop_signals.setdefault(k, {})[name] = sig
  # Per stream, problem and slot: bit r set when the slot is in region region_names[r]. The
  # page reads its region slots from these masks, whatever the task.
  region_bits = {k: sum(r.astype(np.uint8) << b for b, r in enumerate(regs.values())).astype(np.uint8)
                 for k, regs in regions.items()}

  # Answers, statuses.
  status_names, status_codes = [], {}
  dec_out = {}
  if decoders:
    status = {k: np.full((P, S), -1, np.int8) for k in decoders}
    answers = {k: [[None] * S for _ in range(P)] for k in decoders}
    for r in read_jsonl(d / 'decodes_step0.jsonl') + read_jsonl(d / 'decodes.jsonl'):
      k, i, s = r.get('decoder'), r.get('problem', -1), r.get('step', -1) - s0
      if k not in status or not (0 <= i < P and 0 <= s < S):
        continue
      name = r.get('status') or 'unknown'
      if name not in status_codes:
        status_codes[name] = len(status_names)
        status_names.append(name)
      status[k][i, s] = status_codes[name]
      if not grid_task:  # a grid task's answer is the whole grid: the page shows counts instead
        answers[k][i][s] = answer_text(r.get('answer'))
    for k in decoders:
      dec_out[k] = {'correct': enc(arrays[f'correct_{k}'], 'i8'), 'status': enc(status[k], 'i8'),
                    'answers': answers[k] if not grid_task else None}
      for count in ('wrong_cells', 'violations'):  # grid tasks: (P, S) per decoder
        a = arrays.get(f'{count}_{k}')
        if a is not None and a.shape == (P, S):
          dec_out[k][count] = enc(a, 'i16')
      a = arrays.get(f'exact_{k}')  # Maze: exact match with the labelled solution, besides `correct`
      if a is not None and a.shape == (P, S):
        dec_out[k]['exact'] = enc(a, 'i8')

  # Tokens and vocabulary.
  max_id = max([int(meta.get('vocab_size', 0))] + [int(arrays[k].max()) for k in token_keys])
  tok_dtype = 'u16' if max_id < 65536 else 'i32'
  tok_name = tokenizer_name(d)
  specials = {}
  if eos is not None:
    specials[int(eos)] = '⟨eos⟩'
  if pad is not None:
    specials[int(pad)] = '⟨pad⟩'
  fixed_vocab = (grid_task or GRID_TASKS.get(tok_name) or {}).get('vocab')  # tokenizer 'sudoku', 'maze'
  if fixed_vocab is not None:
    vocab = Vocab(tok_name, specials, fixed=fixed_vocab)
  else:
    vocab = Vocab(tok_name, specials) if tok_name else None

  topk_id = topk_logp = None
  if (d / 'topk.npz').is_file():
    with np.load(d / 'topk.npz') as tk:
      if {'topk_id', 'topk_logp'} <= set(tk.files):
        topk_id = tk['topk_id'][..., :args.topk]
        topk_logp = tk['topk_logp'][..., :args.topk]
    if step0 is not None and topk_id is not None and {'topk_id', 'topk_logp'} <= set(step0):
      # Zero-weight tokens of a one-hot step 0 have id -1 and log-weight -inf: the page skips
      # every candidate whose log-probability is not finite.
      topk_id = np.concatenate([step0['topk_id'][:, None, :, :args.topk].astype(topk_id.dtype), topk_id], 1)
      topk_logp = np.concatenate([step0['topk_logp'][:, None, :, :args.topk].astype(topk_logp.dtype), topk_logp], 1)

  exp_id = experiment_id(rel)
  tmp = out_root / f'{exp_id}.tmp'
  shutil.rmtree(tmp, ignore_errors=True)
  tmp.mkdir(parents=True)
  sizes = 0

  # Problem files.
  n_prompt = 0
  for i in range(P):
    g, info = int(gen_len[i]), problems.get(i, {})
    ids = set()
    tokens = {}
    for k in token_keys:
      name = TOKEN_NAMES.get(k, k)
      a = arrays[k][i, :, :g]
      tokens[name] = enc(a, tok_dtype)
      ids.update(np.unique(a).tolist())
    payload = {
      'i': i, 'dataset_index': dataset_index(info, i),
      'question': info.get('question'), 'gold': answer_text(info.get('gold_answer')),
      'ground_truth': info.get('response_ground_truth'),
      'prompt_len': int(prompt_len[i]), 'gen_len': g,
      'content_len': {k: int(v[i]) for k, v in content_len.items()},
      'metrics': {k: enc(disp[k][i, :, :g], 'f32') for k in metric_keys},
      'tokens': tokens,
    }
    payload['settle'] = {k: enc(v[i, :g], 'i16') for k, v in settle.items()}
    payload['region_mask'] = {k: enc(v[i, :g], 'u8') for k, v in region_bits.items()}
    if grids is not None:
      payload['grid'] = {k: enc(v[i, :g], 'u8') for k, v in grids.items()}
      payload['grid'].update(grid_task['extra'](grids['kind'][i, :g], info), task=task)
    if topk_id is not None:
      payload['topk_id'] = enc(topk_id[i, :, :g], tok_dtype)
      payload['topk_logp'] = enc(topk_logp[i, :, :g], 'f32')
      ids.update(np.unique(topk_id[i, :, :g]).tolist())
    prompt, bos = prompt_tokens(d, task, info, vocab)
    if prompt is not None:
      payload['prompt'] = {'tokens': enc(np.array(prompt), 'i32'), 'bos': bos}
      ids.update(prompt)
      n_prompt += 1
    if vocab is not None:
      payload['vocab'] = {str(t): vocab(t) for t in sorted(ids) if t >= 0}
    sizes += js_file(tmp / f'p{i}.js', 'addProblem', exp_id, i, clean(payload))

  # Experiment summary.
  metric_out = {}
  for k in metric_keys:
    edges = bin_edges(disp[k], specs[k])
    metric_out[k] = {'scale': specs[k]['scale'], 'edges': edges.tolist(),
                     'regions': {d: metric_summary(disp[k], r, specs[k], edges)
                                 for d, r in regions.items()}}
  meta_out = {k: v for k, v in meta.items() if k not in (
    'files', 'conventions', 'hydra_overrides', 'accuracy_per_step_sample',
    'accuracy_per_step_argmax', 'gsm8k_test_indices', 'dataset_indices')}
  has = {'correct': bool(decoders), 'answers': bool(status_names), 'top1': 'top1_id' in arrays,
         'settle': bool(settle), 'topk': topk_id is not None,
         'sample': 'sample_id' in arrays, 'tokens_text': bool(vocab and vocab.ok),
         'problems_text': bool(problems), 'detail': True, 'grid': grids is not None,
         'grid_counts': any('wrong_cells' in v for v in dec_out.values()),
         'exact': any('exact' in v for v in dec_out.values()), 'step0': step0 is not None,
         'prompt': n_prompt == P}
  if n_prompt < P:
    print(f'[dashboard] {rel}: the prompt of {P - n_prompt} of {P} problems is unknown; '
          'no whole-sequence view')
  task_info = dict(TASK_INFO.get(task, {}))
  if meta.get('scoring') and task not in TASK_INFO:
    task_info['scoring'] = meta['scoring']
  summary = {
    'id': exp_id, 'path': str(rel), 'task': task, 'task_info': task_info, 'meta': meta_out,
    'regions': list(region_names),
    'dims': {'P': P, 'S': S, 'J': J, 's0': s0, 'N': N,
             'topk': None if topk_id is None else int(topk_id.shape[-1])},
    't': arrays['t'].tolist() if 't' in arrays else None,
    'paper_accuracy': paper_accuracy(meta),
    'problems': {
      'dataset_index': [dataset_index(problems.get(i, {}), i) for i in range(P)],
      'question': [problems.get(i, {}).get('question') for i in range(P)],
      'gold': [answer_text(problems.get(i, {}).get('gold_answer')) for i in range(P)],
      'prompt_len': enc(prompt_len, 'i32'), 'gen_len': enc(gen_len, 'i32'),
      'content_len': {k: enc(v, 'i32') for k, v in content_len.items()}},
    'decoders': dec_out, 'status_names': status_names,
    'metrics': metric_out,
    'streams': {k: TOKEN_NAMES.get(key, key) for k, key in streams.items()},
    'tokens': {k: token_summary(arrays[streams[k]], settle[k], regions[k], s0) for k in settle},
    'stop': {'signals': stop_signals},
    'has': has,
    'arrays': shapes,
  }
  sizes += js_file(tmp / 'summary.js', 'addSummary', exp_id, clean(summary))

  ckpt = checkpoint_key(meta)
  setting_parts = str(meta.get('setting', '')).split('/')
  task_label = TASKS.get(task, task) + (f" ({meta['difficulty']})" if meta.get('difficulty') else
                                        f" ({meta['grid_size']}×{meta['grid_size']})" if meta.get('grid_size') else '')
  known = registry.find(meta)
  if known is not None:                           # the model's name in models.toml
    model = known.name
  elif len(setting_parts) >= 3:
    model = '/'.join(setting_parts[1:3])          # tinygsm/<finetune>/<law>/<run> -> finetune/law
  else:                                           # sudoku/sudoku-law-... -> law-...
    model = re.sub(rf'^{re.escape(task)}-', '', setting_parts[-1]) if setting_parts[-1] else meta.get('setting')
  entry = {
    'id': exp_id, 'path': str(rel), 'task': task, 'task_label': task_label,
    'setting': meta.get('setting'), 'checkpoint': ckpt, 'model': model, 'regions': list(region_names),
    'model_description': known.description if known is not None else None,
    'checkpoint_step': Path(ckpt).stem if ckpt else None,
    'checkpoint_dir': Path(ckpt).parent.name if ckpt else None,
    'steps': N, 'first_step': s0, 'temperature': meta.get('temperature'), 'num_problems': P, 'slots': J,
    'seed': meta.get('seed'), 'batch_size': meta.get('batch_size'),
    'state_update': meta.get('state_update', 'law'),  # recordings before 2026-11-16 18:50: law
    'init': meta.get('init', 'tokens'),  # recordings before 2026-11-16 21:30: tokens
    'time': meta.get('time', 'lab'),  # --time; recordings before 2026-11-23: lab
    'accuracy_final': meta.get('accuracy_final'), 'paper_accuracy': paper_accuracy(meta),
    'started': meta.get('started'), 'metrics': metric_keys, 'decoders': decoders,
    'streams': list(streams), 'has': has,
    'size_bytes': sizes, 'built': f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}',
  }
  shutil.rmtree(out_root / exp_id, ignore_errors=True)
  tmp.rename(out_root / exp_id)
  json.dump({'stamp': input_stamp(d, args), 'entry': entry, 'specs': specs},
            open(out_root / exp_id / 'entry.json', 'w'), indent=1)
  print(f'[dashboard] built {rel} -> data/{exp_id}/ ({P} problems, {S} steps, '
        f'{len(metric_keys)} metrics, {sizes / 1e6:.1f} MB, {time.perf_counter() - t0:.1f} s)')
  return entry, specs


def main():
  args = parse_args()
  Vocab.offline = args.offline
  raw, out = Path(args.raw_dir).resolve(), Path(args.out_dir).resolve()
  out.mkdir(parents=True, exist_ok=True)
  found = sorted(Path(d) for d, _, files in os.walk(raw, followlinks=True)
                 if 'meta.json' in files and 'metrics.npz' in files)
  if not found:
    raise SystemExit(f'no recordings (meta.json + metrics.npz) under {raw}')
  entries, specs, built, kept = [], {}, 0, 0
  for d in found:
    rel = d.relative_to(raw)
    exp_dir = out / experiment_id(rel)
    previous = None
    if (exp_dir / 'entry.json').is_file():
      try:
        previous = json.load(open(exp_dir / 'entry.json'))
      except (OSError, json.JSONDecodeError):
        previous = None
    wanted = args.only is None or args.only in str(rel)
    fresh = previous and previous.get('stamp') == input_stamp(d, args)
    if fresh and wanted and not previous['entry'].get('has', {}).get('tokens_text'):
      # Built without its HF tokenizer (tokens shown as ids): rebuild once it is available.
      name = tokenizer_name(d)
      fresh = not (name and name not in GRID_TASKS and Vocab.load(name) is not None)
    if previous and (not wanted or (fresh and not args.force)):
      entry, exp_specs = previous['entry'], previous['specs']
      kept += 1
    elif wanted:
      entry, exp_specs = build_experiment(d, rel, out, args)
      built += 1
    else:
      continue  # filtered out and never built
    meta = json.loads((d / 'meta.json').read_text())
    entry['context_length'] = meta.get('context_length')
    versions = meta.get('versions', {})
    entry['device'] = 'CPU' if versions.get('gpu') == 'CPU' else 'CUDA' if versions.get('cuda') else None
    entries.append(entry)
    for k, spec in exp_specs.items():
      specs.setdefault(k, spec)

  # Drop outputs of recordings that no longer exist (only folders this script made).
  live = {e['id'] for e in entries}
  for p in out.iterdir():
    if p.is_dir() and p.name not in live and ((p / 'entry.json').is_file() or p.name.endswith('.tmp')):
      shutil.rmtree(p)
      print(f'[dashboard] removed stale data/{p.name}/')

  entries.sort(key=lambda e: e.get('started') or '', reverse=True)
  index = {'build_version': BUILD_VERSION, 'built': f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}',
           'raw_dir': str(raw.relative_to(ROOT)) if raw.is_relative_to(ROOT) else str(raw),
           'experiments': entries,
           'metrics': dict(sorted(specs.items(), key=lambda kv: (kv[1].get('order', 100), kv[0]))),
           'decoders': DECODERS, 'regions': list(REGIONS), 'regions_spec': REGION_SPECS}
  js_file(out / 'index.js', 'addIndex', clean(index))
  total = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
  print(f'[dashboard] {len(entries)} experiments ({built} built, {kept} unchanged), '
        f'{total / 1e6:.1f} MB in {out}')
  print(f'[dashboard] open {out.parent / "index.html"}')


if __name__ == '__main__':
  main()
