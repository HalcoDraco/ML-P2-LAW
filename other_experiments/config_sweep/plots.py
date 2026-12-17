#!/usr/bin/env python
"""Config sweep figures (PLAN.md §10) and figures/index.html. No GPU; reads data/aggregates.npz
(analyze.py aggregate) and data/derived_e2/ (time_response.py derive).

  .venv/bin/python other_experiments/config_sweep/plots.py                  # every figure, linear t
  .venv/bin/python other_experiments/config_sweep/plots.py --x log1mt       # 1 - t on a log axis
  .venv/bin/python other_experiments/config_sweep/plots.py --region content --band spread

E1 card (one per run and per aggregate), 2 x 4 panels against t, sampling order (t = 1 on the
left): inputs at t (% correct of the sampler's state c_k and of training's z_t, with b(t)
dashed); outputs at t (% correct of both sides' outputs); entropy (training's range over
T_c in [1/rho, rho] shaded); softness; d_JS, d_c and d_h (D_x bold, D_tr and D_s thin, the
energy distance E); and the typicality ratio r. Bands: 95% cluster-bootstrap intervals
(PLAN.md §9), or +-1 SD across the children (--band spread); thin lines: the children.
Colors: the sampler blue, training orange, the cross distance ink, the energy distance aqua.
"""
import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
FIG = HERE / 'figures'
GRID = 512
G_T = np.linspace(1, 1e-5, GRID + 1)
TASKS = ('sudoku', 'maze')
MODEL = {'sudoku': 'sudoku-hard', 'maze': 'maze-hard'}
TEMPERATURES = (0.1, 0.5, 1.0, 2.0)
SEEDS = (1, 100)
STEPS = {'sudoku': (64, 128, 256, 512), 'maze': (32, 64, 128, 256)}
# Reference palette of the dataviz skill (light): categorical slots 1-3 validated all-pairs
# (aqua under 3:1 on the surface: every panel that uses it carries a legend); ordinal blue ramp
# 250/400/550/700 validated for 4 levels.
C = dict(surface='#fcfcfb', ink='#0b0b0b', ink2='#52514e', muted='#898781', grid='#e1e0d9', axis='#c3c2b7',
         sampler='#2a78d6', training='#eb6834', energy='#1baf7a')
RAMP4 = ('#86b6ef', '#3987e5', '#1c5cab', '#0d366b')
SEQ = ('#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6', '#256abf',
       '#1c5cab', '#184f95', '#104281', '#0d366b')
BOLD, THIN, CHILD = 1.6, 0.9, 0.6
LOG_FLOOR = 1e-12


def style():
  plt.rcParams.update({
    'figure.facecolor': C['surface'], 'axes.facecolor': C['surface'], 'savefig.facecolor': C['surface'],
    'axes.edgecolor': C['axis'], 'axes.linewidth': 0.8, 'axes.labelcolor': C['ink2'],
    'axes.titlecolor': C['ink'], 'axes.titlesize': 10.5, 'axes.titleweight': 'bold', 'axes.labelsize': 9,
    'axes.grid': True, 'grid.color': C['grid'], 'grid.linewidth': 0.6, 'grid.linestyle': '-',
    'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.color': C['muted'], 'ytick.color': C['muted'], 'xtick.labelcolor': C['ink2'],
    'ytick.labelcolor': C['ink2'], 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 7.5, 'legend.frameon': False, 'legend.labelcolor': C['ink2'],
    'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round',
    'font.family': 'sans-serif', 'figure.titlesize': 12, 'figure.titleweight': 'bold',
  })


# ============================================================================== data access
class Agg:
  """Aggregates of analyze.py: get(quantity, level, key) -> (mean, lo, hi, children) on the grid."""

  def __init__(self, region, band):
    self.a = np.load(DATA / 'aggregates.npz')
    self.index = json.loads(str(self.a['index_json']))
    self.region, self.band = region, band

  def get(self, q, level, key):
    tag = f'{q}_{self.region}|{level}|' + '_'.join(str(v) for v in key)
    if tag + '|mean' not in self.a.files:
      return None
    mean, lo, hi = self.a[tag + '|mean'], self.a[tag + '|lo'], self.a[tag + '|hi']
    children = self.a[tag + '|children'] if tag + '|children' in self.a.files else np.zeros((0, len(mean)))
    if self.band == 'spread' and len(children) > 1:
      sd = np.nanstd(children, axis=0)
      lo, hi = mean - sd, mean + sd
    return mean, lo, hi, children

  def keys(self, level):
    first = next(iter(self.index.values()))
    return [tuple(k) for k in first.get(level, [])]


def xvals(xmode):
  if xmode == 't':
    return G_T
  return np.maximum(1 - G_T, 1 / 1024)       # log1mt: pass 1 (1 - t = 0) drawn at 1/1024


def setup_x(ax, xmode, label=True):
  if xmode == 't':
    ax.set_xlim(1, 0)
    if label:
      ax.set_xlabel('t (sampling order: noise at t = 1 on the left)')
  else:
    ax.set_xscale('log')
    ax.set_xlim(1 / 1024, 1)
    ax.set_xticks([1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1])
    ax.set_xticklabels(['t = 1', '1/256', '1/64', '1/16', '1/4', '1'])
    ax.minorticks_off()
    if label:
      ax.set_xlabel('1 − t (log; pass 1 drawn at the left edge)')


def line(ax, x, series, color, lw, label, scale=1.0, band=True, children=True, log=False, ls='-'):
  if series is None:
    return
  mean, lo, hi, ch = series
  f = (lambda v: np.maximum(v * scale, LOG_FLOOR)) if log else (lambda v: v * scale)
  if children and len(ch) > 1:
    for c in ch:
      ax.plot(x, f(c), color=color, lw=CHILD, alpha=0.45, ls=ls)
  if band:
    ax.fill_between(x, f(lo), f(hi), color=color, alpha=0.12, lw=0)
  ax.plot(x, f(mean), color=color, lw=lw, label=label, ls=ls)


# ============================================================================== E1 cards
def e1_card(agg, level, key, title, path, xmode, b_line=None):
  x = xvals(xmode)
  get = lambda q: agg.get(q, level, key)
  fig, axes = plt.subplots(2, 4, figsize=(18, 8), constrained_layout=True)
  # 1. inputs
  ax = axes[0, 0]
  line(ax, x, get('s_in_argmax'), C['sampler'], BOLD, "sampler's state c_k (argmax)", 100)
  line(ax, x, get('s_in_sample'), C['sampler'], THIN, '… sampled decode', 100, band=False, children=False)
  line(ax, x, get('tr_in'), C['training'], BOLD, "training's input z_t (draw 1)", 100)
  if b_line is not None:
    ax.plot(x, 100 * b_line, color=C['muted'], lw=THIN, ls='--', label='b(t), its expectation')
  ax.set_title('Inputs at t: % of slots correct')
  ax.set_ylim(-2, 102)
  # 2. outputs
  ax = axes[0, 1]
  line(ax, x, get('s_out_argmax'), C['sampler'], BOLD, "sampler's output (argmax)", 100)
  line(ax, x, get('s_out_sample'), C['sampler'], THIN, '… sampled decode', 100, band=False, children=False)
  line(ax, x, get('tr_out'), C['training'], BOLD, "training's first pass at t (argmax)", 100)
  ax.set_title('Outputs at t: % of slots correct')
  lo = min(np.nanmin(s[0]) for s in (get('s_out_argmax'), get('tr_out')) if s is not None)
  ax.set_ylim(max(0, 100 * lo - 3), 100.5)
  # 3. entropy
  ax = axes[0, 2]
  lo_, hi_ = get('tr_entropy_lo'), get('tr_entropy_hi')
  if lo_ is not None and hi_ is not None:
    ax.fill_between(x, np.maximum(lo_[0], LOG_FLOOR), np.maximum(hi_[0], LOG_FLOOR), color=C['training'],
                    alpha=0.10, lw=0, label="training's range, T_c in [1/ρ, ρ]")
  line(ax, x, get('s_entropy'), C['sampler'], BOLD, 'sampler, at T', log=True)
  line(ax, x, get('tr_entropy'), C['training'], BOLD, 'training, at T', log=True)
  ax.set_yscale('log')
  ax.set_title('Confidence: entropy of the outputs (nats, log)')
  # 4. softness
  ax = axes[0, 3]
  line(ax, x, get('s_softness'), C['sampler'], BOLD, 'sampler', log=True)
  line(ax, x, get('tr_softness'), C['training'], BOLD, 'training', log=True)
  ax.set_yscale('log')
  ax.set_title('Softness ‖p̂E − E(top-1)‖ / D_E (log)')
  # 5-7. distances
  for ax, m, name in ((axes[1, 0], 'js', 'd_JS = √JS'), (axes[1, 1], 'c', 'd_c = ‖Δ p̂E‖ / D_E'),
                      (axes[1, 2], 'h', 'd_h = ‖Δ h/|h|‖')):
    line(ax, x, get(f'Dx_{m}'), C['ink'], BOLD, 'D× sampler vs training')
    line(ax, x, get(f'Dtr_{m}'), C['training'], THIN, 'D_tr within training', band=False)
    line(ax, x, get(f'Ds_{m}'), C['sampler'], THIN, 'D_s within the sampler', band=False)
    line(ax, x, get(f'E_{m}'), C['energy'], BOLD, 'E = 2D× − D_tr − D_s (energy)')
    ax.axhline(0, color=C['axis'], lw=0.8)
    ax.set_title(name)
  # 8. typicality ratio
  ax = axes[1, 3]
  line(ax, x, get('r_js'), C['ink'], BOLD, 'r for d_JS')
  line(ax, x, get('r_c'), C['ink2'], THIN, 'r for d_c', band=False)
  ax.axhline(1, color=C['muted'], lw=0.8)
  ax.set_yscale('log')
  ax.set_title('Typicality ratio r = D× / D_tr (log)')
  ratio_axis(ax)
  for ax in axes.flat:
    setup_x(ax, xmode, label=ax in axes[1])
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 1:
      ax.legend(loc='best')
  fig.suptitle(title, x=0.01, ha='left', color=C['ink'])
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, dpi=100)
  plt.close(fig)
  return path


def ratio_axis(ax):
  """Plain tick labels on the log axis of a ratio (0.5, 1, 2, ... instead of 5 x 10^-1)."""
  from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
  ax.yaxis.set_major_locator(FixedLocator([0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32]))
  ax.yaxis.set_minor_locator(NullLocator())
  ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))


def b_of(task, vocab=None, eps=1e-3):
  vocab = vocab or {'sudoku': 12, 'maze': 6}[task]
  return 1 - (1 - eps) * (1 - 1 / vocab) * G_T


# ============================================================================== small multiples
GRID_QUANTITIES = {   # quantity name -> panel content: [(aggregate, color, width, label, scale)]
  'inputs': [('s_in_argmax', 'sampler', BOLD, "sampler's state", 100), ('tr_in', 'training', BOLD, 'z_t', 100)],
  'outputs': [('s_out_argmax', 'sampler', BOLD, 'sampler', 100), ('tr_out', 'training', BOLD, 'training', 100)],
  'd_js': [('Dx_js', 'ink', BOLD, 'D×', 1), ('Dtr_js', 'training', THIN, 'D_tr', 1), ('Ds_js', 'sampler', THIN, 'D_s', 1)],
  'd_c': [('Dx_c', 'ink', BOLD, 'D×', 1), ('Dtr_c', 'training', THIN, 'D_tr', 1), ('Ds_c', 'sampler', THIN, 'D_s', 1)],
  'energy': [('E_js', 'energy', BOLD, 'E for d_JS', 1), ('E_c', 'ink2', THIN, 'E for d_c', 1)],
  'ratio': [('r_js', 'ink', BOLD, 'r for d_JS', 1), ('r_c', 'ink2', THIN, 'r for d_c', 1)],
}


def mean_of(series_list):
  ok = [s for s in series_list if s is not None]
  if not ok:
    return None
  m = np.nanmean([s[0] for s in ok], 0)
  return m, m, m, np.array([s[0] for s in ok])


def cell(ax, agg, quantity, getter, xmode, legend=False):
  x = xvals(xmode)
  for q, color, lw, label, scale in GRID_QUANTITIES[quantity]:
    line(ax, x, getter(q), C[color], lw, label, scale, children=lw == BOLD)
  if quantity == 'ratio':
    ax.axhline(1, color=C['muted'], lw=0.8)
    ax.set_yscale('log')
    ratio_axis(ax)
  if quantity in ('energy', 'd_js', 'd_c'):
    ax.axhline(0, color=C['axis'], lw=0.8)
  setup_x(ax, xmode, label=False)
  if legend:
    ax.legend(loc='best')


def grid_figure(agg, quantity, task, seed, xmode, path):
  Ns = STEPS[task]
  fig, axes = plt.subplots(len(TEMPERATURES) + 1, len(Ns) + 1, figsize=(16, 13), sharex=True, sharey=True,
                           constrained_layout=True)
  for i, T in enumerate(TEMPERATURES):
    for j, N in enumerate(Ns):
      cell(axes[i, j], agg, quantity, lambda q: agg.get(q, 'run', (task, T, seed, N)), xmode, legend=(i == 0 and j == 0))
      axes[i, j].set_title(f'T = {T:g}, N = {N}', fontsize=9)
    cell(axes[i, -1], agg, quantity, lambda q: agg.get(q, 'N', (task, T, seed)), xmode)
    axes[i, -1].set_title(f'T = {T:g}, all N', fontsize=9)
  for j, N in enumerate(Ns):
    cell(axes[-1, j], agg, quantity,
         lambda q: mean_of([agg.get(q, 'run', (task, T, seed, N)) for T in TEMPERATURES]), xmode)
    axes[-1, j].set_title(f'all T, N = {N}', fontsize=9)
  cell(axes[-1, -1], agg, quantity, lambda q: agg.get(q, 'T', (task, seed)), xmode)
  axes[-1, -1].set_title('all T, all N', fontsize=9)
  fig.suptitle(f'{MODEL[task]}, seed {seed}: {quantity} (rows T, columns N; last row and column: averages)',
               x=0.01, ha='left')
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, dpi=90)
  plt.close(fig)
  return path


def overview_figure(agg, quantity, xmode, path):
  fig, axes = plt.subplots(3, len(TASKS) + 1, figsize=(12, 9.5), sharex=True, sharey=True, constrained_layout=True)
  for i, seed in enumerate(SEEDS):
    for j, task in enumerate(TASKS):
      cell(axes[i, j], agg, quantity, lambda q: agg.get(q, 'T', (task, seed)), xmode, legend=(i == 0 and j == 0))
      axes[i, j].set_title(f'{task}, seed {seed}', fontsize=9)
    cell(axes[i, -1], agg, quantity, lambda q: agg.get(q, 'task', (seed,)), xmode)
    axes[i, -1].set_title(f'all tasks, seed {seed}', fontsize=9)
  for j, task in enumerate(TASKS):
    cell(axes[-1, j], agg, quantity, lambda q: mean_of([agg.get(q, 'T', (task, s)) for s in SEEDS]), xmode)
    axes[-1, j].set_title(f'{task}, both seeds', fontsize=9)
  cell(axes[-1, -1], agg, quantity, lambda q: agg.get(q, 'seed', ()), xmode)
  axes[-1, -1].set_title('all tasks, both seeds', fontsize=9)
  fig.suptitle(f'Overview: {quantity} (macro-averages over N and T; bands: cluster bootstrap)', x=0.01, ha='left')
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, dpi=90)
  plt.close(fig)
  return path


# ============================================================================== E2
E2_ROWS = (('keep', 'Keep: input-correct slots still correct'), ('repair', 'Repair: input-wrong slots made right'),
           ('share', 'Output: share of slots correct'), ('change_js', "Change: JS(p̂', q) (nats)"),
           ('entropy', 'Entropy of the output (nats)'))
E2_KINDS = (('Z', 'tokens Z(s) = E(z_s)'), ('Ctr', 'training states C_tr(s)'),
            ('C', "sampler's states C(k) = c_k"), ('H', 'hardened H(k) = E(argmax c_k)'))
E2_SHOWN = {'Z': (1.0, 0.4, 0.1, 0.0), 'Ctr': (1.0, 0.4, 0.1, 0.0), 'C': (1, 5, 32, 127), 'H': (1, 5, 32, 127)}


def e2_card(d, region, path, title):
  times = d['times']
  fig, axes = plt.subplots(len(E2_ROWS), len(E2_KINDS), figsize=(17, 16), sharex=True, sharey='row',
                           constrained_layout=True)
  for j, (kind, kname) in enumerate(E2_KINDS):
    rows = np.flatnonzero(d['kind'] == kind)
    shown = [i for i in rows if d['level'][i] in E2_SHOWN[kind]] or list(rows[:4])
    for li, i in enumerate(shown[:4]):
      level = d['level'][i]
      label = (f's = {level:g}' if kind in ('Z', 'Ctr') else f'k = {int(level)}') + \
              f' ({100 * d[f"input_share_{region}"][i]:.0f}% right)'
      for r, (key, _) in enumerate(E2_ROWS):
        ax = axes[r, j]
        vals = d[f'{key}_{region}'][i]
        ax.plot(times, vals[:len(times)], color=RAMP4[li], lw=BOLD, marker='o', ms=3, label=label)
        ax.plot([d['own_time'][i]], [vals[-1]], marker='o', ms=8, color=RAMP4[li], mec=C['surface'], mew=2, ls='none')
    for r, (key, rname) in enumerate(E2_ROWS):
      ax = axes[r, j]
      ax.set_xlim(1.02, -0.02)
      if r == 0:
        ax.set_title(kname)
        ax.legend(loc='best', title='input level', title_fontsize=7.5)
      if j == 0:
        ax.set_ylabel(rname)
      if key in ('change_js', 'entropy'):
        ax.set_yscale('log')
  for ax in axes[-1]:
    ax.set_xlabel("time t' given (big dot: the input's own time)")
  fig.suptitle(title, x=0.01, ha='left')
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, dpi=90)
  plt.close(fig)
  return path


def e2_heatmap(d, region, path, title):
  from matplotlib.colors import LinearSegmentedColormap
  cmap = LinearSegmentedColormap.from_list('seq_blue', SEQ)
  times = d['times']
  fig, axes = plt.subplots(len(E2_ROWS), len(E2_KINDS), figsize=(17, 15), constrained_layout=True)
  for r, (key, rname) in enumerate(E2_ROWS):
    vals_all = d[f'{key}_{region}'][:, :len(times)]
    log = key in ('change_js', 'entropy')
    v = np.log10(np.maximum(vals_all, 1e-12)) if log else vals_all
    vmin, vmax = np.nanmin(v), np.nanmax(v)
    for j, (kind, kname) in enumerate(E2_KINDS):
      rows = np.flatnonzero(d['kind'] == kind)
      ax = axes[r, j]
      im = ax.imshow(v[rows], aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
      ax.set_xticks(range(len(times)))
      ax.set_xticklabels([f'{t:g}' for t in times], fontsize=6.5, rotation=90)
      ax.set_yticks(range(len(rows)))
      ax.set_yticklabels([(f's={d["level"][i]:g}' if kind in ('Z', 'Ctr') else f'k={int(d["level"][i])}')
                          + f' ({100 * d[f"input_share_{region}"][i]:.0f}%)' for i in rows], fontsize=7)
      ax.grid(False)
      for yi, i in enumerate(rows):   # the input's own time: the grid time closest to it
        xi = int(np.argmin(np.abs(times - d['own_time'][i])))
        ax.plot(xi, yi, marker='o', ms=4, color=C['surface'], mec=C['ink'], mew=0.8, ls='none')
      if r == 0:
        ax.set_title(kname)
      if j == 0:
        ax.set_ylabel(rname)
    cb = fig.colorbar(im, ax=axes[r, :], shrink=0.9, pad=0.01)
    cb.set_label('log10' if log else '', fontsize=7)
  fig.suptitle(title + "  (dots: the grid time nearest each input's own time)", x=0.01, ha='left')
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, dpi=90)
  plt.close(fig)
  return path


def e2_matched(d, region, path, title):
  import time_response
  pairs = time_response.matched_pairs(d, region)
  if not pairs:
    return None
  times = d['times']
  fig, axes = plt.subplots(2, len(pairs), figsize=(max(3.6 * len(pairs) + 1, 9), 6.5), sharex=True, sharey='row',
                           constrained_layout=True, squeeze=False)
  for j, (iz, ic) in enumerate(pairs):
    for r, key in enumerate(('keep', 'repair')):
      ax = axes[r, j]
      for i, color, name in ((iz, C['training'], f"tokens Z({d['level'][iz]:g})"),
                             (ic, C['sampler'], f"sampler's state C({int(d['level'][ic])})")):
        vals = d[f'{key}_{region}'][i]
        ax.plot(times, vals[:len(times)], color=color, lw=BOLD, marker='o', ms=3,
                label=f"{name}, {100 * d[f'input_share_{region}'][i]:.1f}% right")
        ax.plot([d['own_time'][i]], [vals[-1]], marker='o', ms=8, color=color, mec=C['surface'], mew=2, ls='none')
      ax.set_xlim(1.02, -0.02)
      if j == 0:
        ax.set_ylabel(key)
      if r == 0:
        ax.legend(loc='best')
      else:
        ax.set_xlabel("t'")
  fig.suptitle(title, x=0.01, ha='left')
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, dpi=90)
  plt.close(fig)
  return path


def e2_mean_over_T(ds):
  """The E2 measures of one task averaged over its runs (the four T), in the layout of one run."""
  out = dict(ds[0])
  for key in ds[0]:
    if key.endswith(('_all', '_content')) and np.asarray(ds[0][key]).dtype.kind == 'f':
      out[key] = np.nanmean([d[key] for d in ds], 0)
  return out


def e2_clock_figure(ds, path, title, region='all'):
  """Per T: each sampler state C(k)'s best t' (E2) and its matched time from E1's effective time,
  tau'(tau_{k-1}) - delta, against the lab's time tau_k of the pass that reads it; below, how much
  the output's share correct varies over t' (a flat response makes the best t' arbitrary)."""
  agg = np.load(DATA / 'aggregates.npz')
  fig, axes = plt.subplots(2, len(ds), figsize=(4.3 * len(ds), 7.2), sharex=True, sharey='row',
                           constrained_layout=True, squeeze=False)
  for j, d in enumerate(ds):
    task, T, N = str(d['task']), float(d['T']), int(d['N'])
    delta = {'sudoku': 1 / 180, 'maze': 1 / 800}[task]
    rows = np.flatnonzero(d['kind'] == 'C')
    ks = d['level'][rows].astype(int)
    tau = d['own_time'][rows]
    share = d[f'share_{region}'][rows, :len(d['times'])]
    ax = axes[0, j]
    ax.plot([0, 1], [0, 1], color=C['axis'], lw=0.8)
    ax.plot(tau, d[f'best_t_{region}'][rows], 'o', color=C['sampler'], ms=7, mec=C['surface'], mew=1.5,
            label="best t' of C(k) (E2)")
    key = lambda s: f'tau_eff_{region}|run|{task}_{T}_{s}_{N}|mean'   # stored keys write T as a float, 1.0
    curves = [agg[key(s)] for s in SEEDS if key(s) in agg.files]
    if not curves:
      raise SystemExit(f'e2_clock_figure: no effective time for {task}, T = {T}; run analyze.py aggregate')
    if curves:
      eff = np.mean(curves, 0)[np.arange(N) * (GRID // N)]          # tau'(tau_k), k = 0..N-1
      kk = np.arange(1, N)
      lab = np.linspace(1, 1e-5, N + 1)[kk]
      ax.plot(lab, np.clip(eff[kk - 1] - delta, 1e-3, 1), color=C['ink'], lw=BOLD,
              label="matched time tau'(tau_{k-1}) − delta (E1)")
    ax.set_xlim(1.02, -0.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f'T = {T:g}')
    if j == 0:
      ax.set_ylabel("time for the state c_k")
      ax.legend(loc='best')
    ax = axes[1, j]
    ax.plot(tau, 100 * (np.nanmax(share, 1) - np.nanmin(share, 1)), 'o', color=C['sampler'], ms=7,
            mec=C['surface'], mew=1.5)
    for k, x, y in zip(ks, tau, 100 * (np.nanmax(share, 1) - np.nanmin(share, 1))):
      ax.annotate(f'k={k}', (x, y), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=7,
                  color=C['ink2'])
    ax.set_xlabel("lab's time tau_k of the pass that reads c_k")
    if j == 0:
      ax.set_ylabel("spread of the output's % correct over t'")
  fig.suptitle(title, x=0.01, ha='left')
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, dpi=90)
  plt.close(fig)
  return path

# ============================================================================== index
SECTIONS = (  # (title, glob under figures/), in reading order (PLAN.md §10)
  ('E1 overviews: all tasks and seeds per quantity', 'e1/overview_*.png'),
  ('E1 grids: rows T, columns N, with averages', 'e1/grids/*/*.png'),
  ('E1 aggregate cards: over N', 'e1/agg_N/*.png'), ('E1 aggregate cards: over T', 'e1/agg_T/*.png'),
  ('E1 aggregate cards: over tasks and seeds', 'e1/agg_task/*.png'), ('', 'e1/agg_all/*.png'),
  ('E1 run cards', 'e1/runs/*/*/*.png'),
  ('E2: the response to t', 'e2/*/*.png'),
  ('E3: a clock matched to the state', 'e3/*.png'),
)
VARIANTS = (('', 'linear t'), ('_log1mt', '1 − t, log'))


def write_index():
  """figures/index.html: every figure on disk, by section, the linear-t and log variants side by side."""
  parts, listing = [], []
  for title, pattern in SECTIONS:
    files = sorted(FIG.glob(pattern))
    if not files:
      continue
    if title:
      parts.append(f'<h2>{html.escape(title)}</h2>')
    parts.append('<div class="cards">')
    for f in files:
      rel = f.relative_to(FIG).as_posix()
      listing.append(f'<li><a href="{rel}">{html.escape(rel)}</a></li>')
      if f.stem.endswith('_log1mt'):
        continue                                  # shown beside its linear-t twin
      twin = f.with_name(f.stem + '_log1mt.png')
      label = rel[:-4]
      links = f'<a href="{rel}">linear t</a>' + (f' · <a href="{twin.relative_to(FIG).as_posix()}">1 − t, log</a>'
                                                  if twin.is_file() else '')
      parts.append(f'<figure><a href="{rel}"><img src="{rel}" loading="lazy" alt="{html.escape(label)}"></a>'
                   f'<figcaption>{html.escape(label)} · {links}</figcaption></figure>')
    parts.append('</div>')
  page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Config sweep figures</title><style>
:root {{ color-scheme: light; --bg:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#e1e0d9; }}
body {{ margin:0; padding:24px 20px; background:var(--bg); color:var(--ink); font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }}
h1 {{ font-size:20px; margin:0 0 4px; }} h2 {{ font-size:16px; margin:28px 0 10px; }} p {{ color:var(--ink2); max-width:75ch; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(min(100%,560px),1fr)); gap:16px; }}
figure {{ margin:0; background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:8px; }}
img {{ width:100%; height:auto; display:block; }} figcaption {{ color:var(--ink2); font-size:12.5px; margin-top:6px; }}
details {{ margin-top:28px; }} a {{ color:#1c5cab; }} code {{ font-size:12.5px; }}
</style></head><body>
<h1>Config sweep: does LAW's sampling stay in its training distribution?</h1>
<p>Figures of <code>other_experiments/config_sweep/</code> (PLAN.md §10), rebuilt by <code>plots.py</code> (all slots; other
regions and bands carry a suffix). Sampler blue, training orange, the cross distance black, the energy distance aqua.
Bands: 95% cluster bootstrap over the problems; thin lines: the children of an aggregate.</p>
{''.join(parts)}
<details><summary>Every figure ({len(listing)})</summary><ul>{''.join(listing)}</ul></details>
</body></html>"""
  (FIG / 'index.html').write_text(page)
  return FIG / 'index.html'


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('--x', choices=('t', 'log1mt'), default='t', dest='xmode')
  ap.add_argument('--region', choices=('all', 'content'), default='all')
  ap.add_argument('--band', choices=('ci', 'spread'), default='ci')
  ap.add_argument('--only', choices=('e1', 'e2', 'all'), default='all')
  args = ap.parse_args()
  style()
  sfx = ('' if args.xmode == 't' else f'_{args.xmode}') + ('' if args.region == 'all' else f'_{args.region}') + \
        ('' if args.band == 'ci' else '_spread')
  sections = []
  if args.only in ('e1', 'all') and (DATA / 'aggregates.npz').is_file():
    agg = Agg(args.region, args.band)
    overview, runs_cards, agg_cards, grids = [], [], [], []
    have = lambda level: agg.keys(level)
    for (seed,) in have('task'):
      pass
    if have('seed'):
      for quantity in GRID_QUANTITIES:
        overview.append((f'overview: {quantity}', overview_figure(agg, quantity, args.xmode,
                                                                 FIG / 'e1' / f'overview_{quantity}{sfx}.png')))
    for task in TASKS:
      for seed in SEEDS:
        if (task, seed) in have('T'):
          for quantity in GRID_QUANTITIES:
            grids.append((f'grid {quantity}: {task}, seed {seed}', grid_figure(
              agg, quantity, task, seed, args.xmode, FIG / 'e1' / 'grids' / quantity / f'{task}_seed{seed}{sfx}.png')))
    for key in sorted(have('run')):
      task, T, seed, N = key
      path = FIG / 'e1' / 'runs' / task / f'seed{seed}' / f'T{T:g}_N{N}{sfx}.png'
      title = f'{MODEL[task]} · N = {N} · T = {T:g} · seed {seed} · 8 problems × 2 replicas, 2 training draws ({args.region} slots)'
      runs_cards.append((f'{task} seed {seed} T={T:g} N={N}', e1_card(agg, 'run', key, title, path, args.xmode, b_of(task))))
    for level, folder, fmt in (('N', 'agg_N', lambda k: f'{k[0]}_seed{k[2]}_T{k[1]:g}'),
                               ('T', 'agg_T', lambda k: f'{k[0]}_seed{k[1]}'),
                               ('task', 'agg_task', lambda k: f'seed{k[0]}'), ('seed', 'agg_all', lambda k: 'all')):
      for key in sorted(have(level)):
        children = {'N': 'N', 'T': 'T', 'task': 'tasks', 'seed': 'seeds'}[level]
        title = f'Aggregate over {children}: ' + {'N': lambda k: f'{MODEL[k[0]]} · T = {k[1]:g} · seed {k[2]}',
                                                   'T': lambda k: f'{MODEL[k[0]]} · seed {k[1]}',
                                                   'task': lambda k: f'all tasks · seed {k[0]}',
                                                   'seed': lambda k: 'all tasks, both seeds'}[level](key)
        b = b_of(key[0]) if level in ('N', 'T') else None
        agg_cards.append((title, e1_card(agg, level, key, title + ' (bold: macro-average; thin: children)',
                                         FIG / 'e1' / folder / f'{fmt(key)}{sfx}.png', args.xmode, b)))
    sections += [('E1 overviews', overview), ('E1 grids', grids), ('E1 aggregate cards', agg_cards),
                 ('E1 run cards', runs_cards)]
  if args.only in ('e2', 'all'):
    e2_items = []
    for path in sorted((DATA / 'derived_e2').glob('*/*.npz')):
      d = dict(np.load(path))
      task, T = str(d['task']), float(d['T'])
      title = f"E2 · {MODEL[task]} · T = {T:g} · N = {int(d['N'])}, seed {int(d['seed'])} · 16 problems ({args.region} slots)"
      base = FIG / 'e2' / task
      e2_items.append((f'E2 {task} T={T:g}: lines', e2_card(d, args.region, base / f'T{T:g}{sfx}.png', title)))
      e2_items.append((f'E2 {task} T={T:g}: all levels', e2_heatmap(d, args.region, base / f'T{T:g}_heatmap{sfx}.png', title)))
      m = e2_matched(d, args.region, base / f'T{T:g}_matched{sfx}.png',
                     title + ': tokens and sampler states of the same quality')
      if m:
        e2_items.append((f'E2 {task} T={T:g}: matched quality', m))
    by_task = {}
    for path in sorted((DATA / 'derived_e2').glob('*/*.npz')):
      d = dict(np.load(path))
      by_task.setdefault(str(d['task']), []).append(d)
    for task, ds in by_task.items():
      ds = sorted(ds, key=lambda d: float(d['T']))
      title = f'E2 · {MODEL[task]} · mean over T = ' + ', '.join(f"{float(d['T']):g}" for d in ds) + f' ({args.region} slots)'
      base = FIG / 'e2' / task
      e2_items.append((f'E2 {task}: mean over T', e2_card(e2_mean_over_T(ds), args.region, base / f'meanT{sfx}.png', title)))
      e2_items.append((f'E2 {task}: the clock', e2_clock_figure(ds, base / f'clock{sfx}.png',
                       f"E2 · {MODEL[task]}: each sampler state's best t' and matched time, against the lab's", args.region)))
    sections.append(('E2: the response to t', e2_items))
  index = write_index()
  print(f'wrote {sum(len(s[1]) for s in sections)} figures; open {index.relative_to(ROOT)}')


if __name__ == '__main__':
  main()
