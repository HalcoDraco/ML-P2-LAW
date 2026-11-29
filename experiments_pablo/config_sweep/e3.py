#!/usr/bin/env python
"""Config sweep, E3: the outcome of a clock matched to the state (PLAN.md §5). No GPU.

Each E3 run repeats an E2 run (same 16 problems, N = 128, T, seed 1, batch) with another clock
(--time); the E2 run's own sampler, unmodified by its probes, is the lab-clock baseline. Per run
and decoder (argmax, sampled), over the problems:
  accuracy   share of problems correct at pass N
  settling   s*_i = min{s : a_i(s') = a_i(N) for all s' >= s} (NOTATION.md §5): mean and max
  flips      the number of passes where a problem's correctness differs from the pass before
  late fixes problems wrong at pass N/2 and correct at pass N
Writes data/e3_summary.json and figures/e3/<task>.png (the clocks, and the accuracy per pass).

Usage (from the repo root):
  .venv/bin/python experiments_pablo/config_sweep/e3.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
FIG = HERE / 'figures'
DECODERS = ('argmax', 'sample')


def settling(correct):
  """s*_i per problem (1-based passes), correct (P, N) 0/1."""
  P, N = correct.shape
  same = correct == correct[:, -1:]
  # last pass where the correctness differs from the final one; s* is the pass after it
  diff = ~same
  last = np.where(diff.any(1), N - 1 - np.argmax(diff[:, ::-1], axis=1), -1)
  return last + 2   # 0-based index of the last differing pass + 1 -> next pass, 1-based


def summary(rec):
  m = np.load(rec / 'metrics.npz')
  meta = json.load(open(rec / 'meta.json'))
  out = {'folder': str(rec.relative_to(ROOT)), 'time': meta.get('time', 'lab'), 'T': meta['temperature'],
         'model': meta['model'], 'N': meta['steps'], 't': [round(float(v), 6) for v in m['t']]}
  for d in DECODERS:
    c = m[f'correct_{d}'].astype(int)
    s = settling(c)
    out[d] = {'accuracy': float(c[:, -1].mean()), 'correct': int(c[:, -1].sum()), 'problems': int(len(c)),
              'settle_mean': float(s.mean()), 'settle_max': int(s.max()),
              'flips': int(np.abs(np.diff(c, axis=1)).sum()),
              'late_fixes': int(((c[:, c.shape[1] // 2 - 1] == 0) & (c[:, -1] == 1)).sum()),
              'per_pass': [round(float(v), 4) for v in c.mean(0)]}
  return out


def runs():
  """{(task, T): {clock name: recording folder}}: the E2 run as 'lab', and the E3 runs."""
  found = {}
  for meta_path in sorted((DATA / 'time_response').glob('*/*/meta.json')):
    meta = json.loads(meta_path.read_text())
    found.setdefault((meta['model'], meta['temperature']), {})['lab'] = meta_path.parent
  for meta_path in sorted((DATA / 'e3').glob('*/*/meta.json')):
    meta = json.loads(meta_path.read_text())
    name = meta['time'].lstrip('@').split('/')[-1].replace('.json', '').split('_')[-1] if meta['time'].startswith('@') else meta['time']
    found.setdefault((meta['model'], meta['temperature']), {})[name] = meta_path.parent
  return found


def figure(table, model, path):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  import plots
  plots.style()
  temps = sorted(T for (mo, T) in table if mo == model)
  clocks = sorted({c for (mo, T), row in table.items() if mo == model for c in row})
  colors = {'lab': plots.C['ink'], 'eff': plots.C['sampler']}
  extra = [plots.C['training'], plots.C['energy']]
  for c in clocks:
    if c not in colors:
      colors[c] = extra.pop(0) if extra else plots.C['ink2']
  fig, axes = plt.subplots(2, len(temps), figsize=(4.2 * len(temps), 7), sharey='row', constrained_layout=True,
                           squeeze=False)
  for j, T in enumerate(temps):
    row = table[(model, T)]
    for c in clocks:
      if c not in row:
        continue
      s = row[c]
      passes = np.arange(1, s['N'] + 1)
      axes[0, j].plot(passes, s['t'], color=colors[c], lw=plots.BOLD, label=c)
      axes[1, j].plot(passes, 100 * np.array(s['argmax']['per_pass']), color=colors[c], lw=plots.BOLD,
                      label=f"{c}: {s['argmax']['correct']}/{s['argmax']['problems']} at pass {s['N']}")
    for ax in axes[:, j]:
      ax.set_xscale('log')
      ax.set_xlim(1, 128)
    axes[0, j].set_title(f'T = {T:g}')
    axes[1, j].set_xlabel('pass (log)')
    axes[1, j].legend(loc='best')
  axes[0, 0].set_ylabel('time t given to the pass')
  axes[1, 0].set_ylabel('% of problems correct (argmax)')
  axes[0, 0].legend(loc='best')
  fig.suptitle(f'E3 · {model}: the clocks (top) and the accuracy per pass (bottom), 16 problems, N = 128, seed 1',
               x=0.01, ha='left')
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, dpi=90)
  plt.close(fig)
  return path


def main():
  table = {}
  for (model, T), clocks in sorted(runs().items()):
    table[(model, T)] = {c: summary(rec) for c, rec in clocks.items()}
    for c, s in table[(model, T)].items():
      a, smp = s['argmax'], s['sample']
      print(f"{model:12s} T = {T:<4g} {c:8s} argmax {a['correct']:2d}/{a['problems']} (settle mean {a['settle_mean']:5.1f}, "
            f"max {a['settle_max']:3d}, flips {a['flips']:3d}, late fixes {a['late_fixes']}) | sampled "
            f"{smp['correct']:2d}/{smp['problems']} (flips {smp['flips']})")
  (DATA / 'e3_summary.json').write_text(json.dumps({f'{m}|{T:g}': v for (m, T), v in table.items()}, indent=1))
  for model in sorted({m for m, _ in table}):
    print(figure(table, model, FIG / 'e3' / f"{model.split('-')[0]}.png"))


if __name__ == '__main__':
  main()
