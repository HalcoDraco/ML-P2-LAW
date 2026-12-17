# Config sweep: does LAW's sampling stay in its training distribution?

Pablo's two questions (2026-11-29; the plan is `PLAN.md`, the report `config_sweep.ipynb`):

- **Q1.** The looped pass at time $t$ is only ever trained on a one-pass prediction from tokens corrupted at $t + \delta$. Does $f_\theta$ map the sampler's state and training's corrupted answer to the same distribution at the same time, $\mathrm{law}\,f_\theta(c_k, \tau_k) = \mathrm{law}\,f_\theta(E(z_{\tau_k}), \tau_k)$?
- **Q2 (H16).** What does $t$ tell the model, for tokens and for soft states?

Scope, by Pablo's decision of 2026-11-29: hard Sudoku and Maze-Hard only (no GSM8K), E3 included, everything on his RTX 2060. The probes are recorder options (`scripts/record_trajectories.py --replicas`, `--probe-train`, `--probe-time`, `--time @file`; code in `scripts/probes.py`; definitions in NOTATION.md §5, "Probes of the training distribution").

| Part | Runs | What |
|---|---|---|
| E1 | 64: `sudoku-hard` $N$ = 64–512, `maze-hard` $N$ = 32–256; $T$ = 0.1, 0.5, 1, 2; sampling seeds 1, 100 | The first 8 problems × 2 replicas with the lab's sampler. At about 40 passes, 2 training first passes run at the sampler's time. Their outputs are compared with the sampler's by $\sqrt{\mathrm{JS}}$, TV, $\lVert\Delta\,\hat pE\rVert / D_E$ and the direction of $h$, against within-side baselines (energy distance $\mathcal E$, typicality ratio $r$), plus shares correct, entropy, softness and the effective time $\tau'$ |
| E2 | 8: both tasks, the four $T$, $N = 128$, seed 1 | 16 problems (the first 8 and 8 that the model failed once). 32 fixed inputs (corrupted tokens, training's soft states, the sampler's states and those hardened into tokens) are given at 13 times $t'$ each; keep, repair, change and entropy are measured |
| E3 | 24: E2's runs with three other clocks | `eff` (the clock matched to the state by E1's effective time, `clocks.py`), `const1` and `lab1-const0.001`. E2's runs are the lab clock's baseline |

```bash
.venv/bin/python other_experiments/config_sweep/run_recordings.py                    # status of E1 and E2
.venv/bin/python other_experiments/config_sweep/run_recordings.py --run              # record E1 and E2 (about 50 min)
.venv/bin/python other_experiments/config_sweep/checks.py e1 other_experiments/config_sweep/data/recordings/*/*
.venv/bin/python other_experiments/config_sweep/checks.py e2 other_experiments/config_sweep/data/time_response/*/*
.venv/bin/python other_experiments/config_sweep/analyze.py derive                    # E1 curves -> data/derived/
.venv/bin/python other_experiments/config_sweep/analyze.py aggregate                 # bands -> data/aggregates.npz (5 min)
.venv/bin/python other_experiments/config_sweep/time_response.py derive              # E2 -> data/derived_e2/
.venv/bin/python other_experiments/config_sweep/time_response.py aggregate
.venv/bin/python other_experiments/config_sweep/clocks.py                            # E3's matched clocks -> data/clocks/
.venv/bin/python other_experiments/config_sweep/run_recordings.py --run --part e3    # E3 (about 11 min)
.venv/bin/python other_experiments/config_sweep/e3.py                                # E3 table and figure
cd other_experiments/config_sweep && ../../.venv/bin/python plots.py && ../../.venv/bin/python plots.py --x log1mt   # figures/index.html
.venv/bin/python other_experiments/config_sweep/data/dev/make_notebook.py other_experiments/config_sweep/data/dev/conclusions.md
.venv/bin/jupyter nbconvert --to notebook --execute --inplace other_experiments/config_sweep/config_sweep.ipynb
```

Stop a queue after the running recording with `touch other_experiments/config_sweep/STOP`; its log is `data/queue.log`. The recordings are outside `raw_data/`, so the dashboard does not show them. To see one there, copy its folder to `raw_data/<model>/` and rebuild (each replica then shows as a problem; checked on 2026-11-30).

## Results (2026-11-29; the report has the figures and tables)

| | Sudoku | Maze |
|---|---|---|
| Peak $\mathcal E$ for $d_{\mathrm{JS}}$, $T$ = 0.1 / 0.5 / 1 / 2 | 0.16 / 0.21 / 0.27 / 0.38, at $t \approx 0.95$–0.98 | 0.009 / 0.008 / 0.009 / 0.017 |
| Peak typicality ratio $r$ (over $t \ge 0.5$) | 2.2–8.7 | 1.4–1.8 |
| Effective time $\tau'$ of pass 2, 5 (lab's clock: 0.992, 0.969) | 0.73–0.81, 0.33–0.47 | 0.96–0.98, about 1 |
| E2: keep of corrupted tokens at $t' = 1$ against below ($s$ = 0.8 to 0.4) | 0.88–0.94 against 0.96–1.0 | within 1 point |
| E2: spread of keep and repair of the sampler's states over $t'$ | a few points | about 0.1 point of share |
| E3: problems solved at pass 128 (lab, `eff`, `const1`, `lab1-const0.001`), $T$ = 0.1 | 8, 7, 8, 6 of 16 | 9, 9, 9, 9 of 16 |
| E3: latest settling pass, lab and `eff` against the constant clocks | 3–13 for every clock | 31–66 against 6–17 |

- **Q1.** On Sudoku the sampler leaves the looped pass's training distribution from its second pass until about a quarter of the run, far ahead of its clock (H17). On Maze it stays close to training's outputs. On both, the direction of $h$ differs even where the predictions agree, and the problems that end wrong fall behind near $t = 0$.
- **Q2.** $t$ tells the model how far to trust random corruption (Sudoku's tokens), and almost nothing about its own states, soft or hardened: their errors stay at every $t'$.
- **E3.** No clock solves more problems than the lab's. On Maze the constant clocks settle many passes sooner.

Details: the report, `../RESEARCH_NOTEBOOK.md` (2026-11-29 21:30 to 2026-11-30) and `../RESEARCH_PLAN.md` (O15, H16, H17).

## Files

| Path | What | In git |
|---|---|---|
| `PLAN.md` | The plan, with the scope and status at the top | yes |
| `SUMMARY.md` | Short plain-language summary for Pablo: the hypotheses tested, why, and their results (2026-11-30) | yes |
| `run_recordings.py` | The queue: `--part e1` (64), `e2` (8), `e3` (24), `--pilot` | yes |
| `checks.py` | The checks of PLAN.md §3.5 and §7: `same`, `e1`, `e2` | yes |
| `analyze.py` | E1: per-run curves, the common $t$ grid, the cluster bootstrap, aggregates over $N$, $T$, task and seed, the effective time, B1 | yes |
| `time_response.py` | E2: keep, repair, share, change and entropy per input and $t'$ | yes |
| `clocks.py`, `e3.py` | E3: the matched clocks; the outcome table and figure | yes |
| `plots.py` | Every figure and `figures/index.html` | yes |
| `config_sweep.ipynb` | The report | yes |
| `data/` | `recordings/` (E1, 1.7 GB), `time_response/` (E2, 0.44 GB), `e3/` (0.22 GB), `derived/`, `derived_e2/`, `aggregates.npz`, `clocks/`, `e3_summary.json`, `queue.log`, `dev/` (the report's builder and its text) | no |
| `figures/` | 292 PNGs (E1 and E2 in linear $t$ and `_log1mt`, E3) and `index.html`; rebuilt in about 5 min | no |
