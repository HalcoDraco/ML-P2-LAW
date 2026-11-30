# Learned detection

Pablo's request of 2026-11-29 (O16; hypotheses H18–H20 in `experiments_pablo/RESEARCH_PLAN.md`): small classifiers that read several per-pass signals of a LAW run and the pass, and predict at every pass whether the problem has **settled** ($S$), whether it **ends wrong** ($F$), and whether it is **wrong and will not be corrected** ($Y = S\,W$). They replace the single-signal thresholds of the two earlier studies in `old/`. [PLAN.md](PLAN.md) is the plan (definitions, models, evaluation, procedure); the report is [learned_detection.ipynb](learned_detection.ipynb).

Everything runs on sciCORE's A100s and CPUs (AGENT_DOCUMENTATION.md §10; Pablo's rules in `experiments_pablo/AGENTS.md`): every job needs his confirmation.

## Files

| Path | What | In git |
|---|---|---|
| `PLAN.md` | The plan | yes |
| `SUMMARY.md` | Short plain-language summary for Pablo: what was run, whether it tests his two goals, the best model and how to train it (2026-11-30; update it when Phase 2 or 3 report) | yes |
| `run_recordings.py` | The queue of the study's 92 recordings (Phase 1's halves, the grid of $N$ and $T$, seed2) | yes |
| `features.py` | Labels ($S$, $W$, $F$, $Y$, the four states) and about 35 causal features per (problem, pass) of a recording, cached in `data/features/` | yes |
| `models.py` | M0 (the old threshold rules, through `old/settle_detection/settle.py` and `old/wrong_detection/detect.py`), M1–M5, grouped CV on half A, calibration, the combinations (a)–(e), every threshold chosen on A, the ablations; results in `data/fits/phase1/<task>/` | yes |
| `evaluate.py` | The test on half B (stopping, detector, give-up, per pass bin, paired comparisons); `--A-only` prints what A says without reading B's labels | yes |
| `learned_detection.ipynb` | The report, built by `dev/build_report.py` | yes |
| `dev/` | The report's builder (`build_report.py`, `report_text.py`, `report_cells.py`) and the checks of PLAN.md §5.0 (`checks.py`, `test_features.py`, `test_models.py`) | no |
| `data/` | `recordings/` (about 16 GB), `features/`, `settle_cache/` (`settle.py`'s signals of the halves), `fits/`, `queue.log`, `pilot/` | no |
| `old/settle_detection/`, `old/wrong_detection/` | The two threshold studies (O14, O12), whose code M0 reuses | yes, except their `data/` and `dev/` |

## How to run (on sciCORE, from the repo root, `source scripts/scicore/env.sh` first; every `sbatch` with Pablo's confirmation)

```bash
P=experiments_pablo/learned_detection
sbatch scripts/scicore/queue.sbatch $P/run_recordings.py --run --phase 1,2          # recordings (GPU job)
sbatch --cpus-per-task=32 --mem=128G --time=05:00:00 scripts/scicore/cpu.sbatch bash -c "
  .venv/bin/python $P/features.py --phase 1 --jobs 16 &&
  .venv/bin/python $P/models.py --cache-settle --jobs 16 &&
  .venv/bin/python $P/models.py --task sudoku"                                      # one task per process
.venv/bin/python $P/evaluate.py --task sudoku --A-only                              # A only: before B
sbatch ... scripts/scicore/cpu.sbatch .venv/bin/python $P/evaluate.py --task sudoku  # the test on B, once
sbatch ... scripts/scicore/cpu.sbatch .venv/bin/python $P/dev/build_report.py        # the report
```

The checks of PLAN.md §5.0: `dev/checks.py` (the labels on the A100 halves against the RTX 2060's, H19, and the features' causality on one real recording per task); `models.py` itself asserts that its labels and problem order equal `settle.py`'s.
