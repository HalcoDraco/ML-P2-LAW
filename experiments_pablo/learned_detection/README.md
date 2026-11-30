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
| `evaluate.py` | The test on half B (stopping, detector, give-up, per pass bin, paired comparisons); `--A-only` prints what A says without reading B's labels; `--step 3b` adds, from the saved predictions with no refit, F1 beside every accuracy, PR-AUC beside every AUROC, the done rule, both branches together and the test of $\hat P(F \mid S = 1)$ against $\hat P(F)$ (plan §12, step 3b; `data/fits/phase1/<task>/eval3b.pkl`) | yes |
| `rules.py` | The decision rules on per-pass probabilities, for sets of runs of different $N$: stop, give-up, done, the AND, both branches together, and the detector thresholds (accuracy, balanced accuracy, F1, with weights); every threshold chosen on one set, applied to another | yes |
| `phase2.py` | Phase 2 (plan §5.3–5.6): the grid's data, the families (across $N$, across $T$ at one $N$, across both, and each setting alone), the configurations and ablations, M2 and M5 across settings, the leave-one-setting-out fits (`--fit`, resumable, one file per unit in `data/fits/phase2/<task>/fits/`), and H19 and the clocks at every setting (`--labels`) | yes |
| `evaluate2.py` | Phase 2's test on each setting left out (`phase2.py --evaluate`): the rules chosen on the other settings' out-of-fold predictions, calibration per pass bin, give-up, done and both branches, the conditioning test, the ceiling and the floor; `data/fits/phase2/<task>/eval/` | yes |
| `phase3.py` | Phase 3 (plan §5, Phase 3): per-slot labels (Sudoku: blank cells that differ from the solution; Maze: cells that differ from the nearest correct grid, by a minimum over the breadth-first DAG of shortest paths; not corrected; token settling on every task), per-slot features and the grid checks per slot, a logistic regression and boosted trees per target, at the base setting and with each grid setting left out (`--features`, `--fit`, `--evaluate`; `data/phase3/`, `data/fits/phase3/`) | yes |
| `learned_detection.ipynb` | The report, built by `dev/build_report.py` | yes |
| `dev/` | The report's builder (`build_report.py`, `report_text.py`, `report_cells.py`), the checks of PLAN.md §5.0 (`checks.py`, `test_features.py`, `test_models.py`) and the tests of `rules.py` (`test_rules.py`, seconds, no recordings needed) | no |
| `data/` | `recordings/` (about 16 GB), `features/`, `settle_cache/` (`settle.py`'s signals of the halves), `fits/phase1/`, `fits/phase2/` (`labels.pkl`, `fits/`, `eval/`, the job logs) and `fits/phase3/`, `phase3/` (Phase 3's per-slot tables), `queue.log`, `pilot/` | no |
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
sbatch ... scripts/scicore/cpu.sbatch .venv/bin/python $P/evaluate.py --task sudoku --step 3b   # step 3b, no refit
.venv/bin/python $P/dev/test_rules.py                                                # the rules' tests (seconds)
# Phase 2, in CPU jobs with one thread per process (export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1):
sbatch --cpus-per-task=16 --mem=64G --time=00:40:00 scripts/scicore/cpu.sbatch .venv/bin/python $P/features.py --phase 2 --jobs 16
sbatch --cpus-per-task=32 --mem=128G --time=03:00:00 scripts/scicore/cpu.sbatch bash -c "
  .venv/bin/python $P/phase2.py --labels && .venv/bin/python $P/phase2.py --fit --jobs 32 &&
  .venv/bin/python $P/phase2.py --evaluate --jobs 16"                                 # 1,682 fits: about 50 min on 32 CPUs
.venv/bin/python $P/phase2.py --list                                                 # the fit units and how many are done
sbatch --cpus-per-task=16 --mem=96G --time=01:00:00 scripts/scicore/cpu.sbatch .venv/bin/python $P/phase3.py --features --jobs 16
sbatch --cpus-per-task=32 --mem=128G --time=02:00:00 scripts/scicore/cpu.sbatch bash -c "
  .venv/bin/python $P/phase3.py --fit --jobs 32 && .venv/bin/python $P/phase3.py --evaluate"     # Phase 3: 58 fits
sbatch ... scripts/scicore/cpu.sbatch .venv/bin/python $P/dev/build_report.py        # the report
```

The checks of PLAN.md §5.0: `dev/checks.py` (the labels on the A100 halves against the RTX 2060's, H19, and the features' causality on one real recording per task); `models.py` itself asserts that its labels and problem order equal `settle.py`'s.
