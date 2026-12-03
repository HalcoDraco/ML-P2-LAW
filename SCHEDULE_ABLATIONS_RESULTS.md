# LAW time and temperature schedules with paired statistical tests

Snapshot on 3 December 2026. This report uses released checkpoints at 256 NFE and complete evaluation sets.

At fixed temperature, **none of the 63 comparisons among lab, linear and logarithmic variable-time schedules is significant after Holm correction across the 210 time-schedule tests**. Constant time conditioning has task- and temperature-dependent effects.

At T=1, constant t=1 has a significant deficit for Maze and GSM8K. Constant t=0 has a significant deficit for Sudoku and GSM8K. Sudoku at t=1 has no detected difference, and Maze at t=0 loses significance after multiple-comparison correction. A universal claim that both constants always differ from baseline is unsupported.

Absence of a significant difference leaves practical equivalence unresolved. Equivalence would require a pre-specified margin and a dedicated equivalence analysis.

## Protocol and baselines

| Task | Released checkpoint | Examples | Batch | Primary baseline |
| --- | --- | --- | --- | --- |
| Sudoku-Hard | sudoku-hard, training seed 1 | All 2,000 validation puzzles | 100 | Lab t, constant T=1 |
| Maze-Hard | maze-hard, training seed 1, rho=2 | All 1,000 validation mazes | 100 | Lab t, constant T=1 |
| GSM8K | gsm8k-ft50k, Duo-finetuned LAW at 50k | All 1,319 test problems | 64 | Lab t, constant T=0.1 |

The sweep metadata records NVIDIA A100-SXM4-40GB GPUs. Each within-task comparison uses the same checkpoint and final-decode metric. Sudoku uses exact solution match. Maze accepts any shortest route preserving the maze. GSM8K executes the generated Python program against the reference answer.

All schedules share the saved initial tokens per batch. Prior hashes were checked across settings. The GSM8K results combine the original batches and a six-worker continuation. Every setting was checked for complete index coverage and duplicates. This report uses the full 1,319 problems. The older local score grid containing only 192 common GSM8K examples has been superseded.

The primary baselines are **1,922/2,000 = 96.10%** for Sudoku, **875/1,000 = 87.50%** for Maze, and **705/1,319 = 53.45%** for GSM8K. These refer to 256 NFE and the batch sizes above. The training-strategy report uses a different evaluation protocol.

## Schedule definitions

For pass $j=0,\ldots,N-1$, let $N=256$ and $u_j=j/(N-1)$.

| Time schedule | Conditioning at pass j |
| --- | --- |
| Lab | First N entries of linspace(1, 1e-5, N+1) |
| Constant 1 | $t_j=1$ |
| Constant 0 | $t_j=0$ |
| Linear | $t_j=1-u_j$ |
| Logarithmic | $t_j=1-\log(1+9u_j)/\log(10)$ |

Changing t changes the network's time conditioning while retaining the expected-embedding state update. Linear and logarithmic alternatives end at zero. The lab's last consumed time is approximately 1/N.

This logarithmic inference sweep uses scale 9. The new training experiments use a different log-spaced curve with scale 100, defined in the companion report.

| Temperature label | Definition |
| --- | --- |
| Constant 2, 1 or 0 | Fixed temperature at every pass |
| Linear 4, 3, 2 or 1 | $T_j=A(1-u_j)$, where A is the label |
| Constant 0.1 | Additional GSM8K baseline with lab time |

A zero temperature uses the argmax limit for the carry and final decoding. Positive temperature scales the logits used for the expected embedding. All linear temperature schedules reach zero on the final pass.

## Complete score grids

Each cell reports correct examples and accuracy. The Lab row with T=1 is the baseline for Sudoku and Maze. GSM8K's additional T=0.1 lab baseline is 705/1,319.

### Sudoku-Hard

| Time | T=2 | T=1 | T=0 | T linear 4 | T linear 3 | T linear 2 | T linear 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lab | 1950 (97.50%) | 1922 (96.10%) | 1771 (88.55%) | 1914 (95.70%) | 1941 (97.05%) | 1949 (97.45%) | 1917 (95.85%) |
| Constant t=1 | 1914 (95.70%) | 1920 (96.00%) | 1746 (87.30%) | 1928 (96.40%) | 1943 (97.15%) | 1946 (97.30%) | 1922 (96.10%) |
| Constant t=0 | 1703 (85.15%) | 1577 (78.85%) | 1354 (67.70%) | 1668 (83.40%) | 1686 (84.30%) | 1711 (85.55%) | 1588 (79.40%) |
| Linear | 1950 (97.50%) | 1922 (96.10%) | 1767 (88.35%) | 1913 (95.65%) | 1940 (97.00%) | 1949 (97.45%) | 1918 (95.90%) |
| Log | 1946 (97.30%) | 1917 (95.85%) | 1762 (88.10%) | 1904 (95.20%) | 1935 (96.75%) | 1945 (97.25%) | 1915 (95.75%) |

### Maze-Hard

| Time | T=2 | T=1 | T=0 | T linear 4 | T linear 3 | T linear 2 | T linear 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lab | 860 (86.00%) | 875 (87.50%) | 875 (87.50%) | 870 (87.00%) | 876 (87.60%) | 875 (87.50%) | 875 (87.50%) |
| Constant t=1 | 638 (63.80%) | 847 (84.70%) | 850 (85.00%) | 857 (85.70%) | 861 (86.10%) | 859 (85.90%) | 856 (85.60%) |
| Constant t=0 | 838 (83.80%) | 855 (85.50%) | 856 (85.60%) | 856 (85.60%) | 862 (86.20%) | 858 (85.80%) | 859 (85.90%) |
| Linear | 859 (85.90%) | 874 (87.40%) | 875 (87.50%) | 869 (86.90%) | 877 (87.70%) | 875 (87.50%) | 875 (87.50%) |
| Log | 861 (86.10%) | 875 (87.50%) | 874 (87.40%) | 868 (86.80%) | 876 (87.60%) | 877 (87.70%) | 874 (87.40%) |

### GSM8K

| Time | T=2 | T=1 | T=0 | T linear 4 | T linear 3 | T linear 2 | T linear 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lab | 306 (23.20%) | 601 (45.56%) | 561 (42.53%) | 761 (57.70%) | 771 (58.45%) | 798 (60.50%) | 796 (60.35%) |
| Constant t=1 | 0 (0.00%) | 14 (1.06%) | 479 (36.32%) | 570 (43.21%) | 612 (46.40%) | 638 (48.37%) | 646 (48.98%) |
| Constant t=0 | 0 (0.00%) | 3 (0.23%) | 1 (0.08%) | 2 (0.15%) | 1 (0.08%) | 1 (0.08%) | 1 (0.08%) |
| Linear | 313 (23.73%) | 606 (45.94%) | 562 (42.61%) | 770 (58.38%) | 783 (59.36%) | 806 (61.11%) | 796 (60.35%) |
| Log | 333 (25.25%) | 635 (48.14%) | 527 (39.95%) | 734 (55.65%) | 753 (57.09%) | 800 (60.65%) | 800 (60.65%) |

## Statistical analysis

All tests pair outcomes on the same problem indices. Comparing A to B, let b be the number solved only by B and c the number solved only by A. The exact two-sided McNemar test is

$$
p=\min\left(1,\;2P\{\operatorname{Binomial}(b+c,0.5)\leq\min(b,c)\}\right).
$$

When b+c=0, p=1. The paired outcome counts are necessary to reproduce the test. [Exact McNemar implementation](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html)

We use Holm's step-down correction and an adjusted threshold of 0.05. For sorted p-values in a family of size m,

$$
p^{\mathrm{Holm}}_{(i)}
=\min\left(1,\max_{k\leq i}(m-k+1)p_{(k)}\right).
$$

Two exploratory families answer different questions.

- **210 time-only tests** cover three tasks, seven fixed temperature schedules and all ten pairs of the five time schedules. They assess time conditioning at fixed temperature.
- **103 baseline tests** compare 34 settings to the Sudoku reference, 34 to the Maze reference and 35 to the GSM8K constant-T=0.1 reference. They assess complete schedule choices against the task baseline.

The families summarize already-inspected sweeps. Their results are exploratory. [Holm correction](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html)

Pointwise 95% paired bootstrap intervals use 100,000 multinomial resamples of the B-only, A-only and tied outcome counts, with probabilities b/n, c/n and 1-(b+c)/n. The NumPy generator starts at seed 256. These intervals are pointwise. Holm p-values account for the full family, so an interval can exclude zero while the adjusted test is non-significant.

Uncertainty is conditional on the released checkpoints and recorded sampling draws. Replication across training seeds and sampling seeds is needed to assess further variability. Searching the GSM8K test set for a best schedule also introduces selection bias.

## Constant t versus lab time at T=1

Every row holds T at 1 to isolate t. The GSM8K lab comparator here is consequently 601/1,319 = 45.56%. Its primary baseline elsewhere remains T=0.1.

| Task | Constant t | Lab correct | B correct | B-only | A-only | Delta pp | Raw p | Holm p, 210 | Significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sudoku-Hard | 1 | 1922/2000 | 1920/2000 | 4 | 6 | -0.10 | 0.754 | 1 | No |
| Sudoku-Hard | 0 | 1922/2000 | 1577/2000 | 16 | 361 | -17.25 | 3.92e-86 | 6.97e-84 | Yes |
| Maze-Hard | 1 | 875/1000 | 847/1000 | 1 | 29 | -2.80 | 5.77e-08 | 7.62e-06 | Yes |
| Maze-Hard | 0 | 875/1000 | 855/1000 | 22 | 42 | -2.00 | 0.0169 | 1 | No |
| GSM8K | 1 | 601/1319 | 14/1319 | 2 | 589 | -44.50 | 4.32e-173 | 8.2e-171 | Yes |
| GSM8K | 0 | 601/1319 | 3/1319 | 2 | 600 | -45.34 | 2.19e-176 | 4.18e-174 | Yes |

Sudoku's t=1 effect at T=1 is -0.10 percentage points, with raw p=0.754. Maze's t=0 effect is -2.00 points, with raw p=0.0169 and Holm p=1.

At T=2, Sudoku's t=1 difference is significant, with 1,914 against 1,950 correct and Holm p approximately $2.00\times10^{-7}$. The constant-time effect therefore depends on temperature.

## Variable-time schedules

Among lab, linear and log time schedules, **zero of the 63 comparisons is Holm-significant** within the 210-test family. The smallest adjusted p-value is 0.1286.

The T=1 comparisons are shown below.

| Task | A → B | B-only | A-only | Delta pp | Raw p | Holm p, 210 |
| --- | --- | --- | --- | --- | --- | --- |
| Sudoku-Hard | lab → linear | 1 | 1 | +0.00 | 1 | 1 |
| Sudoku-Hard | lab → log | 2 | 7 | -0.25 | 0.18 | 1 |
| Sudoku-Hard | linear → log | 2 | 7 | -0.25 | 0.18 | 1 |
| Maze-Hard | lab → linear | 0 | 1 | -0.10 | 1 | 1 |
| Maze-Hard | lab → log | 2 | 2 | +0.00 | 1 | 1 |
| Maze-Hard | linear → log | 2 | 1 | +0.10 | 1 | 1 |
| GSM8K | lab → linear | 18 | 13 | +0.38 | 0.473 | 1 |
| GSM8K | lab → log | 69 | 35 | +2.58 | 0.00111 | 0.129 |
| GSM8K | linear → log | 61 | 32 | +2.20 | 0.00346 | 0.384 |

GSM8K's lab-to-log comparison at T=1 has raw p=0.00111 but adjusted p=0.1286. Reporting the raw p-value alone changes the decision. A non-significant result leaves smaller differences and practical equivalence unresolved.

## Temperature choices and best observed results

| Task | Baseline | Highest-scoring setting | Baseline correct | B correct | Delta pp | Pointwise CI, pp | Holm p, 103 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sudoku-Hard | t-lab_T-const1 | t-lab_T-const2 | 1922/2000 | 1950/2000 | +1.40 | [+0.85, +2.00] | 0.000122 |
| Maze-Hard | t-lab_T-const1 | t-linear_T-linear3 | 875/1000 | 877/1000 | +0.20 | [-0.60, +1.00] | 1 |
| GSM8K | t-lab_T-const0.1 | t-linear_T-linear2 | 705/1319 | 806/1319 | +7.66 | [+5.31, +10.01] | 2.3e-08 |

Sudoku improves with constant T=2 at lab time. Maze's maximum gain is two mazes and lacks statistical support after correction. GSM8K improves substantially with annealed temperatures.

GSM8K's best setting changes both t and T. Holding the linear-2 temperature schedule fixed gives 798 correct for lab t, 806 for linear t and 800 for log t. The paired time differences lack Holm significance. This pattern supports investigating temperature annealing as the main contributor to the observed combined gain.

## Scoring audit and provenance

The old Sudoku sweep records have an obsolete correct field that can be false when the solution is exact. Sudoku correctness was recomputed with exact and checked against tokenized equality of the generated and target strings for all 70,000 outputs. The original progress.json totals are unsuitable for Sudoku reporting.

Maze uses valid shortest-route correctness and GSM8K uses scored program records. Complete index coverage and shared per-batch prior hashes were checked. Recomputed totals, discordant counts and Holm p-values for all 210 time tests agree with the saved paired-test table within numerical tolerance.

The raw source folders on sciCORE are

- runs/full-schedule-sweeps/35011588-sudoku-hard
- runs/full-schedule-sweeps/35011589-maze-hard
- runs/full-schedule-sweeps/35011590-gsm8k-ft50k
- runs/full-schedule-sweeps/35052120-gsm8k-complete

Sudoku and Maze metadata pin aerdna/LAW-cs433 to revision acdfd24247a98686a9333f87487bc0797a3d2413. The checkpoint paths are seed1/81-15385.ckpt and maze/rho2-seed1/19999-80000.ckpt. GSM8K metadata pins nadjushenka12/law to revision f9162fce1a12151e580cedd04a199c0befd15927 and checkpoint tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/2-50000.ckpt.

Existing analysis exports include t-schedules-paired-256.csv and 35052120-gsm8k-complete/bootstrap-full.csv under runs/full-schedule-sweeps/. This report recalculates all 103 baseline tests using complete datasets. Older p-values based on partial GSM8K data or a GSM8K-only family of 35 comparisons have different correction families.

[Training strategies and results](TRAINING_STRATEGIES_RESULTS.md) · [LAW paper](https://arxiv.org/abs/2610.30068)

## Appendix A — baseline comparisons

Each row supplies the discordant counts needed to reproduce its McNemar test. Changes are in percentage points. Correction uses all 103 comparisons.

<details>
<summary>Expand all 103 baseline comparisons</summary>

| Task | Setting | Correct | B-only | A-only | Delta pp | Pointwise CI | Raw p | Holm p, 103 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sudoku-Hard | t-lab_T-const2 | 1950/2000 | 32 | 4 | +1.40 | [+0.85, +2.00] | 1.94e-06 | 0.000122 |
| Sudoku-Hard | t-lab_T-const0 | 1771/2000 | 14 | 165 | -7.55 | [-8.85, -6.30] | 6.72e-34 | 5.31e-32 |
| Sudoku-Hard | t-lab_T-linear4 | 1914/2000 | 17 | 25 | -0.40 | [-1.05, +0.25] | 0.28 | 1 |
| Sudoku-Hard | t-lab_T-linear3 | 1941/2000 | 25 | 6 | +0.95 | [+0.40, +1.50] | 0.000878 | 0.0404 |
| Sudoku-Hard | t-lab_T-linear2 | 1949/2000 | 31 | 4 | +1.35 | [+0.80, +1.95] | 3.47e-06 | 0.000211 |
| Sudoku-Hard | t-lab_T-linear1 | 1917/2000 | 0 | 5 | -0.25 | [-0.50, -0.05] | 0.0625 | 1 |
| Sudoku-Hard | t-const1_T-const2 | 1914/2000 | 30 | 38 | -0.40 | [-1.20, +0.40] | 0.396 | 1 |
| Sudoku-Hard | t-const1_T-const1 | 1920/2000 | 4 | 6 | -0.10 | [-0.40, +0.20] | 0.754 | 1 |
| Sudoku-Hard | t-const1_T-const0 | 1746/2000 | 15 | 191 | -8.80 | [-10.20, -7.45] | 4.88e-40 | 4.05e-38 |
| Sudoku-Hard | t-const1_T-linear4 | 1928/2000 | 24 | 18 | +0.30 | [-0.35, +0.95] | 0.441 | 1 |
| Sudoku-Hard | t-const1_T-linear3 | 1943/2000 | 27 | 6 | +1.05 | [+0.50, +1.65] | 0.000324 | 0.0156 |
| Sudoku-Hard | t-const1_T-linear2 | 1946/2000 | 30 | 6 | +1.20 | [+0.65, +1.80] | 6.96e-05 | 0.00362 |
| Sudoku-Hard | t-const1_T-linear1 | 1922/2000 | 5 | 5 | +0.00 | [-0.30, +0.30] | 1 | 1 |
| Sudoku-Hard | t-const0_T-const2 | 1703/2000 | 18 | 237 | -10.95 | [-12.45, -9.45] | 6.56e-50 | 5.58e-48 |
| Sudoku-Hard | t-const0_T-const1 | 1577/2000 | 16 | 361 | -17.25 | [-19.00, -15.50] | 3.92e-86 | 3.64e-84 |
| Sudoku-Hard | t-const0_T-const0 | 1354/2000 | 12 | 580 | -28.40 | [-30.45, -26.40] | 4.36e-154 | 4.09e-152 |
| Sudoku-Hard | t-const0_T-linear4 | 1668/2000 | 15 | 269 | -12.70 | [-14.25, -11.15] | 2.25e-61 | 1.96e-59 |
| Sudoku-Hard | t-const0_T-linear3 | 1686/2000 | 16 | 252 | -11.80 | [-13.30, -10.30] | 9.65e-56 | 8.3e-54 |
| Sudoku-Hard | t-const0_T-linear2 | 1711/2000 | 18 | 229 | -10.55 | [-12.05, -9.10] | 9.3e-48 | 7.81e-46 |
| Sudoku-Hard | t-const0_T-linear1 | 1588/2000 | 16 | 350 | -16.70 | [-18.45, -15.00] | 4.95e-83 | 4.56e-81 |
| Sudoku-Hard | t-linear_T-const2 | 1950/2000 | 32 | 4 | +1.40 | [+0.85, +2.00] | 1.94e-06 | 0.000122 |
| Sudoku-Hard | t-linear_T-const1 | 1922/2000 | 1 | 1 | +0.00 | [-0.15, +0.15] | 1 | 1 |
| Sudoku-Hard | t-linear_T-const0 | 1767/2000 | 14 | 169 | -7.75 | [-9.05, -6.50] | 5.78e-35 | 4.63e-33 |
| Sudoku-Hard | t-linear_T-linear4 | 1913/2000 | 17 | 26 | -0.45 | [-1.10, +0.20] | 0.222 | 1 |
| Sudoku-Hard | t-linear_T-linear3 | 1940/2000 | 25 | 7 | +0.90 | [+0.35, +1.45] | 0.0021 | 0.0904 |
| Sudoku-Hard | t-linear_T-linear2 | 1949/2000 | 31 | 4 | +1.35 | [+0.80, +1.95] | 3.47e-06 | 0.000211 |
| Sudoku-Hard | t-linear_T-linear1 | 1918/2000 | 1 | 5 | -0.20 | [-0.45, +0.00] | 0.219 | 1 |
| Sudoku-Hard | t-log_T-const2 | 1946/2000 | 29 | 5 | +1.20 | [+0.65, +1.80] | 3.86e-05 | 0.00212 |
| Sudoku-Hard | t-log_T-const1 | 1917/2000 | 2 | 7 | -0.25 | [-0.55, +0.05] | 0.18 | 1 |
| Sudoku-Hard | t-log_T-const0 | 1762/2000 | 11 | 171 | -8.00 | [-9.30, -6.75] | 4.65e-38 | 3.82e-36 |
| Sudoku-Hard | t-log_T-linear4 | 1904/2000 | 13 | 31 | -0.90 | [-1.55, -0.25] | 0.00956 | 0.365 |
| Sudoku-Hard | t-log_T-linear3 | 1935/2000 | 22 | 9 | +0.65 | [+0.10, +1.20] | 0.0294 | 0.972 |
| Sudoku-Hard | t-log_T-linear2 | 1945/2000 | 28 | 5 | +1.15 | [+0.60, +1.70] | 6.62e-05 | 0.00351 |
| Sudoku-Hard | t-log_T-linear1 | 1915/2000 | 2 | 9 | -0.35 | [-0.70, -0.05] | 0.0654 | 1 |
| Maze-Hard | t-lab_T-const2 | 860/1000 | 5 | 20 | -1.50 | [-2.50, -0.60] | 0.00408 | 0.167 |
| Maze-Hard | t-lab_T-const0 | 875/1000 | 3 | 3 | +0.00 | [-0.50, +0.50] | 1 | 1 |
| Maze-Hard | t-lab_T-linear4 | 870/1000 | 12 | 17 | -0.50 | [-1.60, +0.50] | 0.458 | 1 |
| Maze-Hard | t-lab_T-linear3 | 876/1000 | 10 | 9 | +0.10 | [-0.80, +1.00] | 1 | 1 |
| Maze-Hard | t-lab_T-linear2 | 875/1000 | 4 | 4 | +0.00 | [-0.60, +0.60] | 1 | 1 |
| Maze-Hard | t-lab_T-linear1 | 875/1000 | 1 | 1 | +0.00 | [-0.30, +0.30] | 1 | 1 |
| Maze-Hard | t-const1_T-const2 | 638/1000 | 1 | 238 | -23.70 | [-26.40, -21.10] | 5.43e-70 | 4.84e-68 |
| Maze-Hard | t-const1_T-const1 | 847/1000 | 1 | 29 | -2.80 | [-3.90, -1.80] | 5.77e-08 | 3.81e-06 |
| Maze-Hard | t-const1_T-const0 | 850/1000 | 3 | 28 | -2.50 | [-3.60, -1.50] | 4.65e-06 | 0.000274 |
| Maze-Hard | t-const1_T-linear4 | 857/1000 | 10 | 28 | -1.80 | [-3.00, -0.60] | 0.0051 | 0.204 |
| Maze-Hard | t-const1_T-linear3 | 861/1000 | 8 | 22 | -1.40 | [-2.50, -0.40] | 0.0161 | 0.564 |
| Maze-Hard | t-const1_T-linear2 | 859/1000 | 4 | 20 | -1.60 | [-2.60, -0.70] | 0.00154 | 0.0695 |
| Maze-Hard | t-const1_T-linear1 | 856/1000 | 1 | 20 | -1.90 | [-2.80, -1.10] | 2.1e-05 | 0.00122 |
| Maze-Hard | t-const0_T-const2 | 838/1000 | 20 | 57 | -3.70 | [-5.40, -2.00] | 2.93e-05 | 0.00164 |
| Maze-Hard | t-const0_T-const1 | 855/1000 | 22 | 42 | -2.00 | [-3.60, -0.40] | 0.0169 | 0.573 |
| Maze-Hard | t-const0_T-const0 | 856/1000 | 18 | 37 | -1.90 | [-3.40, -0.50] | 0.0145 | 0.52 |
| Maze-Hard | t-const0_T-linear4 | 856/1000 | 17 | 36 | -1.90 | [-3.30, -0.50] | 0.0127 | 0.468 |
| Maze-Hard | t-const0_T-linear3 | 862/1000 | 21 | 34 | -1.30 | [-2.80, +0.10] | 0.105 | 1 |
| Maze-Hard | t-const0_T-linear2 | 858/1000 | 20 | 37 | -1.70 | [-3.20, -0.20] | 0.0331 | 1 |
| Maze-Hard | t-const0_T-linear1 | 859/1000 | 22 | 38 | -1.60 | [-3.10, -0.10] | 0.0519 | 1 |
| Maze-Hard | t-linear_T-const2 | 859/1000 | 4 | 20 | -1.60 | [-2.60, -0.70] | 0.00154 | 0.0695 |
| Maze-Hard | t-linear_T-const1 | 874/1000 | 0 | 1 | -0.10 | [-0.30, +0.00] | 1 | 1 |
| Maze-Hard | t-linear_T-const0 | 875/1000 | 3 | 3 | +0.00 | [-0.50, +0.50] | 1 | 1 |
| Maze-Hard | t-linear_T-linear4 | 869/1000 | 12 | 18 | -0.60 | [-1.70, +0.50] | 0.362 | 1 |
| Maze-Hard | t-linear_T-linear3 | 877/1000 | 10 | 8 | +0.20 | [-0.60, +1.00] | 0.815 | 1 |
| Maze-Hard | t-linear_T-linear2 | 875/1000 | 4 | 4 | +0.00 | [-0.60, +0.60] | 1 | 1 |
| Maze-Hard | t-linear_T-linear1 | 875/1000 | 1 | 1 | +0.00 | [-0.30, +0.30] | 1 | 1 |
| Maze-Hard | t-log_T-const2 | 861/1000 | 6 | 20 | -1.40 | [-2.40, -0.40] | 0.00936 | 0.365 |
| Maze-Hard | t-log_T-const1 | 875/1000 | 2 | 2 | +0.00 | [-0.40, +0.40] | 1 | 1 |
| Maze-Hard | t-log_T-const0 | 874/1000 | 3 | 4 | -0.10 | [-0.60, +0.40] | 1 | 1 |
| Maze-Hard | t-log_T-linear4 | 868/1000 | 13 | 20 | -0.70 | [-1.80, +0.40] | 0.296 | 1 |
| Maze-Hard | t-log_T-linear3 | 876/1000 | 10 | 9 | +0.10 | [-0.80, +1.00] | 1 | 1 |
| Maze-Hard | t-log_T-linear2 | 877/1000 | 6 | 4 | +0.20 | [-0.40, +0.80] | 0.754 | 1 |
| Maze-Hard | t-log_T-linear1 | 874/1000 | 2 | 3 | -0.10 | [-0.50, +0.30] | 1 | 1 |
| GSM8K | t-lab_T-const1 | 601/1319 | 129 | 233 | -7.88 | [-10.69, -5.08] | 5.04e-08 | 3.38e-06 |
| GSM8K | t-lab_T-const2 | 306/1319 | 65 | 464 | -30.25 | [-33.21, -27.29] | 2.81e-75 | 2.55e-73 |
| GSM8K | t-lab_T-const0 | 561/1319 | 62 | 206 | -10.92 | [-13.27, -8.57] | 3.12e-19 | 2.4e-17 |
| GSM8K | t-lab_T-linear4 | 761/1319 | 159 | 103 | +4.25 | [+1.82, +6.67] | 0.000651 | 0.0306 |
| GSM8K | t-lab_T-linear3 | 771/1319 | 159 | 93 | +5.00 | [+2.65, +7.35] | 3.85e-05 | 0.00212 |
| GSM8K | t-lab_T-linear2 | 798/1319 | 178 | 85 | +7.05 | [+4.70, +9.40] | 9.95e-09 | 6.86e-07 |
| GSM8K | t-lab_T-linear1 | 796/1319 | 164 | 73 | +6.90 | [+4.62, +9.17] | 3.26e-09 | 2.28e-07 |
| GSM8K | t-const1_T-const2 | 0/1319 | 0 | 705 | -53.45 | [-56.10, -50.72] | 1.19e-212 | 1.22e-210 |
| GSM8K | t-const1_T-const1 | 14/1319 | 2 | 693 | -52.39 | [-55.12, -49.66] | 2.94e-204 | 2.8e-202 |
| GSM8K | t-const1_T-const0 | 479/1319 | 54 | 280 | -17.13 | [-19.71, -14.56] | 6.3e-38 | 5.1e-36 |
| GSM8K | t-const1_T-linear4 | 570/1319 | 77 | 212 | -10.24 | [-12.74, -7.81] | 9.48e-16 | 7.11e-14 |
| GSM8K | t-const1_T-linear3 | 612/1319 | 85 | 178 | -7.05 | [-9.40, -4.70] | 9.95e-09 | 6.86e-07 |
| GSM8K | t-const1_T-linear2 | 638/1319 | 90 | 157 | -5.08 | [-7.43, -2.81] | 2.4e-05 | 0.00137 |
| GSM8K | t-const1_T-linear1 | 646/1319 | 85 | 144 | -4.47 | [-6.75, -2.20] | 0.000117 | 0.00585 |
| GSM8K | t-const0_T-const2 | 0/1319 | 0 | 705 | -53.45 | [-56.10, -50.72] | 1.19e-212 | 1.22e-210 |
| GSM8K | t-const0_T-const1 | 3/1319 | 0 | 702 | -53.22 | [-55.88, -50.49] | 9.51e-212 | 9.41e-210 |
| GSM8K | t-const0_T-const0 | 1/1319 | 0 | 704 | -53.37 | [-56.10, -50.64] | 2.38e-212 | 2.4e-210 |
| GSM8K | t-const0_T-linear4 | 2/1319 | 1 | 704 | -53.30 | [-56.03, -50.64] | 8.39e-210 | 8.05e-208 |
| GSM8K | t-const0_T-linear3 | 1/1319 | 1 | 705 | -53.37 | [-56.03, -50.72] | 4.2e-210 | 4.12e-208 |
| GSM8K | t-const0_T-linear2 | 1/1319 | 1 | 705 | -53.37 | [-56.10, -50.64] | 4.2e-210 | 4.12e-208 |
| GSM8K | t-const0_T-linear1 | 1/1319 | 0 | 704 | -53.37 | [-56.03, -50.72] | 2.38e-212 | 2.4e-210 |
| GSM8K | t-linear_T-const2 | 313/1319 | 66 | 458 | -29.72 | [-32.75, -26.69] | 3.25e-73 | 2.92e-71 |
| GSM8K | t-linear_T-const1 | 606/1319 | 130 | 229 | -7.51 | [-10.31, -4.70] | 1.95e-07 | 1.27e-05 |
| GSM8K | t-linear_T-const0 | 562/1319 | 67 | 210 | -10.84 | [-13.27, -8.42] | 2.4e-18 | 1.83e-16 |
| GSM8K | t-linear_T-linear4 | 770/1319 | 165 | 100 | +4.93 | [+2.58, +7.35] | 7.82e-05 | 0.00399 |
| GSM8K | t-linear_T-linear3 | 783/1319 | 168 | 90 | +5.91 | [+3.56, +8.26] | 1.37e-06 | 8.78e-05 |
| GSM8K | t-linear_T-linear2 | 806/1319 | 180 | 79 | +7.66 | [+5.31, +10.01] | 3.11e-10 | 2.3e-08 |
| GSM8K | t-linear_T-linear1 | 796/1319 | 160 | 69 | +6.90 | [+4.70, +9.10] | 1.68e-09 | 1.21e-07 |
| GSM8K | t-log_T-const2 | 333/1319 | 67 | 439 | -28.20 | [-31.16, -25.25] | 4.79e-68 | 4.22e-66 |
| GSM8K | t-log_T-const1 | 635/1319 | 139 | 209 | -5.31 | [-8.04, -2.58] | 0.000207 | 0.0101 |
| GSM8K | t-log_T-const0 | 527/1319 | 72 | 250 | -13.50 | [-16.07, -10.92] | 3.62e-24 | 2.82e-22 |
| GSM8K | t-log_T-linear4 | 734/1319 | 150 | 121 | +2.20 | [-0.23, +4.62] | 0.0888 | 1 |
| GSM8K | t-log_T-linear3 | 753/1319 | 155 | 107 | +3.64 | [+1.21, +6.07] | 0.00361 | 0.152 |
| GSM8K | t-log_T-linear2 | 800/1319 | 175 | 80 | +7.20 | [+4.85, +9.55] | 2.61e-09 | 1.85e-07 |
| GSM8K | t-log_T-linear1 | 800/1319 | 170 | 75 | +7.20 | [+4.93, +9.48] | 1.19e-09 | 8.71e-08 |

</details>

## Appendix B — time-only comparisons

The temperature schedule is held fixed within each row. Correction uses all 210 comparisons.

<details>
<summary>Expand all 210 time comparisons</summary>

| Task | T schedule | A → B | A correct | B correct | B-only | A-only | Delta pp | Raw p | Holm p, 210 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sudoku-Hard | const2 | lab → const1 | 1950 | 1914 | 2 | 38 | -1.80 | 1.49e-09 | 2e-07 |
| Sudoku-Hard | const2 | lab → const0 | 1950 | 1703 | 13 | 260 | -12.35 | 7.79e-61 | 1.23e-58 |
| Sudoku-Hard | const2 | lab → linear | 1950 | 1950 | 0 | 0 | +0.00 | 1 | 1 |
| Sudoku-Hard | const2 | lab → log | 1950 | 1946 | 3 | 7 | -0.20 | 0.344 | 1 |
| Sudoku-Hard | const2 | const1 → const0 | 1914 | 1703 | 43 | 254 | -10.55 | 1.36e-37 | 2e-35 |
| Sudoku-Hard | const2 | const1 → linear | 1914 | 1950 | 38 | 2 | +1.80 | 1.49e-09 | 2e-07 |
| Sudoku-Hard | const2 | const1 → log | 1914 | 1946 | 38 | 6 | +1.60 | 9.43e-07 | 0.00012 |
| Sudoku-Hard | const2 | const0 → linear | 1703 | 1950 | 260 | 13 | +12.35 | 7.79e-61 | 1.23e-58 |
| Sudoku-Hard | const2 | const0 → log | 1703 | 1946 | 257 | 14 | +12.15 | 5.23e-59 | 8.17e-57 |
| Sudoku-Hard | const2 | linear → log | 1950 | 1946 | 3 | 7 | -0.20 | 0.344 | 1 |
| Sudoku-Hard | const1 | lab → const1 | 1922 | 1920 | 4 | 6 | -0.10 | 0.754 | 1 |
| Sudoku-Hard | const1 | lab → const0 | 1922 | 1577 | 16 | 361 | -17.25 | 3.92e-86 | 6.97e-84 |
| Sudoku-Hard | const1 | lab → linear | 1922 | 1922 | 1 | 1 | +0.00 | 1 | 1 |
| Sudoku-Hard | const1 | lab → log | 1922 | 1917 | 2 | 7 | -0.25 | 0.18 | 1 |
| Sudoku-Hard | const1 | const1 → const0 | 1920 | 1577 | 18 | 361 | -17.15 | 4.61e-84 | 8.12e-82 |
| Sudoku-Hard | const1 | const1 → linear | 1920 | 1922 | 5 | 3 | +0.10 | 0.727 | 1 |
| Sudoku-Hard | const1 | const1 → log | 1920 | 1917 | 5 | 8 | -0.15 | 0.581 | 1 |
| Sudoku-Hard | const1 | const0 → linear | 1577 | 1922 | 361 | 16 | +17.25 | 3.92e-86 | 6.97e-84 |
| Sudoku-Hard | const1 | const0 → log | 1577 | 1917 | 360 | 20 | +17.00 | 8.37e-82 | 1.47e-79 |
| Sudoku-Hard | const1 | linear → log | 1922 | 1917 | 2 | 7 | -0.25 | 0.18 | 1 |
| Sudoku-Hard | const0 | lab → const1 | 1771 | 1746 | 25 | 50 | -1.25 | 0.00523 | 0.57 |
| Sudoku-Hard | const0 | lab → const0 | 1771 | 1354 | 72 | 489 | -20.85 | 3.65e-77 | 6.2e-75 |
| Sudoku-Hard | const0 | lab → linear | 1771 | 1767 | 12 | 16 | -0.20 | 0.572 | 1 |
| Sudoku-Hard | const0 | lab → log | 1771 | 1762 | 22 | 31 | -0.45 | 0.272 | 1 |
| Sudoku-Hard | const0 | const1 → const0 | 1746 | 1354 | 84 | 476 | -19.60 | 1.93e-67 | 3.21e-65 |
| Sudoku-Hard | const0 | const1 → linear | 1746 | 1767 | 47 | 26 | +1.05 | 0.0186 | 1 |
| Sudoku-Hard | const0 | const1 → log | 1746 | 1762 | 52 | 36 | +0.80 | 0.109 | 1 |
| Sudoku-Hard | const0 | const0 → linear | 1354 | 1767 | 488 | 75 | +20.65 | 3.51e-75 | 5.93e-73 |
| Sudoku-Hard | const0 | const0 → log | 1354 | 1762 | 487 | 79 | +20.40 | 1.08e-72 | 1.82e-70 |
| Sudoku-Hard | const0 | linear → log | 1767 | 1762 | 21 | 26 | -0.25 | 0.56 | 1 |
| Sudoku-Hard | linear4 | lab → const1 | 1914 | 1928 | 17 | 3 | +0.70 | 0.00258 | 0.294 |
| Sudoku-Hard | linear4 | lab → const0 | 1914 | 1668 | 18 | 264 | -12.30 | 3.15e-57 | 4.82e-55 |
| Sudoku-Hard | linear4 | lab → linear | 1914 | 1913 | 1 | 2 | -0.05 | 1 | 1 |
| Sudoku-Hard | linear4 | lab → log | 1914 | 1904 | 2 | 12 | -0.50 | 0.0129 | 1 |
| Sudoku-Hard | linear4 | const1 → const0 | 1928 | 1668 | 16 | 276 | -13.00 | 2.34e-62 | 3.75e-60 |
| Sudoku-Hard | linear4 | const1 → linear | 1928 | 1913 | 4 | 19 | -0.75 | 0.0026 | 0.294 |
| Sudoku-Hard | linear4 | const1 → log | 1928 | 1904 | 4 | 28 | -1.20 | 1.93e-05 | 0.00237 |
| Sudoku-Hard | linear4 | const0 → linear | 1668 | 1913 | 263 | 18 | +12.25 | 5.9e-57 | 8.97e-55 |
| Sudoku-Hard | linear4 | const0 → log | 1668 | 1904 | 257 | 21 | +11.80 | 8.54e-53 | 1.27e-50 |
| Sudoku-Hard | linear4 | linear → log | 1913 | 1904 | 3 | 12 | -0.45 | 0.0352 | 1 |
| Sudoku-Hard | linear3 | lab → const1 | 1941 | 1943 | 7 | 5 | +0.10 | 0.774 | 1 |
| Sudoku-Hard | linear3 | lab → const0 | 1941 | 1686 | 11 | 266 | -12.75 | 1.3e-64 | 2.11e-62 |
| Sudoku-Hard | linear3 | lab → linear | 1941 | 1940 | 0 | 1 | -0.05 | 1 | 1 |
| Sudoku-Hard | linear3 | lab → log | 1941 | 1935 | 0 | 6 | -0.30 | 0.0312 | 1 |
| Sudoku-Hard | linear3 | const1 → const0 | 1943 | 1686 | 14 | 271 | -12.85 | 6.56e-63 | 1.06e-60 |
| Sudoku-Hard | linear3 | const1 → linear | 1943 | 1940 | 4 | 7 | -0.15 | 0.549 | 1 |
| Sudoku-Hard | linear3 | const1 → log | 1943 | 1935 | 3 | 11 | -0.40 | 0.0574 | 1 |
| Sudoku-Hard | linear3 | const0 → linear | 1686 | 1940 | 265 | 11 | +12.70 | 2.49e-64 | 4.03e-62 |
| Sudoku-Hard | linear3 | const0 → log | 1686 | 1935 | 262 | 13 | +12.45 | 2.15e-61 | 3.41e-59 |
| Sudoku-Hard | linear3 | linear → log | 1940 | 1935 | 0 | 5 | -0.25 | 0.0625 | 1 |
| Sudoku-Hard | linear2 | lab → const1 | 1949 | 1946 | 3 | 6 | -0.15 | 0.508 | 1 |
| Sudoku-Hard | linear2 | lab → const0 | 1949 | 1711 | 14 | 252 | -11.90 | 1.28e-57 | 1.99e-55 |
| Sudoku-Hard | linear2 | lab → linear | 1949 | 1949 | 1 | 1 | +0.00 | 1 | 1 |
| Sudoku-Hard | linear2 | lab → log | 1949 | 1945 | 2 | 6 | -0.20 | 0.289 | 1 |
| Sudoku-Hard | linear2 | const1 → const0 | 1946 | 1711 | 16 | 251 | -11.75 | 1.81e-55 | 2.72e-53 |
| Sudoku-Hard | linear2 | const1 → linear | 1946 | 1949 | 6 | 3 | +0.15 | 0.508 | 1 |
| Sudoku-Hard | linear2 | const1 → log | 1946 | 1945 | 6 | 7 | -0.05 | 1 | 1 |
| Sudoku-Hard | linear2 | const0 → linear | 1711 | 1949 | 252 | 14 | +11.90 | 1.28e-57 | 1.99e-55 |
| Sudoku-Hard | linear2 | const0 → log | 1711 | 1945 | 249 | 15 | +11.70 | 7.72e-56 | 1.17e-53 |
| Sudoku-Hard | linear2 | linear → log | 1949 | 1945 | 2 | 6 | -0.20 | 0.289 | 1 |
| Sudoku-Hard | linear1 | lab → const1 | 1917 | 1922 | 7 | 2 | +0.25 | 0.18 | 1 |
| Sudoku-Hard | linear1 | lab → const0 | 1917 | 1588 | 17 | 346 | -16.45 | 7.1e-81 | 1.22e-78 |
| Sudoku-Hard | linear1 | lab → linear | 1917 | 1918 | 2 | 1 | +0.05 | 1 | 1 |
| Sudoku-Hard | linear1 | lab → log | 1917 | 1915 | 3 | 5 | -0.10 | 0.727 | 1 |
| Sudoku-Hard | linear1 | const1 → const0 | 1922 | 1588 | 18 | 352 | -16.70 | 1.52e-81 | 2.64e-79 |
| Sudoku-Hard | linear1 | const1 → linear | 1922 | 1918 | 2 | 6 | -0.20 | 0.289 | 1 |
| Sudoku-Hard | linear1 | const1 → log | 1922 | 1915 | 5 | 12 | -0.35 | 0.143 | 1 |
| Sudoku-Hard | linear1 | const0 → linear | 1588 | 1918 | 347 | 17 | +16.50 | 3.72e-81 | 6.44e-79 |
| Sudoku-Hard | linear1 | const0 → log | 1588 | 1915 | 346 | 19 | +16.35 | 6.93e-79 | 1.19e-76 |
| Sudoku-Hard | linear1 | linear → log | 1918 | 1915 | 3 | 6 | -0.15 | 0.508 | 1 |
| Maze-Hard | const2 | lab → const1 | 860 | 638 | 0 | 222 | -22.20 | 2.97e-67 | 4.9e-65 |
| Maze-Hard | const2 | lab → const0 | 860 | 838 | 21 | 43 | -2.20 | 0.00815 | 0.847 |
| Maze-Hard | const2 | lab → linear | 860 | 859 | 0 | 1 | -0.10 | 1 | 1 |
| Maze-Hard | const2 | lab → log | 860 | 861 | 3 | 2 | +0.10 | 1 | 1 |
| Maze-Hard | const2 | const1 → const0 | 638 | 838 | 227 | 27 | +20.00 | 1.46e-40 | 2.16e-38 |
| Maze-Hard | const2 | const1 → linear | 638 | 859 | 221 | 0 | +22.10 | 5.93e-67 | 9.73e-65 |
| Maze-Hard | const2 | const1 → log | 638 | 861 | 223 | 0 | +22.30 | 1.48e-67 | 2.48e-65 |
| Maze-Hard | const2 | const0 → linear | 838 | 859 | 43 | 22 | +2.10 | 0.0125 | 1 |
| Maze-Hard | const2 | const0 → log | 838 | 861 | 45 | 22 | +2.30 | 0.00674 | 0.721 |
| Maze-Hard | const2 | linear → log | 859 | 861 | 3 | 1 | +0.20 | 0.625 | 1 |
| Maze-Hard | const1 | lab → const1 | 875 | 847 | 1 | 29 | -2.80 | 5.77e-08 | 7.62e-06 |
| Maze-Hard | const1 | lab → const0 | 875 | 855 | 22 | 42 | -2.00 | 0.0169 | 1 |
| Maze-Hard | const1 | lab → linear | 875 | 874 | 0 | 1 | -0.10 | 1 | 1 |
| Maze-Hard | const1 | lab → log | 875 | 875 | 2 | 2 | +0.00 | 1 | 1 |
| Maze-Hard | const1 | const1 → const0 | 847 | 855 | 41 | 33 | +0.80 | 0.416 | 1 |
| Maze-Hard | const1 | const1 → linear | 847 | 874 | 29 | 2 | +2.70 | 4.63e-07 | 5.92e-05 |
| Maze-Hard | const1 | const1 → log | 847 | 875 | 30 | 2 | +2.80 | 2.46e-07 | 3.23e-05 |
| Maze-Hard | const1 | const0 → linear | 855 | 874 | 42 | 23 | +1.90 | 0.0248 | 1 |
| Maze-Hard | const1 | const0 → log | 855 | 875 | 42 | 22 | +2.00 | 0.0169 | 1 |
| Maze-Hard | const1 | linear → log | 874 | 875 | 2 | 1 | +0.10 | 1 | 1 |
| Maze-Hard | const0 | lab → const1 | 875 | 850 | 1 | 26 | -2.50 | 4.17e-07 | 5.42e-05 |
| Maze-Hard | const0 | lab → const0 | 875 | 856 | 17 | 36 | -1.90 | 0.0127 | 1 |
| Maze-Hard | const0 | lab → linear | 875 | 875 | 0 | 0 | +0.00 | 1 | 1 |
| Maze-Hard | const0 | lab → log | 875 | 874 | 1 | 2 | -0.10 | 1 | 1 |
| Maze-Hard | const0 | const1 → const0 | 850 | 856 | 33 | 27 | +0.60 | 0.519 | 1 |
| Maze-Hard | const0 | const1 → linear | 850 | 875 | 26 | 1 | +2.50 | 4.17e-07 | 5.42e-05 |
| Maze-Hard | const0 | const1 → log | 850 | 874 | 27 | 3 | +2.40 | 8.43e-06 | 0.00105 |
| Maze-Hard | const0 | const0 → linear | 856 | 875 | 36 | 17 | +1.90 | 0.0127 | 1 |
| Maze-Hard | const0 | const0 → log | 856 | 874 | 37 | 19 | +1.80 | 0.0222 | 1 |
| Maze-Hard | const0 | linear → log | 875 | 874 | 1 | 2 | -0.10 | 1 | 1 |
| Maze-Hard | linear4 | lab → const1 | 870 | 857 | 4 | 17 | -1.30 | 0.0072 | 0.763 |
| Maze-Hard | linear4 | lab → const0 | 870 | 856 | 19 | 33 | -1.40 | 0.0704 | 1 |
| Maze-Hard | linear4 | lab → linear | 870 | 869 | 0 | 1 | -0.10 | 1 | 1 |
| Maze-Hard | linear4 | lab → log | 870 | 868 | 1 | 3 | -0.20 | 0.625 | 1 |
| Maze-Hard | linear4 | const1 → const0 | 857 | 856 | 30 | 31 | -0.10 | 1 | 1 |
| Maze-Hard | linear4 | const1 → linear | 857 | 869 | 17 | 5 | +1.20 | 0.0169 | 1 |
| Maze-Hard | linear4 | const1 → log | 857 | 868 | 17 | 6 | +1.10 | 0.0347 | 1 |
| Maze-Hard | linear4 | const0 → linear | 856 | 869 | 33 | 20 | +1.30 | 0.0984 | 1 |
| Maze-Hard | linear4 | const0 → log | 856 | 868 | 33 | 21 | +1.20 | 0.134 | 1 |
| Maze-Hard | linear4 | linear → log | 869 | 868 | 1 | 2 | -0.10 | 1 | 1 |
| Maze-Hard | linear3 | lab → const1 | 876 | 861 | 4 | 19 | -1.50 | 0.0026 | 0.294 |
| Maze-Hard | linear3 | lab → const0 | 876 | 862 | 21 | 35 | -1.40 | 0.0814 | 1 |
| Maze-Hard | linear3 | lab → linear | 876 | 877 | 1 | 0 | +0.10 | 1 | 1 |
| Maze-Hard | linear3 | lab → log | 876 | 876 | 2 | 2 | +0.00 | 1 | 1 |
| Maze-Hard | linear3 | const1 → const0 | 861 | 862 | 29 | 28 | +0.10 | 1 | 1 |
| Maze-Hard | linear3 | const1 → linear | 861 | 877 | 20 | 4 | +1.60 | 0.00154 | 0.178 |
| Maze-Hard | linear3 | const1 → log | 861 | 876 | 20 | 5 | +1.50 | 0.00408 | 0.449 |
| Maze-Hard | linear3 | const0 → linear | 862 | 877 | 36 | 21 | +1.50 | 0.0627 | 1 |
| Maze-Hard | linear3 | const0 → log | 862 | 876 | 35 | 21 | +1.40 | 0.0814 | 1 |
| Maze-Hard | linear3 | linear → log | 877 | 876 | 1 | 2 | -0.10 | 1 | 1 |
| Maze-Hard | linear2 | lab → const1 | 875 | 859 | 3 | 19 | -1.60 | 0.000855 | 0.101 |
| Maze-Hard | linear2 | lab → const0 | 875 | 858 | 20 | 37 | -1.70 | 0.0331 | 1 |
| Maze-Hard | linear2 | lab → linear | 875 | 875 | 0 | 0 | +0.00 | 1 | 1 |
| Maze-Hard | linear2 | lab → log | 875 | 877 | 3 | 1 | +0.20 | 0.625 | 1 |
| Maze-Hard | linear2 | const1 → const0 | 859 | 858 | 29 | 30 | -0.10 | 1 | 1 |
| Maze-Hard | linear2 | const1 → linear | 859 | 875 | 19 | 3 | +1.60 | 0.000855 | 0.101 |
| Maze-Hard | linear2 | const1 → log | 859 | 877 | 22 | 4 | +1.80 | 0.000534 | 0.0635 |
| Maze-Hard | linear2 | const0 → linear | 858 | 875 | 37 | 20 | +1.70 | 0.0331 | 1 |
| Maze-Hard | linear2 | const0 → log | 858 | 877 | 39 | 20 | +1.90 | 0.0183 | 1 |
| Maze-Hard | linear2 | linear → log | 875 | 877 | 3 | 1 | +0.20 | 0.625 | 1 |
| Maze-Hard | linear1 | lab → const1 | 875 | 856 | 1 | 20 | -1.90 | 2.1e-05 | 0.00256 |
| Maze-Hard | linear1 | lab → const0 | 875 | 859 | 21 | 37 | -1.60 | 0.0479 | 1 |
| Maze-Hard | linear1 | lab → linear | 875 | 875 | 0 | 0 | +0.00 | 1 | 1 |
| Maze-Hard | linear1 | lab → log | 875 | 874 | 1 | 2 | -0.10 | 1 | 1 |
| Maze-Hard | linear1 | const1 → const0 | 856 | 859 | 33 | 30 | +0.30 | 0.801 | 1 |
| Maze-Hard | linear1 | const1 → linear | 856 | 875 | 20 | 1 | +1.90 | 2.1e-05 | 0.00256 |
| Maze-Hard | linear1 | const1 → log | 856 | 874 | 20 | 2 | +1.80 | 0.000121 | 0.0145 |
| Maze-Hard | linear1 | const0 → linear | 859 | 875 | 37 | 21 | +1.60 | 0.0479 | 1 |
| Maze-Hard | linear1 | const0 → log | 859 | 874 | 37 | 22 | +1.50 | 0.0674 | 1 |
| Maze-Hard | linear1 | linear → log | 875 | 874 | 1 | 2 | -0.10 | 1 | 1 |
| GSM8K | const2 | lab → const1 | 306 | 0 | 0 | 306 | -23.20 | 1.53e-92 | 2.76e-90 |
| GSM8K | const2 | lab → const0 | 306 | 0 | 0 | 306 | -23.20 | 1.53e-92 | 2.76e-90 |
| GSM8K | const2 | lab → linear | 306 | 313 | 16 | 9 | +0.53 | 0.23 | 1 |
| GSM8K | const2 | lab → log | 306 | 333 | 66 | 39 | +2.05 | 0.0108 | 1 |
| GSM8K | const2 | const1 → const0 | 0 | 0 | 0 | 0 | +0.00 | 1 | 1 |
| GSM8K | const2 | const1 → linear | 0 | 313 | 313 | 0 | +23.73 | 1.2e-94 | 2.18e-92 |
| GSM8K | const2 | const1 → log | 0 | 333 | 333 | 0 | +25.25 | 1.14e-100 | 2.1e-98 |
| GSM8K | const2 | const0 → linear | 0 | 313 | 313 | 0 | +23.73 | 1.2e-94 | 2.18e-92 |
| GSM8K | const2 | const0 → log | 0 | 333 | 333 | 0 | +25.25 | 1.14e-100 | 2.1e-98 |
| GSM8K | const2 | linear → log | 313 | 333 | 56 | 36 | +1.52 | 0.047 | 1 |
| GSM8K | const1 | lab → const1 | 601 | 14 | 2 | 589 | -44.50 | 4.32e-173 | 8.2e-171 |
| GSM8K | const1 | lab → const0 | 601 | 3 | 2 | 600 | -45.34 | 2.19e-176 | 4.18e-174 |
| GSM8K | const1 | lab → linear | 601 | 606 | 18 | 13 | +0.38 | 0.473 | 1 |
| GSM8K | const1 | lab → log | 601 | 635 | 69 | 35 | +2.58 | 0.00111 | 0.129 |
| GSM8K | const1 | const1 → const0 | 14 | 3 | 3 | 14 | -0.83 | 0.0127 | 1 |
| GSM8K | const1 | const1 → linear | 14 | 606 | 593 | 1 | +44.88 | 1.84e-176 | 3.52e-174 |
| GSM8K | const1 | const1 → log | 14 | 635 | 622 | 1 | +47.08 | 3.59e-185 | 6.99e-183 |
| GSM8K | const1 | const0 → linear | 3 | 606 | 604 | 1 | +45.72 | 9.13e-180 | 1.76e-177 |
| GSM8K | const1 | const0 → log | 3 | 635 | 633 | 1 | +47.92 | 1.78e-188 | 3.49e-186 |
| GSM8K | const1 | linear → log | 606 | 635 | 61 | 32 | +2.20 | 0.00346 | 0.384 |
| GSM8K | const0 | lab → const1 | 561 | 479 | 99 | 181 | -6.22 | 1.09e-06 | 0.000138 |
| GSM8K | const0 | lab → const0 | 561 | 1 | 1 | 561 | -42.46 | 7.46e-167 | 1.39e-164 |
| GSM8K | const0 | lab → linear | 561 | 562 | 61 | 60 | +0.08 | 1 | 1 |
| GSM8K | const0 | lab → log | 561 | 527 | 118 | 152 | -2.58 | 0.0444 | 1 |
| GSM8K | const0 | const1 → const0 | 479 | 1 | 1 | 479 | -36.24 | 3.08e-142 | 5.7e-140 |
| GSM8K | const0 | const1 → linear | 479 | 562 | 194 | 111 | +6.29 | 2.32e-06 | 0.00029 |
| GSM8K | const0 | const1 → log | 479 | 527 | 172 | 124 | +3.64 | 0.0062 | 0.67 |
| GSM8K | const0 | const0 → linear | 1 | 562 | 562 | 1 | +42.53 | 3.74e-167 | 7.02e-165 |
| GSM8K | const0 | const0 → log | 1 | 527 | 527 | 1 | +39.88 | 1.2e-156 | 2.24e-154 |
| GSM8K | const0 | linear → log | 562 | 527 | 123 | 158 | -2.65 | 0.0423 | 1 |
| GSM8K | linear4 | lab → const1 | 761 | 570 | 77 | 268 | -14.48 | 7.09e-26 | 1.03e-23 |
| GSM8K | linear4 | lab → const0 | 761 | 2 | 1 | 760 | -57.54 | 1.26e-226 | 2.53e-224 |
| GSM8K | linear4 | lab → linear | 761 | 770 | 18 | 9 | +0.68 | 0.122 | 1 |
| GSM8K | linear4 | lab → log | 761 | 734 | 76 | 103 | -2.05 | 0.0517 | 1 |
| GSM8K | linear4 | const1 → const0 | 570 | 2 | 1 | 569 | -43.06 | 2.96e-169 | 5.59e-167 |
| GSM8K | linear4 | const1 → linear | 570 | 770 | 270 | 70 | +15.16 | 7.68e-29 | 1.12e-26 |
| GSM8K | linear4 | const1 → log | 570 | 734 | 251 | 87 | +12.43 | 1.41e-19 | 1.91e-17 |
| GSM8K | linear4 | const0 → linear | 2 | 770 | 769 | 1 | +58.23 | 2.48e-229 | 5.02e-227 |
| GSM8K | linear4 | const0 → log | 2 | 734 | 733 | 1 | +55.50 | 1.63e-218 | 3.24e-216 |
| GSM8K | linear4 | linear → log | 770 | 734 | 68 | 104 | -2.73 | 0.00743 | 0.781 |
| GSM8K | linear3 | lab → const1 | 771 | 612 | 70 | 229 | -12.05 | 7.1e-21 | 9.73e-19 |
| GSM8K | linear3 | lab → const0 | 771 | 1 | 1 | 771 | -58.38 | 6.22e-230 | 1.26e-227 |
| GSM8K | linear3 | lab → linear | 771 | 783 | 16 | 4 | +0.91 | 0.0118 | 1 |
| GSM8K | linear3 | lab → log | 771 | 753 | 57 | 75 | -1.36 | 0.139 | 1 |
| GSM8K | linear3 | const1 → const0 | 612 | 1 | 1 | 612 | -46.32 | 3.61e-182 | 7.01e-180 |
| GSM8K | linear3 | const1 → linear | 612 | 783 | 238 | 67 | +12.96 | 1.28e-23 | 1.84e-21 |
| GSM8K | linear3 | const1 → log | 612 | 753 | 231 | 90 | +10.69 | 1.94e-15 | 2.62e-13 |
| GSM8K | linear3 | const0 → linear | 1 | 783 | 783 | 1 | +59.29 | 1.54e-233 | 3.15e-231 |
| GSM8K | linear3 | const0 → log | 1 | 753 | 753 | 1 | +57.01 | 1.59e-224 | 3.19e-222 |
| GSM8K | linear3 | linear → log | 783 | 753 | 52 | 82 | -2.27 | 0.012 | 1 |
| GSM8K | linear2 | lab → const1 | 798 | 638 | 65 | 225 | -12.13 | 8.17e-22 | 1.14e-19 |
| GSM8K | linear2 | lab → const0 | 798 | 1 | 0 | 797 | -60.42 | 2.4e-240 | 4.97e-238 |
| GSM8K | linear2 | lab → linear | 798 | 806 | 15 | 7 | +0.61 | 0.134 | 1 |
| GSM8K | linear2 | lab → log | 798 | 800 | 60 | 58 | +0.15 | 0.927 | 1 |
| GSM8K | linear2 | const1 → const0 | 638 | 1 | 1 | 638 | -48.29 | 5.61e-190 | 1.11e-187 |
| GSM8K | linear2 | const1 → linear | 638 | 806 | 229 | 61 | +12.74 | 4.81e-24 | 6.92e-22 |
| GSM8K | linear2 | const1 → log | 638 | 800 | 228 | 66 | +12.28 | 4.85e-22 | 6.83e-20 |
| GSM8K | linear2 | const0 → linear | 1 | 806 | 805 | 0 | +61.03 | 9.37e-243 | 1.97e-240 |
| GSM8K | linear2 | const0 → log | 1 | 800 | 799 | 0 | +60.58 | 6e-241 | 1.25e-238 |
| GSM8K | linear2 | linear → log | 806 | 800 | 55 | 61 | -0.45 | 0.643 | 1 |
| GSM8K | linear1 | lab → const1 | 796 | 646 | 56 | 206 | -11.37 | 2.43e-21 | 3.35e-19 |
| GSM8K | linear1 | lab → const0 | 796 | 1 | 0 | 795 | -60.27 | 9.6e-240 | 1.98e-237 |
| GSM8K | linear1 | lab → linear | 796 | 796 | 8 | 8 | +0.00 | 1 | 1 |
| GSM8K | linear1 | lab → log | 796 | 800 | 40 | 36 | +0.30 | 0.731 | 1 |
| GSM8K | linear1 | const1 → const0 | 646 | 1 | 0 | 645 | -48.90 | 1.37e-194 | 2.71e-192 |
| GSM8K | linear1 | const1 → linear | 646 | 796 | 205 | 55 | +11.37 | 1.63e-21 | 2.27e-19 |
| GSM8K | linear1 | const1 → log | 646 | 800 | 209 | 55 | +11.68 | 2.59e-22 | 3.68e-20 |
| GSM8K | linear1 | const0 → linear | 1 | 796 | 795 | 0 | +60.27 | 9.6e-240 | 1.98e-237 |
| GSM8K | linear1 | const0 → log | 1 | 800 | 799 | 0 | +60.58 | 6e-241 | 1.25e-238 |
| GSM8K | linear1 | linear → log | 796 | 800 | 40 | 36 | +0.30 | 0.731 | 1 |

</details>
