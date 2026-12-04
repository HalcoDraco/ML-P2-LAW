# Settled and wrong detection

**Stages 7 and 8 · sciCORE · 2026-12-04**

**Sudoku saved 97% of passes on B and lost 28 correct answers.**

| Test | Runs | Mean passes, full → replay | Passes saved | Argmax accuracy, full → replay | Settings meeting both 1% targets |
|---|---:|---:|---:|---:|---:|
| Sudoku B | 2,750 | 133.8 → 4.0 | 97.0% | 94.3% → 93.3% | 9/11 |
| Maze B | 1,375 | 133.8 → 79.9 | 40.3% | 91.6% → 91.6% | 0/11 |
| GSM8K B | 640 | 115.2 → 99.3 | 13.8% | 56.7% → 54.8% | 0/5 |
| GSM8K C | 320 | 115.2 → 99.8 | 13.4% | 57.5% → 57.2% | 4/5 |

- On B, **done** reached 3/250 false positives (1.2%) on Sudoku, 2/125 (1.6%) on Maze and 6/128 (4.7%) on GSM8K in the worst settings. Both Sudoku settings over 1% were at $T=2$. All 22 Maze false done stops were on runs that also ended wrong at $N$.
- On B, **doomed** flagged 153 Sudoku runs that were wrong both at the stop and at $N$, plus 4 false positives. Maze flagged zero. GSM8K flagged 24 true and 6 false, with 2/128 false at $N=64, T=1$.
- On **GSM8K C**, done flagged 16 runs, all correct at the stop. Doomed flagged 29 true and 1 false (1/64 at $N=64, T=0.3$).

Replay accuracy uses the argmax decode at the first stop, before any intervention. False positives are counted once per run, divided by all runs in that setting.

## ROC curves

Each run has equal weight across its grid passes. The circle marks the $W$ cutoff with “wrong now” as the positive class, so done fires below that cutoff. The triangles mark the individual head cutoffs for doomed, which requires both heads to fire. The table above reports errors over whole runs.

![Six ROC panels for W and F on Sudoku, Maze and GSM8K, with test C overlaid for GSM8K.](head_rocs.png)

## Thresholds frozen on A

| Task | $W$ route | $F$ route | $\tau_W$ | $\tau_D$ | Passes saved on A |
|---|---|---|---:|---:|---:|
| Sudoku | Combined with Route A | Combined with Route B | 0.04139157 | 0.08460849 | 96.9% |
| Maze | Signals | Signals | 0.07268042 | 0.12489370 | 45.9% |
| GSM8K | Combined with Route A | Full-vector Route A | 0.14426819 | 0.12784657 | 12.1% |

The exact joint sweep on 4,765 runs of A met the 1% limit for each rule in all 27 settings. Replay gives done priority on a simultaneous hit and counts flags at the last grid pass. The fits and thresholds were frozen for all 5,085 runs of B and C. [Exact cutoffs and A replay](data/stage7/thresholds.json) · [Design](SKETCH.md)

<details>
<summary>First-stop counts by setting</summary>

The counts in parentheses are false positives. Bold counts exceed 1%. $\Delta$ correct is the change in the number of correct argmax answers from the full run to replay.

### Sudoku B

| $N$ | $T$ | Runs | Mean passes at stop | Done flags (false) | Doomed flags (false) | $\Delta$ correct |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.1 | 250 | 4.86 | 222 (2) | 27 (1) | -3 |
| 32 | 0.5 | 250 | 4.14 | 234 (2) | 15 (0) | -2 |
| 32 | 1 | 250 | 3.45 | 240 (2) | 10 (0) | -2 |
| 32 | 2 | 250 | 3.87 | 239 (**3**) | 10 (0) | -3 |
| 64 | 1 | 250 | 3.50 | 240 (2) | 10 (0) | -2 |
| 128 | 0.1 | 250 | 5.20 | 228 (2) | 22 (1) | -3 |
| 128 | 0.5 | 250 | 4.31 | 232 (2) | 18 (1) | -3 |
| 128 | 1 | 250 | 3.48 | 239 (2) | 11 (0) | -2 |
| 128 | 2 | 250 | 3.78 | 238 (**3**) | 12 (1) | -4 |
| 256 | 1 | 250 | 3.52 | 239 (2) | 11 (0) | -2 |
| 512 | 1 | 250 | 3.50 | 239 (2) | 11 (0) | -2 |

### Maze B

| $N$ | $T$ | Runs | Mean passes at stop | Done flags (false) | Doomed flags (false) | $\Delta$ correct |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.1 | 125 | 19.52 | 51 (**2**) | 0 (0) | 0 |
| 32 | 0.5 | 125 | 19.52 | 51 (**2**) | 0 (0) | 0 |
| 32 | 1 | 125 | 19.52 | 51 (**2**) | 0 (0) | 0 |
| 32 | 2 | 125 | 19.52 | 51 (**2**) | 0 (0) | 0 |
| 64 | 1 | 125 | 38.50 | 51 (**2**) | 0 (0) | 0 |
| 128 | 0.1 | 125 | 76.46 | 51 (**2**) | 0 (0) | 0 |
| 128 | 0.5 | 125 | 76.46 | 51 (**2**) | 0 (0) | 0 |
| 128 | 1 | 125 | 76.46 | 51 (**2**) | 0 (0) | 0 |
| 128 | 2 | 125 | 76.46 | 51 (**2**) | 0 (0) | 0 |
| 256 | 1 | 125 | 152.38 | 51 (**2**) | 0 (0) | 0 |
| 512 | 1 | 125 | 304.23 | 51 (**2**) | 0 (0) | 0 |

### GSM8K B

| $N$ | $T$ | Runs | Mean passes at stop | Done flags (false) | Doomed flags (false) | $\Delta$ correct |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.1 | 128 | 54.20 | 16 (**6**) | 6 (1) | -3 |
| 64 | 0.3 | 128 | 56.12 | 13 (**2**) | 6 (1) | -2 |
| 64 | 1 | 128 | 58.79 | 7 (**2**) | 6 (**2**) | -3 |
| 128 | 0.1 | 128 | 109.14 | 14 (**3**) | 6 (1) | -2 |
| 256 | 0.1 | 128 | 218.06 | 14 (**3**) | 6 (1) | -2 |

### GSM8K C

| $N$ | $T$ | Runs | Mean passes at stop | Done flags (false) | Doomed flags (false) | $\Delta$ correct |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.1 | 64 | 55.44 | 3 (0) | 6 (0) | 0 |
| 64 | 0.3 | 64 | 55.75 | 4 (0) | 6 (**1**) | -1 |
| 64 | 1 | 64 | 56.94 | 2 (0) | 6 (0) | 0 |
| 128 | 0.1 | 64 | 110.20 | 4 (0) | 6 (0) | 0 |
| 256 | 0.1 | 64 | 220.72 | 3 (0) | 6 (0) | 0 |

</details>

<details>
<summary>Finalist log-loss on A and B</summary>

Cells show A cross-validation → B in nats, with equal run weights. Bold marks the routes chosen on A. Among the six chosen heads, the largest increase from A to B was 0.00527 nats for Sudoku $W$. On GSM8K C the selected heads scored 0.34924 ($W$) and 0.54486 ($F$) nats.

| Task | Head | Signals | Route A with PCA | Full-vector Route A | Route B | Combined with Route A | Combined with Route B |
|---|---|---:|---:|---:|---:|---:|---:|
| Sudoku | $W$ | 0.01673 → 0.02210 | 0.03955 → 0.04315 | 0.03924 → 0.04358 | 0.02274 → 0.02734 | **0.01652 → 0.02179** | 0.01676 → 0.02230 |
| Sudoku | $F$ | 0.05015 → 0.04554 | 0.06223 → 0.05588 | 0.07118 → 0.06857 | 0.06241 → 0.05958 | 0.05170 → 0.04483 | **0.04997 → 0.04550** |
| Maze | $W$ | **0.30719 → 0.26822** | 0.50654 → 0.34193 | 0.38584 → 0.32739 | 0.34666 → 0.26673 | 0.31119 → 0.26991 | 0.31260 → 0.26836 |
| Maze | $F$ | **0.31472 → 0.30348** | 0.46677 → 0.28032 | 0.34112 → 0.27826 | 0.33523 → 0.27568 | 0.31873 → 0.31099 | 0.31725 → 0.30256 |
| GSM8K | $W$ | 0.39966 → 0.40347 | 0.40442 → 0.42909 | 0.38587 → 0.41158 | 0.40261 → 0.40841 | **0.38501 → 0.38785** | 0.38736 → 0.38925 |
| GSM8K | $F$ | 0.64501 → 0.62704 | 0.66698 → 0.64458 | **0.61191 → 0.59912** | 0.66269 → 0.63265 | 0.63482 → 0.61685 | 0.62883 → 0.61345 |

</details>

[Test results and run counts](data/stage8/results.json) · [Job and output paths](AGENTS.md#thresholds-and-held-out-test)
