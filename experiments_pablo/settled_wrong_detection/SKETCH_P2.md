# Settled and wrong detection, part 2: sketch

Retrain with new models and combinations, on more Sudoku and Maze problems. Same labels, folds for part 1's problems, pass grid, threshold search and test as part 1 ([SKETCH.md](SKETCH.md)); anything not listed here stays as there. Details for agents: [PLAN_P2.md](PLAN_P2.md).

## Changes

| Point | Part 1 | Part 2 |
|---|---|---|
| 1 | Route B's per-slot model reads the per-slot signals | Two versions: **B+s** (with them) and **B−s** (without). **Stage 11: B−s dropped** |
| 2 | Per-slot loss: log-loss | Focal loss or log-loss, compared at stage 11: **log-loss** |
| 3 | One-signal baseline chosen per setting | Also one chosen for all settings |
| 4 | Pools: mean and max (signals: mean and the worst slot) | Mean, max and min everywhere |
| 5 | Top-1 surprisal | No change. Top-2 surprisal ranks rows like the log-gap already in, so it is left out |
| 6 | Each head reads one pass | Also a **Recurrent** version |
| 7 | Plain training | **Imbalance-aware** option: focal loss, off or on |
| 8 | Fixed grids, chosen at their simple edge | New stage, **complexity**: a few options per model |
| 9 | Heads $W$, $F$; AND and product | Also the **chain** rule and a **3-case** head |
| Data | Sudoku 250 + 250 problems, Maze 125 + 125 | 4×: 1,000 + 1,000 and 500 + 500 |

## Heads

At each pass $s$, from $x_s$:
- $W$: wrong now. $F$: ends wrong. As in part 1.
- **$F \mid W$**: ends wrong, given wrong now, $p(F{=}1 \mid x_s, W{=}1)$. Fitted only on the rows with $W = 1$.
- **3 cases**: one head with three classes: right now ($W = 0$), wrong now and ends wrong ($W = 1$, $F = 1$), wrong now and ends right ($W = 1$, $F = 0$).

## Decisions

Four ways. Each head comes from its own best model, as in part 1.

| Way | Done | Doomed |
|---|---|---|
| AND | $p(W) < \tau_1$ | $p(W) > \tau_2$ and $p(F) > \tau_3$ |
| Product (part 1) | $p(W) < \tau_W$ | $p(W)\,p(F) > \theta$ |
| Chain | $p(W) < \tau_W$ | $p(W)\,p(F \mid W{=}1) > \theta$ |
| 3 cases | $p(\text{right now}) > 1 - \tau_W$ | $p(\text{wrong now, ends wrong}) > \theta$ |

- AND until 2026-12-12: part 1's rule, $p(W) < \tau_W$ and $\min\{p(W), p(F)\} > 1 - \tau_D$, one doomed cutoff ($\tau_2 = \tau_3$). Stage 15's cutoffs and the reset and heads reports keep it; the decisions report re-chose AND's three cutoffs on A on 2026-12-12.
- Cutoffs: part 1's search on A (most passes saved, ≤ 1% false positives of each kind in every setting).
- 3 cases: argmax is shown beside, as a reference only. It ignores the 1% limit: on A with part 1's heads, 4.5–17.9% false done and 3.9–21.1% false doomed.
- Reference: part 1's chosen heads and AND rule, as frozen in part 1.

## Models

### Inputs: pooled over the generated slots with mean, max and min
- **Signals:** part 1's 8 per-slot signals, each pooled 3 ways (this adds the best slot), plus part 1's quantiles, fractions, history and clock: 42 inputs (part 1: 33).
- **Route A:** $\mathrm{LN}(h^{(k)\ell})$ pooled over slots, then over layers, each with mean, max and min: 9 vectors of length $d$ per pass (part 1: 4).
- **Route B:** the per-slot model, shared by all slots:
  - $\tilde h^\ell$ as in part 1, $\ln s$, $t_s$, $\ln N$, $\ln T$, and in B+s the 8 per-slot signals → 4 logits (change within 1, 4, 16 passes, ever).
  - Signals as $\ln(x + 10^{-12})$ (margin: $\ln(1 - \text{margin} + 10^{-12})$; token change as is), then standardized. Raw, they span 8 orders of magnitude.
  - Both losses are fitted at stage 11: focal loss ($\gamma = 2$, $\alpha = 0.25$) and part 1's log-loss. You see their held-out results and choose one. **Stage 11: log-loss**, and B+s only.
  - Mean, max and min over slots of the 4 logits: 12 features per pass (part 1: 8).
  - Trained on part 1's sample of $h^{(k)}$ (A0 only), as in part 1.

### Routes: 10 per head (13 until stage 11)

| Route | Model | Reads, with $\ln s$, $t_s$, $\ln N$, $\ln T$ |
|---|---|---|
| Signals | boosted tree | the pooled signals |
| Route A, PCA | logistic | a PCA of each of the 9 vectors |
| Route A, full | logistic | the 9 vectors |
| Route B+s | logistic | its 12 features |
| Combined A, Combined B+s | boosted tree | the pooled signals, and that route's logits for $W$, $F$, $F \mid W$ |
| Recurrent, on each of Signals, Route A (×2) and Route B+s | GRU, 4 or 8 units | that route's logits for $W$, $F$, $F \mid W$, pass after pass |

- Logits read by Combined or Recurrent are out of fold on A, as in part 1's Combined.
- No Recurrent on Combined: it would need three nested hold-outs out of 5 folds.
- Every route fits all 4 heads.
- Boosted trees: LightGBM, on and off alike, so that the option compares losses, not libraries.

### Option, crossed with every route and head
- **Imbalance-aware:** off (log-loss) or on (focal loss, $\gamma = 2$, no class weights).
- Focal outputs are under-confident: a true 1% comes out as 15%. They are mapped back to probabilities in closed form, $q_k \propto 1/|h'(p_k)|$ with $h(p) = -(1-p)^\gamma \ln p$, before anything uses them.
- So log-loss stays the criterion for every configuration.

### Complexity
A few options per model. Each configuration keeps the simplest within one standard error of its best CV loss (part 1's rule).

| Model | Options |
|---|---|
| Boosted tree | 2 or 4 leaves × ≥ 400 or 1,600 rows per leaf × L2 1 or 10; 25–400 trees |
| Route A, PCA | 3 or 5 components per vector × $C$ = 0.01, 0.1, 1 |
| Route A, full | $C$ = $10^{-5}$, $10^{-4}$, $10^{-3}$, $10^{-2}$ |
| Route B | $C$ = 0.01, 0.1, 1 |
| Recurrent | 4 or 8 units × weight decay $10^{-3}$, $10^{-2}$ |
| Per-slot model | early stopping, and a weight decay of $10^{-4}$, 0.1, 1 or 10, chosen in each fit on its early-stopping problems (stage 11) |

### Count

| | Part 1 | Part 2 |
|---|---:|---:|
| Per-slot models | 18 | 18 kept (B+s, log-loss), of 72 + 18 fitted |
| Routes per head | 6 | 10 |
| Imbalance-aware | – | off, on |
| Heads | 2 | 4 |
| **Configurations, 3 tasks** | 36 | **240** |
| Complexity options per configuration | 1–32 | 3–40 |
| Decision ways per task | 2 | 4 |
| One-signal baselines | 1 | 2 |
| Problems ending wrong at the base setting in A, Sudoku / Maze | 11 / 16 | 41 / 66 |

## Choosing on A
- Complexity first, then the best configuration per head by CV log-loss (part 1's rule), then each way's cutoffs.
- B and C are scored once, at the end, and change no choice.

## One-signal baselines
- **Per setting:** part 1's form, refit on the larger A.
- **For all settings:** one done signal and one doomed signal per task, with constant thresholds, chosen on A with ≤ 1% false positives in every setting, like the heads' cutoffs.
- The report compares the four ways with both.

## Data
- **Part 1's 69 recordings, replayed once.** Route A's vectors and Route B's features exist only while sampling, so points 1 and 4 need this replay. It must match part 1's recordings exactly.
- **132 new recordings:** Sudoku and Maze chunks A1–A3 and B1–B3, at part 1's 11 settings, seeds 100 + k and 200 + k. They record everything in one pass, with no sample of $h^{(k)}$ and no replay.
- **Problems ending wrong at the base setting:** A grows from 11 to 41 (Sudoku) and from 16 to 66 (Maze), B from 11 to 38 and from 12 to 69 (counted on the earlier recordings of these chunks).
- **Folds:** part 1's problems keep theirs; the new problems of A get 5 folds, stratified by $F$ at the base setting.

## Stages

| Stage | What | Where | Rough cost |
|---|---|---|---|
| 9 | Review of this sketch, your decisions | here | – |
| 10 | Code and CPU tests | login node | – |
| 11 | Per-slot models: B+s and B−s, both losses; log-loss and B+s kept, B+s refit with weight decay | A100, 13 + 11 min | 0.40 GPU-h, done |
| 12 | Recordings: the 69 replayed, 132 new | A100 on `sga03`, ≈ 3–3.5 h | ≈ 3.2 GPU-h (new: 1–1.5), 55 CPU-h |
| 13 | Complexity: every configuration over its options | CPU | 160–240 CPU-h with 14 |
| 14 | Fits on A: the best configuration per head, refit on all of A | CPU | |
| 15 | Cutoffs on A: 4 ways, 2 baselines | CPU | < 1 CPU-h |
| 16 | Test once on B and C, reports | CPU | < 2 CPU-h |
| | **Total** | | **≈ 3.6 GPU-h, 210–300 CPU-h, ≈ 1.2 CHF** |
