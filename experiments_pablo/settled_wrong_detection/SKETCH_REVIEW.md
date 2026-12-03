# Review of SKETCH.md

Review of `SKETCH.md` as of commit `e69a745` ("corrected sketch"), done 2026-12-03 at Pablo's request and checked against his goals in [AGENTS.md](AGENTS.md). The evidence comes from offline CPU computations on the old held-out halves (§5); no GPU was used. **Pablo's decisions are pending**: fill in the Decision column as he answers, and change `SKETCH.md` only as he decides.

Notation: $s$ is the pass, $N$ the number of passes, and $a_s$ the correctness of the argmax decode at pass $s$. $W_s = 1 - a_s$ (wrong now), $F = 1 - a_N$ (ends wrong). $S_{\text{tok}}$ and $S_{\text{corr}}$ are as in the sketch and `../learned_detection/`.

## 1. Summary

| ID | Sketch section | Problem | Fix proposed | Decision |
|---|---|---|---|---|
| R1 | Targets, stop rule | $S_{\text{tok}}$ asks whether the answer will still change, not whether it is already correct (goal 1.1). The risk cell is wider than the loss | Add $W$; stop on $p(W{=}1, F{=}0 \mid x)$, the exact loss | pending |
| R2 | Three ways | "$p(F \mid S{=}1, x)$ decides" contradicts the act rule. $S$ is never observed | Act on the marginal $p(F{=}1 \mid x)$, or $p(W{=}1 \mid x)$ | pending |
| R3 | Training without leaks | $\tau$ and $\tau_F$ are "chosen by log-loss", which cannot choose a threshold | Run-level budgets, on simulated stops | pending |
| R4 | (not in the sketch) | No row selection or weights: long runs and late, settled rows dominate | Equal weight per run and setting; log-spaced passes | pending |
| R5 | Overfitting | The filter on the gap between training and held-out loss (20%) can discard the best configuration | Drop it; keep the one-SE rule | pending |
| R6 | Route B, step 2 | The max over slots is not $P(S_{\text{tok}}{=}0)$ for probabilities | Add $\sum_\ell \ln(1 - p_\ell)$ | pending |
| R7 | Route B | Learns token changes only: weak for $F$, blind to wrong slots (goal 3) | Treat it as an $S$ feature; goal 3 needs per-slot labels | pending |
| R8 | Route B, storage | Per-slot $h$ on a subsample, but step 3 needs its features on every scored row | Store $h$ for all scored rows, or apply the heads online in a re-run | pending |
| R9 | Generalization levels | No level tests the end use (a handful of runs); level 3 compares unequal protocols; runs on training problems may differ | Learning curve, one protocol for all; a train-vs-test check | pending |
| R10 | Test | Half B is not fresh | Fresh problems for the final test | pending |
| m1–m4 | | Minor (§3) | | pending |

## 2. Problems

### R1. The target $S_{\text{tok}}$ does not express goal 1.1

**Sketch:** "Stopping at pass $s$ can lose accuracy only when $S = 0$ and $F = 0$: stop when $p(S{=}0, F{=}0 \mid x_s) < \tau$", with $S = S_{\text{tok}}$.

**Problem.** The statement is true, but $S = 0, F = 0$ is a necessary condition for a loss, not the loss itself. Stopping at $s$ loses accuracy exactly when $W_s = 1$ and $F = 0$, and gains when $W_s = 0$ and $F = 1$. The three risk cells are nested:

$$\{W{=}1, F{=}0\} \subseteq \{S_{\text{corr}}{=}0, F{=}0\} \subseteq \{S_{\text{tok}}{=}0, F{=}0\}.$$

The rows in the difference are right now. Goal 1.1 ("already correct") says stop there; the sketch's rule waits until every top-1 token has frozen.

**Evidence.** Ideal detectors stop each run at its first pass outside the risk cell, so they lose no accuracy; runs that end wrong stop at pass 1 in all three. Mean passes per run:

| Risk cell | GSM8K ($N = 256$, $T = 0.1$) | Sudoku ($512$, $1$) | Maze ($512$, $1$) |
|---|---|---|---|
| $\{S_{\text{tok}}{=}0, F{=}0\}$ (the sketch) | 14.8 | 3.1 | 10.4 |
| $\{S_{\text{corr}}{=}0, F{=}0\}$ | 7.5 | 3.1 | 10.1 |
| $\{W{=}1, F{=}0\}$ (the loss) | **6.7** | 3.1 | **6.4** |

- **GSM8K:** tokens keep changing after the correctness has settled. For the runs that end right, the tokens freeze at a median pass of 9 (mean 26.4, 90th percentile 75); the correctness settles at 7 (mean 13.0, 90th percentile 23). The program's slots alone (before the first EOS) give the same, 26.2: the tail after EOS is not the cause.
- **Maze:** the correctness oscillates in some runs. The first correct pass has a mean of 7.2; the settling pass, 11.6.
- **Sudoku:** no difference, since every slot is scored and the solution is unique.

**Fix.** Add the label $W_s$, wrong now. The answer key labels it, as it does $F$. The cells of $(W, F)$ match Pablo's goals one to one:

| | $F = 0$ (ends right) | $F = 1$ (ends wrong) |
|---|---|---|
| $W = 0$ (right now) | stop, keep (1.1) | stop, keep (1.1; it saves an answer that would be overwritten) |
| $W = 1$ (wrong now) | continue: the only loss | stop, act (1.2, goal 2) |

- **Rules:** stop when $p(W{=}1, F{=}0 \mid x_s) < \tau$. On a stop, act when $p(W{=}1 \mid x_s) > \tau_F$.
- **Unchanged:** the routes and the protocol of the sketch, with $W$ in the place of $S$.
- **The three ways:** the cell $(W{=}0, F{=}1)$ is nearly empty (§4), as $(S_{\text{corr}}{=}0, F{=}1)$ was. That does not hurt the rule, which needs only the loss cell. It does mislead the product way: $W$ and $F$ share their uncertainty ($W = 0$ almost implies $F = 0$), so $p(W \mid x)\,p(F \mid x)$ overstates the loss cell, and stops late. Use the joint model or the chain rule.
- **Not the accuracy criterion of before 2026-11-24.** Pablo left that criterion because a rule could keep the net accuracy while it stopped runs whose correctness still alternated: gains hid losses. $(W, F)$ counts each run's loss on its own, so gains cannot hide losses.
- **$S_{\text{tok}}$ can stay as an extra target.** Its labels need no answer key, and it separates the runs frozen on a wrong answer from those that loop (§4).

**Caveat.** These are ideal detectors. Whether $W$ is as learnable as $S_{\text{tok}}$ from task-agnostic inputs is for the study to measure: fit both, and compare their stopping curves.

### R2. The act decision uses $p(F \mid S{=}1, x)$

**Sketch:** "On a stop, act when $p(F{=}1 \mid x_s) > \tau_F$", and later "$p(F \mid S{=}1, x)$ decides between keeping and acting on settled runs."

**Problem.** $S$ concerns the passes still to come, so it is never observed while sampling, and a run cannot be known to be settled. On runs that only look settled, $p(F \mid S{=}1, x)$ is overconfident. Step 3b of `learned_detection` found this: conditioning on $S$ helped only on truly settled rows, not on the rows a settle detector flagged (`../learned_detection/SUMMARY.md` §3).

**Fix.** Act on the marginal, $p(F{=}1 \mid x) = \sum_{S} p(S \mid x)\, p(F{=}1 \mid S, x)$, as the first sentence says, and delete the second. With R1, act on $p(W{=}1 \mid x)$: that keeps an answer that is right now even in a run that would end wrong. Such runs are rare: of the runs that end wrong, 6 of 235 GSM8K runs were right at some pass, 0 of 74 Sudoku runs and 1 of 137 Maze runs.

### R3. $\tau$ and $\tau_F$ have no criterion

**Sketch:** "Chosen by cross-validation on A (log-loss): … $\tau$ and $\tau_F$ (on the out-of-fold predictions)."

**Problem.**
- The log-loss does not depend on a threshold, so it cannot choose one.
- The rule stops at the first pass where the risk falls below $\tau$, so every pass is one more chance of a wrong stop. The share of runs stopped wrongly is therefore larger than the share of rows misjudged.
- What acting gains is unknown until the intervention runs exist (the sketch says so), so only a budget can set $\tau_F$ now.

**Fix.** Choose both on the out-of-fold predictions of A, by simulating the rule over whole runs:
- $\tau$: the fewest mean passes that lose at most $\varepsilon$ of the runs that end right;
- $\tau_F$: act on at most $\delta$ of the stopped runs whose answer is right.

$\varepsilon$ and $\delta$ are Pablo's budgets (for example 0 or 1%).

### R4. Which rows, and how weighted

**Problem.** The sketch pools the settings ($N$ = 32–512) but does not say which rows enter the fits and the log-loss. A run gives $N$ rows, so without weights:
- a run at $N = 512$ counts 16 times as much as one at $N = 32$;
- the late passes, nearly all settled, dominate both the fits and the log-loss that chooses between configurations.

**Evidence.** Shares of the rows in each $(S_{\text{tok}}, F)$ cell, over passes 1 to $N$, with each run weighted equally (§5):

| Cell | GSM8K | Sudoku | Maze |
|---|---|---|---|
| settled, ends right | 48.7% | 95.9% | 84.5% |
| settled, ends wrong | 35.5% | 0.1% | 10.8% |
| moving, ends wrong | 10.4% | 3.6% | 2.9% |
| **moving, ends right (the risk cell)** | **5.4%** | **0.4%** | **1.8%** |

**Fix.**
- **Weights:** each run counts the same, and so does each setting.
- **Passes:** log-spaced, as in `learned_detection` (every pass up to 16, then 8 per doubling, plus the last).
- **Choice:** choose the route and the way by the stopping curve on the out-of-fold predictions, which is the decision itself, or at least report the log-loss by bin of passes.

### R5. The filter on the gap between training and held-out loss

**Sketch:** "Discard a config whose held-out loss is more than 20% above its training loss."

**Problem.**
- **It depends on scale.** When the losses are near 0 (Sudoku), any tiny absolute gap exceeds 20%. When they are large (GSM8K's $F$), 20% is a large gap.
- **Flexible models always have a gap.** Boosted trees and Route B fit their training folds closely by design.
- **So it can discard the configuration with the best held-out loss.** The held-out loss already measures generalization, and the one-SE rule already prefers simple configurations.

**Fix.** Drop the filter, and log the gap as a diagnostic only.

### R6. Route B pools with the max over slots

**Sketch:** "Mean and max over slots of the 4 logits … (The max of 'ever' is the per-slot form of $S_{\text{tok}}$.)"

**Problem.**
- **For the labels the statement holds:** $1 - S_{\text{tok}} = \max_\ell e_\ell$, where $e_\ell$ says that slot $\ell$ changes again.
- **For predicted probabilities $p_\ell$ it does not.** Assuming independence, $P(\text{some slot changes}) = 1 - \prod_\ell (1 - p_\ell) \ge \max_\ell p_\ell$, and there are 89–400 slots.
- **The mean and the max cannot rebuild the product.** The number of slots differs between tasks and, on GSM8K, between problems.

**Fix.** Add the noisy-OR feature $\sum_\ell \ln(1 - p_\ell)$ (the log-probability that no slot changes, under independence) for each horizon.

### R7. Route B is a model of $S$, not of $F$; goal 3 is not covered

**Problem.**
- **Weak for $F$.** The per-slot head learns token changes only. In settled rows all its labels are 0, whether the run is right or wrong, so nothing teaches it to separate settled-right from settled-wrong. Settled-wrong rows are 35.5% of GSM8K's rows and 10.8% of Maze's (R4). Route B can see $F$ only through instability.
- **Blind to wrong slots (goal 3).** In a run frozen on a wrong answer, the wrong slots never change, so "changes again" cannot find them. Goal 3 needs a per-slot label, "wrong now". It exists only where the answer has a per-slot reference: Sudoku's unique solution, or Maze's nearest correct grid (as in `learned_detection` Phase 3). GSM8K has none. The sketch has no model for goal 3.

**Fix.** Treat Route B as a source of $S$ features. For goal 3, when Pablo wants it, add a per-slot "wrong" head on Sudoku and Maze; it needs task-specific labels.

### R8. Route B needs its features on every scored row

**Sketch:** "Route B keeps a subsample of passes and problems."

**Problem.** The per-slot head can train on a subsample. Its step 3, however, needs the 8 features at every row it scores: out of fold on A, and on B. The stopping curve also needs every route at the same candidate stop passes.

**Fix.** Either of:
- store per-slot $h^{(k)}$ for every scored row, on one pass grid shared by all routes;
- record twice. The subsample trains the heads (one per fold, plus one on all of A), then a re-run applies them online. A re-run with the same machine, seed and batch size reproduces the run; check that it is bit-identical first.

### R9. The generalization levels do not test the end use

**Problems.**
- **(a) Training size.** The end use fits on "a handful of runs" of a new task, but no level varies how much training data there is. The winner with 250–1,000 problems per task (trees, Route B) may lose with 20–50.
- **(b) Unequal protocols.** Level 3 applies the signals model as it is (zero-shot) but refits the hidden routes on each checkpoint.
- **(c) Runs on training problems may differ.** LAW was trained on these problems, so it may solve them more reliably and settle sooner. On Maze's 1,000 training mazes it may make almost no mistakes, which would leave few wrong runs to fit $F$.

**Fix.**
- A learning curve: fit on $n$ = 16, 32, 64 and 128 problems of half A of the held-out checkpoints (and of the left-out task, for the signals), then test on B. Use the same protocol for every route: refit each, and add zero-shot where it is possible.
- For (c), one check: fit on training problems, test on validation problems.

### R10. Half B is not fresh

**Problem.** The B halves were the test set of `settle_detection`, `wrong_detection` and `learned_detection` (Phases 1–3 and step 3b). Some of the sketch's choices come from looking at B:
- the boosted trees M5 for the signals (Phase 2);
- the untempered entropy, from Phase 2's post-hoc "robust" fix, which was found after seeing the test results (`../learned_detection/SUMMARY.md` §2).

**Fix.** A fresh final test:
- **GSM8K:** 403 B problems were never recorded (`splits.json`: B = 659 problems, 256 recorded).
- **Sudoku and Maze:** every validation puzzle (2,000) and maze (1,000) was recorded. New ones can come from the lab's generator with another data seed: the same distribution, and not in training.
- Otherwise keep B, and report it as seen.

## 3. Minor

- **m1. Folds are "stratified on $F$",** but $F$ belongs to a run (a problem at one setting), and a problem needs one stratum. Use $F$ at the base setting, or the problem's share of settings that end wrong.
- **m2. "Normalize entropy by $\ln|V|$."** A slot torn between two tokens has $H = \ln 2$ on every task. $H/\ln|V|$ makes it 0.064 (GSM8K), 0.279 (Sudoku) and 0.387 (Maze). Within a task the division is a constant and changes nothing. Across tasks (level 2) nats compare better, so keep nats.
- **m3. Route A's PCA is unsupervised.** Its 5 components per vector capture variance, not $S$ or $F$. If Route A loses, it will not be known whether the hidden states lack the signal or the PCA dropped it. An option is an L2 logistic regression on the four pooled vectors directly ($4d \le 3072$ inputs). Otherwise accept Route A as a cheap baseline.
- **m4. "A run that ends wrong has $S_{\text{corr}} = 1$ at every pass"** holds nearly, not always: 97.4% (GSM8K), 100% (Sudoku) and 99.3% (Maze) of the runs that end wrong are wrong at every pass (§5). The conclusion, dropping $S_{\text{corr}}$, still holds.

## 4. Checked and fine

- **The loss condition:** a loss happens only when $S_{\text{tok}} = 0$ and $F = 0$ (for the argmax decode).
- **"Wrong runs can loop":** confirmed.
  - Sudoku's wrong runs never freeze: 97% still change after pass $N/2$, and their median freezing pass is $N$.
  - Maze's mostly freeze early (median pass 3; 21% still change after $N/2$).
  - GSM8K is in between (median pass 19; 16%).
- **The three ways:** their assumptions are stated correctly, each gives the four cells, and they are compared on the same rows.
- **The protocol against leaks:**
  - folds of whole problems, kept across settings and stages;
  - standardization and PCAs fitted inside the folds;
  - stacked features out of fold;
  - early stopping on held-out problems;
  - B used once (but see R10).
- **The architecture:** $K$ = 8, 8, 12 and $d$ = 512, 256, 768 match [NOTATION.md](../../NOTATION.md) §2.

## 5. How the numbers were computed

- **Recordings:** `experiments_pablo/learned_detection/old/settle_detection/data/`, made on the RTX 2060 (Pablo's machine). Both halves, all 8 chunks per task, argmax decode:
  - GSM8K: 512 runs at $N = 256$, $T = 0.1$;
  - Sudoku: 2,000 runs at $N = 512$, $T = 1$;
  - Maze: 1,000 runs at $N = 512$, $T = 1$.
- **The study itself will record on sciCORE's A100s,** whose runs differ in detail (one machine per comparison), so expect the same picture, not the same numbers.
- **Per run** (arrays of `metrics.npz`):
  - $s_{\text{corr}}$: the first pass from which `correct_argmax` keeps its value at $N$;
  - $s_{\text{tok}}$: the first pass from which `top1_id` equals its value at $N$ in every generated slot (`gen_mask`). For GSM8K it is also computed over the program's slots, before the first EOS or `[PAD]` of the final decode;
  - $s_{\text{ok}}$: the first correct pass.
- **Ideal stops:** a run that ends wrong stops at pass 1. A run that ends right stops at $s_{\text{ok}}$ for $(W, F)$, at $s_{\text{corr}}$, or at $s_{\text{tok}}$.
- **Cell shares:** over every pass $1, \dots, N$ of a run, with each run weighted equally.
- The script was a one-off and was not kept; these definitions are enough to recompute every number.
