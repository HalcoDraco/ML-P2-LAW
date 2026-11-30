# Learned detection: summary

*A plain-language summary of the report (`learned_detection.ipynb`) and the plan (`PLAN.md`). Written 2026-11-30 after Phase 1, and updated the same evening after step 3b, Phase 2 and Phase 3.*

**Status:** all three phases are done, with step 3b.

**In short:**
- **Stopping:** a small classifier that reads all the per-pass signals stops runs sooner than the old one-signal thresholds, on all three tasks.
- **Your policy works on the two puzzle tasks:** "settled and right: stop" plus "settled and wrong: hand over". Within a few passes it stops the runs that will be right and flags almost every run that will end wrong.
  - Sudoku: 3 passes per puzzle (of 512); 99.1% of the answers given are right, against 96.2% at the last pass.
  - Maze: 15 passes per maze; 99.3% right, against 86.2%.
- **On GSM8K it helps little:** "right or wrong" is hard to see without the answer key.
- **One model per task works across $N$ and $T$**, as well as a model fitted at each setting, as long as its training settings surround the setting it is used at. Telling it $N$ and $T$ does not help.
- **Extrapolating to a lower $T$ breaks the logistic regression; boosted trees hold.** A fix found afterwards (clip the inputs, use temperature-free confidence) makes the logistic regression robust too on the puzzles. It still needs confirming on new data.
- **Which slots of a doomed run are wrong: partly on Sudoku, hardly on Maze.**
  - Sudoku: resetting the 21 cells the model ranks highest would hit about two thirds of a doomed puzzle's wrong cells.
  - Maze: the wrong cells are spread out; a reset that covers them needs about half the maze, close to a restart.

## 1. What was run, and why

**Why.** The two earlier studies used one signal and one threshold, and they hit two limits:
- **Stopping cost too many passes.** To stop every problem only once its correctness had settled, the threshold had to wait for the slowest few problems. Sudoku used 14 passes where an ideal stop needs 3, and GSM8K used 126 where it needs 7.
- **Wrong answers were hard to spot.** On Maze, one signal was right 88% of the time, against 86% for always saying "correct". On GSM8K: 70% against 58%.

The idea: classifiers that read many signals at once, and know the pass, should stop sooner and detect better. They give, at every pass, a probability that the problem has settled ($S$) and one that it ends wrong ($F$). These are the two numbers your policy needs.

**Data.**
- **Phase 1:** the problems of the earlier studies, split into two halves: A to fit, B to test. They were recorded again on sciCORE's A100s.

  | | GSM8K | Sudoku (hard) | Maze-Hard |
  |---|---|---|---|
  | Checkpoint | `gsm8k-ft50k` | `sudoku-hard` | `maze-hard` |
  | $N$, $T$ | 256, 0.1 | 512, 1 | 512, 1 |
  | Problems in A / B | 256 / 256 | 1,000 / 1,000 | 500 / 500 |
  | LAW's accuracy on B at the last pass | 57.8% | 96.2% | 86.2% |

- **Phase 2:** the same problems, a quarter of each half (GSM8K: half), recorded at a grid of $N$ and $T$:
  - Sudoku and Maze: $N$ = 32–512 at $T = 1$, and $T$ = 0.1, 0.5, 2 at $N$ = 32 and 128 (11 settings);
  - GSM8K: $N$ = 64–256 at $T = 0.1$, and $T$ = 0.3, 1 at $N = 64$ (5 settings).

**Labels**, at every pass, from the correctness of the argmax decode:
- **settled:** the correctness does not change again before the last pass;
- **ends wrong:** wrong at the last pass;
- **done:** settled and right; **doomed:** settled and wrong ("wrong and will not be corrected").

**Inputs:** about 30 numbers per pass, each computed only from the passes seen so far:
- confidence (entropy, the gap between the two most likely tokens);
- change since the previous pass;
- history (passes since the answer last changed, how many different answers lately);
- checks that need no answer key: on Sudoku and Maze, the rule violations of the decoded grid; on GSM8K, whether the program runs;
- problem size;
- the pass number, and in Phase 2 also $t$, $N$ and $T$.

**Models,** from simple to flexible: the old one-signal threshold (the baseline); a logistic regression whose weights change with the pass ("M2"), on one signal or on all inputs; a small tree; boosted trees ("M5").

**Phase 3:** in the runs that end wrong, every slot of the answer at every pass, labelled wrong or right. On Sudoku the reference is the unique solution; on Maze it is the correct grid nearest to the decoded one (any shortest path counts).

**Protocol.**
- **Phase 1:** every choice (hyperparameters, calibration, thresholds) was made on A, by cross-validation over problems. B was used once, at the end.
- **Phase 2:** each setting is left out in turn. The model is fitted on the A-problems of the other settings, its thresholds are chosen there, and it is tested on the B-problems of the setting left out.
  - Three families of settings: across $N$, across $T$ at a fixed $N$, and across both.
  - Two references at every setting: a model fitted at that setting itself (the "ceiling"), and Phase 1's model applied as it is (the "floor").

**The rules scored:**
1. **Stop on "settled"** at the threshold that stops 100% (or 95%) of the training problems only once they have settled.
2. **"Ends wrong" detector** at every pass, with its threshold chosen for accuracy or for F1.
3. **Give up** (the "doomed" branch) when $P(\text{doomed})$ passes a threshold that gives up at most 1% (or none) of the training runs that end correct.
4. **Stop and answer** (the "done" branch) when $P(\text{done})$ passes a threshold that stops at most 1% (or none) of the training runs on a wrong answer.
5. **Both branches at once:** each problem is stopped as done, given up as doomed, or run to the end.

$P(\text{doomed})$ and $P(\text{done})$ come from your two-model combinations:
- the product $P(S) \times P(F)$;
- your preferred chain rule $P(S) \times P(F \mid S = 1)$, with the second model fitted on the settled rows only;
- a 4-class model;
- an AND of two thresholds.

## 2. Does it test what you want?

| Your goal | What the experiment measures | Verdict |
|---|---|---|
| (a) The model is already correct, so further passes are unnecessary | The done rule: stop when $P(\text{done})$ is high; the stop counts as right only if the answer there is correct | Yes, directly (new since the first summary) |
| (b) The model is wrong, and further passes will not correct it | The give-up rule on $P(\text{doomed})$ | Yes, directly |
| Robust to $N$ and $T$ | Phase 2: each setting predicted by a model that never saw it | Yes |

What to keep in mind:
- **At every setting tested, "wrong for good" is the same as "will end wrong".** Of the runs that end wrong, all were wrong at every pass, on Sudoku and Maze at every $N$ and $T$; on GSM8K all but 0–3 per setting and half. So your two variants (two models combined, or one model) target the same label.
- **But at $T = 1$ GSM8K corrects late:** a third of the runs that are wrong halfway are right at the end. A doomed flag in mid-run is less reliable there.
- **The answer key is needed only to build the training labels.** At use time, every input is computed without it.
- **One flaw found and fixed:** Phase 1's AND rule had kept the most conservative pair of thresholds, by a sign error. Chosen again, it does about as well as the product.
- **The robust fix of Phase 2 was found after seeing the test results**, so its numbers are optimistic until confirmed on new data.

## 3. Best model, how well it works, and how to train it

### Best model
- **At one setting:** the logistic regression whose weights vary smoothly with the pass (M2). It is calibrated, best or close to best on most targets, and boosted trees overfit GSM8K.
- **Across settings:** the boosted trees (M5). They extrapolate flat, so an unfamiliar setting does not throw them off. M2 does as well inside the trained range, but fails at a $T$ below it. With temperature-free confidence features and inputs clipped to their training range (found afterwards), M2 matches M5 on the puzzles.
- **For your policy, use the chain rule** $P(S) \times P(F \mid S = 1)$ for doomed and $P(S) \times (1 - P(F \mid S = 1))$ for done.
  - It is at least as good as the product in the policy.
  - Its second model is better than the unconditioned $P(F)$ only where the run has truly settled; on runs that only look settled it is overconfident. Multiplying by $P(S)$ keeps it in check.

### How well it works

**Phase 1** (half B, best model):

| | GSM8K | Sudoku | Maze |
|---|---|---|---|
| **No-loss stop on "settled":** problems stopped only once settled | 256/256 | 1,000/1,000 | 500/500 |
| …its mean passes (old one-signal rule) | 97–181 of 256 (126) | 8.7 of 512 (14) | 43–60 of 512 (44) |
| **"Ends wrong" detector:** share of passes right; F1 | 69–70%; 0.68 | 99.9%; 0.99 | 98–99%; 0.97 |
| …always saying "correct" / the old rule | 57.8% / 70.5% | 96.2% / 99.9% | 86.2% / 87.8% |
| **Done, with no wrong stop allowed:** correct problems stopped, wrong stops, mean pass | 0–28 of 148 | all 962, none, 2.8 | all 431, none, 6.0 |
| **Give up (1% budget):** wrong runs caught, correct runs given up | 34/108, 5 | 38/38, 10 | 69/69, 4 |
| **Both branches at once** (chain rule, 1% each): mean passes | 214 of 256 | 3.0 of 512 | 15.5 of 512 |
| …answers given that are right (at the last pass) | 63.8% (57.8%) | 99.1% (96.2%) | 99.3% (86.2%) |
| …problems answered | 90.6% | 95.2% | 86.6% |

**Phase 2** (each setting left out in turn, across $N$ and $T$; boosted trees, chain rule, 1% each):
- **Sudoku:**
  - every run that ends correct is stopped as done;
  - every run that ends wrong is given up, along with 1% of the correct ones;
  - 100.0% of the answers given are right, against 94.3% at the last pass, using 5% of the passes.
- **Maze:** every correct run is stopped as done; 93 of 116 wrong runs are given up; 98.2% of the answers are right, against 91.6%.
- **GSM8K:** 59.2% right, against 56.7%.

### Robust to $N$ and $T$?
- **$N$: yes, on all three tasks.**
  - A model fitted with that $N$ left out is as good as one fitted at that $N$: the same log-loss and AUROC; its 95% stop rule stops 93–96% settled at the same cost.
  - Phase 1's model applied to another $N$ ranks well, but on GSM8K its probabilities are off: log-loss 1.06, against 0.55.
- **$T$: only between known temperatures, or with boosted trees.**
  - The logistic regression fails when the setting left out has a lower $T$ than all its training settings. On Maze at $T = 0.1$, its log-loss for "ends wrong" is 12.4, against 0.06 for a model fitted there.
  - The reason: at low $T$ the entropy hits the float floor and the change between passes is exactly zero. Its inputs then lie thousands of standard deviations outside what it was trained on.
  - Boosted trees do not fail (0.04), and neither does the logistic regression with the fix found afterwards (0.06).
  - When $T = 0.1$ is in training at another $N$, every model is fine there.
- **Giving the model $N$ and $T$ as inputs does not help** anywhere, and the choice of clock ($s$, $t$ or both) hardly matters.
- **The 95% stop rule transfers; the no-loss (100%) rule does not:** that one waits for the slowest training run.

### How it is trained (the recipe to reuse)
1. **Record** the LAW model, on problems with known answers, at the $N$ and $T$ you will use. To cover several settings, record a grid that surrounds them, the lowest $T$ above all. This study used 125–250 problems per setting in Phase 2. `scripts/record_trajectories.py` stores every per-pass signal.
2. **Label** every pass: settled, and ends wrong.
3. **Compute the inputs** at every pass, from the passes so far only (`features.py`). Across temperatures, prefer the temperature-free confidence.
4. **Pick the rows:** every pass up to 16, then 8 per doubling, plus the last. Every run weighs the same.
5. **Fit three models:** $P(\text{settled})$, $P(\text{ends wrong})$, and $P(\text{ends wrong} \mid \text{settled})$ on the settled rows only (`phase2.py`, scikit-learn):
   - boosted trees, with the number of trees chosen on folds;
   - or the spline logistic regression with inputs clipped to their training range;
   - folds over problems, never splitting one problem's runs across folds.
6. **Calibrate** on the out-of-fold predictions: isotonic regression, or Platt scaling when the rarer class has fewer than 100 runs.
7. **Choose the policy's thresholds** on the out-of-fold predictions (`rules.py`):
   - **done:** stop and answer when $P(S)(1 - P(F \mid S))$ reaches the smallest threshold with at most 1% of the training runs stopped on a wrong answer;
   - **doomed:** when $P(S)\,P(F \mid S)$ reaches the smallest threshold with at most 1% of the correct runs given up.
8. **Refit** on all the training problems, and apply the models while sampling.

**Watch out:**
- **Match the share of wrong answers.** On GSM8K, where A had 51% wrong and B 42%, the thresholds drifted.
- **The no-loss thresholds are unstable:** they are set by the slowest problem.
- **The fits are cheap:** all of Phase 2's 1,682 fits took about 50 minutes on 32 CPUs.
- **Where the data is:** this study's recordings and fitted models are on sciCORE (`experiments_pablo/learned_detection/data/`), not on your machine.

## 4. Phase 3: which slots of a doomed run are wrong

**Why:** your policy could reset, or re-temper, only the wrong slots of a run flagged as doomed.

**How it was measured.**
- A per-slot model was fitted on half A's wrong runs and tested on half B's doomed runs.
- It reads the slot's own confidence and change, its neighbourhood (Sudoku: the cell's row, column and box; Maze: its path neighbours), and the run's context.
- It was compared with checks that need no answer key: on Sudoku the cells of a row, column or box with a repeated or missing digit; on Maze the cells a violation points at.

| | Sudoku | Maze |
|---|---|---|
| Wrong slots in a doomed run | 21 of 51 blank cells | 20 of 256 non-wall cells |
| Model's ranking quality (PR-AUC; 1 = perfect, base rate in brackets) | 0.64 (0.41) | 0.38 (0.08) |
| Share of the error covered by resetting as many top-ranked slots as are wrong | 64% | 45% |
| Slots to reset to cover all the errors | 80% of the blanks | 49% of the cells |
| Best check without a model: F1 | 0.49 | 0.10 (precise, but finds 6%) |
| Across settings (each left out): ranking quality, mean | 0.63 | 0.25 |

**What it means:**
- **On Sudoku a partial reset could work:** the top-ranked cells are mostly the wrong ones. Whether LAW then repairs the grid can only be tested by running it.
- **On Maze, the signals do not localize the error;** a restart may be as good as a reset.
- **"Will this token change again?" is predictable,** even on GSM8K (ranking quality 0.80, where 6.5% of the tokens change again). A policy could freeze the tokens predicted to stay.

## 5. What next

- **A policy experiment, on the GPUs:** for the runs the give-up rule flags, compare restarting, resetting the top-ranked slots, or spiking the temperature, against simply running on. It needs new recordings with interventions, so new GPU jobs.
- **Confirm the robust configuration** of Phase 2 on new problems (another chunk, or a second seed).
- **For GSM8K:** a signal of correctness without the answer key is what is missing.
