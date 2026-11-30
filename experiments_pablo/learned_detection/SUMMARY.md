# Learned detection: summary

*A plain-language summary of the report (`learned_detection.ipynb`) and the plan (`PLAN.md`), written 2026-11-30.*

**Status:** Phase 1 is done. Phase 2's recordings exist on sciCORE but have not been analysed. Phase 3 has not started.

**In short:**
- **Stopping:** a small classifier that reads all the per-pass signals stops runs sooner than the old one-signal thresholds, on all three tasks.
- **Wrong for good:** it catches these runs on Sudoku and Maze, but only a third of them on GSM8K.
- **Scope:** everything was tested at one $N$ and $T$ per task, so robustness to $N$ and $T$ is unknown.

## 1. What was run, and why

**Why.** The two earlier studies used one signal and one threshold, and they hit two limits:
- **Stopping cost too many passes.** To stop every problem only once its correctness had settled, the threshold had to wait for the slowest few problems. Sudoku used 14 passes where an ideal stop needs 3, and GSM8K used 126 where it needs 7.
- **Wrong answers were hard to spot.** One signal barely told which runs end wrong. On Maze it was right 88% of the time, against 86% for always saying "correct". On GSM8K it was right 70% of the time, against 58%.

The idea: a classifier that reads many signals at once, and knows the pass, should stop sooner and detect better. It also adds your final target: wrong and will not be corrected.

**Data.** The problems of the earlier studies, split into two halves: A to fit, B to test. They were recorded again on sciCORE's A100s.

| | GSM8K | Sudoku (hard) | Maze-Hard |
|---|---|---|---|
| Checkpoint | `gsm8k-ft50k` | `sudoku-hard` | `maze-hard` |
| $N$, $T$ | 256, 0.1 | 512, 1 | 512, 1 |
| Problems in A / B | 256 / 256 | 1,000 / 1,000 | 500 / 500 |
| LAW's accuracy on B at the last pass | 57.8% | 96.2% | 86.2% |

**Labels**, at every pass, from the correctness of the argmax decode:
- **settled:** the correctness does not change again before the last pass;
- **ends wrong:** wrong at the last pass;
- **wrong for good:** settled and wrong now, so wrong at every later pass (your "wrong and will not be corrected").

**Inputs:** about 30 numbers per pass, each computed only from the passes seen so far:
- confidence: entropy, and the gap between the two most likely tokens;
- change since the previous pass;
- history: passes since the answer last changed, and how many different answers there were lately;
- checks that need no answer key: on Sudoku and Maze, the rule violations of the decoded grid; on GSM8K, whether the program runs, fails or returns nothing;
- problem size;
- the pass number.

**Models,** from simple to flexible:
- the old one-signal threshold (the baseline);
- a logistic regression whose weights change with the pass, on one signal or on all inputs;
- a tree of depth 2–3;
- boosted trees.

**Protocol:** every choice (hyperparameters, calibration, thresholds) was made on A, by cross-validation over problems. B was used once, at the end.

**Three uses, scored on B:**
1. **Stop rule:** stop when $P(\text{settled})$ passes a threshold. The threshold was chosen on A to stop 100% (or 95%) of the problems only once they had settled, at the fewest passes.
2. **Wrong detector:** at every pass, flag the runs that will end wrong.
3. **Give-up rule:** give up when the score for "wrong for good" passes a threshold. The threshold was chosen on A to give up at most 1% (or none) of the runs that end correct. As you asked, the score came either from two models combined (settled and ends wrong, joined by an AND or a product) or from one model of "wrong for good".

**Phases:**

| Phase | Question | Status |
|---|---|---|
| 1 | All of the above, at one $N$ and $T$ per task | Done |
| 2 | One model across $N$, across $T$, and across both, tested on a setting left out | Recorded (56 runs on sciCORE), not analysed |
| 3 | Which tokens are wrong (for example, which Sudoku cells) | Not started |

## 2. Does it test what you want?

| Your goal | What the experiment measures | Verdict |
|---|---|---|
| (a) The model is already correct, so further passes are unnecessary | The stop rule on "settled": from this pass on, the outcome will not change | Yes, for saving passes |
| (b) The model is wrong, and further passes will not correct it | "Wrong for good", as a give-up rule | Yes, directly |

What to keep in mind:
- **(a) detects "nothing will change", not "correct".**
  - Runs that are wrong for good count as settled too. Stopping on "settled" loses no accuracy, but it says nothing about whether the answer is right.
  - To know that, combine it with the ends-wrong model: $P(\text{settled}) \times (1 - P(\text{ends wrong}))$. This combination was not scored on its own.
  - A run that is correct now but overwritten later counts as not settled, so the rule keeps going there. This is rare: at most 0.4% of the passes with a correct answer.
- **At these settings, (b) is the same as "will end wrong".**
  - LAW almost never destroys a correct answer here. Of the runs that end wrong, 235/239 (GSM8K), 79/79 (Sudoku) and 134/135 (Maze) were wrong at every pass, so they were never correct.
  - Wrong answers, by contrast, are fixed often, but early. Nearly every run that ends correct on GSM8K and Sudoku, and over 40% on Maze, is wrong at pass 1 and becomes correct within the first few passes.
  - So a run that ends wrong is wrong for good from pass 1, and your two variants, two models combined or one model, target the same label.
  - The converse does not hold: knowing that a run ends correct does not tell you whether it is correct now. Early in the run it is often still wrong. This is the hard part.
  - Whether correct answers get destroyed at other $N$ and $T$ is unknown.
- **Only one setting per task was tested.** The test problems are held out, but they come from the same dataset and checkpoint. Other $N$, $T$ and checkpoints are untested.
- **The answer key is needed only to build the training labels.** At use time, every input is computed without it.

## 3. Best model, how well it works, and how to train it

### Best model
- **A logistic regression on all inputs, whose weights vary smoothly with the pass** (M2 in the report).
  - It is the best, or close to it, on most targets and tasks.
  - Its probabilities are calibrated. The give-up rule needs that, because it multiplies two probabilities.
- **For (b), use two models and multiply them:** $P(\text{settled}) \times P(\text{ends wrong})$.
  - This product caught the most wrong runs within the budget, on every task.
  - A single logistic model of "wrong for good" did worse. On Maze it caught 23 of 69 runs, against 69 of 69 for the product. At these settings, that label equals "ends wrong" at every pass, so it teaches the model nothing about timing.
- **Inputs:** use all of them, computed over the answer's cells (GSM8K's program, Sudoku's blank cells, Maze's open cells).
  - The checks that need no answer key matter most.
  - On GSM8K, the question and program lengths and the history come next.
  - The change since the previous pass adds little.
- **The alternatives:**
  - Boosted trees overfit GSM8K: they learned to recognize individual problems (by their question length) instead of reading the signals.
  - Interactions between inputs, and monotone constraints, added little or nothing.
  - A depth-3 tree is too coarse.
  - **One exception:** for the strict no-loss stop on GSM8K and Maze, boosted trees stopped sooner on B: 97 and 43 passes, against 181 and 60. That number is set by the one or two slowest problems, and it jumped between variants of the fit. I would not choose a model by it.

### How well it works (half B, best model)

| | GSM8K | Sudoku | Maze |
|---|---|---|---|
| **(a) No-loss stop:** problems stopped only once settled | 256/256 | 1,000/1,000 | 500/500 |
| …its mean passes | 181 of 256 | 8.7 of 512 | 60 of 512 |
| …the old one-signal rule | 254/256, 126 passes | 995/1,000, 14 passes | 497/500, 44 passes |
| …ideal stop (each problem when it settles) | 7.3 passes | 2.8 passes | 9.1 passes |
| **(a) 95% stop** (up to 5% stop early): mean passes, accuracy lost | 21, 2.3 points | 2.7, 4.6 points | 5.2, 1.4 points |
| **Ends-wrong detector:** share of passes classified right | 69–70% | 99.9% | 98–99% |
| …always saying "correct" / the old rule | 57.8% / 70.5% | 96.2% / 99.9% | 86.2% / 87.8% |
| **(b) Give up** (1% budget): wrong runs caught | 34/108 | 38/38, median pass 7 | 69/69, median pass 5 |
| …correct runs given up by mistake | 5/148 | 10/962 | 4/431 |

- **The no-loss threshold depends on the slowest problems.** Along the whole trade-off curve, every learned model beats the old rule. For example, to stop 99% of the problems once settled, the learned models need:
  - GSM8K: 35–52 passes (old rule: 113);
  - Sudoku: 3 passes (old rule: 11);
  - Maze: 21–28 passes (old rule: 33).
- **Answering only the runs that were not given up:**
  - Maze: all the answered mazes are correct, with 85% answered.
  - GSM8K: 65.9% of the answered problems are correct (from 57.8%), with 85% answered.
- **Sudoku with no loss allowed:** all 38 wrong puzzles are given up and no correct one is lost, but only around pass 130–140.

### Does it work on the three tasks?
- **Sudoku:**
  - (a) Yes: the no-loss stop needs 8.7 of 512 passes, close to the ideal 2.8.
  - (b) Yes: every wrong puzzle is given up, with a median of pass 7. In passes 1–4, no model can yet tell the wrong puzzles apart.
- **Maze:** yes, for both.
  - (b) works because the model reads the grid's rule violations.
  - It beats that check alone mostly in the first passes: at pass 2 it is right 94% of the time, against 86%.
- **GSM8K:**
  - (a) Only partly: the 95% stop is cheap (21 passes), but the no-loss stop is not (97–181 of 256).
  - (b) Weak: it catches a third of the wrong runs (AUROC 0.80).
  - The thresholds chosen on A held poorly on B. A likely reason: 51% of A's problems end wrong, against 42% of B's.
- **The pattern:** it works where a cheap check of correctness exists, as on the puzzles. Without one, as on GSM8K, spotting the wrong runs early stays hard.

### Robust to $T$ and $N$?
**Unknown: not tested yet.** Each task was fitted and tested at one $N$ and $T$. What is known so far:
- **$N$: early passes behave the same at any $N$, but the slowest problems settle later.**
  - On a few problems, the change at pass 2 and the median settling pass (2–3) do not depend on $N$.
  - On Sudoku, the last problem settles at pass 6, 51, 87 and 146 for $N$ = 64, 128, 256 and 512. Maze shows the same; GSM8K's 16 problems do not.
  - So the 95% rule may transfer across $N$ more easily than the no-loss rule.
- **$T$: the confidence inputs shift with $T$ by construction.** This affects the entropy and the gap between the top two tokens. Expect to refit, or to give the model $T$ as an input.
- **Phase 2 answers this directly.** Its recordings exist:
  - Sudoku and Maze: $N$ = 32–512 at $T = 1$, and $T$ = 0.1, 0.5 and 2 at $N$ = 32 and 128;
  - GSM8K: $N$ = 64–256 at $T = 0.1$, and $T$ = 0.3 and 1 at $N = 64$.

  It would also recount whether correct answers ever get destroyed at those settings, which would make "wrong for good" differ from "ends wrong". Its analysis is a 2–4 h CPU job on sciCORE: about 0.1–0.3 CHF at the internal rate, or 0.4–1.2 at the external one.
- **Do you need the next phases?**
  - **Phase 2:** only if you want one detector for several $N$ and $T$, or one that holds at a setting it was not fitted on. If you fit one detector per setting, Phase 1's recipe is enough.
  - **Phase 3** (wrong tokens) is not needed for (a) or (b).

### How it is trained (the recipe to reuse)
1. **Record** the LAW model at the $N$ and $T$ you will use, on problems with known answers. This study used 256–1,000 training problems, one run each. `scripts/record_trajectories.py` stores every per-pass signal.
2. **Label** every pass: settled, and ends wrong.
3. **Compute the inputs** at every pass, from the passes so far only (`features.py`).
4. **Pick the rows to fit on:** every pass up to 16, then 8 per doubling of the pass, plus the last pass. That makes about 50 rows per problem. Every problem then weighs the same, and the fit concentrates on the early passes, where settling happens.
5. **Fit two models**, one for $P(\text{settled})$ and one for $P(\text{ends wrong})$ (`models.py`, scikit-learn):
   - a logistic regression on standardized inputs, with every weight a cubic spline in $\ln s$, where $s$ is the pass (knots at passes 1, 2, 4, 8, 16, 64 and $N$);
   - its L2 penalty chosen by 5-fold cross-validation over problems. Never split one problem's passes across folds.
6. **Calibrate** on the out-of-fold predictions: isotonic regression, or Platt scaling when the rarer class has fewer than 100 problems.
7. **Choose the thresholds** on the out-of-fold predictions:
   - **stop** when $P(\text{settled})$ reaches the threshold that stops 100% (or 95%) of the problems once settled, at the fewest passes;
   - **give up** when $P(\text{settled}) \times P(\text{ends wrong})$ reaches the threshold that gives up at most 1% of the correct runs.
8. **Refit** on all the training problems, and apply the models while sampling. Where you stop, decode the argmax.

**Watch out:**
- **Match the share of wrong answers.** The training problems should have the same share of wrong answers as the problems you will run on. On GSM8K, where they did not, the thresholds drifted.
- **The no-loss threshold is unstable.** It is set by the slowest problem, so expect it to move from one sample of problems to another.
- **The fits are cheap:** they take minutes on CPUs.
- **Where the data is:** this study's recordings and fitted models are on sciCORE (`experiments_pablo/learned_detection/data/`), not on this machine.
