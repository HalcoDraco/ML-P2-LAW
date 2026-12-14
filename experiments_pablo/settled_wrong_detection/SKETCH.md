# Settled and wrong detection: sketch

Use: (1) stop a run once its answer is right (**done**), or once it is wrong and will stay wrong (**doomed**; wrong runs can loop); (2) on a doomed run, act: restart it or raise $T$.

At each pass $s$, predict from task-agnostic inputs $x_s$, with two binary heads (argmax decode; the answer key labels them, for training only):
- $W$: the answer is wrong now, at pass $s$.
- $F$: the run ends wrong, at pass $N$.

No $S$: stopping at pass $s$ loses accuracy only when $W = 1$ and $F = 0$, and $p(W{=}1, F{=}0 \mid x_s) \le \min\{p(W{=}1 \mid x_s),\ 1 - p(F{=}1 \mid x_s)\}$. So the two heads decide alone, with no joint model:

| $p(W{=}1 \mid x_s)$ | $p(F{=}1 \mid x_s)$ | Decision |
|---|---|---|
| $< \tau_W$ | any | **done:** stop, keep the decode |
| $> 1 - \tau_D$ | $> 1 - \tau_D$ | **doomed:** stop, act |
| otherwise | | continue |

The two heads may come from different models. Measuring what acting gains needs new GPU runs, after this study.

**Thresholds:** few false positives, even at large $N$. False negatives are acceptable, because a later pass can catch them.
- **False positive:** a run whose first stop is wrong. That is done while $W = 1$, or doomed while $W = 0$ or $F = 0$.
- **How they are chosen:** replay every run of A along the pass grid with its out-of-fold predictions, stopping at the first pass where a rule fires. Take the $\tau_W$ and $\tau_D$ that save the most passes with at most 1% false positives of each kind **in every setting** $(N, T)$. The replay counts every pass at which a run could fire, so a longer run cannot accumulate more false positives.
- **Report:** the ROC curve of each head of the chosen model on B, with its operating points.

One model per task and head, fitted on all its settings $(N, T)$ together: every model also reads $\ln N$ and $\ln T$.

## Models

### Hidden states (frozen backbone)
$h^{(k)}$: the output of block $k = 1, \dots, K$ ($K$ = 8, 8, 12 for Sudoku, Maze, GSM8K; $h^{(K)} = h$). It needs new GPU recordings, with the signals in the same run. They spend GPU-hours instead of disk (Data):
- Route A's four vectors are computed during the recording.
- Per-slot $h^{(k)}$ is kept only as a sample, to train Route B's per-slot model.
- Route B's features come from a second recording of the same runs.

**Route A**
1. Mean and max over the generated slots $\ell \ge P$ of $\mathrm{LN}\big(h^{(k)\ell}\big)$ ($\mathrm{LN}$ as in Route B, so the deep layers do not dominate): two vectors of length $d$ per layer and pass.
2. Mean and max of each over the layers $k$: four vectors of length $d$ per pass.
3. A separate PCA for each of the four (standardized, fitted on the training folds), keeping 5 components; concatenated, one vector of length 20 per pass. Pooling before the PCAs and concatenating after them needs no alignment between PCAs.
4. Logistic regression on the 20 components, $\ln s$, $t_s$, $\ln N$ and $\ln T$, to predict $W$ and $F$, with fixed L2 regularization ($C = 1$ for both heads).
5. The variant fits logistic regression directly on the four standardized vectors ($4d$ inputs) with the same clock inputs. For each head, choose the strongest L2 penalty within one standard error of the best mean run-weighted log-loss on the held-out problem folds of A.

**Route B**
1. A per-slot model, shared by all slots, trained with backpropagation:
   1. Mix over layers: $\tilde h^{\ell} = \sum_k \alpha_k\, \mathrm{LN}\big(h^{(k)\ell}\big)$, with $\alpha = \mathrm{softmax}(w)$ and $\mathrm{LN}$ a LayerNorm without parameters. One vector of length $d$ per generated slot and pass.
   2. Linear layer on $\tilde h^{\ell}$, $\ln N$ and $\ln T$ (and the per-slot signals) $\to 4$: the logits that slot $\ell$'s top-1 token changes again within 1, 4 and 16 passes, and before $N$ ("ever", depends on $N$). Horizons past $N$ are masked. With the signals here, Combined is optional (test it).
2. Freeze it. Mean and max over slots of the 4 logits: 8 features per pass, computed during the second recording (Data).
3. Logistic regression on the 8 features, $\ln s$, $t_s$, $\ln N$ and $\ln T$, to predict $W$ and $F$, with fixed L2 regularization ($C = 1$ for both heads).

### Signals
- Task-agnostic: the same signals for every task, computed only from the model itself. Confidence, change, history, clock, untempered entropy, in nats.
  - No verifier (V), solver, program run, size (Z) or task regions.
  - The answer whose changes the history counts is the argmax tokens of all generated slots.
- A shallow boosted tree predicts each of $W$ and $F$ from the [signals pooled over slots](lib/features.py) at each pass, including $\ln N$ and $\ln T$.

### Combined
The logits for $W$ and $F$ of Route A or B, concatenated with the pooled signals, $\ln N$ and $\ln T$; predict $W$ and $F$ with a boosted tree.

## Data
New recordings use sciCORE's A100s and take chunks from the fixed A/B splits. Sampling uses seed $100 + k$ for chunk $A_k$ and $200 + k$ for chunk $B_k$. [Problem splits](lib/splits.json)

| Task, model | Problems: A + B | Settings |
|---|---|---|
| Sudoku, `sudoku-hard` | A0 + B0: 250 + 250 | $N$ = 32, 64, 128, 256, 512 at $T = 1$; $T$ = 0.1, 0.5, 2 at $N$ = 32 and 128 |
| Maze, `maze-hard` | A0 + B0: 125 + 125 | the same 11 |
| GSM8K, `gsm8k-ft50k` | A0, A1 + B0, B1: 128 + 128. Extra test **C** has 64 problems new to our recordings | $N$ = 64, 128, 256 at $T = 0.1$; $T$ = 0.3, 1 at $N = 64$ |

**Extra GSM8K test C.** Start from the fifth group of 64 questions in half B (`B4` in the queue, with groups numbered from zero). Pablo approved replacing three questions from earlier sciCORE smoke tests with the next unused questions from B. The zero-based GSM8K test indices 6, 17 and 56 are replaced in place by 569, 370 and 258, respectively. C uses seed 204 at all five settings.

- **Pass grid** (rows, stops, Route A's vectors, Route B's features): every pass up to 8, then 4 per doubling, plus the last.
- **Recording:** one chunk of problems sampled at one setting; 69 in all (Sudoku 22, Maze 22, GSM8K 25). A run is one problem of it.
- **Every recording is made twice.** Pablo chose more GPU-hours over 0.48 TB of disk (2026-12-03).
  1. **The first** records three things:
     - the signals;
     - Route A's four vectors, on the pass grid;
     - per-slot $h^{(k)}$ of every block, at 4 passes per run of half A drawn from the pass grid: ≈ 40 GB, to train Route B's per-slot model.
  2. **The second** repeats the first with the same seeds; every run must match the first exactly. It records Route B's 8 features on the pass grid, from each of its per-slot models: one per fold of A, and one on all of A.

## Training without leaks
- **Test, used once at the end:** half B, and C for GSM8K. Everything else uses half A.
- **Folds:** 5 folds of whole problems, stratified on $F$ at the base setting. A problem keeps its fold in every setting $(N, T)$ and every stage.
- **Rows:** the pass grid, weighted so that every run counts the same.
- **Fit on the training folds only.** Standardize every logistic-regression input, including the PCA scores and clock inputs, using the fitting problems. Fit the PCAs, Route B's per-slot model and its early stopping, and the trees within the training folds.
- **Chosen by cross-validation on A (log-loss), for each head:** tree hyperparameters, the L2 of Route A's variant, and the route. Then $\tau_W$ and $\tau_D$ (Thresholds).
- **Stacking:** features made by a model (Route B step 2, the logits in Combined) are out-of-fold on A. On B they come from the model refit on all of A.
- **Overfitting:** cross-validation scores every config on problems it did not see, so an overfit config loses there.
  - Log the log-loss on the training folds and on the held-out fold.
  - Take the simplest config (fewer leaves, more regularization) within one standard error, over folds, of the best CV loss.
  - Route B's per-slot model stops early on a part of its training folds held out by whole problems.
  - On B, report each finalist's loss next to its CV loss: a B loss well above it flags overfitting to A through the selection. B changes no choice.
- **Scope:** one task at a time, all its settings $(N, T)$ pooled, trained on A and tested on B. Not used on a new task for now, so two levels are left for later:
  - across tasks, leaving one task out (signals only);
  - across checkpoints: `sudoku-hard-seed2/3`, `maze-hard-seed2/3`, `maze-hard-noreg`, `gsm8k-ft15k`, `gsm8k-scratch`.
