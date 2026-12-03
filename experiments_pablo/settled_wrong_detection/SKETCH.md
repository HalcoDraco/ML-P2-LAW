# Settled and wrong detection: sketch

Use: (1) stop a run once its answer has settled, or earlier when it will almost surely end wrong (wrong runs can loop); (2) on a run stopped as wrong, act: restart it or raise $T$.

At each pass $s$, predict from task-agnostic inputs $x_s$:
- $S$, settled ($S_{\text{tok}}$): the answer stopped changing, i.e. no top-1 token of a generated slot changes after pass $s$ (needs no answer key). $S_{\text{corr}}$ is dropped: a run that ends wrong has $S_{\text{corr}} = 1$ at every pass, so it would carry $F$.
- $F$: the run ends wrong.

Stopping at pass $s$ can lose accuracy only when $S = 0$ and $F = 0$: stop when $p(S{=}0, F{=}0 \mid x_s) < \tau$. On a stop, act when $p(F{=}1 \mid x_s) > \tau_F$; otherwise keep the decode. Measuring what acting gains needs new GPU runs, after this study.

One model per task, fitted on all its settings $(N, T)$ together: every model also reads $\ln N$ and $\ln T$.

## Models

### Hidden states (frozen backbone)
$h^{(k)}$: the output of block $k = 1, \dots, K$ ($K$ = 8, 8, 12 for Sudoku, Maze, GSM8K; $h^{(K)} = h$). Needs new GPU recordings of $h^{(k)}$, with the signals in the same run. Slot means and maxes take < 2 MB per problem; every slot takes ≈ 50–400 MB per problem in fp16 (all blocks, the pass grid), so Route B keeps a subsample of passes and problems.

**Route A**
1. Mean and max over the generated slots $\ell \ge P$ of $\mathrm{LN}\big(h^{(k)\ell}\big)$ ($\mathrm{LN}$ as in Route B, so the deep layers do not dominate): two vectors of length $d$ per layer and pass.
2. Mean and max of each over the layers $k$: four vectors of length $d$ per pass.
3. A separate PCA for each of the four (standardized, fitted on the training folds), keeping 5 components; concatenated, one vector of length 20 per pass. Pooling before the PCAs and concatenating after them needs no alignment between PCAs.
4. Logistic regression on the 20 components, $\ln s$, $t_s$, $\ln N$ and $\ln T$, to predict $S$ and $F$, with a fixed L2 (C = 1, a proposal). Nothing is searched.

**Route B**
1. A per-slot model, shared by all slots, trained with backpropagation:
   1. Mix over layers: $\tilde h^{\ell} = \sum_k \alpha_k\, \mathrm{LN}\big(h^{(k)\ell}\big)$, with $\alpha = \mathrm{softmax}(w)$ and $\mathrm{LN}$ a LayerNorm without parameters. One vector of length $d$ per generated slot and pass.
   2. Linear layer on $\tilde h^{\ell}$, $\ln N$ and $\ln T$ (and the per-slot signals) $\to 4$: the logits that slot $\ell$'s top-1 token changes again within 1, 4 and 16 passes, and before $N$ ("ever", depends on $N$). Horizons past $N$ are masked. With the signals here, Combined is optional (test it).
2. Freeze it. Mean and max over slots of the 4 logits: 8 features per pass. (The max of "ever" is the per-slot form of $S_{\text{tok}}$.)
3. Logistic regression on the 8 features, $\ln s$, $t_s$, $\ln N$ and $\ln T$, to predict $S$ and $F$.

### Signals
- Task-agnostic: the same signals for every task, so the method applies to unseen tasks. Confidence, change, history, clock, untempered entropy; no verifier (V), size (Z) or task regions. Normalize what depends on $|V|$ (entropy by $\ln|V|$).
- Pooled: the signals pooled over slots at each pass, with $\ln N$ and $\ln T$; predict $S$ and $F$ with a boosted tree (M5 of `learned_detection`).

### Combined
The logits for $S$ and $F$ of Route A or B, concatenated with the pooled signals, $\ln N$ and $\ln T$; predict $S$ and $F$ with a boosted tree.

## Three ways to predict $S$ and $F$
Each works with every model above and gives all four cells of $p(S, F \mid x)$:

| | Model | Assumes |
|---|---|---|
| Joint | one 4-class model of $p(S, F \mid x)$ | nothing |
| Product | $p(S \mid x)\, p(F \mid x)$: two binary models | $S \perp F \mid x$ |
| Chain rule | $p(S \mid x)\, p(F \mid S, x)$: $p(F \mid S, x)$ fitted on the rows with $S{=}0$ and on those with $S{=}1$, or with $S$ as an input | nothing |

Compare them on the same rows of B: log-loss over the 4 cells, and the stopping curve (accuracy lost vs passes saved). $p(F \mid S{=}1, x)$ decides between keeping and acting on settled runs.

## Training without leaks
- **Test, used once at the end:** half B of the problems (`splits.json`) and the held-out checkpoints. Everything else uses half A.
- **Folds:** 5 folds of whole problems, stratified on $F$. A problem keeps its fold in every setting $(N, T)$ and every stage.
- **Fit on the training folds only:** standardization, the PCAs, Route B's per-slot model and its early stopping, the trees.
- **Chosen by cross-validation on A (log-loss):** tree hyperparameters, route, way to predict $S$ and $F$, $\tau$ and $\tau_F$ (on the out-of-fold predictions).
- **Stacking:** features made by a model (Route B step 2, the logits in Combined) are out-of-fold on A. On B they come from the model refit on all of A.
- **Overfitting,** checked for every config:
  - Log the log-loss on the training folds and on the held-out fold. Discard a config whose held-out loss is more than 20% above its training loss, averaged over the 5 rounds (threshold a proposal).
  - Of the configs left, take the simplest (fewer leaves, more regularization) within one standard error, over folds, of the best CV loss.
  - Route B's per-slot model stops early on a part of its training folds held out by whole problems.
  - On B, report each finalist's loss next to its CV loss: a B loss well above it flags overfitting to A through the selection. B changes no choice.
- **Generalization levels**, each trained on A and tested on B:
  1. one task, all its settings $(N, T)$ pooled;
  2. across tasks, leaving one task out: signals only, since the hidden states differ in size and meaning;
  3. across checkpoints: develop on `sudoku-hard`, `maze-hard` and `gsm8k-ft50k`; test on `sudoku-hard-seed2/3`, `maze-hard-seed2/3`, `maze-hard-noreg`, `gsm8k-ft15k` and `gsm8k-scratch`, never used to develop the detector. The signals model transfers as it is; the hidden routes keep their choices and refit their weights on each checkpoint.
