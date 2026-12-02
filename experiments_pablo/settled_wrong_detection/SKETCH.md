# Settled and wrong detection: sketch

At each pass $s$, predict from task-agnostic inputs $x_s$:
- $S$, settled: $S_{\text{tok}}$, no top-1 token of a generated slot changes after pass $s$ (needs no answer key); or $S_{\text{corr}}$, the correctness keeps its final value (as in `learned_detection`).
- $F$: the run ends wrong.

Stopping at pass $s$ can lose accuracy only when $S = 0$ and $F = 0$: stop when $p(S{=}0, F{=}0 \mid x_s) < \tau$.

## Models

### Hidden states (frozen backbone)
$h^{(k)}$: the output of block $k = 1, \dots, K$ ($K$ = 8, 8, 12 for Sudoku, Maze, GSM8K; $h^{(K)} = h$). Needs new GPU recordings of $h^{(k)}$, with the signals in the same run. Slot means take < 1 MB per problem; every slot takes ≈ 50–400 MB per problem in fp16 (all blocks, the pass grid), so Route B keeps a subsample of passes and problems.

**Route A**
1. Average $h^{(k)}$ over the generated slots $\ell \ge P$: one vector of length $d$ per problem and pass.
2. Standardize, fit a PCA on the training folds and keep the first $q$ components ($q$ = 8–32).
3. Logistic regression on the $q$ components, $\ln s$ and $t_s$, to predict $S$ and $F$.
4. Choose $q$ and the L2 strength by cross-validation, with folds of whole problems.
5. Repeat 1–4 for every layer $k$; choose the layer by the same cross-validation. Report the curve: layer vs cross-validated log-loss and AUROC of $S$ and $F$.

**Route B**
1. A per-slot model, shared by all slots, trained with backpropagation:
   1. Mix over layers: $\tilde h^{\ell} = \sum_k \alpha_k\, \mathrm{LN}\big(h^{(k)\ell}\big)$, with $\alpha = \mathrm{softmax}(w)$ and $\mathrm{LN}$ a LayerNorm without parameters. One vector of length $d$ per generated slot and pass.
   2. Linear layer $d \to 4$ (or $d$ + the per-slot signals $\to 4$): the logits that slot $\ell$'s top-1 token changes again within 1, 4 and 16 passes, and before $N$ ("ever", depends on $N$). Horizons past $N$ are masked. With the signals here, Combined is optional (test it).
2. Freeze it. Mean and max over slots of the 4 logits: 8 features per pass. (The max of "ever" is the per-slot form of $S_{\text{tok}}$.)
3. Logistic regression on the 8 features, $\ln s$ and $t_s$, to predict $S$ and $F$.

### Signals
- Task-agnostic: the same signals for every task, so the method applies to unseen tasks. Confidence, change, history, clock, untempered entropy; no verifier (V), size (Z) or task regions. Normalize what depends on $|V|$ (entropy by $\ln|V|$).
- Pooled: the signals pooled over slots at each pass; predict $S$ and $F$ with a boosted tree (M5 of `learned_detection`).

### Combined
The logits for $S$ and $F$ of Route A or B, concatenated with the pooled signals; predict $S$ and $F$ with a boosted tree.

## Three ways to predict $S$ and $F$
Each works with every model above and gives all four cells of $p(S, F \mid x)$:

| | Model | Assumes |
|---|---|---|
| Joint | one 4-class model of $p(S, F \mid x)$ | nothing |
| Product | $p(S \mid x)\, p(F \mid x)$: two binary models | $S \perp F \mid x$ |
| Chain rule | $p(S \mid x)\, p(F \mid S, x)$: $p(F \mid S, x)$ fitted on the rows with $S{=}0$ and on those with $S{=}1$, or with $S$ as an input | nothing |

Compare them on the same rows of B: log-loss over the 4 cells, and the stopping curve (accuracy lost vs passes saved). With $S_{\text{corr}}$ the cell $(S{=}0, F{=}1)$ is nearly empty: runs that end wrong are wrong at every pass.

## Training without leaks
- **Test, used once at the end:** half B of the problems (`splits.json`) and the held-out checkpoints. Everything else uses half A.
- **Folds:** 5 folds of whole problems, stratified on $F$. A problem keeps its fold in every setting $(N, T)$ and every stage.
- **Fit on the training folds only:** standardization, PCA, the per-slot model and its early stopping, the trees.
- **Chosen by cross-validation on A (log-loss):** $q$, L2, layer, tree hyperparameters, route, way to predict $S$ and $F$, and $\tau$ (on the out-of-fold predictions).
- **Stacking:** features made by a model (Route B step 2, the logits in Combined) are out-of-fold on A. On B they come from the model refit on all of A.
- **Generalization levels**, each trained on A and tested on B:
  1. one setting $(N, T)$;
  2. across $N$ and $T$: the train and test settings differ;
  3. across tasks, leaving one task out: signals only, since the hidden states differ in size and meaning;
  4. across checkpoints: develop on `sudoku-hard`, `maze-hard` and `gsm8k-ft50k`; test on `sudoku-hard-seed2/3`, `maze-hard-seed2/3`, `maze-hard-noreg`, `gsm8k-ft15k` and `gsm8k-scratch`, never used to develop the detector. The signals model transfers as it is; the hidden routes keep their choices and refit their weights on each checkpoint.
