# Settled and wrong detection, part 2: plan for agents

Pablo's request of 2026-12-05: retrain the study with new models and combinations. [SKETCH_P2.md](SKETCH_P2.md) is his short design. This file holds the details behind it: each decision with its reason and evidence, the design stage by stage, the counts, the cost, the risks and what is still pending. Read [AGENTS.md](AGENTS.md) first. Its rules apply unchanged: stage by stage under Pablo's control, no Slurm job without his confirmation, no commits, his wording. Part 1 is [SKETCH.md](SKETCH.md) and AGENTS.md's stages 0–8.

**Status on 2026-12-07. Stage 16 completed on B and C. Both existing reports are updated and executed.** On 2026-12-07, at his request, stage 15 was redone with his per-action criterion. Done is chosen alone, with at most 1% of each setting's runs stopped while wrong now and ending right. Doomed is then chosen with done fixed, with at most 10% flagged while right now or ending right. It ran on the login CPU with no job, before B and C were read, and its check passed. Two findings wait for his answer (§5.12). The first stage 15 (2026-12-06, 0.57 CPU-h, part 1's joint search) is kept in `data/p2/stage15_joint/`. Stage 14 (jobs `35762427`–`29`, 22.0 CPU-h, 0.044 CHF) refit all 240 configurations on all of A and froze the choice per head; its check passed (§5.11). Before it: stage 11 compared B+s and B−s with focal loss and log-loss (job `35625944`), then, on Pablo's rules of 2026-12-06, kept **B+s with log-loss** only and refit it with a weight-decay grid, because Maze's per-slot models overfit (job `35645456`; §5.2). Stage 12, recordings, produced all 201 recordings on `sga03` (job `35655090`, 2.62 A100-hours). Verification `35655091` passed all 69 exact replays and 132 new recordings, updated the dashboard and checked the training rows and folds. Stage 13, complexity, completed for Sudoku (`35655092`), Maze (`35655093`) and GSM8K (`35655094`). All 240 configurations passed the checks of saved predictions, held-out log-loss and complexity choices. One full-vector 3-case focal-loss candidate on Sudoku reached its iteration limit in one fold and fell outside its one-standard-error cutoff; the chosen options, edges and overfitting are in §5.10's outcome. [Job details](../RESEARCH_NOTEBOOK.md) [Status for the next chat](AGENTS.md#status-for-the-next-chat)
- **Decided by Pablo on 2026-12-05:**
  - The 3-case decision rule: cutoffs from the search, with argmax shown beside it.
  - More Sudoku and Maze problems, within 2 A100-hours.
  - Top-2 surprisal removed after the check.
  - He chooses the per-slot loss himself at stage 11.
  - Point 7: the imbalance-aware option is focal loss, mapped back to probabilities, and log-loss stays the criterion (§3, point 7).
- **Stage 10, code, done on 2026-12-05 (Pablo's go):** all of part 2's code is in `lib/p2_*.py`, with 26 CPU tests, and the recorder has a version-2 mode. LightGBM 4.6.0 is installed. Nothing has run on a GPU. [Code, decisions while coding and commands](AGENTS.md#part-2-code-and-commands)
- **Stage 11, done on 2026-12-06** (Pablo's rules: drop a model only for a good reason; refit a model that overfits with regularization, and one that underfits with more epochs): focal loss dropped, B−s dropped (312 → 240 configurations), no refit with more epochs, B+s log-loss refit with a weight-decay grid. [Outcome](#52-stage-11-per-slot-models-a100)

## Index

1. [Wording](#1-wording)
2. [Pablo's points and answers](#2-pablos-points-and-answers)
3. [Decisions and reasons](#3-decisions-and-reasons)
4. [What stays as in part 1](#4-what-stays-as-in-part-1)
5. [Design, stage by stage](#5-design-stage-by-stage)
6. [Counts](#6-counts)
7. [Cost](#7-cost)
8. [Risks and caveats](#8-risks-and-caveats)
9. [Pending decisions](#9-pending-decisions)
10. [Checks behind the numbers](#10-checks-behind-the-numbers)
11. [Code and outputs](#11-code-and-outputs)

## 1. Wording

Talk to Pablo with SKETCH_P2.md's labels, defined there:
- **B+s** and **B−s**: Route B's per-slot model with and without the per-slot signals.
- **$F \mid W$**: ends wrong, given wrong now, fitted on the rows with $W = 1$.
- **3 cases**: right now, wrong now and ends wrong, wrong now and ends right. The **3-case head** predicts them as three classes.
- **Ways**: the four ways to decide, AND, product, chain and 3 cases.
- **Recurrent**, **Imbalance-aware**, **complexity** (the stage).
- **Configuration**: one route, one option and one head, on one task.

Stages continue part 1's numbering: 9–16, listed in SKETCH_P2.md under "Stages". Name a stage by its number and its name.

## 2. Pablo's points and answers

**His nine points**, from his first message of 2026-12-05:
1. Route B's per-slot models, with and without the per-slot signals in the linear layer (part 1: always with), crossed with everything else. Mind the scale of the inputs.
2. The per-slot targets are heavily imbalanced (`route_b_stage_4_models_report.ipynb`, since 2026-12-06 `route_b_perslot_models_report.ipynb`). Train them imbalance-aware, for example with focal loss, as a fixed change rather than an option. "Think if focal loss will do the job."
3. One-signal baselines with rules chosen per setting (as now) and with rules chosen for all $N$ and $T$. The report compares with both.
4. Pool with mean, max and min wherever part 1 pools (Route A over slots and over layers, Route B over slots, the signals), and use all three. He asked whether more inputs could make a model ignore the important ones (Combined's logits, the per-slot signals), and expected more regularization to be needed.
5. Add top-1 and top-2 surprisal to the signals if missing. Is heavy correlation between signals harmful?
6. Possibly a recurrent option for the models of the final heads, small enough not to overfit.
7. Imbalance-aware training of the final heads (class weights or focal loss), as an option, on and off.
8. Some models already overfit (`W_F_report.ipynb`). Add regularization or simpler models, in an extra stage that tests only a few options.
9. Four ways to get the 3 cases: the AND (part 1), the product $p(W)\,p(F)$ (part 1), the chain $p(W)\,p(F \mid x, W{=}1)$, and a 3-class model decided by argmax.

**His answers to the agent's review**, in a second message of 2026-12-05:
- **Issue 1, argmax:** accepted. The cutoffs are searched, and argmax is shown beside them.
- **Issue 2, few wrong problems:** record more Sudoku and Maze problems, with up to 2 more A100-hours.
- **Issue 3, imbalance-aware heads:** he did not see the problem. If class weights only shift the logit and the cutoffs are searched, what do they add? Training that changes the ranking would be the interesting part. He asked for a short explanation and no change yet.
- **Point 2:** he will decide himself, at stage 11, whether to use focal loss.
- **Points 4 and 5:** he wanted top-2 surprisal because min top-2 surprisal is the best one-signal rule. If it really adds nothing, remove it. It was removed after the check in §10.8.

**His answer on point 7**, in a third message of 2026-12-05: installing LightGBM is fine. If choosing focal-trained heads by out-of-fold AUPRC instead of log-loss is not a problem, use focal loss; if it is a big enough problem, drop the option. The agent's answer is in §3, point 7: focal loss, and no switch to AUPRC is needed.

## 3. Decisions and reasons

Numbers come from §10.

**Point 1.**
- Two per-slot versions, B+s and B−s, each crossed with everything: Route B, Combined B and Recurrent on Route B.
- **Scale.** Part 1 already standardizes the per-slot side inputs on the training slots (`SlotModel.mean`, `.scale`), folded into the saved layer. The parameter-free LayerNorm puts the hidden part on unit scale. The real problem is the tails. Per-slot entropy and top-1 surprisal span about $10^{-9}$ to 1.7 nats on Sudoku, JS $10^{-13}$ to 0.69, TV $10^{-11}$ to 1. After a z-score nearly every slot sits at one value, and a linear layer sees only the top 1–2%. The old threshold studies scored these signals in $\log_{10}$ for the same reason.
- **Transform.** $\ln(\max(x, 0) + 10^{-12})$ for entropy, log-gap, top-1 surprisal, JS, TV and untempered entropy, and $\ln(\max(1 - \text{margin}, 0) + 10^{-12})$ for margin. Token change stays as is. Then part 1's z-score. Trees are invariant to monotone transforms, so this matters only for the per-slot layer.
- **Clock in the per-slot model.** Both versions also read $\ln s$ and $t_s$; part 1's read only $\ln N$ and $\ln T$. The targets, "ever" above all, depend on how many passes are left. Without the signals the model loses its clues to the stage of the run, so B−s against B+s would also compare a model with and without a clock. The heads already read the clock.

**Point 2.**
- **Both losses are fitted at stage 11, and Pablo chooses one.** Focal loss uses $\gamma = 2$ and $\alpha = 0.25$ for the positive class (the defaults of Lin et al., 2017). The other is part 1's weighted log-loss, with the same new inputs. Show him the held-out per-slot AUPRC per horizon on A0's five folds, as in the stage 4 report. The chosen loss is then fixed for every part-2 per-slot model.
- **What to tell him about focal loss.** Positive slot targets are 1.25–1.74% on Sudoku, 0.04–0.12% on Maze and 0.78–3.48% on GSM8K (stage 4), and nearly all negatives are easy. Focal loss down-weights the easy ones, so it can change the direction a linear model learns. Class weights would mostly move its bias, which the heads re-learn anyway, since they standardize the pooled logits.
- **Why its gain is uncertain.** The per-slot ranking is already good (AUROC 0.94–0.99). Route B uses the logits only after pooling: the max is invariant to a monotone change of the logits, the mean and min are not.

**Point 3.**
- As asked. The all-settings baseline is the like-for-like one: the heads also use one pair of cutoffs per task, with the same 1% limit in every setting.
- The per-setting baseline keeps part 1's form, refit on the larger A.
- The heads' report keeps its reference signal, which is already chosen over all settings. A per-setting reference fits only the figures by $N$ and $T$, where each point's rows come from one setting and so use one signal. Pooling the scores of different signals into one curve would be meaningless.

**Point 4.**
- **Pooling.** Mean, max and min everywhere: Route A, 3 slot pools × 3 layer pools = 9 vectors; Route B, 3 × 4 = 12 features; signals, 3 pools of each of part 1's 8 per-slot signals.
- **What the signals already had.** Part 1 pooled each per-slot signal by its mean and its worst slot: max entropy, min log-gap, max surprisal, min margin, max JS, max TV, max untempered entropy. The max of token change is the history's `answer_changed`. Point 4 adds the best slot.
- **Which new pools carry information.** For hidden states the min is as informative as the max, since the sign of a hidden dimension is arbitrary. For signals the best-slot pool is often constant: min token change is 0 in 95–100% of rows, and min JS and min TV sit at the recording's floor in 69–95%. On GSM8K, min entropy and min surprisal are always 0 and max margin always 1.
- **Pablo's worry, trees.** A tree chooses each split by the best gain over all inputs, so a strong input (a route's logits in Combined, the clock) is not crowded out by weak ones. Column subsampling (LightGBM's `feature_fraction` < 1) would crowd it out: the strong input would be missing from part of the splits. It is excluded on purpose.
- **Pablo's worry, logistic models.** With standardized inputs and L2, an informative input keeps its weight. Extra inputs cost variance.
- **Pablo's worry, Route B.** The per-slot layer gains no inputs from point 4, since pooling comes after it.
- **The real cost is variance.** That is point 8's job, helped by the larger A. Full-vector Route A grows to $9d$ inputs; it already overfit most (56–209%), so its $C$ grid moves down.

**Point 5: removed.**
- Top-1 surprisal is already in: part 1's `surprisal`, $-\log \hat p_{(1)}$.
- Top-2 surprisal, $-\log \hat p_{(2)}$, equals top-1 surprisal plus the log-gap on each slot. Top-1 surprisal is about 0 on most slots, and when two tokens hold nearly all the mass both are monotone in $\hat p_{(2)}$.
- Over all settings of A, min top-2 surprisal against min log-gap: Spearman 0.9996 on Sudoku, 0.9999 on Maze, 0.959 on GSM8K. The same AUROC for $W$ to 3 decimals on Sudoku and Maze; on GSM8K the log-gap is better (0.814 against 0.804).
- Its one edge is Sudoku $F$: AUPRC 0.316 against 0.292, AUROC 0.928 against 0.925, with 11 wrong problems. Min top-2 surprisal won part 1's one-signal choice on Sudoku and Maze by that hair. Min log-gap is already a pooled signal, so top-2 surprisal is left out of the signals and of the per-slot inputs.
- On correlation, as Pablo asked: it does not hurt trees, which pick one of the pair, or L2 models, whose penalty handles collinearity. It only splits feature importances between the pair.

**Point 6.**
- **Recurrent:** a GRU with 4 or 8 units (161–435 weights), reading a base route's cross-fitted logits for $W$, $F$, $F \mid W$ and the clock, pass after pass over the grid. It runs on the 5 base routes, not on Combined.
- **Why logits and not the raw inputs.** A GRU on the inputs would have 600–1,400 weights for 16–46 inputs, too many for the wrong problems available. The logits compress each pass to 3 numbers, and the GRU learns how their history matters, for example how long $p(W)$ has stayed high. Route A and Route B have no history at all; only Signals has hand-made history features.
- **Why not on Combined.** Combined is itself stacked. A recurrent layer on it would need route fits that hold out three folds out of five.

**Point 7: focal loss** (Pablo's decision, 2026-12-05).
- **The option:** off is part 1's log-loss; on is focal loss with $\gamma = 2$ and no class weights, on every head and route (§5.7).
- **Why not class weights:**
  - They mostly shift the logit, and the cutoff search absorbs a shift.
  - A shift matters only where nothing absorbs it: choosing heads by CV log-loss, and the rules that combine heads.
  - Shifted back, they act only through the fit, which rarely helps (van den Goorbergh et al., *JAMIA* 2022).
- **What focal loss does instead:** it changes the ranking. It down-weights rows already ranked right and keeps full weight on confidently wrong ones, which are the false done and doomed stops.
- **Pablo's question: is choosing by out-of-fold AUPRC instead of log-loss a problem?** Yes, a moderate one, for three reasons:
  1. AUPRC ignores calibration, which the rules that combine heads use: the AND's one cutoff for two heads, the product, the chain and the 3-case probabilities.
  2. With wrong as the positive class, AUPRC watches the top of the ranking, where doomed fires, and barely the bottom, where done fires. Log-loss punishes the confident errors at both ends, which are exactly the false positives.
  3. AUPRC turns on how a few top-ranked rows fall, so with few wrong problems it is the noisier criterion for choosing among 26 configurations. Part 1's heads were also chosen by log-loss.
- **No switch is needed.**
  - The agent's earlier claim that focal probabilities cannot be mapped back was wrong. The population minimizer of focal loss satisfies $q_k \propto 1/|h'(p_k)|$, with $h(p) = -(1-p)^\gamma \ln p$ (Charoenphakdee et al., CVPR 2021).
  - The map is exact at the optimum, and approximate for real fits, like the class-weight shift. Checked numerically (§10.11).
  - Raw focal probabilities are far off: a true 1% comes out as 15%. Mapped back, focal configurations are chosen by log-loss like all others, and the product, chain and 3-case rules get probabilities.
- **No class weights ($\alpha$) in the heads' focal loss.**
  - $\alpha$ is the class-weight part, which adds little, and no single $\alpha$ fits heads whose share of positives ranges from 6% to 73%.
  - The per-slot model keeps $\alpha = 0.25$, Lin et al.'s setting for extreme imbalance (§5.2); Pablo chooses its loss at stage 11.
- **All boosted trees move to LightGBM,** on and off alike, so that the option compares losses, not libraries. sklearn's trees take no custom loss. Pablo approved installing LightGBM.

**Point 8.**
- Stage 13, complexity, with the sketch's grids. Each configuration keeps the simplest option within one standard error of its best CV loss (part 1's rule).
- **Evidence: part 1's grids were binding at their simple edge.** All 36 tree fits chose 4 leaves, ≥ 400 rows per leaf and L2 = 1, the simplest corner. All Maze and GSM8K tree fits but one took 50 trees, part 1's minimum. Full-vector Route A chose $C = 0.001$, its minimum, in 5 of 6 heads.
- **Hence the new grids:**
  - Trees gain 2 leaves (stumps, an additive model), 1,600 rows per leaf, L2 = 10 and 25 trees, and drop 8 leaves, 100 rows and L2 = 0.
  - Full-vector Route A's $C$ moves two decades lower.
  - Route A with PCA and Route B, fixed at $C = 1$ in part 1, get a small $C$ grid; the PCA also gets 3 or 5 components.
- The row minimum counts rows. A has 4× the rows on Sudoku and Maze, so 1,600 rows is about the share that 400 was in part 1.

**Point 9.**
- **Chain:** a new head, $F \mid W$. Its target is far less imbalanced than $F$'s: 39%, 72% and 73% positive on part 1's A, against 6%, 13% and 51%.
- **3 cases** (accepted): done when $p(\text{right now}) > 1 - \tau_W$, doomed when $p(\text{wrong now, ends wrong}) > \theta$, both from stage 7's search. Argmax is replayed beside it as a reference only.
- **Stacked inputs.** The stacked models (Combined, Recurrent) read the logits of $F \mid W$ too, so they see every binary head.

**More problems** (Pablo's answer to issue 2).
- **What:** Sudoku and Maze chunks A1–A3 and B1–B3 of `splits.json` (1,000 puzzles and 500 mazes per half, in chunks of 250 and 125), at part 1's 11 settings: 132 recordings.
- **Gain:** the problems ending wrong at the base setting go from 11 to 41 (Sudoku A), 16 to 66 (Maze A), 11 to 38 (Sudoku B) and 12 to 69 (Maze B). That is 3.5–5.8×.
- **Cost:** about 1–1.5 A100-h, within his 2.
- **GSM8K stays as it is,** since its recordings cost most and 66 of its A problems already end wrong.

## 4. What stays as in part 1

- **Data:** the 69 recordings with their problems and seeds. A is for fitting; B and C are tested once, at the end.
- **Folds:** `data/route_b_models/folds.json` for part 1's problems. New problems get folds in the same way (§5.1).
- **Rows:** the pass grid and the labels $W$ and $F$. Each run has total weight one over its grid passes.
- **Per-slot training data:** the sample of per-slot $h^{(k)}$ (4 passes per run of A0, about 38 GB), the per-slot targets (a change within 1, 4 or 16 passes, or ever; horizons past $N$ masked) and their slot weights.
- **Protocols:** Route B's per-fold protocol (approved 2026-12-04) and the stacking protocol of Combined. Run-weighted CV log-loss with part 1's one-standard-error rule.
- **Thresholds:** stage 7's search (`replay_rules.choose_thresholds`) with its error definitions, and done winning a simultaneous hit. Replaced in part 2's stage 15 on 2026-12-07 by Pablo's per-action criterion (§5.12); done still wins a simultaneous hit.
- **Report metrics:** AUPRC first with AUROC beside, and the three cases.

## 5. Design, stage by stage

### 5.1 Outputs, versions and folds

- **Where part 2 writes:** everything goes under `data/p2/`. Part 1's outputs and code paths stay untouched, and its two notebooks must keep reproducing byte for byte.
- **Versions:** the recorder's study block moves to version 2. Mode `third` replays a version-1 first recording, so the replay check must accept version 1 as reference (`hidden_states.replay_reference` checks the version today). Mode `first_v2` makes a new recording with everything in one pass.
- **Folds of the new problems of A** (A1–A3 of Sudoku and Maze):
  - 5 folds from `StratifiedKFold` with shuffling and seed 0, as part 1's, on those problems together, stratified by $F$ at the base setting ($N = 512$, $T = 1$).
  - Written to `data/p2/folds.json` with part 1's assignments, which must stay identical.
  - A problem keeps its fold in every setting and stage. Per fold this gives about 200 Sudoku puzzles with 8 ending wrong, and 100 mazes with 13.

### 5.2 Stage 11, per-slot models (A100)

- **Inputs.**
  - The hidden part is part 1's mix: $\tilde h^\ell = \sum_k \mathrm{softmax}(w)_k\,\mathrm{LN}(h^{(k)\ell})$.
  - Side inputs: B+s reads $\ln s$, $t_s$, $\ln N$, $\ln T$ and part 1's 8 per-slot signals (`features.SLOT_NAMES`), transformed, 12 in all; B−s reads the 4 clock inputs.
  - Transform as in §3, point 1, then the weighted z-score on the training slots, folded into the saved layer. The recorder applies the transform, then the folded affine layer.
- **Losses, both fitted:**
  - Focal: $-\alpha\,y\,(1-p)^\gamma \ln p - (1-\alpha)(1-y)\,p^\gamma \ln(1-p)$, with $\gamma = 2$ and $\alpha = 0.25$.
  - Part 1's weighted log-loss.
  - Each term is multiplied by part 1's slot weights; masked horizons have weight 0.
- **Fit protocol, part 1's:**
  - Early stopping on 20% of the training problems, stratified by $F$ at the base setting: at most 24 epochs, patience 4, on the fit's own loss. An epoch improves when the loss falls by at least 0.3% of the loss at the last improvement (`MIN_RELATIVE_DELTA`). Part 1 used an absolute $10^{-4}$, which is about 0.3% of Sudoku's validation log-loss (0.03) but 2–5% of Maze's; the focal loss is about ten times smaller than the log-loss, so with $10^{-4}$ focal fits would stop after about half the epochs (changed at stage 11, before its job).
  - Then a refit on all training problems for that many epochs.
  - AdamW, learning rate 0.01, weight decay $10^{-4}$, batch 16,384 slots.
- **Data:** A0's sample only (part 1's folds). The new chunks record no sample (§5.3).
- **Fits:** 2 versions × 2 losses × 6 (`fold0`–`fold4`, `all`) × 3 tasks = 72.
- **For Pablo's choice:**
  - Held-out AUPRC per horizon over A0's five held-out folds, as in `route_b_stage_4_models_report.py` (since 2026-12-06 `route_b_perslot_models_report.py`), and its mean over the 4 horizons, per task, version and loss, with AUROC beside.
  - He chooses one loss for all. Stage 12 needs his choice, unless it applies both (§5.3).
- **Outputs in `data/p2/route_b_models/`:**
  - One bundle per task, version and loss, `<model>_<plus|minus>_<focal|logloss>.npz`, with `models` (`fold0`…`all`), `side_names`, `slot_names`, `transform`, `layer_logits` (6, K), `weight` (6, 4, d + number of side inputs) and `bias` (6, 4).
  - `training.json`: settings, per-fit losses (training, early stopping, held out), held-out AUPRC and AUROC per horizon, and checksums.
- **Job:** one A100, 4 CPUs, 48 GB. Part 1's stage 4 fit 18 models in 3 min 54 s, mostly loading the 4.3 M sampled slots; 72 fits take about 15–30 min (with the relative minimum improvement, Maze's fits may run longer than part 1's). Submitted as job `35625944` on 2026-12-05.

**Outcome (2026-12-06).** Numbers in [AGENTS.md](AGENTS.md#status-for-the-next-chat); checks in `data/p2/stage11_*.py` (login CPU).
- **The comparison** (job `35625944`, 12 min 50 s, now in `data/p2/route_b_comparison/`): held-out mean AUPRC, focal / log-loss: B+s 0.574/0.575, 0.245/0.263, 0.618/0.628; B−s 0.394/0.392, 0.009/0.057, 0.547/0.557 (Sudoku, Maze, GSM8K). Focal minus log-loss over 2,000 problem resamples: not resolved on Sudoku and Maze B+s, resolved lower on Maze B−s and GSM8K.
- **Under- and overfitting** (`stage11_fit_check.py`: each fold model on its training problems against its held-out fold). Underfitted: only Maze's B−s log-loss (all 6 fits at the 24-epoch maximum, still improving). No epoch-wise overfitting (early stopping at the validation minimum). Generalization gap of the loss: Sudoku +6–8% and GSM8K +13–15% for every version, loss and part 1's model; Maze +42% (B+s log-loss; AUPRC 0.465 in sample against 0.261 held out), +50% (focal), +57% (B−s), +28% (part 1).
- **Decisions on Pablo's rules** (notebook 2026-12-06 00:28): focal dropped (fair on Sudoku and GSM8K, where it ties or is resolved worse; one loss for all); B−s dropped with no refit (B+s reads its inputs plus 8, overfits less on Maze, beats it held out everywhere; `hidden_states.P2_ROUTE_B_VERSIONS = ('plus',)`); no more epochs (no kept model underfitted); B+s log-loss refit with regularization.
- **The refit** (job `35645456`, 11 min 7 s, `data/p2/route_b_models/`): AdamW decay on the linear layer's weights only (not the bias or the layer mixing), grid $10^{-4}$, 0.1, 1, 10, chosen inside each fit on its early-stopping problems by the best validation loss, ties within 0.3% toward the larger decay; at most 48 epochs; same seeds and early-stopping problems. Chosen: Sudoku $10^{-4}$ in 5 of 6 fits; Maze 0.1 (folds 1–4), 1 (fold 0), $10^{-4}$ (all, on its own early-stopping problems); GSM8K 0.1 in all 6. Held-out mean AUPRC: Sudoku 0.574, Maze 0.277, GSM8K 0.626 (unregularized 0.575, 0.263, 0.628).
- A fit's decay is chosen on its own early-stopping problems, as its epoch count is, so the held-out folds never choose it and the fit on all of A may choose another decay than the fold fits (Maze). Part 1's epochs already differed between fits in the same way.

### 5.3 Stage 12, recordings (A100)

**Two parts, preferably in one job on `sga03`, the node of part 1's stages 3 and 5.**

**(a) The 69 replayed (mode `third`).**
- Same seeds and batch sizes. The trajectory hashes must equal the first recording's (`check_replay`); a mismatch stops the job, and Pablo decides.
- `HiddenStates` computes Route A and Route B in the same pass. Today it computes one or the other.
- It applies part 2's bundles. Part 1's Route B features for these recordings already exist (stage 5).
- Time: part 1's stage 5 took 1 h 27 min with 16 CPUs (1.445 GPU-h) for Route B alone. Route A's pooling is cheap next to the backbone, so allow 1.5–2 h.

**(b) The 132 new recordings (mode `first_v2`).**
- Sudoku and Maze chunks A1–A3 and B1–B3, at the 11 settings, with seeds 100 + k and 200 + k and batches of a whole chunk (250 and 125), as part 1.
- One pass records everything a first recording has, except the sample of $h^{(k)}$: metrics, step 0, decodes, correctness. It also records Route A's 9 vectors, part 2's Route B features and **part 1's** Route B features (part 1's bundles in `data/route_b_models/`). Part 1's features let part 1's chosen rule be scored on the new B chunks as a reference. Part 1's four Route A vectors are among the 9.
- **No leak in Route B:** the per-slot models never saw these problems.
  - In outer fold $f$, part 1's rule applies: the per-slot model of fold $f$ makes the features of every row of that evaluation.
  - The new rows' features are out of sample for every per-slot model. Part 1's rows in the training folds are in sample, the compromise approved on 2026-12-04.
- **Time:** in part 1's stage 3, one chunk of one half at the 11 settings took 14–16.5 min of recording time for Sudoku and 11–14.5 for Maze, run 3 at a time on one A100. 12 chunks take about 2.7 h of recording time, so about 1–1.5 h of the A100, within Pablo's 2. Without the sample they are a little faster.

**Outputs.**
- **(a):** `data/p2/replays/<model>/<recording>/`.
- **(b):** `data/p2/recordings/<model>/<recording>/`, with the usual trajectory files.
- **Both have `route_a.npz`:**
  - `passes`; `names`, the 9 combinations `{mean,max,min}_slots_{mean,max,min}_layers`, slot pool first as in part 1; `vectors`, float32, indexed by problem, grid pass, name and hidden dimension.
  - For (a), part 1's four names must equal part 1's `route_a.npz` bit for bit.
- **Both have `route_b.npz`:**
  - `passes`; `versions` (`plus`, `minus`); `models`; `names`, the 12 combinations `{mean,max,min}_{1,4,16,ever}`; `vectors`, float32, indexed by problem, grid pass, version, model and name.
  - For (b) also `route_b_part1.npz`, in part 1's format.
  - The other loss's bundles can be applied at no extra cost, if Pablo wants to keep that choice open after stage 12.
- **Both have** `meta.json` with the version-2 study block and the bundles' hashes.

**Then:**
- A CPU check job in the form of `data/stage3_postflight.py` for (b), without the sampled block outputs, and of `data/stage5_postflight.py` for (a).
- A dashboard refresh, the repository rule after a recording.

**Disk:** about 37 GB.
- (b): one chunk of one half at the 11 settings takes 2.3 GB (Sudoku) and 2.5 GB (Maze) in part 1 without the sample. Route A's 9 vectors add about 0.6 and 0.2 GB, so the 12 chunks take about 33 GB.
- (a): about 3.8 GB.

### 5.4 Signals (CPU)

- **42 columns:** part 1's 29 pooled and history columns unchanged, then 9 new ones, then the 4 clock columns last (part 1's `Rows.clock` expects the clock last). The new ones: `entropy_min`, `log_gap_max`, `surprisal_min`, `margin_max`, `js_min`, `tv_min`, `token_changed_max`, `token_changed_min`, `entropy_untempered_min`.
- **Redundant columns, kept on purpose** (Pablo's uniform rule; trees ignore constant columns): `token_changed_max` equals the history's `answer_changed`, and several best-slot pools are near-constant (§10.3).
- **Source:** computed from each recording's `metrics.npz` and `step0.npz`. No GPU.

### 5.5 Heads and rows

- **Rows:** part 1's: the grid passes of every run, each weighing 1/(grid length). A has 240,000 rows on Sudoku, 120,000 on Maze and 14,336 on GSM8K.
- **$W$, $F$:** part 1's labels.
- **$F \mid W$:**
  - Fitted on the rows with $W = 1$ only. Part 1's row weights stay as they are, not renormalized per run, so that $p(W{=}1 \mid x)\,p(F{=}1 \mid x, W{=}1)$ estimates the joint under the measure the $W$ head uses.
  - It is still scored on every row: its logits feed the stacked models, and the chain multiplies it by $p(W)$.
  - Share of $F = 1$ among those rows on part 1's A, run-weighted: 39% (Sudoku), 72% (Maze), 73% (GSM8K).
- **3 cases:**
  - Classes: 0, right now ($W = 0$); 1, wrong now and ends wrong; 2, wrong now and ends right.
  - Shares on part 1's A: 85/6/9% (Sudoku), 82/13/5% (Maze), 31/51/19% (GSM8K).
  - Class 2 is empty at a run's last grid pass, where $W = F$.
- **Losses:** binary log-loss, and multinomial log-loss for 3 cases.

### 5.6 Routes

Every route reads $\ln s$, $t_s$, $\ln N$ and $\ln T$, and fits all 4 heads, the 3 cases with 3 outputs. All inputs of logistic models and GRUs are standardized on the training rows with run weights.

- **Signals:**
  - LightGBM gradient-boosted trees (§3 point 7), learning rate 0.05, no early stopping, no column or row subsampling (`feature_fraction` = 1 and `bagging_fraction` = 1, §3 point 4).
  - The complexity grid maps to `num_leaves`, `min_data_in_leaf` (a row count, like sklearn's `min_samples_leaf`) and `lambda_l2`.
  - LightGBM grows trees as part 1's sklearn `HistGradientBoostingClassifier` did: best-first, on 255 histogram bins. At stage 10, check on one grid point that the off option comes close to part 1's sklearn fit. Part 1's numbers stay a reference.
  - Tree counts are read off one fit per shape (`predict(raw_score=True, num_iteration=n)`). Multiclass natively for 3 cases.
- **Route A with PCA:**
  - In each fold, one PCA per vector (9) of standardized inputs with run weights (part 1's `fit_pca`), keeping 3 or 5 components.
  - Logistic regression (lbfgs) on the scores and the clock; multinomial for 3 cases.
- **Full-vector Route A:** logistic regression on the 9 vectors flattened ($9d$: 2,304 Maze, 4,608 Sudoku, 6,912 GSM8K) and the clock.
- **Route B+s, Route B−s:** logistic regression on the version's 12 features and the clock. Features follow part 1's per-fold rule (§5.9).
- **Combined A, Combined B+s, Combined B−s:** a boosted tree on the 42 signals and the source route's three cross-fitted logits ($W$, $F$, $F \mid W$), taken at that route's chosen complexity, for the same imbalance option. Part 1's Combined read two.
- **Recurrent:** §5.8.

### 5.7 Imbalance-aware option: focal loss

- **Loss.** For a row of class $y$ with predicted probabilities $p$: $\ell = -(1 - p_y)^\gamma \ln p_y$, with $\gamma = 2$. That is the softmax version for 3 cases, and the sigmoid version with $p_1 = \sigma(z)$, $p_0 = 1 - p_1$ for binary heads. Each term is multiplied by part 1's row weight. No $\alpha$ (§3 point 7).
- **Map back** to probabilities before anything uses the outputs (CV log-loss, stacking inputs, cutoffs, products, refits, tests): $q_k \propto 1/|h'(p_k)|$, with $|h'(p)| = (1-p)^{\gamma-1}\big[(1-p)/p - \gamma \ln p\big]$.
- **Binary heads, in log space from the logit $z$:**
  - $\ln|h'(\sigma(z))| = -(\gamma-1)\,\mathrm{softplus}(z) + \ln\big(e^{-z} + \gamma\,\mathrm{softplus}(-z)\big)$, and the same at $-z$ for the other class.
  - The mapped logit is $\ln|h'(\sigma(-z))| - \ln|h'(\sigma(z))|$.
  - For $z \gg 0$, evaluate the last term as $-z + \ln\big(1 + \gamma\,e^{z}\,\mathrm{softplus}(-z)\big)$, which tends to $-z + \ln(1+\gamma)$.
- **3 cases:** mapped log-probabilities $-\ln|h'(p_k)|$, normalized.
- **Exactness.** The map is exact for the population minimizer (§10.11), and approximate for fitted trees, penalized logistic models and GRUs, as the class-weight shift would have been. The CV log-loss of the mapped probabilities measures what is left.
- **Implementations:**
  - **Trees:** LightGBM with a custom objective giving the gradient and hessian of $\ell$ in the raw scores (per class for 3 cases).
    - The focal loss is not convex in the logit for confidently wrong rows: the second derivative is negative when a wrong row has $p_y < 0.058$, that is $z < -2.79$ for $y = 1$ (§10.11).
    - So the hessian is clipped below at a small positive value, $10^{-6}$ times the row weight.
    - LightGBM sets no starting score for a custom objective, so give it the log-odds of the class shares (`init_score`).
  - **Logistic models:** sklearn's `LogisticRegression` takes no custom loss. Minimize $C \sum_i w_i \ell_i + \tfrac{1}{2}\lVert\beta\rVert^2$ (sklearn's parameterization, intercept unpenalized) with `scipy.optimize.minimize` (L-BFGS-B, analytic gradient). The objective is not convex, so start from the log-loss solution of the same configuration.
  - **GRU:** the loss in PyTorch; early stopping on the fit's own loss.
- **Whole chain.** A stacked model with the option on reads base logits fitted with it on, after the map.

### 5.8 Recurrent

- **Inputs,** at each grid pass: the base route's cross-fitted logits for $W$, $F$ and $F \mid W$ (same option), $\ln s$, $t_s$, $\ln N$ and $\ln T$, standardized. 7 inputs.
- **Model:** one GRU layer with 4 or 8 units, then a linear layer to 1 logit (binary heads) or 3 (3 cases), at every grid pass. Weights: $3H(7 + H + 2)$ for the GRU plus the output layer, 161–435 in all.
- **Sequences:** each run is a sequence over its pass grid, 16 grid passes at $N$ = 32 and 32 at $N$ = 512. The state starts at zero at pass 1. Runs are padded and masked, and the model is causal. In use, it is updated at the grid passes only, where the rules fire.
- **Training:**
  - Loss: part 1's row weights, log-loss or multinomial log-loss.
  - Adam, learning rate 0.01, at most 300 epochs, batches of whole runs, weight decay as the option.
  - Epochs chosen by early stopping (patience 20) on 20% of the training problems, stratified by $F$ at the base setting as in stage 4. Then a refit on all training problems for that many epochs.
  - Seeds fixed per fold. PyTorch on the CPU, one thread per fit, fits in parallel.

### 5.9 Stacking protocol (Combined, Recurrent)

- **Part 1's protocol** (`combined_designs`):
  - In outer fold $f$, the stacked model trains on the rows of folds $g \neq f$. Their route logits come from route fits on the folds outside $\{f, g\}$: 10 pair fits per route, head and option.
  - It is scored on fold $f$ with the route's out-of-fold logits.
  - The final stacked model trains on all of A's out-of-fold logits. On B and C it reads the route refit on all of A.
- **Part 2 applies it to Combined and Recurrent:**
  - Pair fits for the three binary heads, at the route's chosen complexity, so stage 13 fits the base routes first.
  - $F \mid W$'s pair fits train on the $W = 1$ rows of their folds and predict all rows.
- **Route B:** part 1's rule. In outer fold $f$, the per-slot model of fold $f$ makes the features of every row of that evaluation, the new problems' rows included.
- **Not stacked further:** Recurrent on Combined would need route fits on 2 of 5 folds.

### 5.10 Stage 13, complexity (CPU)

- **CV:** each configuration runs the five folds over its options (SKETCH_P2.md table). Trees read 25, 50, 100, 200 and 400 trees off one fit per shape.
- **Choice:** the simplest option within one standard error of the best mean held-out log-loss (part 1's `one_se`). Simplicity orders:
  - trees: leaves, then larger L2, then larger leaf minimum, then fewer trees (part 1's `tree_simplicity`);
  - PCA: components, then $C$;
  - full vector and Route B: $C$;
  - GRU: units, then larger weight decay.
- **Order of fits:** base routes, then their pair fits, then Combined and Recurrent.
- **Logged for every candidate:** the training and held-out loss of each fold (part 1's `diagnostics`), and the overfitting, held out minus training, also relative.
- **Report to Pablo:**
  - the chosen option of each configuration;
  - the configurations whose choice sits on an edge of its grid;
  - the overfitting by model family.
  - If many sit on the simple edge, propose one extension of the grid.
- **Outputs, `data/p2/stage13/<task>/`:**
  - `cv.json`: every candidate.
  - `oof.npz`: the out-of-fold logits of every configuration at its chosen option, with part 1's row index, labels, folds and weights.
- **Jobs:** split by task, and by head on Sudoku if needed. At least 128 GB for Sudoku (§8.6).

**Outcome (2026-12-06).** Jobs `35655092` (Sudoku, `highmem`, 32 CPUs, 9 h 36 min), `35655093` (Maze, 16 CPUs, 1 h 54 min) and `35655094` (GSM8K, 8 CPUs, 1 h 23 min): 348.4 CPU-h, 0.70 CHF, above the 160–240 CPU-h estimate because each of Sudoku's full-vector 3-case fold units took 6.9–8.8 h. Peak memory 26.8 GiB (Sudoku, 32 workers), 9.6 and 7.0 GiB. All 240 configurations passed the checks (notebook 2026-12-06 16:38); one full-vector 3-case focal candidate on Sudoku ($C = 10^{-2}$, fold 3) hit the iteration limit and was not chosen. Reported to Pablo (notebook 2026-12-06 16:58):
- **Chosen options (one SE):** trees 2 leaves in 64 of 72, ≥ 1,600 rows per leaf in 67, L2 = 10 in 64; GRU 4 units in 95 of 96; PCA 3 components in 23 of 24; full-vector $C$ = $10^{-4}$ or $10^{-3}$ in all 24 (inside the grid); Route B's $C$ spread over its grid.
- **Edges:** the simple edge, as the one-SE rule favours, everywhere but the tree count, at its maximum of 400 in 31 of 72 (21 of Sudoku's 24, where the CV loss still fell 0.5–1.8 SE from 200 to 400 trees, most for $W$). The lowest-mean candidates sit at the complex edge more often (4 leaves 48/72; GRU decay $10^{-3}$ 84/96), within one SE of the choice. No extension proposed: at most about one SE to gain on Sudoku, and a changed grid changes the signature, which invalidates every saved part.
- **Overfitting at the chosen options** (held-out minus training log-loss over training, median per task): GRU −0.1 to +0.9%, Route B +1.3 to +2.1%, trees +4.3 to +5.8%, PCA +2.8 to +11.0%, full vector +19% (Sudoku), +46% (Maze), +95% (GSM8K).

### 5.11 Stage 14, choosing and refits (CPU)

- **Choice:** for each task and head, the configuration with the lowest mean CV log-loss among its 20 (10 routes × 2 options since stage 11; 26 before) (part 1's rule across routes: the minimum, not one standard error).
- **Refits:** every configuration, not only the chosen one, is refit on all of A at its chosen complexity. Stage 16 ranks them all on B, as part 1's stage 8 scored every finalist.
- **Outputs, `data/p2/stage14/<task>/`:** `selected.json`, `models.joblib` (with the GRUs' state dictionaries) and the hashes of the inputs.

**Outcome (2026-12-06).** Jobs `35762427` (Sudoku, 2 h 17 min), `35762428` (Maze, 18 min) and `35762429` (GSM8K, 11 min), each on `scicore-fast` with 8 CPUs: 22.0 CPU-h, 0.044 CHF; peak memory 9.3, 4.0 and 4.4 GiB. The longest unit was Sudoku's full-vector 3-case refit (2 h 16 min; the off fit is repeated as the focal fit's start). Before submitting, stage 14 run on the tests' synthetic task with forked workers and `models.joblib` reloaded from disk scored all 80 configurations identically (notebook 2026-12-06 17:01).
- **Chosen per head** (CV log-loss; runner-up's gap in SE of the chosen):

  | Task | $W$ | $F$ | $F \mid W$ | 3 cases |
  |---|---|---|---|---|
  | Sudoku | Combined A, off (0.0146; Signals +0.01) | Combined A, on (0.0475; +0.32) | Combined B+s, off (0.304; +0.03) | Signals, off (0.0624; +0.08) |
  | Maze | Recurrent on Signals, off (0.293; +0.82) | Recurrent on Signals, off (0.311; +1.41) | Combined B+s, off (0.394; +0.04) | Recurrent on Signals, on (0.370; +0.25) |
  | GSM8K | Recurrent on A full, on (0.375; +0.15) | Recurrent on A full, off (0.611; +0.51) | Recurrent on A full, on (0.444; +0.25) | Recurrent on A full, off (0.690; +0.42) |

  On GSM8K, whose A is part 1's, the best $W$'s CV log-loss is 0.375 against 0.385 for part 1's chosen head, and $F$'s 0.611 against 0.612.
- **Check** (`data/p2/stage14_check.py`, login CPU, 4 min; `stage14_check.json`): selections, hashes and signatures match stage 13; the 240 refits carry stage 13's chosen parameters; every logistic refit converged (≤ 159 iterations); every refit's in-sample log-loss on A is within 0.905–1.059 of stage 13's mean training loss at the same candidate. Route B's ratios sit above 1 (up to 1.06) because the refit reads each row's own fold per-slot model, which never saw it, while stage 13's fold fits read partly in-sample per-slot features; the GRUs' spread (0.905–1.036) comes from training on all of A's out-of-fold base logits instead of pair fits, with their own early-stopped epoch counts (Maze's chosen 3-case GRU: 140 epochs, against 10–105 in stage 13's folds).
- **GRU epoch cap:** 300 epochs were reached in 9% of GSM8K's stage 13 fits (two batches per epoch with 640 runs) and in none on Maze and Sudoku, nor in the fold fits of the four heads chosen on GSM8K (29–213 epochs).

### 5.12 Stage 15, cutoffs on A (CPU)

- **Scores per row, from the chosen heads' logits $u$:**

  | Way | Done score | Doomed score |
  |---|---|---|
  | AND | $-u_W$ | $\min(u_W, u_F)$ |
  | Product | $-u_W$ | $\ln\sigma(u_W) + \ln\sigma(u_F)$ |
  | Chain | $-u_W$ | $\ln\sigma(u_W) + \ln\sigma(u_{F \mid W})$ |
  | 3 cases | $\ln p(\text{right now})$ | $\ln p(\text{wrong now, ends wrong})$ |

- **Search:** `choose_thresholds` on A's out-of-fold logits (stage 13, at the chosen configurations), per task.
- **Argmax beside the 3 cases:** its fixed decisions are replayed with `replay_rules.replay` on indicator scores and cutoffs of 0.5, as in §10.1. It is reported only, never chosen.
- **Frozen before B and C are read:** `data/p2/stage15/thresholds.json`, with the hashes of stages 13 and 14.
- **Part 1's reference:** part 1's chosen heads and AND rule, with its frozen models and cutoffs (`data/stage6/`, `data/stage7/`), not refitted.
- **Baselines, both chosen on the larger A, from part 1's 15 signals at the grid** (`baseline_rules.py`'s cache, computed for the new recordings as well):
  - **Per setting:** part 1's form and search, refit. Output `data/p2/baseline_setting/choices.json`.
  - **For all settings:** part 1's scores, $q = \pm\log_{10} x$. For each rule, the signal whose rule alone saves the most passes with at most 1% false positives in every setting of A; then `choose_thresholds` jointly over all settings, one pair per task. Ties as in part 1: fewer false positives, then the order of `SPECS`. Output `data/p2/baseline_all/choices.json`.
  - Both are written before B and C are read.

**Outcome (2026-12-06).** At Pablo's go, on the login CPU, no Slurm job: `p2_decisions` (6 min 30 s, one thread, 0.9 GB) and `p2_baselines` (27 min, one thread, 1.6 GB; it first computed part 1's 15 signals of the 66 new recordings of A), side by side, then `data/p2/stage15_check.py` (75 s): 0.57 CPU-h. The per-way table is in [AGENTS.md](AGENTS.md#status-for-the-next-chat).
- **Frozen:** `stage15/thresholds.json` (sha256 `c1dad308…`), `baseline_setting/choices.json` (`7169f124…`), `baseline_all/choices.json` (`3b07fcb9…`). Nothing of B or C was read, and no signal file of B was computed.
- **Passes saved on A** (out-of-fold heads), AND, product, chain, 3 cases: Sudoku 96.9, 96.9, 96.7, 96.6%; Maze 30.9, 30.4, 30.9, 26.4%; GSM8K 10.4, 10.4, 10.4, 8.5%.
  - All four within 1% in every setting; false decisions 0.25–1.00% of the runs per rule.
  - AND, product and chain share $\tau_W$ on every task (0.0903, 0.0488, 0.0834): the joint search kept the done cutoff, as part 1's product rule did.
  - Among those three, the chain loses the fewest correct answers (89, 24 and 4, against 93–96, 37–38 and 7).
  - The 3 cases saves the least on Maze and GSM8K, with the fewest false positives in total (87 and 5, against 91–102 and 7–9).
  - False flags make at most 1.7 points of the passes saved (Maze AND), so the budget filling of RESEARCH_PLAN.md §7's proposed item is small here.
- **GSM8K's A is part 1's.** Part 2's AND saves 10.4% against part 1's 12.1%, with 4 false done against 2; a GSM8K setting has 128 runs, so 1 false positive per rule, and its cutoffs turn on a few runs.
- **Argmax** (reported only): 97.8, 98.5 and 97.3% saved; false done 3.7, 12.5 and 4.8%; false doomed 4.5, 6.4 and 34.8% of the runs; over the limit in every setting. §10.1's check with the product of part 1's heads gave 4.5–17.9% and 3.9–21.1%.
- **Baselines:** per setting 93.3, 3.2 and 5.8%; for all settings 91.7, 1.2 and 1.3%. GSM8K's per-setting choices equal part 1's exactly (same A), which checks the cache and the code path. The all-settings rules: Sudoku done at max JS ≤ 1.42 × 10⁻⁴, doomed at mean TV ≥ 0.971; Maze done at min log-gap ≥ 140.3, doomed at mean TV ≥ 0.875; GSM8K done at max entropy ≤ 2.7 × 10⁻²⁶, doomed at max top-1 surprisal ≥ 2.617.
- **Check:** a per-run replay written for the check reproduces every saved result of A; the limits hold; no neighboring pair of candidate cutoffs is better; the cutoffs in probability units decide like the score cutoffs except on rows sitting on a cutoff; the new recordings of A recompute to their cached signals.

**Redone on 2026-12-07 with Pablo's per-action criterion** (his request, before B and C were read). `lib/p2_cutoffs.py` does it, `p2_decisions` and `p2_baselines` call it, and stage 16's replays use its `replay_actions`. Criterion, decisions, outputs, check and results: [AGENTS.md](AGENTS.md#part-2-stage-15-redone-with-the-per-action-criterion).
- **Criterion:**
  - **Done** is chosen alone, with doomed a no-op: most passes saved, with at most $\lfloor P/100 \rfloor$ runs per setting stopped while wrong now and ending right.
  - **Doomed** is then chosen with that done cutoff fixed: most passes saved, with at most $\lfloor P/10 \rfloor$ runs per setting flagged while right now or wrong now and ending right.
  - **The baselines** choose their signals the same way.
- **Frozen:** `stage15/thresholds.json` (`feb4267f…`), `baseline_setting/choices.json` (`a48a522a…`) and `baseline_all/choices.json` (`d23441a6…`). The first stage 15, with its check, is in `data/p2/stage15_joint/`.
- **Check:** `data/p2/stage15_check.py`, 91 s, with an exhaustive search over every distinct score by another algorithm.
- **Passes saved on A,** AND, product, chain and 3 cases:
  - Sudoku: 97.8% for all four.
  - Maze: 96.2, 95.7, 96.6 and 97.9%.
  - GSM8K: 40.2, 40.3, 41.5 and 43.1%.
  - Answers lost: 555–634, 408–498 and 49–61.
- **Baselines,** per setting and for all settings: 96.5/94.8%, 96.4/69.9% and 84.5/63.9%.
- **Two findings wait for Pablo (§9):**
  1. Doomed fills its 10%, because a false flag also saves passes: 42–57% of the doomed flags are false on Sudoku and Maze.
  2. A "settled" signal suits the new done error better than $p(W)$, so on GSM8K A the baselines beat the heads. A done score on $p(\text{wrong now, ends right})$ (chain or 3 cases) would aim at it: 61.3% and 54.7% on GSM8K A, in the scratchpad.

### 5.13 Stage 16, test once and reports (CPU)

- **Scoring:** B (Sudoku and Maze B0–B3, GSM8K B0–B1) and C once, with the refits. Route B's features come from the per-slot models fitted on all of A0, and the stacked inputs from the base refits.
- **Replays:**
  - every way, and argmax beside the 3 cases;
  - both baselines;
  - part 1's reference, scored on all of B and C with part 1's frozen models: part 1's signals, Route A from 4 of the 9 vectors, and part 1's Route B features from `route_b_part1.npz`, or stage 5 for B0.
- **B0 was read in part 1** (stage 8 and both reports), and B1–B3 are fresh. Report B1–B3 alone too, as a check that part 2's choices do not lean on B0.
- **Heads:** part 1's ranking table, now 20 configurations per task and head. Rank by AUPRC on B and show AUROC, the CV loss on A and the overfitting gap on A. For the 3-case head, use the macro mean of the three one-vs-rest areas.
- **Factor summaries:** paired AUPRC differences on B with 2,000 resamples of whole problems, per route, head and task. Compare focal loss with log-loss, and Recurrent and Combined with their respective base routes at the same loss. Stage 11's comparison of B+s and B−s is in the [per-slot models report](route_b_perslot_models_report.ipynb).
- **Decisions:** part 1's measures for the 4 ways, argmax, part 1's reference and both baselines:
  - first stops;
  - the 3 cases at each pass, along the clock, by $N$ and $T$, and at the first stop;
  - macro F1 and macro AUPRC.
- **Form:** at Pablo's request, adapt [the decisions report](models_report.ipynb) and [the heads report](W_F_report.ipynb) in place. Their code remains in `lib/`. The decisions report keeps the done-only accuracy-preservation sweep for the shared $W$ score and the 3-case score.
- **Outputs:** `data/p2/stage16/` holds the four score archives, the aligned part 1 reference logits and `results.json`, including B1–B3. The two baseline replays are in `data/p2/baseline_setting/results.json` and `data/p2/baseline_all/results.json`.

**Stage 16 scoring outcome (2026-12-07).** Job 35990183 scored 103 recordings (17,460 runs) in 9 min 50 s on one sciCORE CPU. The 37 shared recordings reproduced the Part 1 reference logits. All Stage 15 hashes, first-stop counts and held-out head areas passed the checks. The all-settings baseline on GSM8K B and C saved more passes and preserved more accuracy than the four Part 2 learned ways. Job 35995124 executed both reports in 40 min 4 s on one CPU. Combined's paired AUPRC intervals against the base route were above zero in 16 of 16 Sudoku, 15 of 16 Maze and 7 of 16 GSM8K comparisons on B. [Reference numbers](../RESEARCH_PLAN.md#8-reference-numbers)

**Done-only report correction (2026-12-07).** Only a done flag stops the run. Net run-accuracy loss is correct answers lost minus correct answers gained, divided by all runs in the setting. `best_done_by_accuracy` in `lib/p2_cutoffs.py` sweeps the possible first done stops on A and chooses the cutoff with the most passes saved while net loss is at most one percentage point in every setting. Ties favor lower net loss and then a stricter cutoff. The two one-signal baselines choose their done signals under the same criterion. Part 1 AND and 3-case argmax use their original decisions for done.

The analysis uses the existing out-of-fold scores and signals of A, then replays the saved scores and signals of B and C. The original B and C results were already available when the cutoffs were recalibrated. The [reference numbers](../RESEARCH_PLAN.md#8-reference-numbers) give the done-only replays.

**Two first-stop assumptions (2026-12-07, Pablo's request).** The [decisions report](models_report.ipynb) pairs those done rules with the Stage 15 doomed rules on the saved B and C trajectories. Part 1 AND and 3-case argmax use their original rules. The first flag stops the run, done wins ties, and a flag at $N$ counts with zero passes saved.

- The opening tables keep the recorded answer at either flag.
- The three task figures of expected accuracy with a correct answer with probability $X$ at every doomed stop were removed from the report on 2026-12-11 (Pablo's request): that probability does not depend on the recorded answer, which is unrealistic.

**Joint accuracy cutoffs (2026-12-07, Pablo's request).** `p2_accuracy` jointly chooses the two cutoffs using the saved out-of-fold scores on A. It minimizes net answers lost under the keep-answer replay, with a cap of one percentage point in each setting. Among equally accurate pairs it chooses the most passes saved. The single-signal policies select both signals from all ordered pairs of the 15 existing signals, either per setting or across settings. Part 1 AND and 3-case argmax serve as references.

The search uses the prefix maxima at correctness changes to group cutoffs with the same run accuracy. It skips cutoffs that would stop too many runs before their first correct answer to offset with all possible gains. It tightens the chosen cutoffs to preserve early actions. The result is `data/p2/stage15_accuracy/thresholds.json`. The decisions report uses it for the replays and cutoffs and varies each done cutoff with its doomed cutoff held fixed. The heads report marks the new AND and 3-case operating points.

**AND with three cutoffs (2026-12-12, Pablo's request).** In the decisions report only, the AND rule is done $p(W) < \tau_1$, doomed $p(W) > \tau_2$ and $p(F) > \tau_3$ (until then $\min\{p(W), p(F)\} > 1-\tau_D$). `and_three_cutoffs` chooses the three on A with the same criterion, exactly (every candidate $\tau_3$, then the exact pair search above), into `data/p2/and_three_cutoffs/thresholds.json`. `stage15_accuracy` keeps the one doomed cutoff for the reset and heads reports. [Details](AGENTS.md#and-with-three-cutoffs-in-the-decisions-report)

## 6. Counts

- **Recordings:** the 69 replayed, and 132 new.
- **Problems:**

  | | Part 1 | Part 2 |
  |---|---|---|
  | Sudoku A + B | 250 + 250 | 1,000 + 1,000 |
  | Maze A + B | 125 + 125 | 500 + 500 |
  | GSM8K A + B + C | 128 + 128 + 64 | unchanged |

- **Per-slot models:** 2 versions × 2 losses × 6 fits × 3 tasks = 72 fitted for stage 11's comparison; then 18 B+s log-loss fits refit with a 4-value decay grid (72 early-stopping runs). The 18 refits are kept.
- **Configurations:** 10 routes × 2 options × 4 heads × 3 tasks = **240** since stage 11 (13 routes and 312 before B−s was dropped). Part 1: 6 routes × 2 heads × 3 tasks = 36.
- **Complexity candidates** per task, head and option:
  - trees: 3 routes × 8 shapes × 5 tree counts = 120 (160 before stage 11);
  - logistic: 6 + 4 + 3 = 13 (16);
  - Recurrent: 4 × 4 = 16 (20).
  - That makes 149, and × 4 heads × 2 options × 3 tasks = **3,576** (4,704 before stage 11). Part 1: 103 per task and head, 618 in all.
- **Fits:**
  - CV fits per task, head and option: 120 trees (8 shapes × 5 folds × 3 routes), 65 logistic and 160 GRU (early stopping and refit).
  - Over 24 task, head and option groups: about 8,300.
  - Plus about 720 pair fits for stacking and 240 refits: **about 9,300** (about 12,000 before stage 11).
- **Not crossed:** pairs of $W$ and $F$ configurations (26² = 676 per task). Each head is chosen alone, as in part 1, so there are **4 ways per task**, with argmax, part 1's reference and 2 baselines.

## 7. Cost

**GPU, about 3.5 A100-hours: 0.70 CHF internal.**
- Stage 11: 0.40 GPU-h in two jobs (done).
- Stage 12 (a): about 1.5–2 GPU-h.
- Stage 12 (b): about 1–1.5 GPU-h, within Pablo's 2.

**CPU fits, stages 13–14, about 140 CPU-h since stage 11 dropped B−s; 160–240 with a margin** (180 and 200–300 before; the items below are the earlier estimate). Scaled from part 1's stage 6, which took 22, 8.5 and 11.7 min on 8 CPUs for Sudoku, Maze and GSM8K. Sudoku took 2.93 CPU-h for 240 tree fits and 50 full-vector fits, that is about 26 CPU-s per tree fit and 84 per full-vector fit if they split it 60/40. A now has 4× the rows on Sudoku and Maze.
- **Trees:**
  - Per task, about 1,340 fits: 1,280 in CV and 60 pair fits for Recurrent on Signals.
  - Sudoku: 26 CPU-s × 4 × 1.3 × 1.29 ≈ 174 CPU-s per fit, about 65 CPU-h. The 4: rows. The 1.3: a 3-class fit grows 3 trees per iteration, and $F \mid W$ has 14% of the rows. The 1.29: 45 inputs instead of 35.
  - Maze about 32 CPU-h, GSM8K about 4.
  - In all: about 100 CPU-h. LightGBM is usually at least as fast as sklearn's trees; the focal objective adds one NumPy call per iteration.
- **Full-vector Route A:** about 220 fits per task, × 2.25 for the $9d$ inputs. Sudoku about 48 CPU-h, Maze about 12, GSM8K about 4: about 64 in all. Probably less, since a small $C$ converges faster.
- **Recurrent:** about 1,600 fits per task, 7–16 CPU-h in all.
- **The rest** (PCA, small logistic models, signals, cutoffs, baselines): about 5 CPU-h.

**CPU inside the GPU jobs, about 55 CPU-h.** Stage 11: 4 CPUs × 0.3 h ≈ 1. Stage 12: 16 × 3.2 h ≈ 51, plus its checks, about 3.

**Total: about 3.6 GPU-h and 210–300 CPU-h, about 1.2 CHF internal (about 4.5–5 CHF external academic); 260–360 CPU-h before stage 11.** Part 1 used 3.5 GPU-h and about 90 CPU-h, about 0.9 CHF. The estimate is rough, within a factor of 2.

**Wall clock:** stage 11 about 15–20 min; stage 12 about 3–3.5 h; stages 13–14 about 4–6 h with 32 CPUs per job, one or more jobs per task.

**Disk:** about 37 GB (§5.3), about 0.5–0.9 CHF a year at 15–25 CHF per TB-year.

## 8. Risks and caveats

1. **Few wrong problems, now eased.**
   - A will have 41 (Sudoku), 66 (Maze) and 66 (GSM8K) problems ending wrong at the base setting, and B 38 (Sudoku) and 69 (Maze).
   - Part 1's six models were not resolved apart on B; part 2's 26 per head may still mostly not be. Choosing the best of 26 by CV loss is optimistic on A (the winner's curse), and B will show by how much. Read the factor summaries across tasks and heads, not single winners.
2. **Exact replay.** Stage 12 (a) must reproduce the first recordings bit for bit, as stage 5 did on `sga03`. Another node, or a driver update, could break that. The check stops the job. Stage 12 (b) has no reference, but runs on the same node for consistency.
3. **Mixed Route B features within a CV fold** (§5.3 b). Part 1's training rows have in-sample per-slot features; the new rows' are out of sample. This is the approved compromise of 2026-12-04, now on a minority of rows.
4. **B0 was read in part 1** (§5.13).
5. **Stacking depth.** Pair fits use 3 of 5 folds, as part 1's Combined. Recurrent on full-vector Route A inherits that route's overfitting (part 1: 56–209%).
6. **Memory.** Full-vector Route A's design matrix on Sudoku is 240,000 × 4,612 in float64, about 8.9 GB per copy. Ask for at least 128 GB.
7. **The focal map back** (point 7) is exact only at the optimum. Fitted models are only approximately calibrated after it; their CV log-loss shows how far.
   - The focal loss is not convex in the logit, so fits can stop in a local optimum. The safeguards are clipped hessians for the trees and a log-loss start for the logistic models (§5.7).
8. **The cost estimate** is rough (§7).

## 9. Pending decisions

- **Pablo, before stage 10:** his go for stage 10, code. Given on 2026-12-05.
  - The agent's decisions were listed to him on 2026-12-05, and he raised no objection:
    - the clock and the log transform in the per-slot model;
    - Recurrent on the routes' logits, not on Combined;
    - $F \mid W$ in the stacked inputs;
    - the grids;
    - the new problems' folds, recorded without a sample of $h^{(k)}$;
    - focal loss without $\alpha$ on the heads;
    - LightGBM for all trees.
- **At stage 10, done:** LightGBM 4.6.0 (released 2025-02-15) pinned in `env/requirements.txt` and installed in the venv on sciCORE. The check of §5.6: at part 1's grid point (4 leaves, ≥ 400 rows, L2 = 1; Signals, both heads, part 1's folds of A), LightGBM's log-loss option gives a CV log-loss within 0.13–0.74% of part 1's sklearn trees on Sudoku and 0.01–1.65% on Maze, every difference inside part 1's standard error, with the same trend over 50–400 trees.
- **At stage 11, done 2026-12-06:** log-loss and B+s only, on Pablo's rules (§5.2).
- **GRU early stopping:** stage 13 used the existing absolute $10^{-4}$ minimum improvement (`p2_models.GRU_MIN_DELTA`, patience 20) on each fit's own loss. Comparing the loss scales for a possible relative rule remains open.
- **Stage 16 reports:** Pablo chose to adapt the two existing notebooks on 2026-12-07.
- **After stage 15's redo (2026-12-07), Pablo:**
  - **Doomed's 10%:** keep it as 10% of each setting's runs (frozen), or make it 10% of the doomed flags. The second saves 96.8–97.0%, 86.7–89.7% and 11.1–14.1% on A and loses 108–123, 50–53 and 3 answers.
  - **Done's score:** keep $p(W)$ (frozen), or use an estimate of $p(\text{wrong now, ends right})$, which aims at his done error (§5.12).
  - **`SKETCH_P2.md`:** its "Cutoffs" line still names part 1's search. It is his file, so it changes only if he asks.
- **Every job:** his confirmation, with GPU-hours and cost (AGENTS.md).

## 10. Checks behind the numbers

Run on 2026-12-05 on the login CPU, reading saved arrays only (no job). The scripts were throwaway; each check is described here so that it can be redone.

**1. Argmax on the 3 cases.**
- Method:
  - Inputs: stage 6's `oof.npz` and stage 7's selected routes. The rows' probabilities are $(1 - p_W,\ p_W p_F,\ p_W (1 - p_F))$, the product of part 1's heads, and each row takes its argmax.
  - Done fires where the argmax is right now, doomed where it is wrong now and ends wrong.
  - `replay_rules.replay` runs on indicator scores with cutoffs of 0.5.
- Result on A, per task:

  | | Sudoku | Maze | GSM8K |
  |---|---:|---:|---:|
  | False done | 125 of 2,750 (4.5%) | 246 of 1,375 (17.9%) | 68 of 640 (10.6%) |
  | False doomed | 108 (3.9%) | 85 (6.2%) | 135 (21.1%) |
  | Settings over 1% | 11 of 11 | 11 of 11 | 5 of 5 |
  | Passes saved | 97.8% | 98.5% | 90.9% |
  | Passes saved by the AND within the limit | 96.9% | 45.9% | 12.1% |

**2. Class balance.** From stage 6's `oof.npz`, run-weighted. The 3 cases on part 1's A: 85.1/5.8/9.1% (Sudoku), 82.4/12.7/4.9% (Maze), 30.6/50.6/18.8% (GSM8K). Rows with $W = 1$: 8,524, 5,272 and 9,863, with $F = 1$ in 39.1%, 72.2% and 72.9% of them.

**3. Pools and tails.**
- Method:
  - One recording of A per task: `sudoku-hard` A0 at $N$ = 128, $T$ = 1; `maze-hard` A0 at $N$ = 128, $T$ = 1; `gsm8k-ft50k` A0 at $N$ = 64, $T$ = 0.1.
  - Per-slot signals at the grid passes from `features.slot_signals`.
  - Measured: the share of rows whose min (or max) over the generated slots equals the recording's lowest (or highest) value of that signal; per-slot quantiles.
- Shares of rows at the floor (or ceiling):

  | Pool | Sudoku | Maze | GSM8K |
  |---|---:|---:|---:|
  | Min token change, 0 | 100% | 100% | 95% |
  | Min JS | 83% | 94% | 95% |
  | Min TV | 69% | 83% | 95% |
  | Min entropy | 0% (sd $2 \times 10^{-6}$) | 0% (sd $3 \times 10^{-6}$) | 100% |
  | Min top-1 surprisal | 5% | 0% | 100% |
  | Max margin, 1 | 30% | 4% | 100% |

- Per-slot 1% and 99% quantiles on Sudoku: entropy $6.6 \times 10^{-8}$ and 0.73; top-1 surprisal $2.9 \times 10^{-9}$ and 0.45; JS $1.7 \times 10^{-13}$ and 0.69; TV $4.6 \times 10^{-11}$ and 1; log-gap 0.78 and 20.9 (3 and 264 on GSM8K); margin 0.34 and 1.

**4. Part 1's choices** (`data/stage6/<task>/cv.json`):
- Every tree: 4 leaves, ≥ 400 rows per leaf, L2 = 1. Trees: 50 in every Maze and GSM8K fit except GSM8K Combined A for $W$ (100); 100–200 on Sudoku.
- Full-vector Route A: $C = 0.001$ except Sudoku $W$ (0.01).

**5. Wrong problems at the base setting in part 1's A.** Stage 4's log, `.cache/slurm/law-sw-slot-35359655.out`: Sudoku 2+2+2+2+3 = 11, Maze 3+3+3+3+4 = 16, GSM8K 13+13+14+13+13 = 66, over the five folds.

**6. Recording GPU time.** `data/queue.log`, the "GPU stage" minutes of each recording, summed per task and half:

| | A | B (with C for GSM8K) |
|---|---:|---:|
| Sudoku | 4.6 min | 2.2 min |
| Maze | 5.9 min | 3.3 min |
| GSM8K | 50.4 min | 67.5 min |

The wall time summed over the recordings was 16.5 and 13.9 min for Sudoku A0 and B0, and 14.5 and 11.4 for Maze. Stage 5's replays took about 6 min per chunk and half.

**7. Part 1's job accounting** (`sacct`):
- Stage 4, `35359655`: 3 min 54 s.
- Stage 5, `35496225`: 1 h 26 min 41 s with 16 CPUs.
- Stage 6, `35507616`: 42 min 31 s with 8 CPUs. The tasks' `cv.json` were written at 09:53, 10:01 and 10:13, after a 09:31 start.

**8. Top-2 surprisal over all settings of A.**
- Method: part 1's baseline cache (`data/baseline/signals/`, the 32 recordings of A) and `baseline_rules.scores`. Run-weighted AUROC and AUPRC (sklearn) for $W$ and $F$, and Spearman correlations.
- AUROC and AUPRC by task and head:

  | Task | Min top-2 surprisal, $W$ | Min log-gap, $W$ | Min top-2 surprisal, $F$ | Min log-gap, $F$ | Spearman |
  |---|---|---|---|---|---:|
  | Sudoku | 0.9914, 0.9642 | 0.9914, 0.9637 | 0.9282, 0.3157 | 0.9245, 0.2917 | 0.9996 |
  | Maze | 0.7844, 0.6143 | 0.7842, 0.6131 | 0.6951, 0.3360 | 0.6947, 0.3312 | 0.9999 |
  | GSM8K | 0.8040, 0.9019 | 0.8144, 0.9150 | 0.5714, 0.5558 | 0.5729, 0.5584 | 0.9587 |

- The mean versions correlate at 1.0000.
- On one recording per task (check 3), the top-2 pools against part 1's columns: Spearman 1.000, 1.000 and 0.992 for the min against `log_gap_min`; 1.000 for the mean against `log_gap_mean`.

**9. Wrong problems in the new chunks.**
- The learned-detection study's recordings at the base setting (`experiments_pablo/learned_detection/data/recordings/`, $N = 512$, $T = 1$, the same chunk seeds) were counted for argmax wrong at the last pass, chunks 0–3:

  | | A | B |
  |---|---|---|
  | Sudoku | 11, 7, 11, 12 (41) | 11, 10, 8, 9 (38) |
  | Maze | 16, 17, 14, 19 (66) | 12, 14, 16, 27 (69) |

- Those recordings are not bit-identical to this study's. A0's correctness matches on Maze but not on Sudoku, and the top-1 tokens differ on both, with the same counts for A0. So the new chunks are recorded again rather than reused.

**10. Disk per chunk** (`du`): Sudoku A0 at the 11 settings, 10.3 GB with 8.0 GB of sampled block outputs; B0 2.27 GB. Maze A0 11.5 GB with 9.0 GB; B0 2.50 GB. `route_a.npz` per chunk: 0.49 GB (Sudoku) and 0.12 GB (Maze) for 4 vectors.

**11. The focal map back** ($\gamma = 2$, no $\alpha$; NumPy and SciPy).
- **Binary:** for 999 true probabilities $q$ from 0.001 to 0.999, the minimizer $p^*$ of $q\,h(p) + (1-q)\,h(1-p)$ was found numerically. The map recovers $q$ to within $1.5 \times 10^{-8}$, and $p^*$ is monotone in $q$. Focal outputs are under-confident: $q = 0.01$ gives $p^* = 0.154$, and $q = 0.99$ gives $0.846$.
- **3 classes:** for 200 random $q$ (Dirichlet 0.5), the softmax minimizer was found with BFGS. The map recovers $q$ to within $6 \times 10^{-8}$.
- **Convexity:** the second derivative of $\ell$ in the logit is negative for $y = 1$ when $z < -2.79$, and for $y = 0$ when $z > 2.79$, down to $-0.047$.

## 11. Code and outputs

Done at stage 10, mostly as suggested here: part 1's modules keep their behavior, and the new code is in new modules or new functions. The modules as written, the decisions made while coding and the commands are in [AGENTS.md](AGENTS.md#part-2-code-and-commands). Differences from the suggestion: stage 12's queue is the new `p2_recordings.py` (part 1's `run_recordings.py` unchanged), with its check `p2_postflight.py`; the rows are in `p2_rows.py` and the model families in `p2_models.py`; the baselines are in `p2_baselines.py`, which reuses `baseline_rules.py` unchanged.

| Module in `lib/` | Part 2 role |
|---|---|
| `features.py` | add the 42-column pooled signals and the per-slot transform; part 1's functions unchanged |
| `train_route_b.py`, or a new `p2_route_b.py` | stage 11: B+s and B−s, clock inputs, transform, both losses |
| `hidden_states.py` | version 2: mode `third` (replay) and mode `first_v2` (new recording), with Route A's 9 vectors and Route B's 12 features from several bundles, part 1's included, in one pass; accept version-1 references |
| `run_recordings.py` | the 132 new recordings (chunks 1–3 of Sudoku and Maze) and the replays, written under `data/p2/`; part 1's 69 entries unchanged |
| new `p2_heads.py` | stages 13–14: folds of the new problems, routes, heads, options, complexity, stacking, Recurrent; focal loss for LightGBM (custom objective), the logistic models (SciPy) and the GRU, and the map back |
| `env/requirements.txt` (repo root) | add LightGBM, pinned |
| new `p2_decisions.py` | stage 15: the 4 ways, argmax beside, part 1's reference |
| `baseline_rules.py` | the per-setting refit and the all-settings mode on the larger A, writing under `data/p2/` |
| new `p2_evaluate.py` | stage 16: test once |
| new `test_p2_*.py` | CPU tests with generated data, as `test_stage1.py` and `test_stage4.py` |

Outputs: `data/p2/folds.json`, `route_b_models/`, `replays/`, `recordings/`, `stage13/` to `stage16/`, `baseline_setting/` and `baseline_all/`, all under `data/p2/`.
