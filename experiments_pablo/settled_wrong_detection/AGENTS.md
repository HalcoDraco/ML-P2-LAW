# settled_wrong_detection/: brief for agents

Pablo's study, started 2026-12-03. Read this file first whenever you work in this folder, then [SKETCH.md](SKETCH.md), the design. For part 2 (proposed 2026-12-05), also read [SKETCH_P2.md](SKETCH_P2.md), Pablo's short design, and [PLAN_P2.md](PLAN_P2.md), its details for agents. The repo's rules ([../../AGENTS.md](../../AGENTS.md)) and Pablo's ([../AGENTS.md](../AGENTS.md): notebook, plan, clusters) still apply.

**The settled detection report is finished (2026-12-10, Pablo's statement).** `settled_detection.ipynb` and its code (`lib/settled_detection.py`, `lib/test_settled_detection.py`, `data/p2/settled_detection/`) are closed. From now on, an instruction about this folder concerns the normal experiment (the stages, `models_report.ipynb` (until 2026-12-13 `report.ipynb`), `W_F_report.ipynb` and their code), not the settled detection report, unless Pablo explicitly names that report. Do not change it as a side effect of other work. On 2026-12-12 Pablo named it and had it restructured, with no choice redone ([Layout of 2026-12-12](#layout-of-2026-12-12)).

**Wording.**
- In this repo a *pass* is one pass of $f_\theta$ during sampling. When Pablo asks to work "pass by pass", he means **stage by stage**, through the stages listed at the end of this file.
- **Use terms Pablo has already used or agreed on.** Use plain descriptions in messages and reports for labels that appear only in the sketch, notation or instructions for agents. If a label is needed, define it in plain words the first time it appears.
- In messages, name a stage by its number and its name ("stage 3, first recordings"), and describe anything else by what it is.
- Never invent a label for Pablo's reports.
- **The paper calls the study *adaptive stopping*** (Pablo, 2026-12-13: "do not call the experiment settled and wrong detection"). The folder, the code and the other reports keep their names.
- Why: on 2026-12-03 Pablo did not know what "stage 1" meant, because the list had not been shown to him.

## What Pablo wants to know

At each pass $s$ of a LAW run, from what is visible while sampling:

1. **When to stop doing passes, or to intervene on them** (goal 2), because either:
   1. the answer is **already correct**, or
   2. the answer is **wrong, and more passes will not correct it**: it has settled on a wrong answer, or it loops over wrong answers.
2. **When the answer is wrong and more passes will not correct it** (1.2), so that he can act on it: raise $T$, or reset the whole problem.
3. *Optional, ideally:* the same as 2, per slot. **Which slots** to target, raising $T$ or resetting only those slots.

**Restated on 2026-12-05:** predicting $W$ and $F$ well is not the aim in itself. What counts is telling apart three cases at each pass, each with its decision: right now ($W = 0$, **done**: stop), wrong now and ends wrong ($W = 1$, $F = 1$, **doomed**: act), and wrong now but ends right ($W = 1$, $F = 0$: **continue**). Measure the models on these three, and **minimize the false positives of done and doomed**: a false negative can be caught at a later pass, a false positive cannot. [How the report measures it](#done-doomed-or-continue-and-the-product-rule)

## What the study must deliver

- **A good method and its models for goals 1 and 2, soon.** It need not be the optimum. Pablo wants it so that he can start thinking about how to act on wrong runs (2026-12-03).
- **The model is chosen by comparing** several ways of making the predictions and combining them, as `SKETCH.md` lays out: two heads, $W$ (wrong now) and $F$ (ends wrong), each from the best route.
- **Inputs come only from the model itself:** its predictions $\hat p$, its hidden states, the clock, $N$ and $T$. Never use an external check (a solver, a verifier, running the program, grid rules): that would be cheating.
- **Not used on a new task for now** (2026-12-03). Fitting on a handful of runs of a new task is a later aim, and this study does not test it.
- **At the end, show ROC curves** of the chosen model's predictions, one per head, on B, with the operating points. Pablo reads ROC curves directly.
- **Thresholds: few false positives,** even at large $N$. Pablo prefers false negatives, which a later pass can catch, to stopping or acting on runs that should go on. A per-pass rate must not add up over the passes of a long run.

## How to work

- **Pablo opens a new chat for each stage.** Start by reading this file, `SKETCH.md`, the current research plan and the latest notebook entries for the study. Before ending a stage, record the relevant decisions, commands, checks, output locations and remaining work in the Markdown files. The next chat should be able to continue from those files alone.
- **Pablo makes all Git commits himself.** Leave the work for him to commit.
- **Stage by stage, under Pablo's control.** For each stage:
  1. Propose it: what is tested, how, on which data, and what it costs.
  2. Wait for his approval.
  3. Do exactly that, report, and stop.

  Do not start the next stage without his approval. The same holds for adding a model, a target or a setting, and for changing a choice of the sketch. He must always know what is being tested and done.
- **Messages and reports to Pablo are short, visual, schematic and concise.** Lead with the answer. Use tables, small figures and one line per point. Leave out long prose and side material unless he asks for it.
- **Pablo answers at a high level** and does not read long documents. Decide the details yourself in line with his goals, and list each decision to him in one line.
- **Files written for agents can be more extensive**: this brief, plans, code docs. Put the detail there, not in messages to him.
- **Errors in the sketch:** say what is wrong and why, concisely, propose a fix, and wait for his decision. Never fix his sketch silently. Edit `SKETCH.md` only when he asks, with minimal changes, and list each change to him.
- Record every stage, run and decision in [../RESEARCH_NOTEBOOK.md](../RESEARCH_NOTEBOOK.md). On sciCORE, follow Pablo's cluster rules: no job without his confirmation, with its GPU-hours and cost.

## Files

**Only the Markdown files and the notebooks (four since 2026-12-09, five since 2026-12-11) stay at this folder's root; all the code is in `lib/`** (2026-12-05, Pablo's request). Each notebook keeps its text in Markdown cells and its code in the module of the same name in `lib/`: one setup cell imports the module and calls its `setup()`, then each code cell is one line that calls one function, which draws one table or figure. Change a table or figure in the module, never in the notebook, then restart the kernel or re-execute the notebook. The modules import each other relatively, as the package `experiments_pablo.settled_wrong_detection.lib`. Commands, jobs and notebook entries before 2026-12-05 13:45 ran them from this folder's root, as `experiments_pablo.settled_wrong_detection.<module>` and `experiments_pablo/settled_wrong_detection/run_recordings.py`.

| File | What |
|---|---|
| `AGENTS.md` | This brief: Pablo's goals, his preferences, how to work, the stages. `CLAUDE.md` imports it |
| `SKETCH.md` | The design: targets, decision rule, thresholds, models, data, protocol. Pablo's file, updated on 2026-12-03 with his decisions on the agent's review (notebook 2026-12-03 13:31) |
| `SKETCH_P2.md` | Part 2's design, for Pablo (2026-12-05, his request): the changes from part 1, the heads $F \mid W$ and 3 cases, the four ways to decide, 13 routes, the imbalance-aware option, the complexity grids, the count, the baselines, the 4× Sudoku and Maze problems and stages 9–16. Short and schematic; all of Pablo's decisions of 2026-12-05 are in |
| `PLAN_P2.md` | Part 2 for agents: Pablo's nine points, each decision with its reason and evidence, the design stage by stage, counts, cost, risks, pending decisions, the checks behind the numbers and a suggested code layout |
| `data/` | Git-ignored recordings and fits on sciCORE, including ≈ 40 GB of per-slot $h^{(k)}$ and the recordings' metrics |
| `lib/run_recordings.py` | Lists and queues the 69 recordings from the sketch. Its `STUDY`, `ROOT` and `DATA` are this folder, the repo's root and `data/` |
| `lib/recording_queue.py`, `lib/splits.json` | A100 scheduling, cost estimates, the settings grid and the fixed A/B problem splits used by both parts and the reset queues |
| `lib/hidden_states.py` | Records Route A and the sample of $h^{(k)}$, or applies Route B's per-slot models and checks the repeated trajectory. `scripts/record_trajectories.py` imports it |
| `lib/features.py` | Pass grid, labels $W$ and $F$, per-slot and pooled signals |
| `lib/train_route_b.py` | Fits Route B's per-slot models on A and saves the problem folds and fit diagnostics |
| `route_b_perslot_models_report.ipynb` | The report of Route B's per-slot models, on the held-out folds of A (until 2026-12-06 `route_b_stage_4_models_report.ipynb`, the stage 4 model alone; Pablo's request). It shows the model kept at stage 11 (B+s, log-loss, weight decay), in five sections: (1) a bar plot of held-out AUPRC by horizon and its mean for the six sets of per-slot fits (the kept one, the rest of stage 11's comparison, stage 4's), with a table of each mean minus the kept one's and its 95% interval over 2,000 problem resamples; (2) one 2×2 figure of F1 at the best threshold (the probability threshold with the highest F1 for each task and horizon, chosen on the same scores and printed under each F1), positive class rate, AUPRC and AUROC over all generated slots; (3) precision–recall (left) and ROC (right) curves in one 4×6 figure, the 0.5 and best thresholds marked; (4) the four metrics by pass (left) and along the clock $t$ in bins of 0.05 (right), one line per horizon, in one 4×6 figure; (5) "Metrics by generated slot", the positive class rate (log colors), AUPRC, F1 at the best threshold and AUROC per slot, gray where no change is observed (the notebook stops if those slots ever differ from the ones lacking both classes). It streams the sampled block outputs once for all six sets; executing it takes about 7 min on one login CPU |
| `lib/route_b_perslot_models_report.py` | The per-slot models report's code. `setup()` applies the style and scores the held-out folds of A with the six sets of fits on one thread (`scores()`, cached: `slot_scores()` streams, `compare_models()` gives the bars and table, `kept_results()` the rest), and `check_saved()` stops unless each set reproduces its saved held-out results (part 2's `training.json` files; part 1's `training.json` and `data/p2/stage11_check.json`); then one function per figure, in the notebook's order. [Method](#per-slot-models-report) |
| `lib/train_heads.py` | Fits and compares both heads on A using the saved folds, then refits the candidates on all of A |
| `lib/replay_rules.py` | Searches both thresholds jointly and counts the passes and errors at each run's first stop |
| `lib/evaluate_stopping.py` | Freezes the threshold pair for each task on A, scores B and C with the saved refits, and writes the test results and ROC curves |
| `models_report.ipynb` | Decisions report: until 2026-12-13 `report.ipynb`, the name in earlier bullets, sections and notebook entries (renamed and rewritten at Pablo's request). It shows the four learned rules at the reset report's most accurate cutoffs on A, for stopping at either flag, policy 1 and policy 5, on the reset report's test sets (Sudoku B, Maze B, GSM8K B and C pooled). Its order:<br>• **The chosen heads and the rules:** each rule's flags, their cases and their three uses.<br>• **Cases at the first flag:** three figures, one per use; red frames mark a flag outside its own case. Then results.<br>• **Macro F1 and macro AUPRC:** by pass and along the clock, then by $N$ and by $T$; F1 has a row per use. Then results.<br>• **Two tables:** the cutoffs as probabilities and, folded, the first flags by setting.<br>It executes in 3 min 24 s on the login CPU. From 2026-12-07 to 2026-12-13 it showed argmax, Part 1 AND and both baselines at the keep-answer cutoffs, the first stops on B1–B3, the done-only sweep and, from 2026-12-12, AND's three cutoffs (`lib/and_three_cutoffs.py`). Those views stay in `lib/report.py`. [Stage 16](#part-2-stage-16-test-once-and-reports) · [AND's three cutoffs](#and-with-three-cutoffs-in-the-decisions-report) · [This version](#the-decisions-report-at-the-most-accurate-cutoffs) |
| `W_F_report.ipynb` | Head report, updated in place for Part 2 on 2026-12-07. Precision–recall and ROC curves for $W$, $F$, $F \mid W$ and the 3-case head. Class balance, diagnostic areas by pass, clock and setting, ranks for the 20 configurations of each head, and paired differences on B. [Stage 16](#part-2-stage-16-test-once-and-reports) |
| `settled_detection.ipynb` | Settled detection report (2026-12-09, Pablo's request): one figure, accuracy preserved against passes saved on B and C, one curve per rule, with a rule's cutoffs chosen together on A for every target share of A's correct answers. Since 2026-12-10 also fixed truncation and the oracle, 95% bands, the area above 95% in each legend, and a table at the targets 100, 99, 98 and 95% with intervals. Since the evening of 2026-12-10 (Pablo's re-choice) its learned rules are Chain ($p(W)(1-p(F\mid W)) <$ cutoff), 3 cases ($p(\text{wrong now, ends right}) <$ cutoff) and the OR rule ($p(W) <$ cutoff 1 or $p(W)p(F) >$ cutoff 2), each with its heads chosen on A among every combination of configurations, and a table gives those heads and every rule's area on A. Since 2026-12-12 (Pablo's request) the figure comes first, then short results, the chosen heads, their cutoffs at the targets, the legend, the table at the targets and that table last, without its heads ([Layout](#layout-of-2026-12-12)). Since late that evening the heads are chosen by the area above 95% cross-validated over A's 5 folds (until then by the area on all of A, in sample: that version is in `data/p2/settled_detection/in_sample_2026-12-10/`); the four ways with stage 14's heads, and that version of the notebook, are in `data/p2/settled_detection/four_ways_2026-12-10/`. [Method](#settled-detection-report) |
| `lib/settled_detection.py` | The settled detection report's code: the exact joint cutoff search on A (`pair_staircase`, `search`, `combine_settings`), the learned rules' scores (`rule_scores`) and their heads' choice by the area above 95% cross-validated over A's folds (`cv_points`, `combination_area`, `combination_areas`, with `tightened_many` and `replayed_many`, the vectorized tightening and replay), `main()` writing `data/p2/settled_detection/choices.npz`, and the notebook's `setup()`, tables and figure (`chosen_on_A()`; `chosen_heads()`; `cutoffs_at_targets()`, with `cutoff_probabilities()`, the cutoffs as bounds on probabilities; `summary()`: curves, bands, areas and target values per rule and test set; `truncation_choices()`, `oracle_options()`). [Method](#settled-detection-report) |
| `lib/report.py` | Decisions report and shared chart functions. `case_rows()` checks every replay against the held-out results, on all tests and on B1–B3. `scores_by_snapshot()` evaluates the cases over passes, along the clock and at each setting. `done_tradeoff()` checks the two sweeps against the frozen cutoffs. Since 2026-12-12 its AND rule reads `and_three_cutoffs` (`case_rows()`, `case_scores()`, `accuracy_thresholds()`). Since 2026-12-13 no notebook calls these views, because the decisions report's code is `lib/models_report.py`. The module stays: the other reports import its style, chart and resampling functions |
| `lib/models_report.py` | The decisions report's code since 2026-12-13 (Pablo's request). It reads the reset report's most accurate cutoffs (`data/p2/reset_best_accuracy/results.json`) and stage 16's saved scores of B and C.<br>• `test_rows()` pools each test set's rows (GSM8K B and C together), with each row's decision for each use and rule.<br>• `first_flags()` replays each run to its first flag with `p2_cutoffs.replay_actions`.<br>• `setup()` runs `check()`, which stops on any of these mismatches:<br>&nbsp;&nbsp;◦ the runs and problems differ from the reset report's;<br>&nbsp;&nbsp;◦ stopping at either flag, accuracy and passes differ from its values by more than $10^{-12}$;<br>&nbsp;&nbsp;◦ under policies 1 and 5, the runs reset by case differ from its counts;<br>&nbsp;&nbsp;◦ the rows' decisions do not give the replays' first flags.<br>• `snapshot_scores()` gives macro F1 and macro AUPRC by pass, clock, $N$ and $T$, with AND's 95% band over 2,000 problem resamples.<br>[Method](#the-decisions-report-at-the-most-accurate-cutoffs) |
| `lib/test_models_report.py` | 3 CPU tests: the cutoffs as probabilities decide like the scores' cutoffs for every rule, on generated outputs; their formatting; and each row's decision, read up to the run's first flag, against `replay_actions`, on 30 generated grids with ties between done and doomed |
| `lib/and_three_cutoffs.py` | The AND rule with three cutoffs for the decisions report (2026-12-12, Pablo's request): done $p(W) < \tau_1$, doomed $p(W) > \tau_2$ and $p(F) > \tau_3$, chosen on A by the report's keep-answer criterion with an exact search (each candidate $\tau_3$, then `p2_cutoffs`' exact pair search for $\tau_1$ and $\tau_2$), tightened; writes `data/p2/and_three_cutoffs/thresholds.json` once; `and_policies()` reads it. Since 2026-12-13 only `lib/report.py`'s views use the three cutoffs. [Method](#and-with-three-cutoffs-in-the-decisions-report) |
| `lib/test_and_three_cutoffs.py` | 7 CPU tests: the doomed score against both comparisons and the old rule, the front values against every cutoff, the search and `tighten()` against every triple of cutoffs (30 generated cases, with ties; the strictest cutoffs), `choose()`'s checks, a case that needs $\tau_2 \ne \tau_3$, and the probability units |
| `lib/W_F_report.py` | Head report. Loads the Stage 13 out-of-fold scores, the Stage 14 selections and the Stage 16 refit scores. Recomputes metrics, compares models with 2,000 whole-problem resamples, and draws the head diagnostics. |
| `lib/product_rule.py` | The product rule (2026-12-05, Pablo's request): doomed when $p(W)\,p(F) > \theta$. Chooses the cutoffs on A with stage 7's search into `data/product_rule/threshold.json`, then replays B and C once into `data/product_rule/results.json`. [Details](#done-doomed-or-continue-and-the-product-rule) |
| `lib/test_product_rule.py` | Checks the product's score, its runs' rows and order, and a case where the product and the minimum disagree |
| `lib/test_stage1.py` | Small checks on the CPU with generated data |
| `lib/test_stage4.py` | Checks the per-slot targets, problem splits and saved models with generated data |
| `lib/test_replay_rules.py` | Checks the joint search against brute force and verifies the error budget and first-stop behavior |
| `lib/baseline_rules.py` | The single-threshold baseline (2026-12-04, Pablo's request): the old rules' form refitted on this study's runs, chosen on A for each setting and tested once on B and C, in `data/baseline/`. [Details](#single-threshold-baseline) |
| `lib/test_baseline_rules.py` | Checks the baseline's score orientation, each rule's search against brute force, and its thresholds in the signals' units |
| `lib/p2_route_b.py` | Part 2, stage 11: the per-slot models. The comparison fitted B+s and B−s, each with focal loss and log-loss (72 fits, job `35625944`); the kept models, B+s with log-loss, were refit with a weight-decay grid chosen inside each fit (`--versions plus --losses logloss --weight-decays 1e-4 0.1 1 10 --max-epochs 48`, job `35645456`). Held-out AUPRC and AUROC in `training.json` and `choice.md`; `--choose` records the loss. [Part 2's code](#part-2-code-and-commands) |
| `lib/p2_recordings.py` | Part 2, stage 12: the queue of the 69 replays (mode `third`) and the 132 new recordings (mode `first_v2`), with `--pilot` |
| `lib/p2_postflight.py` | Part 2, stage 12's CPU check of both kinds of recording, and the dashboard refresh. Since 2026-12-11 `verify_new` also checks GSM8K's new recordings (their problem ids are `gsm8k_test_index`, not `dataset_index`) |
| `lib/p2_rows.py` | Part 2's rows of A, B or C: the 42 signals, Route A's nine vectors, Route B's features, the four heads' labels, run weights, and the folds of `data/p2/folds.json` |
| `lib/p2_models.py` | Part 2's model families: focal loss and its map back, LightGBM (its own objective off, focal on), logistic regression on L-BFGS with implicit standardization, PCA, the GRU |
| `lib/p2_heads.py` | Part 2, stages 13 and 14: every configuration's complexity and CV on A, the pair fits for stacking, the choice per head, the refits on all of A, and the scoring of new rows |
| `lib/p2_cutoffs.py` | Part 2, stage 15 since 2026-12-07: Pablo's per-action criterion. Done is chosen alone (doomed a no-op), with at most 1% of each setting's runs stopped while wrong now and ending right. Doomed is then chosen with that done cutoff fixed, with at most 10% of each setting's runs flagged while right now or wrong now and ending right. Both maximize the passes saved. Also `replay_actions`, the replay with each run's action counted by its case at the stop. [Criterion and outcome](#part-2-stage-15-redone-with-the-per-action-criterion) |
| `lib/p2_decisions.py` | Part 2, stage 15: the four ways' cutoffs on A by the per-action criterion, and argmax beside the 3 cases; frozen in `data/p2/stage15/thresholds.json` on 2026-12-07 (the first, joint choice of 2026-12-06 is in `data/p2/stage15_joint/`). It refuses to overwrite `thresholds.json` |
| `lib/p2_baselines.py` | Part 2, stages 15 and 16: the one-signal baselines per setting and for all settings, chosen on the larger A by the per-action criterion (frozen in `data/p2/baseline_setting/` and `baseline_all/` on 2026-12-07; the first choice in `data/p2/stage15_joint/`), tested on B and C |
| `lib/p2_evaluate.py` | Part 2, stage 16. Scores B and C with all 240 refits and saves the aligned Part 1 reference logits. Writes the head metrics and first-stop results, also for B1–B3 alone. |
| `lib/test_p2_*.py` | Part 2's 35 CPU tests with generated data: `recorder`, `route_b`, `queue` (and rows, folds), `models`, `heads` (the whole pipeline, stacking without leaks), `decisions` (the ways, the per-action search against brute force, its replay by case, and the baselines' per-action choice) |
| `reset_policies.ipynb` | Resetting doomed runs, the report (2026-12-11; shortened 2026-12-12 at Pablo's request; since the evening of 2026-12-12 its policies are numbered by the most resets they make, policy 1 (full run) and policies 1 to 5). Since 2026-12-13 (Pablo's requests) every number in it uses cutoffs chosen on A, the most accurate ones except along the frontier's curves. Its order:
<br>• **Three figures:** passes taken against accuracy under policies 1 to 5, over the whole range and from 3 points below the full runs' accuracy (the frontier), with settled detection's Chain at its cutoffs for 100, 99 and 95% of A's correct answers in every panel (since 2026-12-13, Pablo's request; the zoom keeps the curves' range); then each policy and reference at its most accurate cutoffs on A, as accuracy minus the full run's and passes taken on the test sets, one mark per rule with its 95% interval.
<br>• **Their results:** 5 bullets.
<br>• **One reset of every run of A:** its two figures, then 2 results.
<br>• **One merged legend.**
<br>• **Every table:** the frontier's two choices; accuracy; passes and resets per run reset; the runs reset by case.
<br>• **The links.**
<br>It executes in 29 s on the login CPU with the kernel's start. [Method](#resetting-doomed-runs) · [Policies by their most resets](#policies-numbered-by-their-most-resets) · [Frontier](#passes-taken-against-accuracy-under-the-reset-policies) · [Most accurate cutoffs and this layout](#the-reset-report-at-the-most-accurate-cutoffs) |
| `lib/reset_policies.py` | Resetting doomed runs (2026-12-10, Pablo's request): the selection of the runs flagged doomed on B and C (`--select`, frozen in `data/p2/resets/selection.json`), the fresh runs' scores from stage 14's refits (checked against stage 16's archive on recorded runs), Pablo's policies (since 2026-12-12 numbered by the most resets they make: policy 1 (full run) and policies 1 to 5; `POLICIES`, `CHAIN`, `UP_TO`) and the references replayed per run, and `data/p2/resets/results.json` (the version of 2026-12-11, three policies under their old names, kept as `results_2026-12-11.json`); and the report's `setup()` (which replays every total again and checks it against `results.json`, and since 2026-12-11 `reset_cutoffs`' results too) and its tables and figures, `policy_1_*` for the cutoffs chosen for policy 1 (`policy_2_*` until the renaming). Since 2026-12-13 the report shows `accuracy_and_passes()`, `accuracy_table()`, `passes_table()` and `reset_runs_by_case()` from `reset_best_accuracy` instead (the most accurate cutoffs on A). This module's versions, at stage 15's cutoffs, stay here, and `rule_marks()` gained a `scale` argument. [Method](#resetting-doomed-runs) · [Renaming](#policies-numbered-by-their-most-resets) |
| `lib/reset_runs.py` | The fresh runs of the reset policies: the queue of 160 recordings (5 replicas of every selected run, seeds 401–405, recorded like stage 12's new recordings), `--check` and `--dashboard` |
| `lib/test_reset_policies.py` | 8 CPU tests of the reset policies on generated runs: every policy against a pass-by-pass simulation, the references against `replay_actions`, the policies' numbers (written out), policy 1 (full run)'s and policies 1 to 5's special cases, policy $k$'s limit of $k$ resets for every $k$, the $k$ consecutive fresh runs of each rotation, the replicas' stacking and the summary |
| `lib/reset_cutoffs.py` | Cutoffs for resetting doomed runs with policy 2, policy 1 since 2026-12-12 (2026-12-11, Pablo's request): the four ways' cutoffs chosen on A for the most expected correct answers when doomed resets the run, a reset counted with the reset experiment's statistics by its case at the flag (`gathered()`, from `data/p2/resets/results_2026-12-11.json`); the exact search (`search()`), `tighten()`, the expected replay, `data/p2/reset_cutoffs/thresholds.json` (written once), and policy 2 on B and C with the fresh runs (`policy_2()`, `per_run()`, `evaluate()`, `results.json`). [Method](#cutoffs-chosen-for-policy-2) |
| `lib/test_reset_cutoffs.py` | 4 CPU tests of `reset_cutoffs` on generated runs: the search against every pair of cutoffs (40 cases, with tied scores), rates of one, `tighten()` (same first flags, strictest), and policy 2 with and without fresh runs against `test_reset_policies`' pass-by-pass simulation and `reset_policies.outcomes` |
| `lib/reset_runs_a.py` | One reset of every run of A (2026-12-12, Pablo's request), for the reset report's first two figures: the queue of 98 recordings (each recording of A again with seed 500 + k for chunk $A_k$, recorded like stage 12's new recordings), shared by several GPU jobs (`run_shared()`, claims in `data/p2/resets_a/claims/`), and `--check`, which writes `data/p2/resets_a/runs.npz` (one row per run of A: its first right pass and end, and its fresh run's) and `verification.json`. The figures are `reset_policies.reset_by_ending()` and `reset_by_first_right()`. [Method](#one-reset-of-every-run-of-a) |
| `lib/test_reset_runs_a.py` | 7 CPU tests: one fresh recording per recording of A (same problems, order, $N$, $T$ and batch size; seed 500 + k), the shared queue (two simulated jobs make every recording once; a failure stops its job and keeps its claim), the first right pass, the figures' bins and their merging, and the share with its interval |
| `lib/reset_frontier_runs.py` | The fresh runs of the frontier of passes taken against accuracy (2026-12-12, Pablo's request): the queue of 907 recordings that give every run of A, B and C 5 fresh runs (A's replicas 2–5, seeds $100(r+4)+k$; B's and C's runs not selected on 2026-12-10, replicas 1–5, seeds $1000+100r+k$), shared by several GPU jobs (`reset_runs_a.run_shared()`, claims in `data/p2/reset_frontier/claims/`), and `--check` (stage 12's `verify_new`, the problems, and every fresh run's initial tokens against its recorded run's and its other replicas'). [Method](#passes-taken-against-accuracy-under-the-reset-policies) |
| `lib/reset_frontier_heads.py` | Out-of-fold heads for A's fresh runs: the four rules' configurations refitted per fold of A at stage 13's chosen candidates (base routes, then Combined and Recurrent on stage 13's saved pair logits), checked against stage 13's out-of-fold outputs (`check_fold()`, tolerance $10^{-5}$; `fit()` refuses to save otherwise), and `score_rows()`, fold $f$'s rows scored with fold $f$'s models. Outputs `data/p2/reset_frontier/fold_models/`. [Method](#passes-taken-against-accuracy-under-the-reset-policies) |
| `lib/reset_frontier.py` | The frontier (2026-12-12, Pablo's request): the fresh runs' scores (`--score`: A with the fold refits, B and C with stage 14's refits), every pair of cutoffs on a grid replayed under policies 1 to 5 on A, B and C at once (`--tables`, `setting_table()`), the corners of A's staircase and their replays (`--results`, checked against the reset report at stage 15's cutoffs), and the report's figures and tables at the top of `reset_policies.ipynb` (`passes_against_accuracy()`, `frontier_table()`). Since 2026-12-13 the figures also mark settled detection's Chain (`settled_points()`: `settled_detection`'s saved choices for 100, 99 and 95% of A's correct answers, replayed on the test set shown; it stops unless its runs, pass budget and full-run accuracy are the frontier's). For those tables `--results` also replays two choices per rule and policy run by run on the test set shown (`per_run()`, `point_on_test()`). The replays must equal the tables, and the accuracy minus the full runs' gets a 95% interval over problem resamples. [Method](#passes-taken-against-accuracy-under-the-reset-policies) |
| `lib/test_reset_frontier.py` | 6 CPU tests: every pair of cutoffs replays like `reset_policies.outcomes` for policies 1 to 5 (4 generated settings with tied scores, 62 pairs each), and so does the run-by-run replay at one pair, run by run (3 settings, 22 pairs each); the first hits, the corners against a brute-force staircase, the grid's ends, and the scores file read back and aligned with recorded runs in another order (one set of fresh runs unsorted, runs missing or doubled caught) |
| `lib/test_reset_frontier_heads.py` | 1 CPU test (4 min): stage 13 on the tests' generated task, then every fold's refits of all stacked configurations and two base ones reproduce its out-of-fold outputs (≤ $10^{-9}$), another fold's models do not, new rows of each fold are scored with that fold's models and per-slot Route B model only, and `subset()` keeps whole runs in order |
| `lib/reset_best_accuracy.py` | The reset report at the most accurate cutoffs on A (2026-12-13, Pablo's request). Per task, rule and policy or reference, it picks the pair with the highest accuracy on A on the frontier's grids: for policies 1 to 5, the frontier's first corner; for done alone, stopping at either flag and policy 1 (full run), A's tables computed here (`reference_tables()`). Each pair is replayed run by run on the test sets with `reset_policies.outcomes`, with 95% intervals and paired differences, into `data/p2/reset_best_accuracy/results.json`. It also holds the report's `accuracy_and_passes()`, `accuracy_table()`, `passes_table()` and `reset_runs_by_case()`. [Method](#the-reset-report-at-the-most-accurate-cutoffs) |
| `lib/test_reset_best_accuracy.py` | 3 CPU tests: A's tables of done alone, stopping at either flag and policy 1 (full run) against `reset_policies.outcomes`, pair by pair (4 generated settings with tied scores, 64 pairs each); the most accurate pair and its ties; and the Settings built from aligned runs listed in another order, which replay every policy and reference run by run like the originals |
| `lib/test_settled_detection.py` | 11 CPU tests of the settled detection report on generated runs: the pair search in both loop orders against every pair of cutoffs, the search over several pairs, the per-setting combination against every combination, the replay against `replay_actions`, the vectorized stops against first hits, the area above 95% (exact and against a fine sum), the band's first reach, the oracle against a brute-force dynamic program, with resampled weights, (2026-12-10 evening) the learned rules' scores against their formulas, and (late evening) the vectorized tightening and replay against `tighten_accuracy_pair` and `replay` at every pair of cutoffs, and every combination's cross-validated area against a reference by loops (one by one tightening, replay and exact fractions), with targets from 85% and from 0% |
| `paper/` | The paper-like report (2026-12-13, Pablo's request; a first draft he will refine): LaTeX in the layout of `BAIGES/interpretability/paper/`. `main.tex` (preamble, header, macros), `section.tex` (the main text, 3 pages), `appendix.tex` (5 pages; limits 3 + 7 since the third refinement), `tables/` and `figures/` (generated, never edit them: the tables and the appendix's figures by `lib/paper_assets.py`, Figures 1–3 by `lib/paper_figures.py` from `figures/data.json`), `main.pdf` (the built PDF, in git), built in place by VS Code's LaTeX Workshop, whose build files are git-ignored. Titled *Adaptive stopping* since 2026-12-13. [Paper](#paper-like-report) |
| `lib/paper_assets.py` | The paper's tables and the appendix's figures, read from the executed notebooks `settled_detection.ipynb`, `models_report.ipynb` and `reset_policies.ipynb`, so it needs no `data/` and runs on Pablo's laptop: each figure is a cell's PNG with its title cropped, each table a cell's HTML or Markdown table rewritten in LaTeX. [Paper](#paper-like-report) |
| `lib/paper_figures.py` | The paper's Figures 1–3, vector PDFs at its width and in its fonts (2026-12-13, Pablo's request). `export()` runs once on sciCORE (read-only, about 75 s on the login node) and writes `paper/figures/data.json` from the notebooks' own functions; `draw()` runs anywhere with the venv and TeX Live. [Figures](#paper-figures-of-2026-12-13) |

## Stages

On sciCORE, in this order. Each starts only when Pablo approves it, and ends with a short report to him. The 69 recordings are those of `SKETCH.md` "Data" (Sudoku 22, Maze 22, GSM8K 25; a recording is one chunk of problems at one setting, and a run one problem of it). Costs are rough; a job's request gives its own.

| Stage | What | Where | Rough cost |
|---|---|---|---|
| 0 | Review of the sketch, Pablo's decisions, sketch updated | here | done 2026-12-03 |
| 1 | **Code.** Route A's four vectors, the sample of per-slot $h^{(k)}$, and a recorder mode that applies Route B's per-slot models while sampling. The queue covers 69 recordings. The labels $W$, $F$ and the signals are implemented. Small tests on the CPU passed | login node, no job | done 2026-12-03, none |
| 2 | **Pilot**: every recording cut to 8 problems × 8 passes, to test the code end to end and measure sizes and times | GPU job `35276605` | done 2026-12-03, 0.13 GPU-h and 3.58 GB |
| 3 | **First recordings**, all 69: the signals, the correctness at every pass, Route A's four vectors and the sample of $h^{(k)}$ | GPU job `35313466`, CPU job `35354502` | done 2026-12-03, 1.87 GPU-h and 61.31 CPU-h, 50.63 GB of recordings |
| 4 | **Route B's per-slot models**: one per fold of A and one on all of A, for each task (18) | A100 job `35359655` | done 2026-12-03, 0.065 GPU-h and 0.26 CPU-h |
| 5 | **Second recordings**: the 69 again, with the per-slot models applied, giving Route B's 8 features. Every run matched stage 3 exactly | GPU job `35496225`, CPU job `35496226` | done 2026-12-04, 1.445 GPU-h and 23.13 CPU-h |
| 6 | **Fits on A** for heads $W$ and $F$: the signals model, Route A and its variant, Route B and Combined, chosen by cross-validation; the best route per head | CPU job `35507616` | done 2026-12-04, 5.67 CPU-h |
| 7 | **Thresholds**: replay the runs of A to choose $\tau_W$ and $\tau_D$ | CPU job `35513626` | done 2026-12-04, 0.052 CPU-h jointly with stage 8 |
| 8 | **Test, once**, on B and C: ROC curves of both heads, the done and doomed rules per setting, and a short report | same job | done 2026-12-04 |
| 9–16 | **Part 2** (proposed 2026-12-05): review, code, per-slot models, third recordings, complexity, fits on A, cutoffs on A, test once. [Stages](SKETCH_P2.md#stages) · [Details](PLAN_P2.md#5-design-stage-by-stage) · [Code and commands](#part-2-code-and-commands) | sciCORE | stages 9 and 10 done 2026-12-05; stage 11 done 2026-12-06 (jobs `35625944`, `35645456`: log-loss and B+s only, refit with weight decay); stages 12, 13 and 14 done 2026-12-06 (2.62 GPU-h, 415.4 CPU-h); stage 15 done 2026-12-06 on the login CPU (0.57 CPU-h, no job), and redone 2026-12-07 with Pablo's per-action criterion (login CPU, no job); stage 16 waits for Pablo's go |

For stage 6, Route A with PCA and Route B use fixed L2 regularization ($C = 1$) for both heads. The full-vector Route A variant chooses $C$ separately for each head by cross-validation on A. Fit the logistic-regression input scaling on the training problems in each fold. [Model design](SKETCH.md#models)

In all, about 3–4 GPU-h and a few tens of CPU-h: about 1 CHF at the internal rate, 3–5 at the external academic one.

## Status for the next chat

- **Stage 1, code, is complete.** Seven CPU tests passed. A synthetic CPU test also verified exact replay through both recording modes. The queue lists 22 Sudoku, 22 Maze and 25 GSM8K recordings in both the full and pilot plans. GPU use and Slurm cost were zero.
- **The extra GSM8K test is settled.** The queue uses the three replacements Pablo approved in the Data section of `SKETCH.md`. They occupy positions 11, 13 and 35 of the 64-question group. The five settings use seed 204. The pilot uses questions in positions 1 through 8.
- **Stage 2, pilot, complete (2026-12-03).** SciCORE job `35276605` on `a100` completed all 69 recordings of 8 problems by 8 passes in 7 min 44 s. Checked the labels, pooled features and hidden-state arrays, including 1,024 sampled problem-passes and 38 exact matches across repeated settings. The pilot recordings use 3.58 GB (3.48 GB sampled block outputs), at 0.034 CHF internal or 0.136 CHF external academic. Details are in the [research notebook](../RESEARCH_NOTEBOOK.md).
- **Stage 3, first recordings, complete on sciCORE (2026-12-03).** A100 job `35313466` completed all 69 recordings (9,850 runs, 1,288,320 problem-passes) in 1 h 52 min 13 s. The files take 50.63 GB, including 38.22 GB of sampled block outputs. Job `35354502` on `scicore-fast` with QoS `fast` verified all recordings and rebuilt the dashboard with the 69 full and 69 pilot recordings. See `data/stage3_verification.json` for the checks and the [research notebook](../RESEARCH_NOTEBOOK.md) for resources and costs.
- **Stage 4, Route B's per-slot models, complete on sciCORE (2026-12-03).** Job `35359655` on `a100` with QoS `a100-30min` fit all 18 models on 32 recordings of A with 4,328,340 sampled slots. All ten CPU tests passed. All three model bundles passed the recorder's load check, and the checks confirmed the fold assignments, early-stopping splits and held-out losses. The job took 3 min 54 s on one A100 and four CPUs (0.014 CHF internal or 0.054 CHF external academic). Outputs and fold assignments are in `data/route_b_models/`. [Commands](#fitting-route-bs-per-slot-models)
- **Stage 5, second recordings, complete on sciCORE (2026-12-04).** Job `35496225` replayed all 69 recordings exactly on `sga03`. Job `35496226` verified the eight features from each of the six models per task over 215,840 problem-passes on the grid, and refreshed the dashboard. The outputs take 42.5 MB. Stage 5 cost 0.335 CHF at the internal rate. [Commands and outputs](#second-recordings)
- **Stage 6, fits on A, complete on sciCORE (2026-12-04).** CPU job `35507616` fit both heads for all three tasks. The selected routes for $W$ and $F$ are Combined with Route A and Combined with Route B on Sudoku, signals for both on Maze, and Combined with Route A and full-vector Route A on GSM8K. The saved predictions and refits passed verification. [Command and outputs](#fitting-the-heads-on-a)
- **Stage 7, thresholds, complete on sciCORE (2026-12-04).** Job `35513626` froze one pair per task from 4,765 out-of-fold runs on A. Both rules met the 1% false-positive limit in every setting. [Exact thresholds](data/stage7/thresholds.json)
- **Stage 8, test once, complete on sciCORE (2026-12-04).** The same job evaluated 5,085 runs from 37 held-out recordings. On B the rules saved 97% of Sudoku passes, 40% of Maze passes and 14% of GSM8K passes. The done rule exceeded 1% in 2, 11 and 5 settings, respectively. GSM8K C saved 13% of passes and had one false doomed flag. [Report](models_report.ipynb)
- **The report is a notebook (2026-12-04, Pablo's request).** `report.ipynb` holds `REPORT.md`'s content, with every table and the ROC figure computed from the saved scores; `REPORT.md` and `head_rocs.png` were deleted. Its table rows equal the old report's, except the finalists' log-loss table, whose numbers moved into the model ranking on 2026-12-05. [Re-executing it](#thresholds-and-held-out-test)
- **Single-threshold baseline, complete on the login node (2026-12-04, Pablo's request).** The old rules' own numbers are not comparable with this study's, so Pablo approved refitting their form on this study's runs, one pair of thresholds per setting. On every test set the heads save more passes and lose fewer correct answers. Sudoku B: 97.0% of passes against 93.7%, with 28 answers lost against 75. Maze B: 40.3% against 4.5%, 0 against 33. GSM8K B: 13.8% against 6.8%, 12 against 17. GSM8K C: 13.4% against 8.4%, 1 against 14. The comparison is in the report. [Details](#single-threshold-baseline)
- **All models ranked, with the class balance and AUROC at each pass, in the report (2026-12-05, Pablo's request).** The metric is AUROC, because the share of wrong runs changes with the pass and the rules' cutoffs are far from 0.5. On B, no model beats the chosen one by a margin that a bootstrap over problems resolves. Tree models take the top three places on Sudoku, for both heads, and on GSM8K $W$. The three logistic models are resolved worse on Sudoku, and Route A with PCA also on GSM8K. Maze is not resolved, because only 12 of its 125 problems in B end wrong. At each pass, $W$'s AUROC on Maze and GSM8K falls from 0.95–0.97 at the first passes to 0.72–0.80 from pass 64; $F$ stays at 0.61–0.78. Ranked by AUPRC since later that day (below). [Method](#model-ranking-auprc-and-auroc-at-each-pass)
- **Code in `lib/`, and the notebooks only call it (2026-12-05, Pablo's request).** Only the Markdown files and the two notebooks stay at the root; each notebook is a setup cell and one line per table or figure. Only paths and imports changed. The 15 CPU tests passed, and both notebooks, re-executed on the login CPU, reproduced every output byte for byte. [Layout](#files)
- **AUPRC first, and the class balance along the clock, in the report (2026-12-05, Pablo's request, for the class imbalance).** The curves, the curves against one signal and the areas at each pass are each one 3×4 figure, precision–recall or AUPRC on the left and ROC or AUROC on the right; the class balance adds six panels along the clock $t$. The ranking and the curves' table lead with AUPRC, AUROC beside it. The ranking's two log-loss values became one change from A to B, plus a new column, the overfitting on A (held-out minus training loss of each fold). Three functions were renamed: `pr_and_roc_curves()`, `pr_and_roc_curves_against_one_signal()`, `auprc_and_auroc_at_each_pass()`. Results: no model beats the chosen one in AUPRC by a resolved margin; the heads beat the reference signal everywhere but Maze $F$, a tie near chance; full-vector Route A overfits A most on every task and head (held-out loss 56–209% above training), Route B least (3–17%). The change from A to B does not compare overfitting (method below). The notebook executes in 36 s; its unchanged tables are byte-identical, and the old AUROC values, bands, class balance and losses are reproduced exactly. [Method](#model-ranking-auprc-and-auroc-at-each-pass)
- **Done, doomed or continue, and the product rule, in the report (2026-12-05, Pablo's request).** A new section after the first table measures the three cases with both rules (≤ 4 figures, he asked; three are used): 3×3 matrices of case by decision at each grid pass and at the first stop, then the doomed flags at the first stop as the doomed cutoff varies, with a table of AUPRC per pass for the rows wrong now and ending wrong. The product's $\theta$ was chosen on A by stage 7's search, which kept $\tau_W$ on every task: 0.9136, 0.7718 and 0.8618 (current $1-\tau_D$: 0.9154, 0.8751, 0.8722). Results: the product changes the first decision of 3 of the 5,085 held-out runs and no false positive; across cutoffs it is never ahead on Sudoku and crosses the current rule on Maze and GSM8K; per pass its AUPRC is resolved lower on Sudoku and GSM8K (by 0.002–0.033). Of the false positives on the test sets, done made 62 (32 on runs that end wrong anyway), doomed 11 (all on runs wrong now that would end right). Done on the login CPU, no Slurm job; the 18 CPU tests passed and every earlier output of the notebook is byte-identical. [Details](#done-doomed-or-continue-and-the-product-rule)
- **The report split in two (2026-12-05, Pablo's request).** `report.ipynb` keeps the decisions, done, doomed or continue: the first-stop results, the three cases with the product rule, the rules against one signal with a threshold, the thresholds frozen on A and the counts by setting. `W_F_report.ipynb` has the heads $W$ and $F$: their precision–recall and ROC curves, the curves against the reference signal, all models ranked, the class balance and both areas at each pass. Their functions moved verbatim from `lib/report.py` to the new `lib/W_F_report.py`, which imports the shared loaders, style, AUPRC and `table()` from `report.py`. The text changed only in each report's title and lead findings (the heads' three are taken from their sections), in the cross-references between the two, and in a sentence defining the reference signal, which opens the heads' section "Against one signal". Both notebooks, re-executed on the login CPU (20 s and 25 s, no Slurm job), reproduce every output of the old report byte for byte. [Files](#files)
- **Macro F1 and macro AUPRC of the three cases, by pass and along the clock, in `report.ipynb` (2026-12-05, Pablo's request, for the class imbalance).** Two figures after the matrices at each pass, each with pass on the left and $t$ on the right, both rules on each test set, the current rule's 95% band. Results: macro F1 at the frozen cutoffs falls with the pass on Maze and GSM8K (0.49 → 0.21; 0.40 → 0.10 on B; 0.35 → 0.06 on C), as continue keeps nearly every row while fewer runs are wrong now and end right, and doomed never fires on Maze B; on Sudoku 0.45–0.74. Macro AUPRC stays above chance (1/3): 0.69–0.84, 0.64 → 0.41, 0.68 → 0.53, 0.64–0.77. The product's is higher at 44 of the 53 passes on Maze and GSM8K (paired interval), never lower, mostly through the case wrong now and ending right, which no rule acts on (on Maze also through wrong now and ending wrong, where neither rule flags a row of B); macro F1 is resolved apart only on Sudoku (product lower at 3 of 13 passes). The clock helpers, axes and `two_groups()` moved from `lib/W_F_report.py` to `lib/report.py` (`two_groups()` takes the panel grid). Both notebooks re-executed on the login CPU, no Slurm job; every earlier output is byte-identical, and the 18 CPU tests pass. [Method](#done-doomed-or-continue-and-the-product-rule)
- **Performance by $N$ and $T$ in both reports (2026-12-05, Pablo's request).** Four figures, each with $N$ on the left and $T$ on the right ($N$ at $T$ = 1, or 0.1 on GSM8K; $T$ at $N$ = 32 and 128 pooled, or 64 on GSM8K), each point over all grid passes of its settings with run weights. `report.ipynb`: macro F1 and macro AUPRC of the three cases, both rules, every test set. Macro F1 rises with $N$ on Sudoku (0.79 → 0.87) and with $T$ on GSM8K (0.20 → 0.27 on B, 0.32 on C), and stays at 0.25–0.27 on Maze; macro AUPRC barely moves; the product's macro AUPRC is higher at all 21 points of Maze and GSM8K. `W_F_report.ipynb`: AUPRC and AUROC of all models on B. Sudoku $F$ rises with $N$ (0.89 → 0.97); GSM8K $W$ rises with $T$ (0.93 → 0.98) as more runs are wrong, and GSM8K $F$ falls at $T = 1$ (0.64); the chosen heads' AUROC is at least 0.83 ($W$) and 0.62 ($F$) at every setting. `case_rows()` now prepares the rows for both of `report.py`'s loaders over time and by setting; `macro_by_snapshot` and `areas_by_snapshot` take optional run weights. Both notebooks re-executed on the login CPU (77 s together), no Slurm job; every earlier output is byte-identical, and the 18 CPU tests pass. [Method, heads](#model-ranking-auprc-and-auroc-at-each-pass) · [Method, three cases](#done-doomed-or-continue-and-the-product-rule)
- **Part 2; stage 9, review, done (2026-12-05, Pablo's request).** Stage 10, code, done the same evening (next bullet).
  - **What:** a retraining with his nine points: Route B with and without per-slot signals, a per-slot loss he chooses at stage 11 (focal or log-loss), an all-settings one-signal baseline, mean/max/min pooling, a Recurrent option, an imbalance-aware option (focal loss on the heads, off or on), a complexity stage, the chain rule and a 3-case head.
  - **Data:** 4× the Sudoku and Maze problems (chunks A1–A3 and B1–B3, 132 new recordings, within his 2 A100-h).
  - **Size and cost:** 312 configurations, about 3.5 GPU-h and 260–360 CPU-h, about 1.3 CHF internal.
  - **His decisions:**
    - 3 cases: cutoffs from the search, argmax beside them.
    - More problems.
    - Top-2 surprisal removed: it ranks rows like the log-gap, Spearman 0.9996–0.9999 over all settings of A on Sudoku and Maze.
  - **Point 7:**
    - Focal loss ($\gamma = 2$, no class weights). Its outputs are mapped back to probabilities in closed form (Charoenphakdee et al., CVPR 2021), so log-loss stays the criterion; the agent checked the map numerically.
    - Choosing by AUPRC instead would ignore calibration, which the combined rules use. It would also watch only the top of the ranking, and it is noisier.
    - All trees move to LightGBM, which Pablo approved installing.
  - [Sketch](SKETCH_P2.md) · [Plan](PLAN_P2.md)
- **Part 2; stage 10, code, done (2026-12-05, Pablo's go).** Stage 11, per-slot models, was submitted the same evening (next bullet).
  - **Code** for stages 11–16 in `lib/p2_*.py`, and a version-2 mode of the recorder (`--p2-route-b`). Part 1's code paths are unchanged: `features.py` and `hidden_states.py` only gained part 2's functions and classes. LightGBM 4.6.0 (February 2025) is pinned in `env/requirements.txt` and installed in the venv. [Code and commands](#part-2-code-and-commands)
  - **Tests:** the 26 new CPU tests and part 1's 18 pass (`lib/test_p2_*.py`; 30 s on the login CPU). Both of part 1's reports, re-executed to a scratch copy, reproduce every code-cell output byte for byte.
  - **Checks on real data (login CPU, no job):**
    - LightGBM's log-loss option against part 1's sklearn trees, at part 1's grid point of 4 leaves, ≥ 400 rows and L2 = 1 (Signals, both heads, part 1's folds of A): Sudoku CV log-loss within 0.13–0.74%, Maze within 0.01–1.65%, every difference inside part 1's standard error, with the same trend over the tree count.
    - Stage 11's inputs check: the folds recomputed from the sample equal part 1's, 4,328,340 sampled slots.
    - Part 2's 42 signals keep part 1's 33 columns bit for bit on real recordings of all three tasks.
  - **Checks on generated data (in the tests):**
    - The focal map recovers the population minimizer to 1.5 × 10⁻⁸ (binary).
    - The custom focal objective at γ = 0 reproduces LightGBM's own objective to 2 × 10⁻¹⁵.
    - The logistic fits equal sklearn's to 10⁻⁹.
    - The version-2 recorder reproduces part 1's four Route A vectors and part 1's Route B features bit for bit.
    - Forked workers give outputs identical to one process.
  - Nothing run on a GPU, no Slurm job, no cost.
- **Part 2; stage 11, per-slot models, done (2026-12-05 and 06, Pablo's go and his rules).**
  - **Kept:** B+s with log-loss, refit with a weight decay chosen inside each fit: `data/p2/route_b_models/` (bundles `<model>_plus_logloss.npz`, `training.json`, `choice.md`, `loss.json` written by `--choose logloss`). The stage 12 queue lists 201 recordings, each applying only `plus_logloss`. Focal loss and B−s are dropped: 240 configurations instead of 312 (`hidden_states.P2_ROUTE_B_VERSIONS`).
  - **Jobs:** the comparison `35625944` (`a100`, `sgc02`, 12 min 50 s, 0.214 GPU-h, 0.044 CHF; outputs moved to `data/p2/route_b_comparison/`) and the refit `35645456` (`a100-fast`, `sga06`, 11 min 7 s, 0.185 GPU-h, 0.039 CHF; log `.cache/slurm/law-sw-p2-slot-reg-35645456.out`). Study total: 3.908 GPU-h, 96.15 CPU-h, 0.973 CHF internal.
  - **Early stopping** uses a relative minimum improvement (0.3%), decided before the first job, because the focal loss is about ten times smaller than the log-loss.
  - **The comparison** (held out over A0's five folds, pooled, slot-weighted; mean AUPRC over the 4 horizons, focal / log-loss; focal minus log-loss with its 95% interval over 2,000 resamples of the problems):

    | Task | Version | Focal | Log-loss | Focal − log-loss |
    |---|---|---:|---:|---|
    | Sudoku | B+s | 0.574 | 0.575 | −0.002 (−0.009, +0.005) |
    | Sudoku | B−s | 0.394 | 0.392 | +0.002 (−0.003, +0.008) |
    | Maze | B+s | 0.245 | 0.263 | −0.017 (−0.039, +0.003) |
    | Maze | B−s | 0.009 | 0.057 | −0.048 (−0.075, −0.027) |
    | GSM8K | B+s | 0.618 | 0.628 | −0.010 (−0.014, −0.006) |
    | GSM8K | B−s | 0.547 | 0.557 | −0.010 (−0.014, −0.006) |

  - **Under- and overfitting** (Pablo's question; `data/p2/stage11_fit_check.py`, each fold model on its training problems against its held-out fold, pooled over the folds):
    - Underfitted: only Maze's B−s log-loss (all 6 fits at the 24-epoch maximum, still improving 4–10% over 4 epochs). Every other fit stopped on its own or was on a plateau, with the validation loss flat while the training loss kept falling.
    - No epoch-wise overfitting: early stopping took the validation minimum (the validation loss rose 0–3.5% after it).
    - Generalization gap of the loss: Sudoku +6–8% and GSM8K +13–15% for both losses, both versions and part 1's model; Maze +42% for B+s log-loss (AUPRC 0.465 in sample against 0.261 held out), +50% for focal, +57% for B−s, +28% for part 1's model.
  - **Decisions** (Pablo asked the agent to decide on his rules; notebook 2026-12-06 00:28):
    1. Focal dropped: fair on Sudoku and GSM8K (same gaps, no underfitting), where it ties or is resolved worse; on Maze it overfits more than log-loss. One loss serves all tasks, so refitting focal could not change the choice.
    2. B−s dropped with no refit: B+s reads B−s's inputs plus 8 signals, overfits less on Maze, and beats it held out on every task, resolved (+0.18, +0.21, +0.07). Caveat: in Combined the tree also sees the pooled signals, so the advantage is not strict there.
    3. No refit with more epochs: no kept model underfitted.
    4. B+s log-loss refit with regularization, since Maze overfits: AdamW's decay of $10^{-4}$ had shrunk the weights by about 0.2% per fit.
  - **The refit:** decay of $10^{-4}$, 0.1, 1 or 10 on the linear layer's weights only (not the bias or the layer mixing), chosen inside each fit on its own early-stopping problems (ties within 0.3% toward the larger decay), at most 48 epochs, part 1's seeds. Chosen: Sudoku $10^{-4}$ in 5 of 6 fits (fold 3: 0.1); Maze 0.1 in folds 1–4, 1 in fold 0, $10^{-4}$ for the fit on all of A (its own early-stopping problems); GSM8K 0.1 in all 6.
  - **Check of the refit** (`data/p2/stage11_reg_check.py`): regularized minus unregularized held-out mean AUPRC, Sudoku −0.001 (−0.004, +0.002), Maze +0.014 (−0.011, +0.040), GSM8K −0.002 (−0.004, +0.000), none resolved. On Maze the decay let early stopping run longer (27–47 epochs), raising the fit in sample (0.465 → 0.512) and held out (0.261 → 0.273); the gap stayed at +40%, and decays of 1 and 10 were worse on validation in every Maze fit, so what remains is the difference between mazes, not variance that weight decay removes.
  - **Against part 1's per-slot model** (the kept models): Sudoku −0.016 (−0.028, −0.004), Maze +0.045 (+0.003, +0.082), GSM8K −0.004 (−0.012, +0.003). Part 2's model adds the clock inputs and the log transform of the signals; the Sudoku drop is not attributed.
  - **Checks:** every recomputation from the saved bundles on the CPU equals the jobs' held-out losses and metrics to $2 \times 10^{-6}$; part 2's 29 CPU tests and part 1's stage 1 and 4 tests pass.
- **Part 2, stage 12, recordings, and stage 13, complexity, complete on sciCORE (2026-12-06).** All 201 recordings passed verification, and all 240 configurations passed the checks of their saved fold scores and complexity choices. Stages 12 and 13 used 2.620 GPU-h and 393.368 allocated CPU-h, costing 1.311 CHF internal. [Status and job IDs](PLAN_P2.md) · [Verification and accounting](../RESEARCH_NOTEBOOK.md)
  - **Stage 13's results** (reported to Pablo 2026-12-06): the one-SE choices sit on the simple edge (2 leaves 64/72, 4 GRU units 95/96, 3 PCA components 23/24), except the tree count, at its maximum of 400 in 31 of 72 (21 of Sudoku's 24, loss still falling 0.5–1.8 SE per doubling; no extension proposed: at most about one SE, and a changed grid invalidates every saved part). Full-vector $C$ always inside its grid. Overfitting at the chosen options: GRU ≈ 0%, Route B +1–2%, trees +4–6%, PCA +3–11%, full vector +19/46/95% (Sudoku/Maze/GSM8K). 348.4 CPU-h, above the 160–240 estimated, for Sudoku's full-vector 3-case fits. [Outcome](PLAN_P2.md#510-stage-13-complexity-cpu)
- **Per-slot models report (2026-12-06, Pablo's request).** `route_b_stage_4_models_report.ipynb` is now `route_b_perslot_models_report.ipynb`, with its code in `lib/route_b_perslot_models_report.py`.
  - **What changed:** it shows the per-slot model kept at stage 11 (B+s, log-loss, weight decay) instead of stage 4's. It opens with a bar plot of the six sets of per-slot fits tested. The precision–recall and ROC curves are side by side in one 4×6 figure, and a new 4×6 figure shows the four metrics by pass and along the clock, before the metrics by generated slot.
  - **Checks:** every set reproduces its saved held-out results.
  - **Results:** mean held-out AUPRC of the kept fits 0.574, 0.277 and 0.626 (Sudoku, Maze, GSM8K). Each other set's mean minus the kept fits', with its 95% interval:
    - B+s, log-loss without the chosen decay: +0.001, −0.014, +0.002; none resolved.
    - B+s, focal loss: −0.000, −0.031, −0.008; Maze and GSM8K resolved.
    - B−s: −0.18, −0.22 to −0.27, −0.07 to −0.08; all resolved.
    - Stage 4's model: +0.016 (resolved), −0.045 (resolved), +0.004.
  - **Cost:** executed on the login CPU in about 7 min, no Slurm job. [Method](#per-slot-models-report)
- **Part 2, stage 14, fits on A, complete on sciCORE (2026-12-06, Pablo's go).** Jobs `35762427` (Sudoku, 2 h 17 min), `35762428` (Maze, 18 min) and `35762429` (GSM8K, 11 min) on `scicore-fast`, 8 CPUs each: 22.0 CPU-h, 0.044 CHF; study total 6.528 GPU-h, 511.5 CPU-h, 2.329 CHF.
  - **Chosen per head** (lowest CV log-loss of 20): Sudoku $W$ Combined A, $F$ Combined A (focal), $F \mid W$ Combined B+s, 3 cases Signals; Maze $W$, $F$ Recurrent on Signals, $F \mid W$ Combined B+s, 3 cases Recurrent on Signals (focal); GSM8K Recurrent on full-vector Route A for all four ($W$ and $F \mid W$ focal). The runner-up is within 0.5 SE for 9 of 12 heads. GSM8K (same A as part 1): $W$ 0.375 against part 1's 0.385, $F$ 0.611 against 0.612.
  - **Outputs:** `data/p2/stage14/<task>/selected.json` and `models.joblib`, all 80 configurations per task refit on all of A at their chosen complexity, for stage 16.
  - **Checks:** `data/p2/stage14_check.py` (login CPU, 4 min): selections, hashes and parameters match stage 13, every logistic refit converged, in-sample log-loss within 0.905–1.059 of stage 13's training loss. Before the jobs, `models.joblib` reloaded from disk scored the tests' synthetic task identically. Nothing of B or C read.
  - Stage 15 followed the same evening (next bullet). [Outcome](PLAN_P2.md#511-stage-14-choosing-and-refits-cpu)
- **Part 2, stage 15, cutoffs on A, done on the login CPU (2026-12-06, Pablo's go; superseded on 2026-12-07 by his per-action criterion, next bullet).** No Slurm job and no cost: `p2_decisions` 6 min 30 s and `p2_baselines` 27 min, one thread each, side by side; 0.57 CPU-h with the check.
  - **Frozen before B and C are read** (nothing of B or C was read):
    - `data/p2/stage15/thresholds.json` (sha256 `c1dad308…`): each way's heads, score cutoffs, cutoffs in probability units and replay of A by setting, argmax's replay, and the hashes of stages 13 and 14 and of part 1's stage 7 thresholds.
    - `data/p2/baseline_setting/choices.json` (`7169f124…`) and `data/p2/baseline_all/choices.json` (`3b07fcb9…`).
    - Part 1's 15 signals for the 66 new recordings of A, added to `data/baseline/signals/`; part 1's 69 files are unchanged.
  - **The ways on A** (out-of-fold heads of stage 13 at stage 14's choice; runs 11,000, 5,500 and 640; flags with the false ones in parentheses):

    | Task | Way | Done when | Doomed when | Passes saved | Done | Doomed | Correct answers lost |
    |---|---|---|---|---:|---:|---:|---:|
    | Sudoku | AND | $p(W) < 0.0903$ | $\min\{p(W), p(F)\} > 0.9322$ | 96.9% | 10,272 (60) | 716 (42) | 96 |
    | Sudoku | Product | same | $p(W)\,p(F) > 0.9318$ | 96.9% | 10,275 (60) | 712 (39) | 93 |
    | Sudoku | Chain | same | $p(W)\,p(F \mid W) > 0.9314$ | 96.7% | 10,279 (60) | 699 (35) | 89 |
    | Sudoku | 3 cases | $p(\text{right now}) > 0.9104$ | $p(\text{wrong, ends wrong}) > 0.9465$ | 96.6% | 10,287 (75) | 688 (28) | 96 |
    | Maze | AND | $p(W) < 0.0488$ | $\min > 0.8300$ | 30.9% | 1,586 (55) | 220 (47) | 38 |
    | Maze | Product | same | $> 0.7873$ | 30.4% | 1,586 (55) | 196 (47) | 37 |
    | Maze | Chain | same | $> 0.7635$ | 30.9% | 1,586 (55) | 223 (36) | 24 |
    | Maze | 3 cases | $> 0.9462$ | $> 0.7571$ | 26.4% | 1,326 (45) | 172 (42) | 26 |
    | GSM8K | AND | $p(W) < 0.0834$ | $\min > 0.8104$ | 10.4% | 38 (4) | 25 (5) | 7 |
    | GSM8K | Product | same | $> 0.8079$ | 10.4% | 38 (4) | 25 (5) | 7 |
    | GSM8K | Chain | same | $> 0.9003$ | 10.4% | 38 (4) | 24 (3) | 4 |
    | GSM8K | 3 cases | $> 0.8650$ | $> 0.8712$ | 8.5% | 45 (2) | 12 (3) | 1 |

    - Every way meets the 1% limit in every setting; the false decisions are 0.25–1.00% of the runs per rule (1.00%: Maze's done, 55 runs). False flags make at most 1.7 points of the passes saved (Maze AND).
    - Part 1's AND on part 1's A: 96.9, 45.9 and 12.1% (Sudoku and Maze: A0 only, a quarter of part 2's A, so not comparable; GSM8K: the same A, where part 2's AND saves 10.4% with 4 false done and 5 false doomed against part 1's 2 and 5).
  - **Argmax beside the 3 cases** (reported only): 97.8, 98.5 and 97.3% of passes saved, but false done 3.7, 12.5 and 4.8% and false doomed 4.5, 6.4 and 34.8% of the runs, over the limit in every setting; 839, 541 and 236 correct answers lost.
  - **Baselines on A** (passes saved): per setting 93.3, 3.2 and 5.8% (GSM8K identical to part 1's choices, as its A is unchanged); for all settings 91.7, 1.2 and 1.3%, with done at max JS ≤ 1.42 × 10⁻⁴, min log-gap ≥ 140.3 and max entropy ≤ 2.7 × 10⁻²⁶, and doomed at mean TV ≥ 0.971, mean TV ≥ 0.875 and max top-1 surprisal ≥ 2.617. Their doomed flags are often false: 109 of 174, 55 of 130 and 5 of 32 per setting; 86 of 103, 53 of 64 and 1 of 10 for all settings.
  - **Check** (`data/p2/stage15_check.py`, login CPU, 75 s; `stage15_check.json` and `.log`): a per-run replay written for the check reproduces every saved result of A (4 ways, argmax, both baselines, every setting); every way and baseline within the 1% limit; no neighboring pair of candidate cutoffs saves more within the limit; the cutoffs in probability units decide like the score cutoffs except on rows sitting on a cutoff; the 66 new recordings of A recompute to their cached signals; no signal file exists for the new recordings of B; part 1's cache unchanged.
  - **Next:** stage 16, test once on B and C (`p2_baselines --test`, `p2_evaluate`; a CPU job, Sudoku's B has 240,000 rows), after Pablo's go, with the form of the reports his choice (PLAN_P2.md §5.13). `p2_evaluate`'s docstring still says 104 configurations per task, the count before stage 11 dropped B−s; the code scores the 80 of `models.joblib`. [Outcome](PLAN_P2.md#512-stage-15-cutoffs-on-a-cpu)
- **Part 2, stage 15 redone with Pablo's per-action criterion (2026-12-07, his request, before B and C were read).** Login CPU, no Slurm job, no cost.
  - **Criterion:** done alone (doomed a no-op): most passes saved, with at most 1% of each setting's runs stopped while wrong now and ending right; a stop while wrong now and ending wrong is not counted. Then doomed with that done cutoff fixed: most passes saved, with at most 10% of each setting's runs flagged while right now or wrong now and ending right. Done wins a tie. The same for both one-signal baselines.
  - **Frozen:** `data/p2/stage15/thresholds.json` (`feb4267f…`), `baseline_setting/choices.json` (`a48a522a…`), `baseline_all/choices.json` (`d23441a6…`). The first stage 15 is in `data/p2/stage15_joint/`. Check passed (`data/p2/stage15_check.py`, 91 s).
  - **On A, passes saved:** AND, product, chain, 3 cases: Sudoku 97.8% each (was 96.6–96.9%); Maze 96.2, 95.7, 96.6, 97.9% (was 26.4–30.9%); GSM8K 40.2, 40.3, 41.5, 43.1% (was 8.5–10.4%). Correct answers lost: 555–634, 408–498 and 49–61 (was 89–96, 24–38 and 1–7).
  - **Findings, reported to Pablo:** (1) doomed fills its 10%, because a false flag also saves passes: 42–57% of doomed flags are false on Sudoku and Maze. (2) Done's new error makes a "settled" signal the better done score: on GSM8K the baselines save 63.9–84.5% against the heads' 40–43%. A done score on p(wrong now, ends right) would aim at the new error. Both are his to decide.
  - **Next:** Pablo's answer on the two findings, then stage 16 after his go. `SKETCH_P2.md`'s "Cutoffs" line still describes part 1's search (his file, not edited). [Criterion, decisions and results](#part-2-stage-15-redone-with-the-per-action-criterion)
- **Part 2, stage 16, test once (Pablo's request, 2026-12-07).** The two existing reports are adapted in place for the Part 2 models and recordings. Job 35990183 scored B and C and replayed both baselines. Job 35995124 executed both notebooks. The jobs used 0.832 CPU-h and CHF 0.00166 internal. [Stage 16](#part-2-stage-16-test-once-and-reports)
- **Settled detection report (2026-12-09, Pablo's request).** `settled_detection.ipynb`, one figure: accuracy preserved against passes saved on B and C, one curve per rule, with both cutoffs (and a baseline's two signals) chosen together on A for every target share of A's correct answers, and each curve's area. Login CPU, no Slurm job; 5 new CPU tests pass.
  - **Areas** (B; C): Sudoku 3 cases 98.54, Chain 98.53, Product and AND 98.52, one signal across settings 98.37, per setting 98.22. Maze: per setting 98.70, across 98.69, AND 98.47, Product 98.45, Chain 98.37, 3 cases 98.07. GSM8K: across 93.59 (91.39), per setting 90.99 (87.84), 3 cases 83.14 (81.36), Chain 80.95 (80.66), Product 80.77 (80.03), AND 80.73 (80.13).
  - **At the cutoffs for 100% of A:** Sudoku every rule saves 92.9–93.9% on B, keeping 99.7–100%. GSM8K: one signal across settings saves 44.4% / 43.7% keeping 99.5% / 98.9%; the learned rules 11–16%; per setting 75% but keeps 93.7% / 90.2% (it does not carry over from A). Maze: per setting 90.9% (99.6%), 3 cases 65.5% (99.0%), AND and Product 36.5% (99.8%), across settings 9.7%.
  - [Method](#settled-detection-report)
- **Settled detection report: references, area above 95%, intervals (2026-12-10, Pablo's request).** Login CPU, no Slurm job; `choices.npz` unchanged; 8 CPU tests pass; the notebook executes in about 2 min.
  - **Added:** fixed truncation (every run stops at grid pass $k$, one $k$ chosen on A for every target) and the oracle; the area above 95% replaces the full area; a table at the targets 100, 99, 98 and 95%; 95% bands and intervals over 2,000 problem resamples.
  - **Area above 95%, B (C):** GSM8K one signal across settings 71.5 (58.1), fixed truncation 49.4 (43.7), per setting 27.8 (18.0), learned rules 12.5–16.5 (9.4–15.2), oracle 94.2 (92.7). Sudoku: 3 cases 96.8, AND, Product and Chain 96.5, across settings 96.2, per setting and truncation 93.7, oracle 98.1. Maze: both baselines 92.4, AND 87.3, Product 86.9, Chain 85.3, 3 cases 79.9, truncation 77.5, oracle 98.7.
  - **Paired differences** (95% interval): GSM8K truncation minus AND +33.0 [+25.5, +39.2] on B, +30.3 [+18.2, +42.1] on C; across settings minus truncation +22.0 [+11.5, +30.3] on B, +14.4 [−3.4, +26.7] on C. Sudoku 3 cases minus across settings +0.6 [−0.3, +1.4]; AND minus truncation +2.8 [+1.8, +3.8]; across minus per setting +2.5 [+1.2, +4.1]. Maze per setting minus AND +5.0 [+0.7, +10.6]; across minus AND +5.1 [−2.0, +14.0]; 3 cases minus across −12.6 [−23.7, −3.1].
  - **GSM8K's truncation at 99%** stops every run at pass 64: 44.4% saved, 100% kept on B and 98.9% on C.
  - [Method](#additions-of-2026-12-10-references-area-above-95-intervals)
- **Settled detection report: learned rules re-chosen on A (2026-12-10 evening, Pablo's request).** No training, login CPU (4 worker processes, 19 min 19 s, 0.86 CPU-h), no Slurm job; 10 CPU tests pass; the notebook executes in 91 s. Three rules replace the four ways: Chain ($p(W)(1-p(F\mid W)) <$ cutoff), 3 cases ($p(\text{wrong now, ends right}) <$ cutoff) and the OR rule ($p(W) <$ cutoff 1 or $p(W)p(F) >$ cutoff 2), each with its heads chosen among every combination of the 20 configurations per head (400, 20, 400) by the area above 95% of its staircase on A. Baselines, truncation and oracle unchanged (the baselines' choices are identical to the previous file's).
  - **Area above 95%, B (C):** GSM8K one signal across settings 71.5 (58.1), Chain 65.2 (53.4), 3 cases 63.7 (61.4), truncation 49.4 (43.7), OR rule 45.7 (47.7), per setting 27.8 (18.0), oracle 94.2 (92.7). Maze: Chain 94.2, baselines 92.4, OR rule 90.9, 3 cases 85.3, truncation 77.5, oracle 98.7. Sudoku: Chain and 3 cases 97.1, OR rule 96.5, across settings 96.2, per setting and truncation 93.7, oracle 98.1. The four ways had 12.5–16.5 (9.4–15.2), 79.9–87.3 and 96.5–96.8.
  - **Paired differences** (95% interval): GSM8K Chain minus across settings −6.3 [−21.4, +6.8] on B, 3 cases minus it +3.3 [−13.1, +20.8] on C; Chain minus per setting +37.3 [+13.9, +53.4] on B. Maze Chain minus across settings +1.8 [−0.1, +4.1], minus truncation +16.8 [+11.2, +22.1]; 3 cases minus across −7.1 [−13.5, −1.5]. Sudoku Chain minus across settings +0.9 [+0.3, +1.4], minus per setting +3.4 [+2.1, +5.0]. Oracle minus the best rule: Sudoku 1.0, Maze 4.5, GSM8K 22.8 (31.2).
  - **Heads chosen** (in the notebook's first table): GSM8K Chain $W$ Route B+s focal, $F\mid W$ Combined B+s log-loss; 3 cases Route B+s log-loss. Maze Chain $W$ Combined A focal, $F\mid W$ Route B+s focal. Sudoku Chain $W$ Recurrent · Signals focal, $F\mid W$ Combined A focal. On A, stage 14's heads rank 349 of 400 for GSM8K's Chain (60.2 against 80.1).
  - **From A to B and C** the learned rules save more and keep less at each target (Maze Chain keeps 97.5% at the 99% target), and lose 14–27 points of area on GSM8K (one signal across settings 5–19).
  - [Method](#re-choice-of-2026-12-10-the-learned-rules-heads-chosen-on-a)
- **Settled detection report: heads chosen by cross-validation on A (2026-12-10 late evening, Pablo's request).** No training, login CPU (4 worker processes, 50 min 36 s, 2.9 CPU-h), no Slurm job; 11 CPU tests pass; the notebook executes in 90 s. Each combination's area above 95% is cross-validated over A's 5 folds (cutoffs chosen on 4, replayed on the fifth, pooled at each target), the largest is kept, and its cutoffs are then chosen on all of A. All nine learned rules changed heads; baselines, truncation and oracle unchanged (identical arrays).
  - **Area above 95%, B (C), in-sample choice → cross-validated choice:** GSM8K Chain 65.2 (53.4) → 74.9 (63.5), 3 cases 63.7 (61.4) → 73.2 (64.2), OR rule 45.7 (47.7) → 45.7 (46.5); Maze Chain 94.2 → 94.9, 3 cases 85.3 → 85.2, OR rule 90.9 → 91.0; Sudoku Chain 97.1 → 96.8, 3 cases 97.1 → 96.4, OR rule 96.5 → 96.3.
  - **Paired differences** (95% interval): GSM8K Chain minus one signal across settings +3.5 [−8.1, +10.2] on B, +5.4 [−12.5, +23.7] on C; Chain minus fixed truncation +25.5 [+8.5, +32.7] on B (resolved, was not). Maze Chain minus one signal across settings +2.5 [+0.7, +4.9] (resolved, was not). Sudoku Chain minus it +0.6 [−0.1, +1.3] (was +0.9, resolved). Oracle minus the best rule: Sudoku 1.3, Maze 3.8, GSM8K 19.3 (28.5).
  - **The cross-validated area on A predicts B**: GSM8K Chain 75.0 on A, 74.9 on B (in sample 80.1 → 65.2); except Maze 3 cases, 93.7 → 85.2.
  - [Method](#heads-chosen-by-cross-validation-on-a-2026-12-10-late-evening)
- **Resetting doomed runs (2026-12-10 and 11, Pablo's request), done; the dashboard refresh waits for his confirmation of a CPU job.** Three policies for a run flagged doomed (reset: new noise, $t = 1$, passes from 0): (1) run the fresh run to the end, (2) done may stop it, (3) done stops it and doomed resets it again, up to 5 resets. Names of 2026-12-11, used in this bullet: since 2026-12-12 they are policy 1 (full run), policy 1 and policy 5 (below). Measured on B and C for the four learned rules at stage 15's per-action cutoffs (and the decisions report's keep-answer cutoffs), from 5 fresh runs of each flagged run (GPU job `36241331`, 3.13 GPU-h; the CPU job `36241332` failed on GSM8K's problem ids, fixed, and its work redone on the login CPU). Report `reset_policies.ipynb`.
  - **Accuracy:** a reset beats stopping at the doomed flag everywhere (+2.0 to +17.9 points, resolved) and letting the doomed run continue on Sudoku (+0.8 to +1.8, resolved), barely on GSM8K (+0.4 to +1.7), not on Maze (−0.1 to +0.2). Against the full run only Sudoku's policy 3 is level or above (+0.3 to +0.5, not resolved), with 6.2–6.3% of the passes; at $T = 0.1$ it is +1.8 to +3.2, resolved. Maze stays 0.7–1.6 points below the full run, GSM8K 0.2–2.1.
  - **Passes** (% of the full runs'): policy 1 Sudoku 10.0–11.2, Maze 16.1–21.1, GSM8K 81.7–86.5 (done alone 6.9, 9.6, 80.7–84.0); policy 2 about done alone's; policy 3 6.2–6.3, 10.1–11.6, 85.6–94.1 (up to 133% at GSM8K's $N = 64$, $T = 1$).
  - **Why:** fresh runs fix 24–40% of Sudoku's reset runs that would end wrong, 12–17% of Maze's and 8–15% of GSM8K's, and lose 9–13%, 6–10% and 18–45% of those that would end right. On GSM8K done never fires on the runs reset, so policies 1 and 2 are identical.
  - [Method, decisions, commands, outcome](#resetting-doomed-runs)
- **Cutoffs chosen for policy 2 (2026-12-11, Pablo's request; policy 1 since 2026-12-12), done on the login CPU (no job).** The four ways' done and doomed cutoffs chosen on A for the most expected correct answers when a doomed flag resets the run with policy 2; a reset on A counts the share of runs reset in the same case at the flag that ended right on B and C (Sudoku 91.9 / 24.1 / 86.7% for right now / wrong now and ending wrong / wrong now and ending right; Maze 91.3 / 13.2 / 91.7%; GSM8K 79.2 / 12.1 / 78.9%). Results in `data/p2/reset_cutoffs/results.json` (shown in `reset_policies.ipynb` until 2026-12-12, then removed at Pablo's request); code `lib/reset_cutoffs.py`.
  - **Sudoku B:** 95.63–95.66% against the full run's 94.45% (+1.18 to +1.20, resolved) with 6.7–7.1% of the passes, at every setting (+0.5 to +3.4, resolved). Doomed is far stricter than stage 15's (601–621 runs reset, 97% wrong now and ending wrong); done too ($\tau_W$ 0.0052–0.0066).
  - **Maze B:** 86.28–86.66% (−0.28 to +0.09, not resolved) with 35–65% of the passes; **GSM8K** B 55.56–57.76% against 56.72%, C 55.94–58.63% against 57.50%, none resolved, with 85–92%.
  - **Open:** 141 runs reset at the new cutoffs have no fresh runs (5 Sudoku, 11 Maze, 77 GSM8K B, 48 GSM8K C, mostly AND's), counted with the rates; recording them is an optional GPU job, proposed to Pablo, not started. Since 2026-12-13 they have fresh runs: the frontier's recordings cover every run of B and C (`reset_cutoffs`' results were not recomputed with them).
  - [Method, decisions, commands, outcome](#cutoffs-chosen-for-policy-2)
- **Settled detection report restructured (2026-12-12, Pablo's request), less verbose; nothing re-chosen.**
  - **Order:** figure first, then 6-point results, the chosen heads, their cutoffs as probabilities at the targets, the legend and the two tables.
  - **Heads:** Recurrent · Signals and Combined A give 10 of the 15; Route A alone is never chosen.
  - **Cutoffs at 100%:** Chain stops when $p(W)(1-p(F\mid W)) <$ 0.0133 (Sudoku), 0.00829 (Maze) or 0.02 (GSM8K). GSM8K's OR rule keeps its doomed flag off at all four targets.
  - 12 CPU tests pass; the notebook executes in 108 s. [Layout](#layout-of-2026-12-12)
- **AND with three cutoffs in the decisions report (2026-12-12, Pablo's request), done on the login CPU (no job).** Done $p(W) < \tau_1$; doomed $p(W) > \tau_2$ and $p(F) > \tau_3$ (until then $\min\{p(W), p(F)\} > 1-\tau_D$). Re-chosen on A for `report.ipynb` only, with its keep-answer criterion, by an exact search (75 s); 7 new CPU tests pass.
  - **On A:** $\tau_1$ unchanged (0.00659, 0.0571, 0.0520); $\tau_2$ / $\tau_3$ = 0.99987 / 0.986 (Sudoku), 0.950 / 0.960 (Maze), 0.997 / 0.855 (GSM8K), against $1-\tau_D$ = 0.990, 0.959, 0.863. Passes saved 92.32 → 92.49%, 33.56 → 33.59%, 3.984 → 3.985%, still zero net loss.
  - **On B and C:** only Sudoku changes, 92.9 → 93.1% of passes saved on B (B1–B3 93.0 → 93.2%), same accuracy, 43 doomed flags (were 0). Maze B, GSM8K B and C identical. The notebook executes in 3 min 55 s.
  - **Unchanged:** stage 15's cutoffs, `data/p2/stage15_accuracy/` (read by the reset and heads reports, whose AND keeps one doomed cutoff) and part 1's reference. [Method](#and-with-three-cutoffs-in-the-decisions-report)
- **Reset report shortened (2026-12-12, Pablo's request).** `reset_policies.ipynb` keeps only the first figure, then 4 one-line results, the legend, and the two tables (accuracy and passes; runs reset by case). Policy 3 by setting, the keep-answer table and "Cutoffs chosen for policy 2" removed; nothing recomputed. [Layout](#report-layout-of-2026-12-12)
- **One reset of every run of A (2026-12-12, Pablo's request), done; the dashboard refresh waits for his confirmation of a CPU job.** Four 1-GPU jobs `36473822`–`36473825` made 17,140 fresh runs (1.78 GPU-h, 0.41 CHF). The first two figures of `reset_policies.ipynb`: the fresh run ends right for 25% (Sudoku), 13% (Maze) and 13% (GSM8K) of the runs that end wrong, against 98%, 99% and 90% of those that end right; by when the run is first right, Sudoku drops from 98–100% to 85–88% after 1/8 of the run, Maze stays at 96–100% and GSM8K at 85–95%. Code `lib/reset_runs_a.py`, figures in `lib/reset_policies.py`. [Method](#one-reset-of-every-run-of-a)
- **Reset policies numbered by their most resets (2026-12-12, Pablo's request), done on the login CPU (no job).** Policy 1 → policy 1 (full run), policy 2 → policy 1, policy 3 → policy 5, and new policies 2, 3 and 4 (like policy 5, at most 2, 3 and 4 resets): policy $k$ makes at most $k$ resets. From the same fresh runs (no recording), `reset_policies.ipynb` updated. Stage 15's per-action cutoffs, B and C:
  - **Sudoku:** each extra reset adds accuracy at the same passes: policies 1 to 5 are −0.4 to −0.6, −0.0 to −0.2, +0.1 to +0.2, +0.2 to +0.4 and +0.3 to +0.5 points from the full run (only policy 1 with 3 cases resolved), with 6.1–6.4% of its passes; the runs reset while wrong now and ending wrong end right 24, 30, 34–35, 37–38 and 39–40% of the time.
  - **Maze** stays 0.7–1.6 points below the full run (+0.2 to +0.3 from policy 1 to 5), **GSM8K** 0.2–2.1 (AND and Product −0.2 to −0.8 from policy 1 to 5, Chain and 3 cases +0.2 to +0.7; not resolved), and GSM8K's passes rise from 81.7–86.5% to 85.6–94.1%: its fresh runs are mostly flagged doomed again (policy 5: 4.0–4.7 resets per run reset).
  - [Method, files, results](#policies-numbered-by-their-most-resets)
- **Passes taken against accuracy under the reset policies (2026-12-12 and 13, Pablo's request), done.** For each task, rule and policy 1 to 5, the cutoffs with the fewest passes on A for every accuracy on A (his choice: chosen on A) are replayed on B and C. The figures and tables are at the top of `reset_policies.ipynb`.
  - **Data:** 907 new recordings give every run of A, B and C 5 fresh runs (16 one-GPU jobs `36475818`–`36475833`, 11.71 GPU-h, 2.72 CHF, 181 GB). A's fresh runs are scored out of fold, with the heads refitted per fold. The CPU jobs took 12.12 CPU-h.
  - **Sudoku B:** every policy beats the full run at its most accurate pair, by +1.2 (policy 1) to +2.6 points (policy 5), all resolved, with 6.5–9.0% of the passes.
  - **Maze B:** −0.6 to +0.4 points (none resolved) at 65–68% of the passes; the cheapest pairs at A's full-run accuracy lose 0.6–1.2 points at 11–16%.
  - **GSM8K B and C:** −1.4 to +1.5 points at 88–104% of the passes. The cheapest choices on A lose 2.5–4.7 points on B and C, all resolved.
  - **Open, for Pablo:** the dashboard refresh (a CPU job) and whether to keep the recordings.
  - [Method, jobs, results](#passes-taken-against-accuracy-under-the-reset-policies)
- **The reset report at the most accurate cutoffs (2026-12-13, Pablo's request), done on the login CPU (no job).** Every number of `reset_policies.ipynb` now uses cutoffs chosen on A: each policy's and reference's most accurate pair instead of stage 15's per-action cutoffs. The report is reordered: figures, short results, one merged legend, then the tables. Policies 1 to 5 take the frontier's most accurate pairs; done alone, stopping at either flag and policy 1 (full run) are chosen the same way on A. The pairs are replayed on Sudoku B, Maze B, and GSM8K B and C pooled:
  - **Sudoku B:** policies 1 to 5 gain +1.2 to +2.6 points (all resolved) at 6.5–9.0% of the passes; done alone is −0.02 to −0.05.
  - **Maze B:** −0.6 to +0.4 points (none resolved) at 35–68% of the passes; done alone is −0.2 to −0.6.
  - **GSM8K B and C:** −1.4 to +1.5 points (resolved above only for Chain, policies 4 and 5) at 88–104%; done alone is −0.1 to −1.9.
  - [Method, checks, results](#the-reset-report-at-the-most-accurate-cutoffs)
- **The decisions report at the most accurate cutoffs (2026-12-13, Pablo's request), done on the login CPU (no job).** `report.ipynb` is now `models_report.ipynb`, with its code in `lib/models_report.py` (3 CPU tests). It reads the reset report's most accurate cutoffs for stopping at either flag, policy 1 and policy 5, on Sudoku B, Maze B, and GSM8K B and C pooled. It opens with the heads and the rules, then the cases at the first flag (three figures), macro F1 and macro AUPRC by pass, clock, $N$ and $T$, and two tables. Argmax, Part 1's AND, the baselines, B1–B3 and the done-only sweep are out of it; their views stay in `lib/report.py`.
  - **Stopping at either flag,** doomed is nearly off: AND and Product flag it on 11 mazes only. Done is rarely outside its case: 2 of Sudoku's 10,390 stops, 5% of Maze's, 10% of GSM8K's.
  - **Under policies 1 and 5,** doomed resets 596–694 of Sudoku's runs (88–98% of them wrong now and ending wrong), 413–2,106 of Maze's (28–54%) and 260–836 of GSM8K's (47–79%).
  - [Method, checks, results](#the-decisions-report-at-the-most-accurate-cutoffs)
- **Paper-like report, first draft (2026-12-13, Pablo's request), on his laptop (no job).** `paper/`: 2 pages of main text on his six points (objective, models and routes, heads, experimental setting, settled detection, stopping done runs and resetting doomed ones) and 4 of appendix (Tables A1–A10, Figures A1–A2). Its figures and tables come from the executed notebooks (`lib/paper_assets.py`). Open: paper-size figures, which need `data/` on sciCORE (red placeholders in the captions of Figures 1 and 2). Refined the same evening (Pablo's request): titled *Adaptive stopping*, built in place to `paper/main.pdf`, Sections 2 and 3 rewritten, and the appendix's models part made schematic (Tables A1–A3; the appendix now has Tables A1–A11). Refined again that night (Pablo's request): Sections 2–5 restructured, the cases renamed done, on its way and doomed, Table 1 now the passes saved on B at the 100% and 98% targets, its old version Table A4 (appendix: Tables A1–A12). Refined a third time late that night (Pablo's request): Table 1 laid out one row per quantity, Section 6 rewritten in his structure with its procedure moved to notes under Table A7, the main text proofread; 3 + 5 pages (limits now 3 + 7). Then the figures (Pablo's request), which closes the open point above: Figures 1–3 are vector PDFs drawn by `lib/paper_figures.py` from data exported once on sciCORE (read-only, no job). Figure 1 has one panel per task on B with its zoom inset, four lines and no bands; Figure 2 is the policies' accuracy and passes, redrawn; Figure 3, new, is passes taken against accuracy under policy 5, with a zoom inset. [Paper](#paper-like-report) · [Figures](#paper-figures-of-2026-12-13)

## Recording and reading the data

On the sciCORE login node, source `scripts/scicore/env.sh` from the repo root. These commands list the full and pilot queues and run the CPU checks.

```bash
.venv/bin/python experiments_pablo/settled_wrong_detection/lib/run_recordings.py --commands
.venv/bin/python experiments_pablo/settled_wrong_detection/lib/run_recordings.py --pilot
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_stage1
```

The pilot job used one A100, 32 CPUs, 96 GB RAM and a 10-minute limit. It ran up to four recordings at once with eight GSM8K scoring processes per recording. The queue estimated 7 min 35 s. Slurm estimated the earliest start on `a100` and started the job 6 min 15 s after submission.

```bash
source scripts/scicore/env.sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 sbatch --parsable \
  --account=boguno0000 --partition=a100 --qos=a100-30min \
  --job-name=law-sw-pilot --gres=gpu:1 --cpus-per-task=32 --mem=96G --time=00:10:00 \
  scripts/scicore/queue.sbatch experiments_pablo/settled_wrong_detection/lib/run_recordings.py \
  --pilot --run --per-gpu 4 --workers 8
```

With Pablo's approval for the respective job, pass the queue script and its `--run` argument to `scripts/scicore/queue.sbatch`. Keep `--pilot` for stage 2, pilot. All 69 pilot entries keep their chunk and seed, with the original $N$ in the directory name. Each uses the first eight problems of the chunk and eight passes. The full batch sizes are 250, 125 and 32 for Sudoku, Maze and GSM8K. For stage 5, second recordings, add `--route-b <models directory>` to the queue args.

Stage 3 uses one A100 for all settings and a dependent CPU job to verify the files and rebuild the dashboard. The post-recording script `data/stage3_postflight.py` is local to the sciCORE checkout. It checks settings, prompts and initial tokens, scored decodes, the pass grid, pooled vectors and the sampled block outputs. It writes `data/stage3_verification.json` and updates `dashboard/data/` with both the pilot and full recordings.

```bash
source scripts/scicore/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
gpu_job=$(sbatch --parsable --account=boguno0000 --partition=a100 --qos=a100-6hours \
  --job-name=law-sw-first --gres=gpu:1 --cpus-per-task=32 --mem=96G --time=02:15:00 \
  scripts/scicore/queue.sbatch experiments_pablo/settled_wrong_detection/lib/run_recordings.py \
  --run --per-gpu 3 --workers 16)
sbatch --parsable --account=boguno0000 --partition=scicore-fast --qos=fast \
  --job-name=law-sw-check --cpus-per-task=2 --mem=32G --time=01:30:00 \
  --dependency="afterok:${gpu_job%%;*}" --kill-on-invalid-dep=yes \
  scripts/scicore/cpu.sbatch .venv/bin/python -u \
  experiments_pablo/settled_wrong_detection/data/stage3_postflight.py
```

After the recording job has succeeded, run the verification submission without the dependency options.

First recordings live under `data/recordings/<model>/<recording>/`, with `data/pilot/` as the parent for the pilot. They add these arrays to the ordinary trajectory data.

| File | Arrays |
|---|---|
| `route_a.npz` | `passes` is the one-based pass grid. `vectors` is float32, indexed by problem, grid pass, pooling operation and hidden dimension. `names` gives the four pooling operations in order. |
| `hidden.npy` | Only recordings of A. Memory-mapped float16 block outputs, indexed by block, packed generated slot and hidden dimension. |
| `hidden_index.npz` | `passes[i, j]` is sampled pass $j$ of problem $i$. Its generated slots are `hidden[:, offsets[4*i+j]:offsets[4*i+j+1], :]`. The four passes are sampled uniformly without replacement with the chunk seed. |
| `metrics.npz` | Adds `entropy_untempered` for every pass and generated slot, in nats. The regular argmax correctness provides the labels. |

`features.read_rows(first_recording)` gives one row per problem and grid pass with pooled signals, $W$, the run's $F$, equal total weight per run, the clock and the setting. `features.slot_signals` gives the per-slot values in `SLOT_NAMES` order. Pass 1 uses step 0 for change signals. Route A and Route B use parameter-free LayerNorm in float32 with epsilon $10^{-5}$.

## Fitting Route B's per-slot models

Stage 4 reads the 32 first recordings of A. Its five folds stratify whole problems by $F$ at the base setting ($N = 512$, $T = 1$ for Sudoku and Maze, and $N = 256$, $T = 0.1$ for GSM8K). Reuse the problem IDs and fold assignments in `data/route_b_models/folds.json` at every setting in subsequent stages.

The slot targets use changes between consecutive argmax tokens. A fixed horizon is masked if it extends past $N$. The “ever” target includes changes through pass $N$, as in the earlier token settling analysis. Pass $N$ has no future target. Each run has total weight one over its observed targets. For each fit, a stratified 20% of the eligible problems chooses the epoch count by masked log-loss. The model is then refit for that many epochs on all its eligible problems, with fresh standardization of the scalar inputs. The training script folds this standardization into the saved linear layer. `data/route_b_models/training.json` records training and early-stopping losses, held-out fold losses and model checksums.

```bash
source scripts/scicore/env.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.train_route_b --check-inputs
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_stage1 \
  experiments_pablo.settled_wrong_detection.lib.test_stage4
```

Job `35359655` was submitted with Pablo's approval using the following command. Its log is `.cache/slurm/law-sw-slot-35359655.out`.

```bash
sbatch --parsable --account=boguno0000 --partition=a100 --qos=a100-30min \
  --job-name=law-sw-slot --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=00:30:00 \
  scripts/scicore/cpu.sbatch .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.train_route_b
```

The models directory for stage 5 contains `<model>.npz` for each task. `models` names the five fits `fold0` through `fold4` followed by `all`. `slot_names` gives `features.SLOT_NAMES`. Save `layer_logits` with shape `(6, K)`, `weight` with shape `(6, 4, d + 2 + len(slot_names))` and `bias` with shape `(6, 4)`. A row of `weight` reads the mixed hidden state, $\ln N$, $\ln T$ and the per-slot signals, in that order. Its output order is horizons 1, 4, 16 and ever.

## Second recordings

Second recordings live under `data/repeats/<model>/<recording>/`. `route_b.npz` contains `vectors`, indexed by problem, grid pass, model and pooled logit. `passes`, `models` and `names` give the respective axis labels. The recorder compares hashes of the prompt, time grid, step 0, both sets of decoded tokens and all recorded prediction metrics to the first recording before writing `route_b.npz`. The first recording supplies correctness for those same decodes.

Job `35496225` uses the Stage 4 bundles and the Stage 3 node `sga03`. It allows up to three recordings at a time with 16 CPUs, since the replays reuse Stage 3's scoring. Job `35496226` checks the matching trajectory and bundle hashes, the pass grid, and all six models' eight pooled logits per problem and grid pass. Its script `data/stage5_postflight.py` refreshes `dashboard/data/` from the full and pilot trajectories and writes `data/stage5_verification.json`.

```bash
source scripts/scicore/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
gpu_job=$(sbatch --parsable --account=boguno0000 --partition=a100 --qos=a100-6hours --nodelist=sga03 \
  --job-name=law-sw-second --gres=gpu:1 --cpus-per-task=16 --mem=96G --time=02:00:00 \
  scripts/scicore/queue.sbatch experiments_pablo/settled_wrong_detection/lib/run_recordings.py \
  --run --per-gpu 3 --workers 4 --route-b experiments_pablo/settled_wrong_detection/data/route_b_models)
sbatch --parsable --account=boguno0000 --partition=scicore-fast --qos=fast \
  --job-name=law-sw-second-check --cpus-per-task=1 --mem=8G --time=01:00:00 \
  --dependency="afterok:${gpu_job%%;*}" --kill-on-invalid-dep=yes \
  scripts/scicore/cpu.sbatch .venv/bin/python -u \
  experiments_pablo/settled_wrong_detection/data/stage5_postflight.py
```

Logs are in `.cache/slurm/law-sw-second-35496225.out` and `.cache/slurm/law-sw-second-check-35496226.out`. Both jobs exited `0:0`. The verifier found 22 Sudoku, 22 Maze and 25 GSM8K recordings, covering 9,850 runs and 215,840 problem-passes on the grid. The dashboard indexes the 69 full and 69 pilot trajectories. [Job accounting](../RESEARCH_NOTEBOOK.md)

## Fitting the heads on A

Stage 6 uses the 32 matching pairs of recordings from A, with 4,765 runs and 104,336 problem-passes on the grid. Each run has total weight one. Route A with PCA and Route B use fixed $C = 1$. The full-vector Route A uses $C \in \{0.001, 0.01, 0.1, 1, 10\}$, chosen separately for each head. Its choice is the strongest penalty within one standard error of the best run-weighted cross-validation log-loss. The four PCAs and all standardizers for the logistic inputs are fitted on the training rows with run weights. The boosted trees use the earlier M5 grid for leaves, minimum leaf size and L2, with 50, 100, 200 or 400 trees. The simplest tree within one standard error is chosen for each head. The route with the lowest held-out log-loss after tuning is selected for each task and head.

Pablo approved using a single per-slot model for each Route B evaluation fold on 2026-12-04. It was fitted on the other four folds, and makes features for both the training rows and the held-out rows of that evaluation. It has seen the training rows in its per-slot fit. Using each training row's own fold model here would include fits that had seen the scored fold. The final Route B heads use each row's own out-of-fold features to train on all of A. The later test uses features from the per-slot model fitted on all of A.

Combined reads the logits of both heads from Route A with PCA or Route B, along with the pooled signals and clock. In each outer fold, the logits for fitting the tree come from head fits that also hold out the problem's inner fold. Combined with Route B uses the outer fold's per-slot model throughout. The final Combined trees train on the out-of-fold head logits of all of A.

Job `35507616` ran on `scd03` for 42 min 31 s on eight CPUs. It exited `0:0` and used 5.67 allocated CPU-h (0.01134 CHF internal) and zero GPU-hours. Its log is `.cache/slurm/law-sw-fits-35507616.out`.

```bash
source scripts/scicore/env.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.train_heads --check-inputs
sbatch --parsable --account=boguno0000 --partition=scicore-fast --qos=fast \
  --job-name=law-sw-fits --cpus-per-task=8 --mem=32G --time=03:00:00 \
  scripts/scicore/cpu.sbatch .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.train_heads
```

Outputs go under `data/stage6/<task>/`. `cv.json` holds per-fold training and held-out log-loss, the tuning choices and the selected route per head. `oof.npz` holds the logits by row, route and head, with problem IDs, settings, passes, folds, labels and weights for stage 7. `models.joblib` holds the models refitted on all of A, ordered as $W$, $F$, and their preprocessors. For the final test, `linear_design` applies the saved PCA projection and combines it with the clock before the saved scaler. Combined appends both logits from its saved source route to the signals in their saved order.

The checks matched the row IDs, settings, pass grids, folds, weights and labels to all 32 recording pairs from A. They reproduced every selected candidate's held-out fold losses from its saved logits, checked the tuning and route choices, and reloaded and scored a sample from A with every refit. The nine files total 9.27 MB. [Cross-validation results](../RESEARCH_PLAN.md#8-reference-numbers-paper-vs-ours)

## Thresholds and held-out test

Stages 7 and 8 ran as CPU job `35513626` on `scicore-fast` with QoS `fast`. It exited `0:0` on `scd02` after 1 min 34 s with two CPUs, using 0.052 CPU-h (0.000104 CHF internal) and zero GPU-hours. Its log is `.cache/slurm/law-sw-test-35513626.out`.

```bash
source scripts/scicore/env.sh
sbatch --parsable --account=boguno0000 --partition=scicore-fast --qos=fast \
  --job-name=law-sw-test --cpus-per-task=2 --mem=8G --time=00:30:00 \
  scripts/scicore/cpu.sbatch .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.evaluate_stopping
```

Stage 7 sweeps both strict cutoffs at all distinct first hits of the selected heads' out-of-fold predictions on A. It maximizes total passes saved with at most $\lfloor 0.01\,P\rfloor$ false positives per rule in a setting of $P$ runs. Ties prefer fewer false positives and then stricter cutoffs, starting with done. The first firing pass wins, with done taking precedence when both fire together. Flags at pass $N$ count toward the error budget and save zero passes.

`data/stage7/thresholds.json` stores the chosen routes, $\tau_W$, $\tau_D$, exact score cutoffs and the A replay for all settings. For head logits $u_W$ and $u_F$, compare $-u_W$ to the first cutoff and $\min(u_W,u_F)$ to the second, using `>` for each. The file is written before stage 8 scores B or C and records the digests of the stage 6 inputs.

`data/stage8/` holds the head logits and row indices for each split and task, `results.json` with per-setting first-stop results and log-loss, and `head_rocs.png`. Route B uses the per-slot fit on all of A. Each B archive scores every finalist, and C scores the selected heads. A later invocation can regenerate the summary and figure from the saved scores with the same thresholds. [Report](models_report.ipynb)

The reports' code recomputes each test set's summary and ROC curves with `evaluate_stopping.summarize_split` (`held_out_tests()` in `lib/report.py`), stops if any differs from `results.json`, and draws the figures itself (the ROC curves in `W_F_report.ipynb`, by `lib/W_F_report.py`). Re-execute both notebooks on the login node after a change to either:

```bash
source scripts/scicore/env.sh
cd experiments_pablo/settled_wrong_detection
OMP_NUM_THREADS=1 ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace models_report.ipynb W_F_report.ipynb   # report.ipynb until 2026-12-13
```

## Single-threshold baseline

At Pablo's request on 2026-12-04, the study compares the trained heads against rules that apply a threshold to one per-pass signal. The earlier threshold studies give the two rule forms. [Objectives O12 and O14](../RESEARCH_PLAN.md#4-objectives)

**Their own numbers are not comparable with this study's:**
- **Other targets.** O14 asks whether the correctness of the decode will still change before pass $N$; O12 whether the sampled decode ($\eta_{\mathrm{raw}}$) is wrong at pass $N$. This study predicts $W$ and $F$ of the argmax decode.
- **Other inputs.** Their search includes task regions (Sudoku's blank and clue cells; Maze's open, path and fixed cells; GSM8K's program before the first EOS and the tail after it) and the sampled decode. All six of O14's chosen rules read a task region, and so did O12's Sudoku detectors (blank cells). On Sudoku and Maze the same signal over all generated slots does as well or nearly; GSM8K's chosen O14 rules depend on the first EOS.
- **Other criteria.** O14 stops 100% or 95% of A settled; O12 maximizes mean per-pass accuracy. Here: at most 1% false positives per rule and setting.
- **Other machine and data.** They used the RTX 2060 halves (recorded on Pablo's machine on 2026-11-19 and 20) at one setting per task, at every pass. A rerun on the A100 halves on 2026-11-30 moved Maze's 95% rule from 10.7 to 8.0 NFE and GSM8K's 100% rule from 112.5 to 125.5. The baseline here is fitted and evaluated on this study's A100 recordings. [Rerun details](../RESEARCH_NOTEBOOK.md)
- **Their measures are task-agnostic,** like this study's (answer-key correctness, NFE). The grid checks in their reports are only references.

**The baseline** (`baseline_rules.py`) refits their form on this study's runs, so that only the predictor differs:
- The 15 candidate signals over all generated slots of the argmax decode, from `scripts/stopping_rules.py` (`load(run, 'argmax')`, `signal(d, 'all', spec)`), at the pass grid.
- Done stops when its signal is on the settled side of a constant threshold. Doomed fires when its signal is on the unsettled side of another. Done wins a simultaneous hit (`replay_rules.replay`).
- One pair per setting, on A. Each rule takes the signal whose rule alone saves the most passes within 1% false positives (ties: fewer false positives, then the order of `SPECS`). `replay_rules.choose_thresholds` then sets both thresholds together.
- Scores are $q = \log_{10} x$ for signals whose low values indicate settling and $q = -\log_{10} x$ for the others. NaN scores as $+\infty$ before clipping to $\pm 10^{300}$. A disabled rule scores $-\infty$. Thresholds are shown as inclusive bounds in the signal's units.
- `data/baseline/choices.json` is written before B and C are read. The labels are checked against stage 6's `oof.npz` (A) and stage 8's archives (B, C).
- For the ROC curves, each head gets the signal with the highest run-weighted AUROC on A, pooled over settings.

```bash
source scripts/scicore/env.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_baseline_rules
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.baseline_rules
```

It ran on the login node, with no Slurm job: 2 min 27 s on one CPU and 1.2 GB peak, computing the signals of all 69 first recordings; 64 s from the cached signals. Deleting `choices.json` and `results.json` refits; deleting only `results.json` retests the frozen choices.

Outputs in `data/baseline/`: `signals/<model>/<recording>.npz` (`X` with shape (signal, problem, grid pass) in float32, the settled directions, `W`, `passes`, `ids`, `specs` and the hash of the recording's `meta.json`), `choices.json` (per task: each setting's signals, score cutoffs, thresholds in the signals' units and replay of A; each head's ROC signal and its AUROC on A; the hashes of A's signal files), `results.json` (the replay of B and C by setting, with the hash of `choices.json`) and `run.log`.

| Test | Passes saved, heads / one signal | Correct answers lost | Settings meeting both 1% targets | Doomed flags (false) |
|---|---:|---:|---:|---:|
| Sudoku B | 97.0% / 93.7% | 28 / 75 | 9/11 / 0/11 | 157 (4) / 29 (25) |
| Maze B | 40.3% / 4.5% | 0 / 33 | 0/11 / 1/11 | 0 (0) / 43 (34) |
| GSM8K B | 13.8% / 6.8% | 12 / 17 | 0/5 / 1/5 | 30 (6) / 35 (17) |
| GSM8K C | 13.4% / 8.4% | 1 / 14 | 4/5 / 0/5 | 30 (1) / 20 (14) |

As predictors on B, the heads' AUROC beats the best single signal's for $W$ (0.999/0.990, 0.835/0.801, 0.893/0.843) and for $F$ on Sudoku and GSM8K (0.994/0.927, 0.743/0.602). Maze's $F$ is a tie (0.636/0.647). In AUPRC, the main metric since 2026-12-05: $W$ 0.996/0.958, 0.700/0.642, 0.946/0.915; $F$ 0.925/0.304 (Sudoku) and 0.691/0.504 (GSM8K); Maze's $F$ a tie near chance (0.167/0.174, chance 0.084).

## Model ranking, AUPRC and AUROC at each pass

Pablo's requests of 2026-12-05. First: list all the models tested, ranked by performance; show the class imbalance; plot performance at each pass with the right metric, and say why it is right. Later that day, because of the class imbalance: precision–recall curves left of the ROC curves, AUPRC as the main metric with AUROC beside it, the ranking by AUPRC, the log-loss change from A to B as one number, a column for the overfitting on A, and the class balance along the clock $t$. All of it is computed by `lib/W_F_report.py` (`model_scores()`, `pr_curves_on_tests()`), which `W_F_report.ipynb` calls (`lib/report.py` and `report.ipynb` until the split of 2026-12-05), from saved scores (stage 6's `oof.npz` and `cv.json`, stage 8's archives, the baseline's cached signals, each first recording's clock).

- **Metric: AUPRC, with AUROC beside it** (Pablo's choice, 2026-12-05; AUROC was the metric until then). AUPRC is the area under the precision–recall curve with wrong as the positive class, the step sum of sklearn's `average_precision_score` (no interpolation), with run weights. Its chance level is the share of wrong rows, which changes with the pass ($W$: 50–100% at pass 1, 4–52% at the last) and between tasks and test sets, so the report prints or draws it beside every AUPRC, and AUPRC compares models only on the same rows. AUROC's chance level is 0.5 everywhere. Neither needs a cutoff (the rules fire at $p(W) <$ 0.04–0.14 for done, both heads above 0.87–0.92 for doomed). Log-loss remains stage 6's selection criterion.
- **Ranking:** for each task and head, the six models of stage 6 at their tuned settings (refitted on all of A and scored on B in stage 8), and the baseline's reference signal, by AUPRC on B pooled over passes and settings with run weights, as in the curves. AUPRC and AUROC on A are out of fold (`oof.npz`), except the reference signal's. All tree models chose the simplest shape (4 leaves, at least 400 rows per leaf, L2 = 1); the notebook stops if that changes.
- **Reference signal:** still the one frozen in `data/baseline/choices.json` before B was read, the best of the 15 on A by AUROC. By AUPRC on A the choice is the same for 5 of the 6 heads; on GSM8K $F$, mean top-1 surprisal would edge out min log-gap (0.5596 against 0.5584, chance 0.508; checked on the login CPU on 2026-12-05, not computed in the report).
- **Intervals:** 2,000 resamples of B's problems (seed 20261205), because each problem appears in every setting. `precision_sums` reduces the AUPRC to two matrices, problem by score of a wrong row (the weight of the problem's wrong rows, and of all its rows, at or above that score), so a resample costs two matrix products; the notebook checks that its AUPRC equals sklearn's for every model on B. Against the chosen model, *worse* or *better* means the 95% interval of the paired difference in AUPRC excludes 0; otherwise *not resolved*. The AUROC band at each pass still uses `pair_matrix`, a problem-by-problem matrix of ordered pairs.
- **Log-loss columns:** *Log-loss change, A → B* is the loss on B minus the cross-validated loss on A (`cv.json`'s `mean`). *Overfitting on A* is the held-out minus the training loss of each fold in `cv.json`, averaged with the folds' run weights like the cross-validated loss (the notebook checks that average), and in parentheses relative to the training loss. Pablo asked whether the change from A to B compares the models' overfitting. It does not: A's value is already out of fold; the change moves all models of a task together (every loss falls on Maze B, where fewer runs end wrong); it points the wrong way for Route A with PCA on Maze (the largest fall, the second-largest overfitting); and with A held fixed, resampling B's problems resolves a model's change from the chosen one's for 8 of 30 models only.
- **At each pass**, the scores pool one equally weighted row per run still going. Both classes need runs from at least five problems. This omits Sudoku $W$ at pass 1 (22 right runs from 2 problems) and GSM8K $W$ at passes 1 and 2. The chosen model's band uses the same bootstrap at that pass. A resample needs positives for AUPRC and both classes for AUROC. AUPRC's chance level there is B's share of wrong runs at that pass.
- **Class balance:** the share of wrong runs at each pass on A, B and C, and overall with run weights, as the fits see it. Along the clock (`share_by_clock`), every run counts once at every $t$, with its label at its last grid pass at or before $t$; $t$ comes from each first recording's `metrics.npz`, the clock the models read, $t = 1 - (s-1)(1-10^{-5})/N$. $F$'s share is then flat, and $W$ ends at $F$'s share, which the notebook checks.
- **Along the clock**, score each recorded $t$ on B using each run's latest grid row, with the final row carried through $t = 0$. Use the same five-problem minimum per class and problem resamples as at each pass. The AUPRC chance line uses B's class balance along the clock, checked against the rows used to score each point.
- **By $N$ and by $T$** (`area_by_n_and_t('auprc')` and `('auroc')`, `scores_by_setting()`, Pablo's request of 2026-12-05): both areas on B for the six models and the reference signal, each point pooling all grid passes of its settings' runs with run weights, as in the ranking. `setting_axes` (in `lib/report.py`) reads the axes off the settings: $N$ at the base $T$, the $T$ at which most $N$ were run (1 on Sudoku and Maze, 0.1 on GSM8K); $T$ at every $N$ run at more than one $T$ (32 and 128 on Sudoku and Maze, pooled at each $T$; 64 on GSM8K). It stops if a setting is on neither axis or a pooled $N$ misses a $T$. Pooling hides little: for the chosen heads on B, $N$ = 32 and 128 move the same way across $T$, within 0.06 of each other (largest on Sudoku $F$: 0.89–0.92 against 0.92–0.95), inside the bands (checked on the login CPU, not in the report). Same five-problem minimum per class (no point dropped), the same resamples as the ranking (`model_scores()`'s seed and order) for the chosen model's band, and the AUPRC chance line at each setting's share of wrong rows. Log axes: base 2 for $N$, base 10 for $T$, ticked at the values shown; markers on every line.
- **Each figure** uses two 3×2 groups (tasks by heads) divided by a vertical rule (`two_groups`). Precision–recall is on the left and ROC on the right for the two figures of curves. The class balance and the separate AUPRC and AUROC figures each show pass on the left and $t$ on the right; the AUPRC and AUROC figures by setting, $N$ on the left and $T$ on the right. AUPRC comes first. The legends in the precision–recall and area panels use matplotlib's `loc='best'`, as no fixed corner is free in every panel.
- **Colors:** the six models take slots 3–8 of the dataviz reference palette, so blue and orange keep meaning B and C. The palette validator needs node, which sciCORE's login node lacks; the slots are used in their documented order.
- The old report's finalists' log-loss table became the ranking's log-loss columns, with 4 decimals instead of 5.

## Done, doomed or continue, and the product rule

Pablo's request of 2026-12-05: measure how well the models tell apart the three cases at a pass, and compare the current doomed rule with the product of the heads' probabilities, with a new threshold for the product; at most 4 figures. The report's section "Done, doomed or continue" follows the first table. Everything is computed by `lib/report.py` (`product_rule_tests()`, `three_cases()`, `three_cases_over_time()`) from stage 8's archives, stage 7's thresholds, `data/product_rule/` and the recordings' clocks, on the login CPU in about 6 s, plus about 8 s by pass and along the clock and 9 s by setting; the notebook executes in about 40 s (20 s before the macro figures, 40 s before the heads' part moved to `W_F_report.ipynb` on 2026-12-05).

- **Cases** (rows of every matrix): right now ($W = 0$), wrong now and ends wrong ($W = 1$, $F = 1$), wrong now and ends right ($W = 1$, $F = 0$). **Decisions** (columns): done when $p(W) < \tau_W$; doomed by the rule; continue otherwise. Done wins a simultaneous hit, as in `replay_rules.replay`. A false positive is a done or doomed decision on a run in another case: the stage 7 definition, framed in red in the matrices.
- **The two doomed rules.** Current: $p(W) > 1-\tau_D$ and $p(F) > 1-\tau_D$, that is $\min\{p(W), p(F)\} > 1-\tau_D$, the upper Fréchet bound of $p(W{=}1, F{=}1 \mid x)$. Product: $p(W)\,p(F) > \theta$, the joint probability if $W$ and $F$ were independent given $x$. The chain rule $p(W)\,p(F \mid x, W{=}1)$ needs an $F$ head fitted on the rows with $W = 1$; Pablo left it for later. From 2026-12-12 (Pablo's request) to 2026-12-13 the AND rule of `report.ipynb` had one doomed cutoff per head, $p(W) > \tau_2$ and $p(F) > \tau_3$, and done $p(W) < \tau_1$ ([below](#and-with-three-cutoffs-in-the-decisions-report)). Since 2026-12-13 the decisions report, `models_report.ipynb`, reads the reset report's most accurate cutoffs, with one doomed cutoff for AND ([the decisions report at the most accurate cutoffs](#the-decisions-report-at-the-most-accurate-cutoffs)).
- **$\theta$** (`lib/product_rule.py`): stage 7's joint search (`choose_thresholds`) on A's out-of-fold logits, with $\log p(W) + \log p(F)$ as the doomed score; the module stops if the done cutoff differs from stage 7's, and it did not on any task, so fixing $\tau_W$ or searching both gives the same $\theta$. `threshold.json` (cutoffs, $\theta$, the replay of A, hashes of stage 6's `oof.npz` and stage 7's `thresholds.json`) was written before B and C were read; `results.json` holds the replay of B and C by setting, with the hash of `threshold.json`. The report recomputes both and stops on any difference.
- **At each pass:** all grid rows of the test sets, each run's rows weighing one run as in the curves, as a share of the case's rows (row-normalized), with each case's share of all rows beside. Rows after a run's first stop count: it measures the heads, not the rules.
- **By pass and by the clock** (`macro_by_pass_and_clock('f1')` and `('auprc')`, Pablo's request of 2026-12-05): one number per point, averaged over the three cases with equal weight (macro), for both rules on every test set. Pass on the left (the runs still going, one unweighted row per run), $t$ on the right (every run at each recorded $t$ with its latest grid row, `rows_by_clock` as in `W_F_report.ipynb`).
  - **Macro F1:** each case's F1 against its own decision (right now: done; wrong now and ends wrong: doomed; wrong now and ends right: continue) at the frozen cutoffs, $2\,TP/(\text{case's rows} + \text{decision's rows})$, averaged over the three. It depends on cutoffs chosen for few false positives, not for F1; it has no fixed chance level, so no chance line.
  - **Macro AUPRC:** each case's one-vs-rest AUPRC (`precision_sums`, `auprc`) for a score, no cutoff, averaged (`case_scores`). Right now: $-u_W$ for both rules. Current rule: $\min(u_W, u_F)$ and $\min(u_W, -u_F)$, the logits of the upper Fréchet bounds $\min\{p(W), p(F)\}$ and $\min\{p(W), 1-p(F)\}$. Product: $\log p(W) + \log p(F)$ and $\log p(W) + \log(1-p(F))$. The second column is each rule's doomed score (checked). Chance is each case's share, so the macro chance is exactly 1/3 when all three are present. Since 2026-12-12 the AND rule's second column is its three-cutoff doomed score, $\min(u_W - c_2, u_F - c_3)$ (how far both heads are past their doomed cutoffs, in logits), and its third is unchanged.
  - **A point needs runs from at least five problems in every case** (`MIN_PROBLEMS`). That drops Sudoku's pass 1 and GSM8K's passes 1–2 (B) and 1–3 (C), too few right now, and every pass after 23 (Sudoku), 64 (Maze) and 54 (GSM8K), too few wrong now and ending right; along the clock, the points stop at $t$ = 0.58, 0.75 and 0.16. At a run's last pass that case is empty ($W = F$), so the clock's last point is never scored.
  - **Intervals:** the problem resamples of `case_rows()`. The band is the current rule's macro value; the bullets' "higher" or "lower" uses the paired interval of product minus current (`*_difference`). A resample missing a case is left out.
  - **Checks:** each case's F1 and AUPRC equal sklearn's `f1_score` and `average_precision_score` at every point; the decisions pooled over the passes with run weights equal the per-pass matrices of `three_cases()`.
  - **Colors:** ink (2.4) for the current rule and muted gray (1.4) for the product; the band in ink at 13% opacity; chance dotted.
  - **By $N$ and by $T$** (`macro_by_n_and_t('f1')` and `('auprc')`, `three_cases_by_setting()`, Pablo's request of 2026-12-05): the same two metrics, each point pooling all grid passes of its settings' runs with run weights, as in the matrices at each pass; the axes from `setting_axes` (see the heads' figures by setting). No point is dropped by the five-problem minimum. Pooled over the passes, the values differ from those at each pass: Sudoku's macro F1 is 0.74–0.87 by setting against 0.45–0.74 at each pass, because the late passes, mostly right now with done near 1, count too. Markers: 6 for the current rule, 4 for the product, inside it.
- **At the first stop:** each run once, by its first decision and its case at that pass; a run never stopped by its case at $N$, where $W = F$, so the last cell of the last row is always empty ("–", checked). The framed cells sum to the false positives of stage 8's `results.json` (current rule) and of `data/product_rule/results.json` (product), checked.
- **Passes saved with done alone** (2026-12-07, Pablo's request). `accuracy_preserved_as_the_done_cutoff_varies()` replaces the doomed cutoff sweep. `replay_rules.sweep_done_tradeoff` sweeps the record highs of the done score on the saved stage 8 runs, with a doomed flag treated as continue. The horizontal axis is replay run accuracy as a percentage of full-run accuracy at $N$. Both accuracies are fractions of all runs that return a correct answer. The vertical axis is the share of all scheduled passes skipped. The frozen cutoff is checked against a direct replay. The lower panels zoom in on 95–100% of full-run accuracy and give the mean of the best observed savings across those targets. Comparisons use the same runs and settings and a target range chosen in advance.
- **Colors:** the reference blue ramp (steps 100–700) for the matrices, the palette's neutral gray for empty cells, the critical status red for the false-positive frames (with their legend entry), with the done cutoff sweep in muted gray and its best savings by budget in blue.

```bash
source scripts/scicore/env.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_product_rule
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.product_rule
```

It ran on the login node in 6 s, with no Slurm job. Deleting `threshold.json` chooses $\theta$ again; deleting only `results.json` retests the frozen one.

| Task | $\tau_W$, both | Current $1-\tau_D$ | Product $\theta$ | Doomed flags on A (false), current / product | First decisions changed on the test sets | Doomed false positives on the test sets, current / product |
|---|---:|---:|---:|---:|---:|---:|
| Sudoku | 0.0414 | 0.9154 | 0.9136 | 167 (9) / 167 (9) | 1 of 2,750 (24 doomed flags moved, 23 later) | 4 / 4 |
| Maze | 0.0727 | 0.8751 | 0.7718 | 6 (6) / 6 (6) | 0 of 1,375 | 0 / 0 |
| GSM8K | 0.1443 | 0.8722 | 0.8618 | 43 (5) / 44 (5) | 2 of 640 on B, 0 of 320 on C (3 doomed flags moved earlier) | 6 / 6 on B, 1 / 1 on C |

On Maze A both doomed cutoffs flag one run at pass 2 in six settings, all false: stage 7's search maximizes the passes saved within the 1% budget, and each of those stops saves $N - 2$ passes. Neither flags a Maze run on B.

## Per-slot models report

Pablo's request of 2026-12-06. The stage 4 report was renamed `route_b_perslot_models_report.ipynb`. It now shows the per-slot model kept at stage 11 instead of stage 4's, with:
- the curves side by side;
- a figure by pass and along the clock;
- an opening bar plot of the models tested.

Everything is computed by `lib/route_b_perslot_models_report.py`. The notebook executes on the login CPU in about 7 min on one thread, with a 3.5 GB peak and no Slurm job.

- **Data:** the sampled block outputs of the 32 first recordings of A (stage 3's sample in `data/recordings/`): 4,328,340 sampled slots, with part 1's folds (`data/route_b_models/folds.json`) and training weights (`train_route_b.slot_weights`).
- **The six sets of fits:** each slot is scored by the fit of the fold that held its problem out. The memory-mapped block outputs are streamed once for all six sets (`slot_scores`):
  - the kept fits, in `data/p2/route_b_models/`. They are named by `loss.json` and `hidden_states.P2_ROUTE_B_VERSIONS`. The module stops if these no longer name B+s with log-loss, or if `loss.json` was written for another `training.json`;
  - the four fits of stage 11's comparison, in `data/p2/route_b_comparison/`;
  - part 1's fits, in `data/route_b_models/`.
- **Checks** (`check_saved`; all pass on 2026-12-06):
  - Each bundle's sha256 equals its manifest.
  - Part 2's held-out AUPRC and AUROC per horizon equal their `training.json` to $10^{-5}$.
  - For the kept fits, the positive class rate and weight per horizon also match (relative $10^{-6}$), and so does each fold's held-out log-loss (relative $10^{-5}$).
  - Part 1's out-of-fold log-loss, positive class rate and weight per horizon equal its `training.json` ($10^{-6}$), and its AUPRC per horizon equals `data/p2/stage11_check.json` ($10^{-5}$).
- **Section 1, the models tested** (`compare_models`, `models_compared`):
  - The bars show held-out AUPRC per set and horizon (`report.precision_sums`, `report.auprc`), and its mean over the four horizons, stage 11's criterion. Dotted segments mark the positive class rate.
  - The table gives each mean minus the kept fits' mean, with the 95% interval of the paired difference over 2,000 resamples of A's problems (`report.REPLICATES`, `report.SEED`). The difference is in bold when the interval excludes 0.
  - The bars have no error bars, because marginal intervals would overlap where the paired differences are resolved.
  - Colors: the hue gives the version (blue B+s, orange B−s, gray part 1), the lightness the variant, and the kept fits are the darkest. The palette validator needs node, which the login node lacks, so the reference ramp's steps are used as documented.
- **Section 4, by pass and along the clock** (`metrics_by`, `metrics_by_pass_and_clock`):
  - The x values come from each run's 4 sampled passes, drawn from the pass grid when it was recorded.
  - By pass, a point pools every setting sampled at that pass.
  - Along the clock, $t$ comes from each first recording's `metrics.npz`, the clock the models read. It is cut into 20 bins of 0.05 from $t = 1$, and each point sits at its bin's center.
  - All points use the training weights. A point needs targets from at least `report.MIN_PROBLEMS` (5) problems. AUPRC, F1 (at section 2's best threshold) and AUROC also need both classes, each from at least 5 problems.
  - The positive class rate is on a log scale, so a rate of 0 leaves a gap. The horizons use the reference blue ramp's steps 250–700 as an ordinal ramp.
  - The pass ticks are 1, 4, 16, 64 and 256 (`PASS_TICKS`), because `report.pass_axis`'s powers of 2 crowd these narrow panels.
  - `report.two_groups` gained a `sharey` argument, set to `'row'` here. Its default, True, leaves the other reports unchanged.
- **Section 2's F1 sentence** was checked on the login CPU from the scored slots, not in the report. Choosing each fold's best threshold on the other four folds lowers F1 by at most 0.004 on Sudoku, 0.006 on GSM8K and 0.029 on Maze. For stage 4's model it was 0.003, 0.003 and 0.017.
- **Results** (held out on A's five folds; mean AUPRC over the four horizons):

  | Fits | Sudoku | Maze | GSM8K |
  |---|---|---|---|
  | B+s, log-loss, weight decay (kept) | 0.574 | 0.277 | 0.626 |
  | B+s, log-loss | 0.575 · +0.001 (−0.002, +0.004) | 0.262 · −0.014 (−0.040, +0.010) | 0.627 · +0.002 (−0.000, +0.004) |
  | B+s, focal loss | 0.574 · −0.000 (−0.008, +0.006) | 0.245 · **−0.031 (−0.063, −0.001)** | 0.618 · **−0.008 (−0.014, −0.002)** |
  | B−s, log-loss | 0.392 · **−0.182 (−0.204, −0.161)** | 0.057 · **−0.219 (−0.269, −0.175)** | 0.557 · **−0.069 (−0.080, −0.058)** |
  | B−s, focal loss | 0.394 · **−0.180 (−0.202, −0.158)** | 0.009 · **−0.268 (−0.319, −0.218)** | 0.547 · **−0.079 (−0.090, −0.068)** |
  | Stage 4 model | 0.590 · **+0.016 (+0.004, +0.028)** | 0.231 · **−0.045 (−0.082, −0.003)** | 0.630 · +0.004 (−0.003, +0.012) |

  Kept fits by pass:
  - Sudoku: AUPRC rises from 0.46–0.55 at pass 1 to 0.59–0.87 at pass 215, and AUROC from 0.89–0.91 to 1.00.
  - GSM8K: AUPRC falls late at horizons 1 and 4 and for Ever (Ever: 0.80 at pass 1, 0.17 at pass 76).
  - Maze: AUPRC varies without a trend (0.06–0.59).
  - On Maze and GSM8K, AUROC stays at or above 0.96. Their lines stop between passes 11 and 76, where fewer than 5 problems have a change.

## Part 2: code and commands

Stage 10, code (2026-12-05, Pablo's go). The design is in [SKETCH_P2.md](SKETCH_P2.md) and [PLAN_P2.md](PLAN_P2.md); this section says how the code carries it out, what was decided while coding, and how to run stages 11–16. Every output goes under `data/p2/` (git-ignored); part 1's outputs and code paths are untouched. Each job needs Pablo's confirmation, with its GPU-hours and cost (the commands below are templates; each stage's proposal gives its own resources).

**Decisions made while coding** (none changes the sketch):
- **Route B's versions** in `route_b.npz` are named `<plus|minus>_<loss>` (`plus_focal`, ...), so a recording says which bundles it applied. Pablo's choice of the loss at stage 11 is recorded in `data/p2/route_b_models/loss.json` (`p2_route_b --choose`), which the queue and the later stages read; `p2_recordings --both-losses` also applies the other loss's bundles (PLAN_P2.md §5.3).
- **Stage 11** uses part 1's seeds and early-stopping problems for every version and loss, so B+s and B−s, focal and log-loss differ only in inputs and loss.
- **Stage 11's decisions** (2026-12-06, on Pablo's rules): focal loss and B−s dropped; `hidden_states.P2_ROUTE_B_VERSIONS = ('plus',)` is the one place that sets the versions recorded and fitted from stage 12 on (`p2_recordings`, `p2_rows`, `p2_heads`: routes `route_b_plus`, `combined_b_plus`, `recurrent_route_b_plus`), while `RouteBV2` and the recorder still accept B−s bundles. The kept per-slot models decay only the linear layer's weights (`p2_route_b.optimizer_for`), with the decay chosen by `choose_weight_decay` inside each fit on its early-stopping problems, so a fit on all of A may choose another decay than the fold fits. [Outcome](PLAN_P2.md#52-stage-11-per-slot-models-a100)
- **Stage 11's early stopping** (decided at stage 11, before its job): an epoch improves when the validation loss falls by at least 0.3% of the loss at the last improvement (`p2_route_b.MIN_RELATIVE_DELTA`, `improves()`), instead of part 1's absolute $10^{-4}$, because the focal loss is about ten times smaller than the log-loss. Patience 4, at most 24 epochs and the refit stay as in part 1. `training.json`'s settings record `min_relative_delta`.
- **Logistic regression** is our own L-BFGS-B fit of sklearn's objective and tolerances (`p2_models.fit_logistic`, equal to sklearn to 10⁻⁹ in the tests). Why: the focal loss needs a custom objective (PLAN_P2.md §5.7), and folding the standardization into the coefficients keeps full-vector Route A on Sudoku (240,000 × 4,612) at a few hundred MB per worker. Fits start from zero, as sklearn's; a focal fit starts from the log-loss fit of the same configuration.
- **3-case focal objective for LightGBM:** its diagonal hessian carries LightGBM's factor K/(K−1) of the softmax objective, so that at γ = 0 the custom objective is LightGBM's own (checked to 2 × 10⁻¹⁵); off and on then differ only by the loss.
- **Standardization** of a logistic route or a GRU uses the rows its head is fitted on (W = 1 for $F \mid W$); Route A's PCAs use all training rows, as in part 1, since they do not depend on the head.
- **Combined A** reads Route A with PCA, as part 1's Combined A did.
- **GRU:** Adam with L2 weight decay (the complexity option), learning rate 0.01, batches of 512 whole runs, at most 300 epochs, early stopping with patience 20 and part 1's minimum improvement of 10⁻⁴. Seeds 1–5 for the folds and 6 for the refit on all of A, as part 1's per-slot fits; the early-stopping problems are a stratified 20% (by $F$ at the base setting) drawn with that seed.
- **Pair fits:** Route B fits twice per pair of folds, once with each outer fold's per-slot features, as part 1's `combined_designs`; the other routes fit once per pair.
- **Argmax** ties go to the earlier class: right now, then wrong now and ends wrong.
- **Stages 13 and 14** run one job per task, with forked worker processes of one thread each (`p2_heads` refuses several workers otherwise). Each unit of work is saved in `parts/` as it finishes, so a stopped job resumes where it was.
- **Stage 12 has an optional pilot** (`p2_recordings --pilot`, 8 problems × 8 passes, as part 1's stage 2), into `data/p2/pilot/`.

**Outputs, all under `data/p2/`:** `route_b_comparison/` (stage 11's comparison of versions and losses, job `35625944`), `route_b_models/` (stage 11's kept bundles, B+s with log-loss and weight decay, `training.json`, `choice.md`, then `loss.json`), `stage11_fit_check.py` and `stage11_reg_check.py` with their `.json` and `.log` (the over- and underfitting check and the check of the refit), `stage11_check.py` with its `.json` and `.log` (stage 11's check on the login CPU, local to the sciCORE checkout like part 1's postflight scripts), `replays/` and `recordings/` (stage 12), `stage12_verification.json`, `folds.json` (written by the first stage 13 run), `stage13/<task>/` (`cv.json`, `oof.npz`, `parts/`), `stage14/<task>/` (`selected.json`, `models.joblib`, `parts/`), `stage14_check.py` with its `.json` and `.log` (stage 14's check on the login CPU, local to the sciCORE checkout), `stage15/` (`thresholds.json`, and `run.log`, the log of `p2_decisions`), `baseline_setting/` and `baseline_all/` (`choices.json`, then `results.json`; `baseline_all/run.log` is the log of `p2_baselines`'s choice on A), `stage15_check.py` with its `.json` and `.log` (stage 15's check on the login CPU, local to the sciCORE checkout), all by the per-action criterion since 2026-12-07, `stage15_joint/` (the first stage 15 of 2026-12-06, part 1's joint search: its `stage15/`, `baseline_setting/`, `baseline_all/` and check, whose paths now point there), `stage16/` (`<task>_<split>.npz`, `results.json`). Stage 15 also added part 1's 15 signals of the 66 new recordings of A to part 1's cache, `data/baseline/signals/`; stage 16's `--test` adds those of B.

**Where the plan's pieces are:**

| Plan | Code |
|---|---|
| §5.2 per-slot models, both losses, AUPRC for the choice | `p2_route_b.fit_task`, `ranking_metrics`, `table` |
| §5.3 replays and new recordings in one pass | `hidden_states.HiddenStatesV2`, `RouteBV2`; `scripts/record_trajectories.py --p2-route-b`; `p2_recordings`; `p2_postflight` |
| §5.4 42 signals, §3 point 1 per-slot transform | `features.pooled_signals_v2`, `read_rows_v2`, `transform_slot_signals` |
| §5.1 folds, §5.5 heads and rows | `p2_rows.fold_manifest`, `load_rows`, `Rows2.labels`, `Rows2.mask` |
| §5.6–5.8 routes, focal option, Recurrent | `p2_models`; `p2_heads.tree_cv`, `logistic_cv`, `gru_cv` |
| §5.9 stacking | `p2_heads.pair_unit`, `stacked_designs`, `stacked_cv_unit` |
| §5.10 complexity, §5.11 choice and refits | `p2_heads.choose` (one SE), `stage13`; `select`, `refit_unit`, `stage14` |
| §5.12 cutoffs, argmax, baselines | `p2_decisions`; `p2_baselines` |
| §5.13 test once | `p2_heads.score_configs`, `p2_evaluate` |

**Commands,** from the repo root after `source scripts/scicore/env.sh`.

```bash
# Tests (login node, 30 s), and stage 11's inputs check (folds against part 1's, 1 min)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest \
  experiments_pablo.settled_wrong_detection.lib.test_p2_recorder experiments_pablo.settled_wrong_detection.lib.test_p2_route_b \
  experiments_pablo.settled_wrong_detection.lib.test_p2_queue experiments_pablo.settled_wrong_detection.lib.test_p2_models \
  experiments_pablo.settled_wrong_detection.lib.test_p2_heads experiments_pablo.settled_wrong_detection.lib.test_p2_decisions
.venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_route_b --check-inputs

# Stage 11's comparison: one A100, 72 fits, job 35625944 (12 min 50 s; outputs since moved to data/p2/route_b_comparison/)
sbatch --parsable --account=boguno0000 --partition=a100 --qos=a100-6hours \
  --job-name=law-sw-p2-slot --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=01:00:00 \
  scripts/scicore/cpu.sbatch .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_route_b
# Stage 11's refit of the kept models with a weight-decay grid: job 35645456 on a100-fast (11 min 7 s)
sbatch --parsable --account=boguno0000 --partition=a100-fast --qos=a100-6hours \
  --job-name=law-sw-p2-slot-reg --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=01:00:00 \
  scripts/scicore/cpu.sbatch .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_route_b \
  --versions plus --losses logloss --weight-decays 1e-4 0.1 1 10 --max-epochs 48
.venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_route_b --choose logloss   # stage 11's choice
# Stage 11's check (login CPU, about 5-10 min with 4 threads): the held-out logits recomputed from the saved bundles
# against training.json, and 2,000 problem resamples for the AUPRC differences -> data/p2/stage11_check.json
PYTHONPATH=$PWD OMP_NUM_THREADS=4 .venv/bin/python -u experiments_pablo/settled_wrong_detection/data/p2/stage11_check.py
# ... and stage11_fit_check.py (7 min: in-sample against held out, per fold model) and stage11_reg_check.py (5 min:
# the refit against the comparison's B+s log-loss and part 1's model), the same way

# Stage 12: the queue on sga03 (stages 3 and 5's node), then the CPU check and dashboard
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
.venv/bin/python experiments_pablo/settled_wrong_detection/lib/p2_recordings.py          # list, with status
gpu_job=$(sbatch --parsable --account=boguno0000 --partition=a100 --qos=a100-6hours --nodelist=sga03 \
  --job-name=law-sw-p2-rec --gres=gpu:1 --cpus-per-task=16 --mem=96G --time=05:00:00 \
  scripts/scicore/queue.sbatch experiments_pablo/settled_wrong_detection/lib/p2_recordings.py \
  --run --per-gpu 3 --workers 4)
sbatch --parsable --account=boguno0000 --partition=scicore-fast --qos=fast \
  --job-name=law-sw-p2-check --cpus-per-task=2 --mem=32G --time=02:00:00 \
  --dependency="afterok:${gpu_job%%;*}" --kill-on-invalid-dep=yes \
  scripts/scicore/cpu.sbatch .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_postflight

# Stages 13 and 14: one CPU job per task (Sudoku: at least 128 GB), one thread per worker
.venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_heads --check-inputs   # after stage 12
sbatch --parsable --account=boguno0000 --partition=scicore --qos=1day --job-name=law-sw-p2-cv-sudoku \
  --cpus-per-task=32 --mem=160G --time=12:00:00 scripts/scicore/cpu.sbatch \
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_heads --task sudoku --workers 32
# Stage 14 as run (jobs 35762427-29): the same with --refit, 8 CPUs per task on scicore-fast (Sudoku 64G and 5 h,
# Maze 32G and 3 h, GSM8K 24G and 3 h), then the check on the login CPU -> data/p2/stage14_check.json
sbatch --parsable --account=boguno0000 --partition=scicore-fast --qos=fast --job-name=law-sw-p2-refit-sudoku \
  --cpus-per-task=8 --mem=64G --time=05:00:00 scripts/scicore/cpu.sbatch \
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_heads --task sudoku --refit --workers 8
PYTHONPATH=$PWD OMP_NUM_THREADS=4 .venv/bin/python -u experiments_pablo/settled_wrong_detection/data/p2/stage14_check.py

# Stage 15, per-action criterion (login node, one thread; 2026-12-07: 9 s and 13 s, the check 91 s): the ways' cutoffs
# and both baselines, before B and C are read, then the check -> data/p2/stage15_check.json. Both refuse to run over
# their frozen outputs (stage 16's archives also record thresholds.json's hash and stop if it changes). The first
# stage 15 (2026-12-06: 6 min 30 s and 27 min, part 1's joint search) is in data/p2/stage15_joint/ with its check
# (the run's logs: data/p2/stage15/run.log and data/p2/baseline_all/run.log)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_decisions
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_baselines
PYTHONPATH=$PWD OMP_NUM_THREADS=1 .venv/bin/python -u experiments_pablo/settled_wrong_detection/data/p2/stage15_check.py

# Stage 16: test once (CPU job)
.venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_baselines --test
.venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.p2_evaluate
```

`p2_heads --check-inputs` and everything after it need stage 12's recordings; until then only the tests and stage 11's inputs check run on real data.

## Part 2, stage 15 redone with the per-action criterion

Pablo's request of 2026-12-07, made before stage 16, so nothing of B or C had been read. He wants the cutoffs of the four ways and of both one-signal baselines chosen differently for each action, and judged on each run's action (done, doomed or continue).
- **Done:** the fewest passes "while having less than a 1% of runs that were wrong now but were about to get right and ended too early". A done stop on a run that is wrong now and ends wrong is not an error: "it is still saving passes and no accuracy is lost". While done is chosen, "the action for doomed is a no-op, and the run just continues".
- **Doomed:** "minimize the two misclassifications (the run was right now, and the run was wrong but it would have ended right) equally", with the two "combined to be less than a 10%".
- **Both:** "There is no problem in never stopping a run, except that it is not saving steps." When both rules fire, done has priority.

**The criterion** (`lib/p2_cutoffs.py`, used by `p2_decisions` and `p2_baselines`):
1. **Done alone**, with doomed a no-op. Take the cutoff that saves the most passes such that, in every setting of $P$ runs, at most $\lfloor P/100 \rfloor$ runs are stopped while wrong now and ending right.
2. **Doomed**, with that done cutoff fixed (done wins a tie). Take the cutoff that saves the most passes, done and doomed together, such that, in every setting, at most $\lfloor P/10 \rfloor$ runs are flagged while right now or wrong now and ending right. Both kinds count alike.
3. **Ties:** fewer false decisions (done's in step 1, both rules' in step 2), then the stricter cutoff.
4. **Baselines:** done takes the signal whose done rule alone saves the most within its limit. Doomed's signal and cutoff are then chosen with that done rule fixed. Ties as above, then the order of `SPECS`. There is one pair per setting, and one pair for all settings, as before.

**Decisions by the agent**, listed to Pablo:
- **The limits** are at most $\lfloor P/100 \rfloor$ and $\lfloor P/10 \rfloor$ in every setting, as before. His "less than" is read as the limit used so far: 10 and 100 runs on Sudoku, 5 and 50 on Maze, 1 and 12 on GSM8K.
- **Doomed's 10% counts runs**, like done's 1%, not doomed flags.
- **The baselines' doomed signal** is chosen with the done rule fixed, like its cutoff.
- **A flag at the last pass** still counts and saves nothing. A done stop there is never false now, since $W = F$ at $N$.
- **Stage 16 replays with `replay_actions`.** It counts each rule's runs by case: `right_now`, `wrong_ends_wrong` and `wrong_ends_right`. Part 1's false done stops are `wrong_ends_wrong + wrong_ends_right`, and the runs that reach $N$ unflagged are in `continue`.

**Search and tests.**
- **Search:** loosening a cutoff never lowers the passes saved, so each step takes the loosest cutoff within its limit, ties aside. The false decisions do not move monotonically, so every candidate is scored. The candidates are the record highs, as in stage 7, and each step is one pass of prefix sums over them.
- **Tests** (`test_p2_decisions.py`, 6 new):
  - brute force over every cutoff on 40 generated cases, with budgets of 0–3 runs;
  - the replay by case against `replay_rules.replay`;
  - the integer limits;
  - done stopping runs that end wrong (part 1's search stops none of them);
  - doomed at exactly 10%, and done winning a tie;
  - the baselines' per-action signal choice.
- **Suite:** the 44 tests of part 2 and part 1's threshold, baseline and product-rule modules pass (29 s).

**Outputs, frozen before B and C are read:**
- `data/p2/stage15/thresholds.json` (`feb4267f…`). Per task: `criterion`, and each way's heads, cutoffs, replay of A by setting (`settings`) and done alone (`done_alone`); argmax's replay; the hashes.
- `data/p2/baseline_setting/choices.json` (`a48a522a…`) and `data/p2/baseline_all/choices.json` (`d23441a6…`), each with `criterion`, replays of A and of done alone.
- Logs `stage15/run.log` and `baseline_all/run.log`. The runs took 9 s and 13 s on one login CPU, 0.9 and 0.6 GB.
- The first stage 15 (joint search, 2026-12-06) and its check moved to `data/p2/stage15_joint/`, with the same hashes.

**Check** (`data/p2/stage15_check.py`, 91 s, writes `stage15_check.json` and `.log`). Everything below passed:
- A per-run replay reproduces every saved result: both rules, done alone, argmax and both baselines.
- Every limit holds.
- An exhaustive search by another algorithm gives every frozen cutoff and both baselines' signals. It adds rows from the highest score down and tries every distinct score as a cutoff.
- The probability units decide like the scores away from a cutoff.
- The signal files are those checked on 2026-12-06, and the reference signals for the curves are unchanged.
- The archive's hashes are intact.

**On A** (out-of-fold heads; 11,000, 5,500 and 640 runs). Passes saved and answers lost are given first (2026-12-06) → now; flags are now, with the false ones in parentheses; "ends wrong" counts done's allowed stops on runs that end wrong:

| Task | Way | Passes saved | Done alone | Done flags (false; ends wrong) | Doomed flags (false) | Correct answers lost |
|---|---|---|---:|---|---|---|
| Sudoku | AND | 96.9 → 97.8% | 92.4% | 9,748 (75; 5) | 1,252 (565) | 96 → 614 |
| Sudoku | Product | 96.9 → 97.8% | 92.4% | 9,733 (75; 6) | 1,267 (581) | 93 → 634 |
| Sudoku | Chain | 96.7 → 97.8% | 92.4% | 9,817 (75; 6) | 1,183 (497) | 89 → 555 |
| Sudoku | 3 cases | 96.6 → 97.8% | 92.4% | 9,722 (70; 5) | 1,278 (591) | 96 → 621 |
| Maze | AND | 30.9 → 96.2% | 86.7% | 4,556 (50; 331) | 879 (500) | 38 → 488 |
| Maze | Product | 30.4 → 95.7% | 86.7% | 4,551 (50; 330) | 870 (494) | 37 → 498 |
| Maze | Chain | 30.9 → 96.6% | 86.7% | 4,607 (50; 341) | 849 (474) | 24 → 408 |
| Maze | 3 cases | 26.4 → 97.9% | 89.6% | 4,651 (53; 342) | 849 (470) | 26 → 408 |
| GSM8K | AND | 10.4 → 40.2% | 10.3% | 66 (3; 5) | 193 (57) | 7 → 58 |
| GSM8K | Product | 10.4 → 40.3% | 10.3% | 66 (3; 5) | 198 (58) | 7 → 61 |
| GSM8K | Chain | 10.4 → 41.5% | 10.3% | 66 (3; 5) | 202 (52) | 4 → 50 |
| GSM8K | 3 cases | 8.5 → 43.1% | 13.1% | 92 (3; 9) | 208 (58) | 1 → 49 |
| Sudoku | Baseline per setting / all | 93.3 / 91.7 → 96.5 / 94.8% | 95.2 / 94.5% | 9,517 (85; 309) / 9,861 (48; 409) | 1,359 (1,100) / 904 (856) | 153 / 86 → 1,179 / 904 |
| Maze | Baseline per setting / all | 3.2 / 1.2 → 96.4 / 69.9% | 91.8 / 63.4% | 4,618 (47; 391) / 3,835 (9; 323) | 858 (550) / 459 (284) | 50 / 31 → 568 / 269 |
| GSM8K | Baseline per setting / all | 5.8 / 1.3 → 84.5 / 63.9% | 76.0 / 60.9% | 459 (4; 204) / 390 (1; 188) | 170 (60) / 36 (12) | 5 / 1 → 64 / 13 |

- **Cutoffs:**
  - AND, product and chain share $\tau_W$ = 0.1212, 0.2083 and 0.1334 (was 0.0903, 0.0488 and 0.0834).
  - 3 cases: $\tau_W$ = 0.0927, 0.2656 and 0.2147.
  - Doomed: $1-\tau_D$ = 0.438, 0.356 and 0.663 (AND); $\theta$ = 0.417, 0.316 and 0.648 (product), 0.496, 0.414 and 0.782 (chain), 0.415, 0.390 and 0.755 (3 cases).
- **All-settings baselines:**
  - Sudoku: done at mean TV ≤ 0.0301, doomed at mean TV ≥ 0.953.
  - Maze: done at max JS ≤ 2.98 × 10⁻⁸, doomed at min top-2 surprisal ≤ 0.719.
  - GSM8K: done at max TV ≤ 4.43 × 10⁻⁸, doomed at mean log-gap ≤ 8.79.
- **Argmax**, reported only: 97.8, 98.5 and 97.3% saved, with 383, 282 and 25 false done stops and 496, 354 and 223 false doomed flags.

**Findings, reported to Pablo for his decision:**
1. **Doomed fills its 10%.** A false doomed flag also saves passes, so the search loosens doomed until some setting reaches its limit: 1–4 settings per way.
   - 42–57% of the doomed flags are false on Sudoku and Maze, 26–30% on GSM8K, and 81% for Sudoku's per-setting baseline.
   - If a doomed flag only stops the run, 408–634 answers are lost on Sudoku and Maze.
   - If doomed's 10% counted doomed flags instead (at most 10% of each setting's flags false), the ways would save 96.8–97.0%, 86.7–89.7% and 11.1–14.1%. They would lose 108–123, 50–53 and 3 answers (computed in the scratchpad, not frozen).
2. **Done's new error makes settling the target.** Done may now stop a run settled on a wrong answer, which $p(W) < \tau_W$ rarely does: 5–9 such GSM8K stops on A, against 188–204 for the baselines' settling signals (TV or JS to the previous pass, or the margin).
   - So the baselines beat the heads on GSM8K A: 63.9% for all settings and 84.5% per setting, against 40.2–43.1%.
   - A done score that estimates $p(W{=}1, F{=}0 \mid x_s)$ would aim at the new error: the chain's $p(W)\,(1-p(F \mid W{=}1))$, or the 3-case head's $p(\text{wrong now, ends right})$.
   - With the same criterion on A (scratchpad, not frozen), that score saves 61.3% (chain) and 54.7% (3 cases) on GSM8K, 97.7–97.9% on Maze and 97.7% on Sudoku. With the AND's bound $\min\{p(W), 1-p(F)\}$ or the product it does not help.
   - It changes the ways' done rule, a choice of the sketch, so it is Pablo's call.

## Part 2, stage 16, test once and reports

Stage 16 used the per-action cutoffs chosen on A. See [PLAN_P2.md §5.13](PLAN_P2.md#513-stage-16-test-once-and-reports-cpu) for splits and comparisons. Job 35990183 ran both Stage 16 commands in 9 min 50 s. Job 35995124 ran both notebooks in 40 min 4 s, mostly the paired bootstraps in the heads report. Both notebooks use the repo's Python kernel. Execute them from the study folder or the repo root after sourcing the sciCORE environment.

- **Evaluation:** `data/p2/stage16/<task>_<split>.npz` has the aligned pass-grid predictions from the 80 refits per task. The paired `*_part1.npz` file holds the Part 1 logits checked against Stage 8 on shared recordings. `data/p2/stage16/results.json` includes the routes, metrics, and replays on B and C and on B1–B3 alone. The baseline replays live in each baseline folder's `results.json`.
- **Stopping:** `lib/p2_accuracy.py` chooses both cutoffs on A for minimum net accuracy loss when either flag keeps the answer. Run it as a module to write `data/p2/stage15_accuracy/thresholds.json`. `report.ipynb` replays the first flag with those cutoffs on B and C. The done cutoff sweep holds the calibrated doomed cutoff fixed. Since 2026-12-12 the AND rule of `report.ipynb` uses its three cutoffs from `data/p2/and_three_cutoffs/thresholds.json` instead ([AND with three cutoffs](#and-with-three-cutoffs-in-the-decisions-report)); `stage15_accuracy` is unchanged, and the reset and heads reports still read its AND. Since 2026-12-13 the decisions report (`models_report.ipynb`) reads the reset report's most accurate cutoffs instead. These replays stay in `lib/report.py` ([the decisions report at the most accurate cutoffs](#the-decisions-report-at-the-most-accurate-cutoffs)).
- **Decision diagnostics:** first-stop counts and per-pass decisions use the cutoffs shown in the tables. For the one-signal policies, rank cases with margins relative to the calibrated cutoffs in the run-weighted A percentiles. Done and doomed use their respective margins, and continue uses the negative larger margin.
- **Heads:** `W_F_report.ipynb` shows the joint AND and 3-case cutoffs on the precision–recall and ROC curves and ranks by held-out AUPRC, with macro one-vs-rest areas for the 3-case head. A defines the choice in each route for the diagnostic figures. The $F \mid W$ comparison uses the frozen $F$ reference signal on rows wrong now. The rankings and factor differences use the same 2,000 problem resamples within each comparison.

## AND with three cutoffs in the decisions report

Pablo's request of 2026-12-12: the AND rule's flags become done $p(W) < \tau_1$ and doomed $p(W) > \tau_2$ and $p(F) > \tau_3$ (his threshold1–3; until then doomed was $\min\{p(W), p(F)\} > 1-\tau_D$, one cutoff for both heads), and the three cutoffs are re-chosen for the AND rule only, in `report.ipynb` only.

**Decisions by the agent** (listed to Pablo):
- **Criterion:** the report's own (`p2_accuracy.CRITERION`): keep the answer at the first flag, done winning a tie; minimize the net correct answers lost on A, with at most $\lfloor P/100 \rfloor$ in every setting of $P$ runs; then the most passes saved. Heads: stage 15's AND heads, with A's out-of-fold logits (stage 13's `oof.npz`), as `p2_accuracy`.
- **A new file**, `data/p2/and_three_cutoffs/thresholds.json`. `data/p2/stage15_accuracy/thresholds.json` is not rewritten: the reset report records its hash and reads its AND, and the heads report marks its AND cutoffs on the precision–recall and ROC curves. Both keep the one doomed cutoff.
- **Replay:** the doomed score $\min(u_W - c_2, u_F - c_3)$ with cutoff 0 is exactly $u_W > c_2$ and $u_F > c_3$ in floating point (also at $\pm\infty$); with $c_2 = c_3$ it decides like the old rule. $\tau_1 = \sigma(-c_1)$, $\tau_2 = \sigma(c_2)$, $\tau_3 = \sigma(c_3)$.
- **Macro AUPRC:** the doomed case is ranked by that score; continue keeps $\min(u_W, -u_F)$.

**The search is exact** (`search()`):
- For a fixed $c_3$, doomed is one score ($u_W$ where $u_F > c_3$, else $-\infty$), so `p2_cutoffs`' exact pair search (`accuracy_candidates`, `best_accuracy_pair`) gives the best $c_1$ and $c_2$.
- **$c_3$'s candidates:** a run's correctness at its stop changes with $c_3$ only when, at a pass $k$ where $W$ changes next, $\max\{u_F[j] : j \le k,\ u_W[j] > c_2\}$ crosses $c_3$. For any $c_2$ that is the $u_F$ of a point of passes $\le k$ that no other point beats on both $u_W$ and $u_F$ (`front_values`). Every such value is tried, exactly (a point at $c_3$ does not fire), from strict to loose, then $-\infty$ (doomed reads $p(W)$ alone): 6,800 (Sudoku), 2,718 (Maze), 975 (GSM8K). Between two of them every run's correctness at its stop is the same for any $c_1$ and $c_2$, and the looser $c_3$ only moves stops earlier.
- **Ties:** the first $c_3$ (the strictest), then `best_accuracy_pair`'s order. `tighten()` then takes the strictest cutoffs with the same early stops and actions.
- **Tests** (`test_and_three_cutoffs.py`, 7, 3 s): the search against every triple of cutoffs on 30 generated cases with tied scores and caps of 0 or 2 runs, `tighten()` (same totals, stops and actions; the strictest), the front values against every cutoff, the score against both comparisons, a case that needs $\tau_2 \ne \tau_3$, the probability units. `test_p2_decisions`, `test_replay_rules` and `test_product_rule` pass too (26 tests).
- **Checks:** `choose()` replays A at the tightened cutoffs and stops unless the passes saved and net losses equal the search's, within the cap in every setting. Independently (scratchpad, 10.5 min): 1.06 million triples on A (every done candidate, and 81 quantiles of $u_W$ and $u_F$ and 81 of their top 10% for $c_2$ and $c_3$) — none beats the choice. In the executed notebook, every table differs from the committed version only in AND's rows.

**Commands** (repo root, login CPU; the search refuses to overwrite its output):
```bash
source scripts/scicore/env.sh
.venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.and_three_cutoffs     # 75 s, 0.9 GB
cd experiments_pablo/settled_wrong_detection
OMP_NUM_THREADS=1 ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace report.ipynb   # 3 min 55 s; models_report.ipynb since 2026-12-13
```

**Outputs:** `data/p2/and_three_cutoffs/thresholds.json` (`ae733f83…`): request, rule, criterion, the hashes of stage 15's `thresholds.json`, of `stage15_accuracy/thresholds.json` and of stage 13's `oof.npz`; per task the heads, `score_cutoffs` $(c_1, c_2, c_3)$ in logits, $\tau_1$, $\tau_2$, $\tau_3$, the number of $c_3$ candidates, the replay of A by setting, and the one-doomed-cutoff choice of 2026-12-07 ($\tau_W$, $\tau_D$, its totals on A). Log `run.log`.

**Outcome:**

| Task | $\tau_1$ | $\tau_2$ | $\tau_3$ | Before, $1-\tau_D$ | Passes saved on A | Doomed flags on A | Test sets |
|---|---|---|---|---|---|---|---|
| Sudoku | 0.00659 | 0.99987 | 0.98609 | 0.98964 | 92.32 → 92.49% | 20 → 47 | B 92.92 → 93.14% saved (B1–B3 93.0 → 93.2%), same accuracy; doomed flags 0 → 43 |
| Maze | 0.05714 | 0.94970 | 0.95955 | 0.95891 | 33.56 → 33.59% | 10 → 10 | B identical |
| GSM8K | 0.05200 | 0.99693 | 0.85514 | 0.86286 | 3.984 → 3.985% | 5 → 5 | B and C identical |

- Zero net loss on A before and after; $\tau_1$ is unchanged on every task (done sits at its loss bound, as before).
- The extra cutoff buys little: 0.17, 0.03 and 0.001 points of the passes on A.

**Since 2026-12-13** no notebook shows the three cutoffs. The decisions report, now `models_report.ipynb`, reads the reset report's most accurate cutoffs, with one doomed cutoff for AND ([the decisions report at the most accurate cutoffs](#the-decisions-report-at-the-most-accurate-cutoffs)). `lib/report.py`'s views still read the three cutoffs.

## Settled detection report

Pablo's request of 2026-12-09: a report, `settled_detection.ipynb`, that compares only how well the rules detect that a run has **settled**, $W = F$ at the pass (right now and ends right, or wrong now and ends wrong: the set {done or doomed}). Right and wrong are not told apart. He wants to know how many passes can be saved while losing a given share of the accuracy. The thresholds are chosen on A only to save the most passes while keeping a share $q$ of the accuracy, jointly for a rule's two heads; one-signal baselines, per setting and across settings, are chosen the same way. The report holds one figure: per task and test set, a curve per rule of the percentage of the accuracy at $N$ preserved against the percentage of passes saved, over the targets; a larger area under it is better.

**Replay** (`replay()`, checked against `p2_cutoffs.replay_actions`): the first done or doomed flag stops the run and keeps its argmax answer at that pass; an unflagged run returns its answer at $N$. Which flag fires does not matter, only the pass. Accuracy preserved = correct answers at the stops ÷ correct answers at $N$; passes saved = passes skipped ÷ the full pass budget; both pooled over all runs and settings of the test set.

**Decisions by the agent** (listed to Pablo):
- **The target is pooled over A's settings**, like the figure's axes: at least $\lceil q \cdot C_A \rceil$ correct answers on A, where $C_A$ counts the correct answers at $N$ over all of A. (The 1-point cap of 2026-12-07 was per setting.)
- **Every target is used.** The choices are the corners of A's staircase (the most passes saved for at least $k$ correct answers, as $k$ falls; ties to more correct answers): 313–10,298 per rule and task. Each corner is one point of the curve on B or C.
- **Tightened**: each choice moves to the strictest cutoffs with the same stops on A (`p2_cutoffs.tighten_accuracy_pair`, as `p2_accuracy`), and the replay of A is checked unchanged.
- **The rules:** the four ways with their stage 15 heads and scores (`p2_decisions.way_scores`); argmax (no cutoff) and part 1's AND (other A) are left out. Replaced in the evening of 2026-12-10 by Pablo's three re-chosen rules ([below](#re-choice-of-2026-12-10-the-learned-rules-heads-chosen-on-a)).
- **The one-signal baselines keep their pair form**, as named in the reports: one of part 1's 15 signals on its settled side (done) and one on its unsettled side (doomed), $q = \pm\log_{10} x$ as in `baseline_rules`. All 225 ordered pairs are tried at every target, and either flag may be off (its cutoff at $\infty$), so one signal with one cutoff is included. Across settings: one pair of signals and of cutoffs per task. Per setting: a pair in each setting, chosen together for the pooled target (below).
- **Area** (replaced on 2026-12-10 by the area above 95%, below): the curve runs from no pass saved (100%, every rule's cutoffs at $\infty$) through the choices on B or C from the strictest target down, to every run stopped at its first grid pass (every rule's loosest cutoffs). The area by trapezoids in that order, over 100, is the mean accuracy preserved (%) over passes saved; its domain is the same for every rule of a test set. A step back along $x$ is subtracted, as for any parametric curve.
- **Figure** (2026-12-09; additions below): 2 × 4 panels: the test sets (Sudoku B, Maze B, GSM8K B and C) in columns, the whole range above; below, accuracy preserved from 90% and passes saved from 10 points before the first curve falls under 99%, rounded down to a multiple of 5 (`zoom_start`: 85, 65, 0 and 0). Colors and line styles of `report.METHOD_STYLES`; each upper panel's legend ranks the rules by area, to 2 decimals.

**The search is exact** (`pair_staircase`, `search`, `combine_settings`):
- **Candidates per action** (`candidates`): never ($\infty$), each distinct running maximum of the score at a pass where $W$ changes, and always (just below the lowest finite score). A run's correctness at its stop changes only when the stop crosses such a pass, which needs a cutoff to cross the running maximum there; between two such values every run's correctness is fixed and loosening only saves passes, so the loosest cutoff of each interval is enough, on both axes at once, since the stop is the earlier of the two hits.
- **Sweep:** one action's candidates (outer) are walked from strict to loose. The other's (inner) are swept by prefix sums over its record highs (`p2_cutoffs._events`): passing one moves that run's inner hit to it and the stop to the earlier hit. The prefix sums are kept as differences by inner candidate; an outer step updates only the runs whose outer hit moved, so the work is about (outer candidates × inner candidates) + (outer events × their runs' inner events). The cheaper orientation is taken. Each block of 128 outer steps enters a running best by exact correct count through a gate (a point is kept only if no point with at least as many correct answers saves as many passes).
- **Several pairs** (baselines): each pair's staircase, merged into one.
- **Per setting**: each setting's staircase $E_s(k)$ over all 225 pairs, then their max-plus convolution $H(K) = \max \sum_s E_s(k_s)$ with $\sum_s k_s = K$, which is the most passes saved with at least $K$ correct answers since each $E_s$ is non-increasing; $H$'s corners are the rule's choices, backtracked to one corner per setting.
- **Tests** (`test_settled_detection.py`, 5 on 2026-12-09, 8 since 2026-12-10, under 1 s): every pair of cutoffs by a loop over runs and passes, on 30 generated cases with ties and disabled scores, in both loop orders and with blocks of 3; the merge of 3 pairs; the per-setting combination against every combination of the settings' corners; the replay against `replay_actions`; the area.
- **Checks:** every corner is replayed on A after tightening and must give the search's correct answers and passes saved (`tightened`); the notebook's `setup()` replays all of A again from the saved file and stops on any difference, and stops if the out-of-fold scores or stage 15's `thresholds.json` changed (hashes in the file).

**Cost:** the choice on A took 9 min 21 s on one login CPU (1.9 GB peak; Sudoku's two baselines 175 s and 157 s, each learned rule 32–36 s); executing the notebook took 2 min 44 s (its check of A 72 s; about 2 min with the additions of 2026-12-10, below). No Slurm job.

**Outputs:** `data/p2/settled_detection/choices.npz` (per task and rule, one row per corner: cutoffs and signals by setting, correct answers and passes saved on A; `meta` holds the criterion, the input hashes, the settings, $C_A$ and the budget) and `run.log`.

```bash
source scripts/scicore/env.sh
OMP_NUM_THREADS=1 .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_settled_detection
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.settled_detection --workers 4 \
  > experiments_pablo/settled_wrong_detection/data/p2/settled_detection/run.log   # choose on A (since 2026-12-10 evening)
cd experiments_pablo/settled_wrong_detection
OMP_NUM_THREADS=1 ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace settled_detection.ipynb
```

### Additions of 2026-12-10: references, area above 95%, intervals

Pablo's request ("Add all three points"), after the agent's review of the curves: (1) reference curves, fixed truncation and the oracle; (2) the full area replaced by what he asked about, the passes saved at given accuracies; (3) intervals. `choices.npz` is unchanged; everything is computed when the notebook runs (`summary()`, cached per rule and test set).

- **Fixed truncation** (`truncation_choices`): every run stops at grid pass $k$, or at $N$ when $N < k$, one $k$ for all settings of a task, with $k$ over the union of the settings' grids (each grid is a prefix of the longest). Its choices are the corners of A's staircase over $k$ (`staircase`), like the other rules', so its curve on B and C is drawn the same way. Decision: one shared absolute pass, the rule without a signal; a $k$ per setting was not tried.
- **The oracle** (`oracle_options`, `oracle_steps`, `oracle_points`, `oracle_saved_at`): it knows every pass's correctness. Per run only two stops can be best: the first grid pass (most passes saved, its correctness there) or the first right pass (one correct answer). From every run at its first grid pass, moving runs that are wrong there and right later to their first right pass, cheapest first, gives the most passes saved for each number of correct answers, exactly (each move adds one). Read on the test set itself, so it is an upper bound, not a rule chosen on A. Its curve starts at its most correct answers from no pass saved (up to 101.9% on GSM8K B) and ends at every run stopped at its first grid pass. With resampled weights a run's copies cost the same, so the passes spent are linear between steps. Tested against a dynamic program over every stop of every run.
- **Area above 95%** (`area_above`, `FLOOR = 95`): the area between the curve, clipped to accuracy preserved from 95 to 100%, and 95%, divided by 5: the passes saved averaged over accuracy preserved from 95 to 100% (a rule keeping 100% up to $x$% saved, then dropping, scores $x$). Exact for the piecewise-linear curve (the clipped integral of each segment in closed form); segments follow the targets' order, so a step back along $x$ is subtracted. Gains above 100% count as 100%. Decision: 95% as the floor, the lowest target of the table.
- **Table** (`passes_saved_at_targets`): per test set and rule, at the targets 100, 99, 98 and 95%: the choice made on A for that target (the most passes saved with at least that share of A's correct answers at $N$, `target_choices`), its passes saved and accuracy preserved on the test set; the oracle at that share of the test set's own correct answers; and the area above 95%. Each with its interval.
- **Intervals and bands:** `report.problem_draws` (2,000 resamples, seed 20261205) of the test set's problems; a problem appears once in every setting (checked), so its runs move together. The same resamples serve every rule, so paired differences are available (`summary()['area_resampled']`; the notebook's text quotes some, computed in the scratchpad). They cover the test set's sampling only: the choices on A stay fixed. Per resample, each choice's correct answers and passes saved are the draws times a problem-by-choice matrix (`outcomes`, float32, exact for these integers); the curve's ends (correct answers at $N$ and at the first pass, the budget) are resampled too. The band at a passes-saved value is the 2.5–97.5 percentiles of the resampled curves' accuracy where each first reaches that value (`first_reach`, on `GRID`, 801 points; plain interpolation for a curve that never steps back). The oracle has no band.
- **Figure:** bands only in the lower panels (they cluttered GSM8K's full view), dotted lines at 100% and 95%, each upper legend ranks the rules (oracle and truncation included) by area above 95% to one decimal, the figure legend has 8 entries. Styles: the reports' for the six rules, ink for the oracle, muted gray dashes for fixed truncation. `zoom_start` uses the six rules only.
- **Replay:** `rule_stops` gives every run's stop at all choices of a rule at once: the first pass where a score exceeds its cutoff is the first where its running maximum does, so one sorted search per run serves every cutoff (`stop_passes`, tested against `first_hit`). `setup()` replays A with it and stops on any difference from `choices.npz`, as before (about 30 s).
- **Checks** (2026-12-10): each rule's point curve lies inside its band at every grid point where both exist (all 28 curves); the 8 tests and `test_p2_decisions` pass (22 tests).
- **Cost:** the notebook executes in about 2 min on the login CPU (1.7 GB peak), of which about 1 min for Sudoku's summaries (2,000 × 1,000 × up to 10,298 matrix products). No Slurm job.

### Re-choice of 2026-12-10: the learned rules' heads, chosen on A

Pablo's request, after the review of why the one-signal rules won on Maze and GSM8K. The four ways' flags were done $= p(W)$ low and doomed $=$ a product or minimum high. That shape misses the passes where a wrong answer will not turn right but $p(W)$ is uncertain. The score that matches this report is the risk of the only stop that loses an answer, $p(W = 1, F = 0)$. Stage 14 also chose each head by its mean CV log-loss, not for stopping. Re-choose on A, with no training, among every combination of the saved configurations, for three rules (`rule_scores`; a flag fires when its score is above its cutoff):

| Rule | Stops when | Done score | Doomed score | Heads |
|---|---|---|---|---|
| Chain | $p(W)\,(1 - p(F\mid W)) <$ cutoff | $-[\log\sigma(u_W) + \log\sigma(-u_{F\mid W})]$ | off ($-\infty$) | $W$ × $F\mid W$: 400 |
| 3 cases | $p(\text{wrong now, ends right}) <$ cutoff | $-\log p_2$ (class 2 of the 3-case head) | off | 3 cases: 20 |
| OR rule | $p(W) <$ cutoff 1 or $p(W)\,p(F) >$ cutoff 2 | $-u_W$ | $\log\sigma(u_W) + \log\sigma(u_F)$ | $W$ × $F$: 400 |

**Decisions** (listed to Pablo):
- **Every combination**: each head from any of its 20 configurations (stage 13's 10 routes × log-loss or focal), independently of the others. The OR rule's $p(W)$ in its product is its done flag's $W$ head (stage 15's Product way with free heads). Scores are stage 13's out-of-fold outputs on A (`oof.npz`, all configurations), and stage 16's outputs of stage 14's refits on B and C (`score_rows`, which checks the routes, options and heads).
- **Criterion: the area above 95% on A**, superseded the same night by its cross-validated version ([below](#heads-chosen-by-cross-validation-on-a-2026-12-10-late-evening)); the figure's measure (`area_of`: `trace` and `area_above` on the combination's exact staircase on A, from no pass saved through its corners to every run stopped at its first grid pass; `combination_areas`). The largest wins; ties go to the first in route order (none occurred).
- **One combination per rule and task, for every target.** Its cutoffs are the corners of its staircase, tightened as before (`choose_shared` with the combination), and B and C replay its refits. `main()` checks that the chosen staircase gives the search's area.
- **Baselines, truncation and oracle unchanged.** The baselines choose their pair of signals (and the per-setting one, per setting) at every target, so on A they have more freedom than the learned rules' one combination per task with one cutoff for all settings. Pablo expected them to be chosen "on the best signal and best threshold for that purpose only", and they are. The rerun reproduced their 36 arrays of the previous `choices.npz` exactly.
- **The previous version is kept** in `data/p2/settled_detection/four_ways_2026-12-10/`: its notebook with outputs, module, tests, `choices.npz` and `run.log`. None of them had been committed, and git ignores that folder. The notebook's last link points to that copy.
- **Workers:** `--workers N` forks N processes for the combinations, after loading A's rows. One process and 4 gave identical areas (GSM8K's 3 cases).

**Outputs:** `choices.npz` (sha256 `6f121e53…`) adds, per task and learned rule:
- `combinations` (combinations × heads × 2: route and option indices), `areas` (each combination's area on A) and `chosen`.

Its `meta` adds `heads_criterion`, `routes`, `options` and, per task, `area_on_A` for each rule; `choices()` checks them. The notebook's table `chosen_on_A` (its first until 2026-12-12, its last since) gives:
- each learned rule's heads (until 2026-12-12; since then in `chosen_heads()`);
- every rule's area above 95% on A, in-sample (truncation's from `truncation_choices`);
- the area and rank of stage 14's heads among the combinations.

**Results on A** (area above 95%, in-sample):

| Task | Chain | 3 cases | OR rule | Per setting | Across settings | Truncation |
|---|---|---|---|---|---|---|
| Sudoku | 97.3 | 97.2 | 97.4 | 96.5 | 95.9 | 92.4 |
| Maze | 94.7 | 94.3 | 93.6 | 95.9 | 90.2 | 77.5 |
| GSM8K | 80.1 | 77.6 | 54.2 | 84.1 | 76.8 | 50.4 |

Stage 14's heads under the same rules, on A:
- Sudoku: 97.1 (rank 67 of 400), 97.1 (9 of 20), 97.4 (rank 1: the OR rule's chosen heads are stage 14's $W$ and $F$).
- Maze: 94.3 (51), 94.1 (4), 89.4 (159).
- GSM8K: 60.2 (349), 61.8 (16), 19.1 (388).

**Results on B and C:** see the status above and the notebook's Results.

**Checks:** 2 new tests (10 in all, 1.3 s):
- the rules' scores against their formulas, in probabilities;
- every combination's area on A against an exhaustive search over every cutoff, for every rule on generated runs, with the curve's ends against replays.

Also: every corner replays A unchanged after tightening; `setup()` replays A from the file; the baselines are identical to the previous file's.

**Cost:** the choice took 19 min 19 s on the login CPU with 4 worker processes: 51 CPU-min, 1.9 GB peak per process. Sudoku's OR rule took 651 s (400 two-cutoff searches of 3–4 s each), and Sudoku's baselines 173 s and 156 s. The notebook executes in 91 s (1.75 GB). No Slurm job.

### Heads chosen by cross-validation on A (2026-12-10, late evening)

Pablo's request ("choose the models by cross-validation on A"), after the in-sample re-choice above lost 14–27 points of area from A to B and C on GSM8K. The area of a combination's staircase on all of A is read where its cutoffs were chosen, and the largest of 400 such areas is optimistic. Cross-validating the area measures how a combination's cutoffs carry over to other problems, as they must from A to B. Still no training.

**The criterion** (`cv_points`, `combination_area`, `combination_areas`; `HEADS_CRITERION`):
- **Folds:** stage 13's 5 folds of A, by problem (`data/p2/folds.json`; `rows['fold']`, constant within a run and across settings, checked in `run_folds`). The scores are stage 13's out-of-fold outputs, as before.
- **For each fold:**
  1. The staircase of the other 4 folds' runs (`pair_staircase`).
  2. Its corners from `CV_LOWEST` = 85% of those runs' correct answers at $N$ up, tightened on those runs (`tightened_many`, the vectorized `tighten_accuracy_pair`).
  3. Replayed on the fold (`replayed_many`).
- **Pooled at each target:** the targets are every kept corner's share of its training runs' correct answers. At each target, each fold takes its own corner saving the most passes with at least that share (no corner: no pass saved). The 5 held-out results are summed into one point, with shares compared exactly as integers. The curve runs through these points from the highest target down, between the usual ends of A (`area_of`).
- **Choice:** the largest cross-validated area above 95%, ties to the first in route order (none occurred; the runner-up is 0.002–0.03 below on Sudoku and Maze's single-cutoff rules, 0.07–1.1 on Maze's OR rule and GSM8K). The kept combination's cutoffs are then chosen on all of A (`choose_shared`), so B and C are replayed as before.

**Decisions** (listed to Pablo):
- **The cutoffs are tightened inside the cross-validation**, as in the final choice, so the held-out folds see the rule as it would be applied.
- **The 5 held-out folds are pooled at each target**, like the test sets' curves (pooled over runs and settings), rather than averaging 5 per-fold areas: GSM8K's folds hold about 26 problems each.
- **Targets under 85% are left out**, which halves the cost. Their held-out accuracy is far below 95%, so they cannot reach the area:
  - `main()` stops if the lowest target keeps 95% or more on the held-out folds; the highest such value over all combinations was 87.0%.
  - A check with every target (scratchpad, not in the module) gave the same areas within 4 × 10⁻¹⁴: GSM8K's 820 combinations, Maze's Chain and 3 cases (420) plus 60 of its OR rule, and Sudoku's 3 cases (20) plus 40 of its Chain and 6 of its OR rule.
- **The baselines are unchanged**: their pair of signals is chosen at every target on all of A, as before. Cross-validating them was not asked for.
- **The in-sample version is kept** in `data/p2/settled_detection/in_sample_2026-12-10/`: `choices.npz` (`6f121e53…`) and `run.log`, its notebook with outputs, and its module and tests (from commit `9c80fcd`). git ignores that folder.

**Outputs:** `choices.npz` (sha256 `8c02c27a…`):
- Per learned rule: `cv_areas` and `cv_lowest` (the held-out accuracy at the lowest target, per combination), replacing `areas`.
- Its `meta` adds `cv_area_on_A` and `cv_lowest_accuracy` per task and rule.

The notebook's `chosen_on_A` table gives the cross-validated and in-sample areas on A (and the heads until 2026-12-12), and the cross-validated area and rank of stage 14's heads.

**Heads chosen** (W, then F|W or F; route/option):

| Task | Chain | 3 cases | OR rule |
|---|---|---|---|
| Sudoku | recurrent_signals/on, combined_a/off | recurrent_signals/off | combined_a/off, recurrent_signals/on |
| Maze | combined_a/on, combined_b_plus/off | route_b_plus/on | signals/off, combined_a/on |
| GSM8K | route_b_plus/off, combined_a/off | recurrent_signals/on | recurrent_signals/on, combined_b_plus/on |

**On A** (area above 95%, cross-validated / in sample):

| Rule | Sudoku | Maze | GSM8K |
|---|---|---|---|
| Chain | 97.2 / 97.3 | 94.4 / 94.6 | 75.0 / 78.6 |
| 3 cases | 97.1 / 97.2 | 93.7 / 94.0 | 70.9 / 75.5 |
| OR rule | 97.1 / 97.4 | 91.8 / 92.8 | 49.6 / 52.8 |

Further results on A:
- **The in-sample choices, cross-validated:**
  - Sudoku: 97.11, 97.03, 97.01 (ranks 8, 8 and 56).
  - Maze: 94.04, 93.69, 87.69 (ranks 21, 2 and 113).
  - GSM8K: 71.19, 64.15, 44.66 (ranks 28, 12 and 6).
- **Stage 14's heads, cross-validated:**
  - Sudoku: 97.0 for every rule (ranks 33, 9 and 56).
  - Maze: 93.9, 93.0, 78.6 (ranks 34, 8 and 240).
  - GSM8K: 56.2, 54.5, 8.7 (ranks 290, 16 and 385).

**On B and C:** see the status above and the notebook's Results. At the 100% target, GSM8K B's Chain saves 72.4% and keeps 99.45% (in sample: 79.3% and 98.07%). One signal across settings saves 44.4% and keeps 99.45%.

**Checks:**
- 11 CPU tests (7.7 s). The 2 new ones:
  - `tightened_many` and `replayed_many` against `tighten_accuracy_pair` and `replay` at every pair of cutoffs on 10 generated cases;
  - every rule's cross-validated area against a reference by loops: one-by-one tightening and replay, exact fractions, targets from 85% and from 0%, with the lowest target's accuracy. The generated runs settle on their final answer, so the areas differ (by more than 1 point) and the 85% cut leaves targets out.
- Also: the baselines' 36 arrays are identical to the in-sample version's; `setup()` replays A from the file.

**Cost:** 50 min 36 s on the login CPU with 4 worker processes: 2.9 CPU-h, 1.9 GB peak per process. Sudoku's OR rule took 37 min (5 two-cutoff searches of about 2.4 s per combination); a single-process check ran beside it. The notebook executes in 90 s (1.8 GB). No Slurm job.

### Layout of 2026-12-12

Pablo's request: the report was too verbose. He asked for the figure first, then shorter results, the chosen models (routes), the chosen cutoffs and where they are chosen, the legend, the table at the targets, and `chosen_on_A()` last. Nothing is re-chosen (`choices.npz` unchanged). The figure is byte-identical, and `passes_saved_at_targets()` and `chosen_on_A()` give the same tables.

- **Order:**
  1. The figure.
  2. Results, 6 one-line points (numbers and paired differences recomputed in the scratchpad, unchanged).
  3. "Chosen heads" (`chosen_heads()`): route and loss of each head, rule by task.
  4. "Chosen cutoffs" (`cutoffs_at_targets()`).
  5. The legend: the former introduction, the tables' reading guide and a key of the routes.
  6. The table at the targets.
  7. "Areas on A" (`chosen_on_A()`): the cross-validated and in-sample areas on A and stage 14's heads' area and rank. Its heads column, a repeat of `chosen_heads()`, was dropped the same day at Pablo's request; the areas and ranks are unchanged.
  8. The links.
- **Cutoffs as probabilities** (`cutoff_probabilities()`, `STOPS_WHEN`):
  - Chain and 3 cases stop when their $p(W = 1, F = 0) < e^{-c}$.
  - The OR rule's done flag fires when $p(W) < \sigma(-c)$, its doomed flag when $p(W)\,p(F) > e^{c}$.
  - A cutoff of $+\infty$ shows as "off".
  - The table shows the choice for each target of `passes_saved_at_targets()` (`target_choices`), to 3 significant digits. It stops if a learned rule's cutoffs differ between settings.
- **Checks:**
  - A new test (12 in all, 7.7 s): for the three rules, the bounds fire exactly as the scores, at cutoffs between score values and at $+\infty$.
  - In the scratchpad, the bounds at the four targets replay A's stored correct answers and passes saved for all 36 choices, with a margin of 1e-9 relative. Without it, 13 choices differ by floating-point ties, since a tightened cutoff lies one ulp below a firing score.
  - The probability forms match the scores within 1e-14 relative, on A, B and C.
- **Cost:** the notebook executes in 108 s on the login CPU (1.7 GB). No Slurm job.

## Resetting doomed runs

Pablo's request of 2026-12-10, after the settled detection report was closed: define the action on a doomed run, starting with a reset, and measure whether accuracy rises or falls and how the passes change. A **reset** starts the run again: new initial noise $z$, $t = 1$ and the pass count back to 0, at the same problem, $N$ and $T$. His policies, numbered since 2026-12-12 by the most resets they make ([renaming](#policies-numbered-by-their-most-resets); until then three, policies 1, 2 and 3, now policy 1 (full run), policy 1 and policy 5):

| Policy | After a doomed flag |
|---|---|
| 1 (full run), `reset_to_end` | one reset; the fresh run makes all $N$ passes, never flagged again; its answer at $N$ is kept |
| 1, `reset_done` | one reset; done may stop the fresh run and keep its answer; doomed is ignored |
| $k$ = 2 to 5, `resets_up_to_<k>` | done stops the fresh run, doomed resets it again, at most $k$ resets in all; after the $k$-th, as policy 1 (policies 2 to 4 added on 2026-12-12) |

**Design** (`lib/reset_policies.py`; decisions listed to Pablo with the job request):
- **Before the first reset** each rule runs the recorded run of B or C as stage 16 did: the first flag on the pass grid decides, done winning a tie; done stops the run and keeps its answer, doomed resets it, and a run with no flag keeps its answer at $N$. A doomed flag at the last pass also resets.
- **Test sets B and C only**: the heads and cutoffs were chosen on A.
- **Flags:** the four learned rules (AND, Product, Chain, 3 cases) at stage 15's per-action cutoffs (`data/p2/stage15/thresholds.json`, Pablo's criterion for acting on doomed runs), the main set. The decisions report's keep-answer cutoffs (`data/p2/stage15_accuracy/thresholds.json`) are also replayed: they flag few runs doomed (AND and Product: 0 on Sudoku and GSM8K), and their runs cost 2 recordings' worth more. The one-signal baselines are not included.
- **Fresh runs, shared:** a fresh run depends only on the problem, the setting and its noise, not on the rule that flagged it. Every run that any rule flags doomed first, with either cutoff set, is recorded 5 times with new noise (the most policy 5 can use), once for all rules and policies. The fresh runs' flags come from stage 14's refits of the same heads and the same frozen cutoffs, as on B.
- **Rotations:** a reset takes the fresh runs in turn, starting from fresh run $j$; each run's outcome is averaged over $j = 1, \dots, 5$, so every fresh run is the first reset once and policy $k$ uses $k$ of them in order.
- **After the $k$-th reset** (policy $k$) the fresh run behaves as in policy 1: done may stop it, doomed is ignored.
- **Passes:** every pass made is counted, the recorded run's up to its flag and then the fresh runs', as a share of the full runs' passes ($\sum N$); it can exceed 100%.
- **References:** the full run ($N$ passes), done alone (doomed ignored) and stopping at either flag with the answer kept (stage 16's replay, equal to it on every setting).
- **Intervals:** 95% intervals over 2,000 resamples of whole problems (seed 20261210), with paired differences against each reference.

**The selection** (`reset_policies --select`, login CPU, 6 s, frozen in `data/p2/resets/selection.json` on 2026-12-10 before any fresh run): runs flagged doomed first (per-action AND, Product, Chain, 3 cases; keep-answer the same):

| Test set | Per-action | Keep-answer | Runs recorded again (per setting) |
|---|---|---|---|
| Sudoku B (11,000 runs) | 1,057, 1,057, 1,010, 1,117 | 0, 0, 0, 121 | 1,169 (54–222) |
| Maze B (5,500) | 779, 866, 1,070, 1,153 | 11, 11, 51, 152 | 1,323 (104–134) |
| GSM8K B (640) | 261, 278, 161, 140 | 0, 0, 27, 0 | 289 (55–63) |
| GSM8K C (320) | 136, 146, 76, 73 | 0, 0, 10, 2 | 150 (24–34) |

`--select` first checks that this replay of the recorded runs equals stage 16's saved per-action replay (every way and setting) and `replay_actions` with both cutoff sets.

**The fresh recordings** (`lib/reset_runs.py`): one per task, test set, setting and replica $r$, with the selected problems in increasing order and seed $400 + r$ (401–405); 160 recordings (55 Sudoku, 55 Maze, 25 GSM8K B, 25 GSM8K C), 14,655 fresh runs, 1,779,360 problem-passes. Each is made like stage 12's new recordings (`ResetRecording` subclasses `p2_recordings.P2Recording`, mode `first_v2`): signals, correctness at every pass, Route A's nine vectors, Route B+s's features and part 1's Route B features, in `data/p2/resets/recordings/<model>/<B|C>_steps<N>_T<T>_n<n>_bs<b>_seed<400 + r>/`. GSM8K had never been recorded in this mode (stage 12 only replayed it); `test_p2_recorder` covers its variable prompt lengths with part 1's bundle on the CPU. `--check`: stage 12's `verify_new` on each, and every fresh run's initial tokens differ from its recorded run's and from the other replicas'. `--dashboard`: links `resets_<recording>` in `data/dashboard_recordings/`, then the incremental build.

**Scoring path check** (`reset_policies --check-scoring`, login CPU, 12 s): loading recorded recordings through the fresh runs' path (`p2_rows.load_rows(..., srcs=...)`, an optional argument added for this) and scoring them with `p2_heads.score_configs` on the ways' heads reproduces stage 16's archive. The largest difference is 1.8 × 10⁻¹⁵ on Sudoku, and 1.9 × 10⁻⁶ on Maze and 1.3 × 10⁻⁶ on GSM8K (float32 recurrent heads). Every way's first flags are identical with both cutoff sets, on 2 recordings per test set. `evaluate()` reruns this check before scoring.

**Commands** (from the repo root after `source scripts/scicore/env.sh`; each job needs Pablo's confirmation):

```bash
.venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.reset_policies --select     # done 2026-12-10
.venv/bin/python experiments_pablo/settled_wrong_detection/lib/reset_runs.py [--commands]   # the queue, with status
gpu_job=$(sbatch --parsable --account=boguno0000 --partition=a100 --qos=a100-6hours --nodelist=sga03 \
  --job-name=law-sw-resets --gres=gpu:1 --cpus-per-task=16 --mem=96G --time=05:00:00 \
  scripts/scicore/queue.sbatch experiments_pablo/settled_wrong_detection/lib/reset_runs.py --run --per-gpu 3 --workers 4)
sbatch --parsable --account=boguno0000 --partition=scicore-fast --qos=fast --job-name=law-sw-resets-eval \
  --cpus-per-task=2 --mem=32G --time=04:00:00 --dependency="afterok:${gpu_job%%;*}" --kill-on-invalid-dep=yes \
  scripts/scicore/cpu.sbatch bash -c '.venv/bin/python -u experiments_pablo/settled_wrong_detection/lib/reset_runs.py --check \
  && .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_policies \
  && .venv/bin/python -u experiments_pablo/settled_wrong_detection/lib/reset_runs.py --dashboard'
OMP_NUM_THREADS=1 .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_reset_policies
# 2026-12-11, after the CPU job failed and the fix: its first two steps on the login CPU (4 min 46 s and 3 min 48 s)
.venv/bin/python -u experiments_pablo/settled_wrong_detection/lib/reset_runs.py --check
OMP_NUM_THREADS=4 .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_policies \
  > experiments_pablo/settled_wrong_detection/data/p2/resets/evaluate.log 2>&1
# the report (17 s)
cd experiments_pablo/settled_wrong_detection
OMP_NUM_THREADS=2 ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace reset_policies.ipynb
```

**Outputs** in `data/p2/resets/`: `selection.json`, `recordings/`, `queue.log`, `verification.json`, `scores/<task>_<split>.npz` (the fresh runs' rows and the ways' head outputs) and `results.json` (per task, test set, cutoff set, rule and policy: accuracy, passes, resets and the reset runs by their case at the flag, in total and by setting, with intervals and paired differences).

**Jobs** (Pablo's go, 2026-12-10 22:46): GPU job `36241331` (`a100`, QoS `a100-6hours`, `sga03`, one A100, 16 CPUs, 96 GB, 5 h limit) ran from 23:03 to 02:11 (3 h 8 min, 3.13 GPU-h, 50.1 CPU-h, 0.727 CHF internal) and wrote all 160 recordings with no failure; GSM8K's recordings took 4.44 of the 5.82 h of summed recording time (sandbox scoring on the CPUs, at most 2 at a time), and the GPU was at 0% in 44% of the 5-s samples. CPU job `36241332` (`scicore-fast`, QoS `fast`, 2 CPUs) failed after 3 min 39 s in `--check` at the first GSM8K recording: `p2_postflight.verify_new` read the problem id from `dataset_index`, which only Sudoku's and Maze's `problems.jsonl` have (stage 12 had checked no new GSM8K recording). Logs `.cache/slurm/law-sw-resets-36241331.out` and `.cache/slurm/law-sw-resets-eval-36241332.out`.

**Fixes** (2026-12-11, GSM8K only): `verify_new` reads `gsm8k_test_index` for GSM8K; `reset_runs.check` compares each problem's initial tokens over its own generated slots (`initial_tokens`), since GSM8K pads every recording to its longest generation with −1, so a fresh recording's width differs from its recorded one's (485 against 483).

**Redone on the login CPU** (no job, 2026-12-11): `reset_runs.py --check` passed all 160 recordings in 4 min 46 s (1.4 GB; 14,655 distinct new starts, 23.3 GB, `verification.json`); `reset_policies` (the scoring check, then the scores and the policies) in 3 min 48 s (4.1 GB; log `data/p2/resets/evaluate.log`). Check outside the module (scratchpad): on the same problems, the fresh runs' $p(W)$ ranks $W$ as on the recorded runs (AUROC 0.999/0.999 Sudoku, 0.814/0.803 Maze, 0.831/0.841 and 0.857/0.877 GSM8K B and C, recorded/fresh), and done fires on none of the GSM8K runs reset, recorded or fresh, for every rule.

**Report** `reset_policies.ipynb` (code in `lib/reset_policies.py`, 17 s; `setup()` replays every total again from the saved scores and stops unless it equals `results.json`'s): the figure of accuracy minus the full run's and passes, the table, the runs reset by case, policy 3 by setting, the keep-answer table and the results (summed up in the status above). Decisions: stopping at either flag is left out of the first figure (4.1–18.4 points below the full run, which would flatten the rest) and given in the table; the rules keep the reports' colors (the palette validator needs node, which the login node lacks).

**Status:** done, except the dashboard refresh (`reset_runs.py --dashboard`): its incremental build of 160 recordings takes about 1 h on one CPU and writes about 19 GB to `dashboard/data/` (39 GB now; both scaled from the builds of stages 3, 5 and 12 by problems × passes: Sudoku and Maze 0.83 h and 16.6 GB, GSM8K 0.21 h and 2.8 GB), so it needs a CPU job, which waits for Pablo's confirmation. 30 CPU tests pass (`test_reset_policies`, `test_p2_decisions`, `test_p2_queue`, `test_replay_rules`, `test_p2_recorder`).

### Report layout of 2026-12-12

Pablo's request: the report was too long and verbose. Keep only the first figure and its tables, without policy 3 by setting or the cutoffs chosen for policy 2; put the figure first, then short results, the legend, and the tables last. Nothing recomputed: `lib/reset_policies.py` is unchanged except its docstring.

- **Order:** title (one line) and setup; the figure (`accuracy_and_passes()`); "Results", 4 one-line points (numbers rechecked against `data/p2/resets/results.json`); "Legend", the former introduction with a "Reset" row added and the keep-answer sentence dropped; "Tables": `accuracy_and_passes_table()`, then `reset_runs_by_case()`; the links (without the policy-2 cutoffs' files).
- **Removed:** `policy_3_by_setting()`, the keep-answer table (`accuracy_and_passes_table('keep_answer')`) and the whole section "Cutoffs chosen for policy 2" (`policy_2_statistics()`, `policy_2_cutoffs()`, `policy_2_accuracy_and_passes()`, `policy_2_table()`, `policy_2_by_setting()`, its results). The functions stay in `lib/reset_policies.py`, and `setup()` still checks `data/p2/reset_cutoffs/results.json` too.
- **Kept `reset_runs_by_case()`** (agent's decision): it explains the figure (why Sudoku gains and Maze does not), and the results cite it.
- **Check:** the notebook executes in place without error; the figure's PNG is byte-identical to the previous version's, and both tables' HTML is identical once pandas' random styler ids are normalised.
- **Figures of [One reset of every run of A](#one-reset-of-every-run-of-a)** (added 2026-12-12, 20:57): after the title and setup, a section "One reset of every run of A" (both figures, "Results", "Legend"); this layout follows unchanged under "Resetting doomed runs on B and C", which took the title cell's intro line. The links gained the runs of A, their recorder and the method.
- **Policies renamed** (2026-12-12, evening; [Policies numbered by their most resets](#policies-numbered-by-their-most-resets)): the table of accuracy and passes is now two, `accuracy_table()` and `passes_table()`; `reset_runs_by_case()` has one row per case; `policy_3_by_setting()` is `policy_by_setting()`, the `policy_2_*()` functions are `policy_1_*()`.

### Policies numbered by their most resets

Pablo's request of 2026-12-12, evening: rename the policies (1 → "1.full-run", 2 → 1, 3 → 5) and add policies 2, 3 and 4, "like the new policy 5 but with two, three and four resets", so that a policy's number is the most resets it makes; update `reset_policies.ipynb`. Slurm jobs were allowed if needed (several in parallel, with estimates); none was.

| Policy | Key | Until 2026-12-12 | Most resets | After the last reset |
|---|---|---|---|---|
| 1 (full run) | `reset_to_end` | policy 1 | 1 | the fresh run makes all $N$ passes, no flag |
| 1 | `reset_done` | policy 2 | 1 | done may stop the fresh run; doomed is ignored |
| 2, 3, 4 | `resets_up_to_2`, `_3`, `_4` | new | 2, 3, 4 | as policy 1 |
| 5 | `resets_up_to_5` | policy 3 | 5 | as policy 1 |

- **No new recording:** policy $k$ uses at most $k$ of the 5 fresh runs of each run reset. Policies 2 to 4 are `chain()` with at most 2, 3 and 4 resets: from fresh run $j$, fresh runs $j, \dots, j+k-1$ (mod 5), each outcome averaged over the 5 starts, as for policy 5.
- **Keys kept**, so both results files hold the same numbers under the same keys; only the names changed (`POLICIES`, `SHORT`). "Policy 1 (full run)" is the agent's style for Pablo's "policy 1.full-run".
- **Results files:** `evaluate()` (login CPU, 79 s, 1.0 GB) rewrote `data/p2/resets/results.json` with the 9 policies (log `evaluate.log`; the previous log kept as `evaluate_2026-12-11.log`). The previous `results.json` is kept byte for byte, read-only, as `results_2026-12-11.json`: `reset_cutoffs`' frozen `thresholds.json` records its hash, so `reset_cutoffs` reads and checks that file (`RESULTS_2026_12_11`). All 1,728 summaries under the old keys (totals and by setting, with intervals and paired differences) are identical in both files.
- **Report:** the figure has 7 positions (done alone, policy 1 (full run), policies 1 to 5) and a thin line per rule joining policies 1 to 5. The table of accuracy and passes is split in two, `accuracy_table()` (runs reset and accuracy) and `passes_table()` (passes, and resets per run reset for policies 2 to 5); `reset_runs_by_case()` has one row per test set, rule and case (48 rows, 8 columns) instead of 15 columns. 5 one-line results; the legend's policy rows rewritten, with a row for the old names. Renamed: `policy_3_by_setting()` → `policy_by_setting(policy)`, `policy_2_*()` → `policy_1_*()`, `check_policy_2_results()` → `check_policy_1_results()`, `POLICY_2_SETS` → `POLICY_1_SETS`.
- **Tests:** `test_reset_policies` has 8 tests: 2 new (the numbering, written out; each rotation's $k$ consecutive fresh runs on a constructed run), the reset limit checked for every $k$, and policies 1 to 5 equal when no fresh run is flagged doomed. With `test_reset_cutoffs` and `test_reset_runs_a`, 19 tests pass (1 min 13 s).
- **Check:** the notebook executes in place (1 min 6 s with the kernel's start); `setup()` replays all 9 policies against `results.json` and the policy-1 cutoffs' results against theirs; the two figures of A are byte-identical.

**Commands** (from the repo root after `source scripts/scicore/env.sh`; login CPU, no job):

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_reset_policies
OMP_NUM_THREADS=4 .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_policies \
  > experiments_pablo/settled_wrong_detection/data/p2/resets/evaluate.log 2>&1   # 79 s, 1.0 GB
cd experiments_pablo/settled_wrong_detection
OMP_NUM_THREADS=2 ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace reset_policies.ipynb   # 1 min 6 s
```

**Results** (B and C, stage 15's per-action cutoffs; ranges over the four rules and, for GSM8K, over B and C):

| | Policy 1 (full run) | Policy 1 | Policy 2 | Policy 3 | Policy 4 | Policy 5 |
|---|---|---|---|---|---|---|
| Sudoku: points from the full run | −0.43 to −0.36 | −0.56 to −0.44 | −0.17 to −0.03 | +0.06 to +0.22 | +0.22 to +0.37 | +0.33 to +0.50 |
| Sudoku: passes (%) | 10.0–11.2 | 6.3–6.4 | 6.2–6.3 | 6.1–6.3 | 6.1–6.3 | 6.2–6.3 |
| Sudoku: runs wrong now and ending wrong that end right (%) | 24 | 24 | 30 | 34–35 | 37–38 | 39–40 |
| Maze: points | −1.55 to −0.88 | −1.59 to −0.92 | −1.53 to −0.83 | −1.43 to −0.77 | −1.36 to −0.74 | −1.31 to −0.70 |
| Maze: passes (%) | 16.1–21.1 | 9.8–10.0 | 9.9–10.5 | 10.0–10.8 | 10.0–11.2 | 10.1–11.6 |
| GSM8K: points | −2.06 to −0.31 | −2.06 to −0.31 | −1.87 to −0.31 | −1.81 to −0.19 | −1.84 to −0.19 | −1.94 to −0.19 |
| GSM8K: passes (%) | 81.7–86.5 | 81.7–86.5 | 82.7–88.4 | 83.7–90.1 | 84.7–92.0 | 85.6–94.1 |
| Resets per run reset | 1 | 1 | 1.74–1.95 | 2.38–2.89 | 2.97–3.80 | 3.49–4.71 |

Against the full run only Sudoku's policy 1 with 3 cases (−0.56) and Maze's 3 cases (every policy) are resolved. Against done alone, Sudoku gains +0.8 (policy 1) to +1.7–1.8 (policy 5), resolved; Maze −0.1 to +0.2; GSM8K +0.4 to +1.7 (resolved for 3 cases on B with policies 3 to 5). On GSM8K, AND and Product lose 0.2–0.8 points from policy 1 to 5 and Chain and 3 cases gain 0.2–0.7, a few runs each (one run is 0.16 points on B, 0.31 on C).

**Status:** done; no Slurm job.

## Cutoffs chosen for policy 2

Policy 2 is **policy 1** since 2026-12-12 ([renaming](#policies-numbered-by-their-most-resets)); this section keeps the old name. Its report functions are `policy_1_*()`, and `gathered()` and `choice()` read the reset results of 2026-12-11, kept as `data/p2/resets/results_2026-12-11.json`, whose hash `thresholds.json` records.

Pablo's request of 2026-12-11, after the reset results: "Based on the gathered statistics, I want you to choose new cutoffs for the models in [`report.ipynb`], that try to maximize the accuracy of the models given that doomed runs apply policy 2." Earlier that day the decisions report's figures that gave every doomed stop the same probability $X$ of a correct answer were removed at his request (too unrealistic: $X$ did not depend on the recorded answer). Here a reset's chance depends on the run's case at the flag. With it he asked how many runs of each case a reset corrected: the reset report's table of the runs reset by case answers it (policy 2, per-action cutoffs: Sudoku 24% of the runs wrong now and ending wrong end right after the reset, 88–95% of those right now and 86–87% of those wrong now and ending right, against 0%, 100% and 99–100% had they continued; Maze 12–14%, 82–98% and 90–93%; GSM8K 8–15%, 70–90% and 55–82%).

**Method** (`lib/reset_cutoffs.py`):
- **Action:** done stops and keeps the answer, doomed resets with policy 2 (done may stop the fresh run, doomed ignored after the reset), done wins a tie, an unflagged run keeps its answer at $N$; a doomed flag at the last pass resets.
- **A reset on A** (A has no fresh runs): it ends right with probability RATE[case at the flag], the share of the runs reset in that case at stage 15's per-action cutoffs that ended right under policy 2 on B and C, pooled over the four ways and GSM8K's B and C, per task; it costs the passes up to the flag plus the mean share of $N$ of those fresh runs (`gathered()`, which also checks the counts against `data/p2/resets/results.json`, since 2026-12-12 `results_2026-12-11.json`):

  | Task | Right now: runs, ends right, fresh passes | Wrong, ends wrong | Wrong, ends right |
  |---|---|---|---|
  | Sudoku | 84, 91.9%, 13% of $N$ | 2,411, 24.1%, 77% | 1,746, 86.7%, 16% |
  | Maze | 416, 91.3%, 51% | 1,344, 13.2%, 60% | 2,108, 91.7%, 34% |
  | GSM8K | 25, 79.2%, 100% | 918, 12.1%, 100% | 328, 78.9%, 100% |

- **Criterion,** per way and task, one pair of cutoffs for all settings as at stage 15: the most expected correct answers on A (done stops count their answer, unflagged runs theirs at $N$, resets their RATE), then the fewest expected passes; then each cutoff tightened to the strictest value with the same first flags on A (`tighten()`; the tie-break of stage 15).
- **Search, exact:** every doomed record high is a candidate, all at once by prefix sums over the runs' record highs; done is swept from strict to loose one record high at a time, each run's contributions to the doomed axis kept up to date, and read before every done record high whose new stop is wrong now and at the loosest cutoff. Why that suffices: a done record high whose new stop is right now, at any doomed cutoff, either changes nothing (doomed still fires first) or replaces a later done stop, reset or answer at $N$ by a right answer with fewer passes, so the cutoff just past it is never worse. Per way and task 1–9 s on one login CPU (2,000–10,700 done cutoffs read).
- **On B and C** (`evaluate()`): each way's recorded runs with the new cutoffs; a reset takes the run's 5 fresh runs from `data/p2/resets/` with policy 2 and the new done cutoff (averaged over them, `reset_policies.chain`); a reset run without fresh runs counts RATE[case] and the expected passes, and the results count those runs (`runs_reset_without_fresh_runs`) and give the accuracy with every reset counted at its rate (`accuracy_every_reset_at_its_rate`). References at the new cutoffs: the full run, done alone and stopping at either flag; intervals as the reset report's (2,000 problem resamples, seed 20261210).

**Decisions by the agent**, listed to Pablo:
- **The four learned rules only:** the one-signal baselines have no scores on the fresh runs (their signals were never computed there), Part 1's AND keeps part 1's frozen cutoffs and the 3-case argmax has none.
- **Rates per task and case,** pooled over settings, the four rules and GSM8K's B and C (per setting, the right-now cells hold 0–45 runs). Sudoku's rate for runs wrong now and ending wrong ranges 17–30% across $T$; Maze's and GSM8K's vary less.
- **No per-setting cap** (the keep-answer search allowed at most one point of net loss per setting): he asked for the highest accuracy.
- **The rates come from the test sets:** three numbers per task, from the per-action resets on B and C; the choice itself reads only A.
- **Results in the reset report** (`reset_policies.ipynb`, section "Cutoffs chosen for policy 2", removed from it on 2026-12-12 at Pablo's request: [Report layout of 2026-12-12](#report-layout-of-2026-12-12); its functions `policy_2_*()` stay in `lib/reset_policies.py`); `report.ipynb` is unchanged (it replays keep-answer stops, and its code was being edited the same day by another session).

**Commands** (from the repo root after `source scripts/scicore/env.sh`; login CPU, no job):

```bash
.venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_cutoffs \
  > experiments_pablo/settled_wrong_detection/data/p2/reset_cutoffs/run.log 2>&1   # 1 min 29 s, 0.95 GB: A, then B and C
OMP_NUM_THREADS=1 .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_reset_cutoffs  # 4 tests, 1 min
cd experiments_pablo/settled_wrong_detection
OMP_NUM_THREADS=2 ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace reset_policies.ipynb   # 22 s
```

**Outputs** in `data/p2/reset_cutoffs/`: `thresholds.json` (request, criterion, the statistics used, input hashes of stage 15's thresholds, the reset results and stage 13's out-of-fold outputs; per task and way the heads, score cutoffs, $\tau_W$ and $\tau_D$ or $\theta$, the done cutoffs read and the expected replay of A by setting; `choose()` refuses to overwrite it), `results.json` (per task, test set and way: the four tested policies in total and by setting, with intervals, paired differences, the runs reset by case and the coverage; hashes of `thresholds.json` and of the reset selection) and `run.log`.

**Checks:** the search equals a brute force over every pair of cutoffs on 40 generated cases with tied scores, and the test catches a search that reads only the loosest done cutoff (37 of 40 cases differ) or reads before the wrong stops' complement (19 of 40); `choose()` replays each choice by brute force; `tighten()` keeps every first flag; policy 2 matches `test_reset_policies`' pass-by-pass simulation and `reset_policies.outcomes`; the report's `setup()` recomputes the statistics and every total of both results files.

**On A** (expected, full run in parentheses): Sudoku 95.13–95.16% (93.71%) with 7.3–7.8% of the passes, $\tau_W$ = 0.0066 (3 cases 0.0052), doomed $1 - \tau_D$ = 0.937 (AND), $\theta$ = 0.935, 0.932 and 0.933, 706–726 resets; Maze 87.33–87.40% (86.87%) with 28–65%, $\tau_W$ = 0.057 (3 cases 0.098), 349–421 resets; GSM8K 50.18–50.41% (49.22%) with 95–101%, $\tau_W$ = 0.052 (3 cases 0.152), 141–341 resets.

**On B and C** (policy 2 at the new cutoffs; stage 15's and the keep-answer cutoffs' policy 2 in parentheses):
- **Sudoku B:** 95.63–95.66% against 94.45% (+1.18 to +1.20, resolved; 93.89–94.01% and 94.36–94.71%) with 6.7–7.1% of the passes; at every setting +0.5 to +3.4 (resolved), +3.3 to +3.4 at $N = 32$, $T = 0.1$. Resets: 601–621 runs, 97% wrong now and ending wrong (stage 15: 1,010–1,117, 54–60%). Done alone at the new cutoffs 94.36–94.39%.
- **Maze B:** 86.28–86.66% against 86.56% (−0.28 to +0.09; 84.97–85.64% and 86.20–86.41%) with 35.5–65.0% of the passes (stage 15: 9.8–10.0%); +0.27 to +0.32 over done alone (resolved).
- **GSM8K B:** 55.56–57.76% against 56.72% (−1.16 to +1.04, not resolved) with 85.3–91.1%; **C:** 55.94–58.63% against 57.50% (−1.56 to +1.13, not resolved) with 88.3–92.2%. Product and Chain above the full run on both, AND and 3 cases below.
- **Every reset at its rate instead of its fresh runs:** within 0.2 points on Sudoku and Maze, up to 1.5 on GSM8K.

**Status:** done. Open, both waiting for Pablo:
- **Optional GPU job** (no longer needed since 2026-12-13: the frontier's recordings give these runs 5 fresh runs each): record the 141 runs reset at the new cutoffs that have no fresh runs (5 Sudoku, 11 Maze, 77 GSM8K B, 48 GSM8K C; per rule: Sudoku 5, Maze 0–11, GSM8K AND 71 and 45, Chain 10 and 8), 5 replicas each, 705 fresh runs in 125 recordings. Estimate from job `36241331`'s per-recording times (GSM8K 1.24 min + 0.78 min per 1,000 problem-passes; Sudoku and Maze 0.2–0.3 min each): 2.2 h of recording time, about 1.2 h on one A100 of `sga03` with 3 recordings at a time, about 0.3 CHF. Needs code first: a second selection, seeds 411–415 so that names and noise differ from the first batch, its check and scoring, and `policy_2()` reading both batches.
- **Dashboard refresh** of the 160 fresh recordings (CPU job, see [Resetting doomed runs](#resetting-doomed-runs)).

## One reset of every run of A

Pablo's request of 2026-12-12, for the very top of `reset_policies.ipynb`:
1. A 1 × 2 figure: of the runs that **end wrong** (left) and those that **end right** (right), the share whose reset ends right. He expects the right much higher: runs that end wrong are hard problems.
2. A line plot: that share by the $t$ (or share of the run) at which the run's argmax answer is **first right**, the runs that end wrong at the last $t$. He expects early-right runs to end right after a reset, and late-right ones to end wrong more often.

He asked for it **on A**, which had no fresh runs (those of B and C cover only runs flagged doomed), and for the job's GPU and CPU hours and wall clock, parallelized. He may edit the report while the job runs; the figures go at its top anyway.

**Method** (`lib/reset_runs_a.py`; figures in `lib/reset_policies.py`):
- **A reset** is a fresh run of the same problem, $N$ and $T$ with new noise, run to $N$ with no flag; it ends right when its argmax answer at pass $N$ is right. It does not depend on any rule or cutoff.
- **Nodes:** the recorded runs of A are from `sga03`; the fresh runs may come from any A100 40 GB node (Pablo's rule of 2026-12-12: the one-machine rule covers different hardware only).
- **One fresh run per run of A:** each recording of A (stage 12's sources: chunk $A_k$ at one setting) recorded again with seed $500 + k$ (the recorded runs used $100 + k$; 200 + k, 300 + k and 401–405 are taken), the same problems in the same order and the same batch size (Sudoku 250, Maze 125, GSM8K 32), mode `first_v2` like the fresh runs of B and C (so the heads could score them later). 98 recordings (44 Sudoku, 44 Maze, 10 GSM8K), 17,140 fresh runs, 2,281,728 problem-passes, in `data/p2/resets_a/recordings/<model>/A<k>_steps<N>_T<T>_n<n>_bs<b>_seed<500 + k>/`. The recorder's commands differ from the recorded runs' only in the seed, the output folder and the feature options of part 2.
- **`--run`, shared by several jobs** (`run_shared()`, Pablo's request to use four 1-GPU jobs instead of one 4-GPU job, which waited for four free GPUs): `run_shared()` uses the same device discovery, memory budget and job deadline as `lib/recording_queue.py`. A job starts a recording (longest first, at most 3 per GPU within its memory, 15 s apart, only if twice its estimate ends before the job's limit) only after claiming it with an exclusive file in `data/p2/resets_a/claims/<model>__<recording>`; every recording is made once, by whichever job is free first. The exclusive create is atomic across nodes on the repo's NFSv3 file system, so the jobs may run on any A100 node. After a failure a job starts no more, and the failed recording keeps its claim (delete the claim to retry). Estimates per recording: `ESTIMATE` (minutes = start + rate × problem-passes / 1000, fitted on stage 12's and job `36241331`'s times).
- **`--check`** (login CPU): stage 12's `verify_new` on each recording, each recorded run's `problems.jsonl` against the fresh one's problems, and every fresh run's initial tokens against its recorded run's. It writes `data/p2/resets_a/runs.npz`, one row per run of A: `task`, `problem`, `N`, `T`, `first_right` (the first pass, 1..N, at which the recorded run's argmax answer is right; 0 if never), `ends_right`, the same two for the fresh run, and `recording`; and `verification.json` (counts, hosts, jobs, GPUs, and per task the runs that end wrong and right with their fresh runs that end right).
- **Figure 1** (`reset_by_ending()`): per task, the share of fresh runs that end right among the runs that end wrong and among those that end right, with 95% intervals over 2,000 resamples of whole problems (seed 20261210, as the rest of the report).
- **Figure 2** (`reset_by_first_right()`): one panel per task. The runs that end right are binned by their first right pass over $N$ (equal to $1 - t$ at that pass plus $1/N$, as $t = 1 - (k-1)/N$), in log2 bins $(2^{-j-1}, 2^{-j}]$, since most runs are right very early (median 3.1% of the run on Sudoku, 1.6% on Maze, 9.4% on GSM8K). A bin with fewer than 20 runs joins its sparser neighbour (`first_right_bins()`); each bin is drawn at its runs' median share. The runs that end wrong sit at the right end, apart. Same intervals.
- **Decisions by the agent:** one fresh run per run (figure 1's cells hold 325–10,308 runs; the late bins of figure 2 hold 25–77 runs per task, so wide intervals there; 4 more fresh runs for the late and wrong runs would have cost mostly GSM8K time, about 2.5× its recordings); the share of the run on a log axis instead of a linear $t$; the runs that end wrong as a separate point rather than at share 1, where runs first right at pass $N$ sit; whole chunks per recording, as recorded.

**Smoke tests** (scratchpad, not in the report): both figures drawn from B's runs reset with their first fresh run (runs flagged doomed only); `check()` passed on 3 fresh recordings of C paired with another replica.

**Commands** (from the repo root after `source scripts/scicore/env.sh`; the job needed Pablo's confirmation):

```bash
.venv/bin/python experiments_pablo/settled_wrong_detection/lib/reset_runs_a.py [--commands]   # the queue, with status
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
for i in 1 2 3 4; do   # four 1-GPU jobs sharing the queue, on any A100 40 GB node
  sbatch --parsable --account=boguno0000 --partition=a100,a100-fast --qos=a100-6hours \
    --job-name=law-sw-resets-a --gres=gpu:1 --cpus-per-task=16 --mem=96G --time=02:00:00 \
    scripts/scicore/queue.sbatch experiments_pablo/settled_wrong_detection/lib/reset_runs_a.py --run --per-gpu 3 --workers 4 --stagger 15
done
.venv/bin/python -u experiments_pablo/settled_wrong_detection/lib/reset_runs_a.py --check     # login CPU, after the job (19 min, NFS-bound)
OMP_NUM_THREADS=1 .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_reset_runs_a   # 7 tests, 12 s
```

**Estimate** (stage 12's per-chunk recording times for Sudoku and Maze, job `36241331`'s per-pass times for GSM8K, and a simulation of the queue): 180 min of summed recording time; on 4 A100 about 20–25 min (25–35 min with a margin), against 75–105 min on one; about 2 GPU-h and 32 CPU-h, ≈ 0.46 CHF.

**Jobs** (Pablo's go, 2026-12-12): GPU job `36473597` (4 A100 on `sga03`, 19:18) was cancelled while pending at 19:32, at his request, and replaced by four 1-GPU jobs pinned to `sga03` (`36473768`–`36473771`), which Slurm planned one after another; at 19:38, after Pablo narrowed his one-machine rule to machines with different hardware, those were cancelled (never started) and relaunched on any node of `a100` or `a100-fast` (all A100-SXM4-40GB): `36473822`–`36473825` (QoS `a100-6hours`; each 1 A100, 16 CPUs, 96 GB, 2 h limit). Logs `.cache/slurm/law-sw-resets-a-<job>.out`, queue log `data/p2/resets_a/queue.log` (lines prefixed by the job). Estimate: about 1.5 GPU-h and 24 CPU-h (≈ 0.35 CHF); 25–35 min if the four start together.

**Outcome:** the four jobs started within 2 min (19:43–19:45) on `sgc01` (two), `sga02` and `sgc02`, and all ended at 20:10–20:11 with exit `0:0` (27 min 37 s, 27 min 21 s, 26 min 7 s, 25 min 46 s): 98 recordings (24, 23, 26, 25), no failure, 27.6 min of wall clock; 1.781 GPU-h and 28.49 CPU-h, 0.413 CHF. `--check` on the login CPU took 19 min (NFS reads; 13% of one core): all 98 verified on A100-SXM4-40GB, 23.7 GB of recordings, `runs.npz` 17,140 rows.

**Results** (`reset_policies.ipynb`, top):
- **Figure 1:** the fresh run ends right for 25.3% [19.2, 32.4] of Sudoku's 692 runs that end wrong, 13.2% [6.4, 21.2] of Maze's 722 and 13.2% [8.2, 19.2] of GSM8K's 325; for 98.4% [98.0, 98.9], 99.2% [98.2, 99.8] and 89.8% [85.4, 93.9] of the runs that end right (10,308, 4,778 and 315).
- **Figure 2:** Sudoku 97.6–100% for runs first right within 1/8 of the run, 85.5–87.5% after (364 runs); Maze 95.6–100% in every bin (all 211 runs first right after 1/8 end right again); GSM8K 85.3–94.7%, intervals overlapping.
- **Within each $N$** (the axis mixes them), the runs that end right split at their median first right pass, the later half against the earlier one: Sudoku 91.2–97.9% against 99.7–100%, Maze 97.9–98.4% against 100%, GSM8K 80.0–86.8% against 92.3–94.4%.
- **Sanity:** the fresh runs are as accurate as the recorded ones (+0.12, +1.00, +1.72 points; none resolved over problem resamples). Maze's +1.0 comes from a few mazes: its 95 runs wrong → right are 14 mazes (5 of them at all 11 settings), its 40 right → wrong 5 mazes, consistent with a maze's runs sharing their seed across settings.

**Status:** done. Open, waiting for Pablo: the dashboard refresh of the 98 recordings (not coded; like `reset_runs.py --dashboard`, about 1.3 h on one CPU and about 24 GB in `dashboard/data/`, scaled from the B/C estimate by problem-passes), a CPU job.

## Passes taken against accuracy under the reset policies

Pablo's request of 2026-12-12, late evening, recalling his question of earlier that evening: "sticking to a certain reset policy on doomed flags, I would like to choose the thresholds that, for a given preserved accuracy between 0 and the maximum achieved, save the maximum number of passes". His details:
- **y axis:** the passes taken, a share of the full runs' passes. A run that does nothing has 1.0, a run that saves 90% has 0.1, and one with twice the passes has 2.0.
- **x axis:** the accuracy itself, with a dashed vertical line at the full runs' accuracy. It ends at the highest accuracy the policy can reach at any pass cost, with the cutoffs chosen for accuracy alone.
- **Plots:** one per task and policy, policies 1 to 5 (not policy 1 (full run)), at the top of `reset_policies.ipynb`.
- **Options:** a search over heads was allowed. Jobs were to run in parallel, with estimates of GPU and CPU hours, CHF and wall time.

Asked how to choose (AskUserQuestion), he took **"Choose on A"**: cutoffs chosen on A, replayed once on B and C. The alternatives were cross-fitting on halves of B and C, and no jobs.

**Method** (`lib/reset_frontier.py`):
- **Rules:** AND, Product, Chain and 3 cases, with stage 14's heads (`reset_policies.frozen_heads`) and `p2_decisions.way_scores`, as in the reset report. AND keeps its one doomed cutoff.
- **Replay of a pair of cutoffs** (done, doomed), as `reset_policies.outcomes`:
  - The first flag on the pass grid decides, and done wins a tie.
  - Done stops the run and keeps its answer; doomed resets it; an unflagged run keeps its answer at $N$.
  - The fresh runs are flagged with the same cutoffs. Under policy $k$, at most $k$ resets, then doomed is ignored and done may still stop the run.
  - A reset takes the fresh runs in turn from start $j$, averaged over the 5 starts (`reset_policies.chain`).
- **Implementation:** `setting_table()` replays every pair and every policy at once: it loops over done cutoffs and vectorizes over doomed cutoffs, with first hits from running maxima (`hits()`).
- **Measures, pooled over a split's settings:**
  - accuracy: correct answers over runs;
  - passes taken: every pass made, the recorded run's up to its flag and then the fresh runs', over $\sum N$.
- **Grid per score** (`grid_of()`, 258–259 values):
  - "always", just below the lowest finite value;
  - 256 quantiles at probit-spaced levels $\Phi(\mathrm{linspace}(-4, 4, 256))$, denser in both tails, of the running maxima of A's recorded and fresh runs;
  - stage 15's per-action cutoff;
  - "never" ($+\infty$).
- **Choice** (`corners()`), per task, rule and policy: the corners of A's staircase. For each accuracy reached on A, the pair with the fewest passes on A among those at least as accurate. Ties go to the strictest pair, done then doomed. The first corner is the most accurate pair on A at any passes, which ends the x axis.
- **Replay on B and C:** each corner once, and on B and C pooled for GSM8K (the figure's test set).
- **Heads on A, out of fold:**
  - recorded runs: stage 13's `oof.npz`;
  - fresh runs: the same configurations refitted per fold (`lib/reset_frontier_heads.py`, below).
- **Heads on B and C:**
  - recorded runs: stage 16's archive;
  - fresh runs: `data/p2/resets/` for the 2,931 runs selected on 2026-12-10, and this study's recordings for the others, all scored with stage 14's refits (`reset_policies.score_heads`).
- **Check** (`check_stage15()`): `--results` stops unless the tables at stage 15's per-action cutoffs equal the reset report's totals (`data/p2/resets/results.json`) for policies 1 to 5 on B and C, within $10^{-12}$.
- **The tables' two choices** per task, rule and policy: the first corner (the most accurate pair on A), and the last corner at least as accurate on A as the full runs (the fewest passes there), or none. `--results` replays each run by run on the test set shown (`per_run()`, `point_on_test()`, with `reset_policies.chain`) and stops unless the replay's totals equal the tables'. The accuracy minus the full runs' gets a 95% interval over 2,000 resamples of the test set's problems, with the reset report's seed (`reset_policies.DRAW_SEED`); a problem of B and one of C are different problems.
- **A cutoff of $+\infty$** ("never") is stored as null in `results.json`, as in stage 15's files.

**Fresh runs** (`lib/reset_frontier_runs.py`): every run needs 5, since a swept cutoff can reset any run and policy $k$ takes up to $k$.
- **Already there:**
  - A had 1 per run (`reset_runs_a.py`, seed $500+k$).
  - B and C had 5 per run only for the runs selected on 2026-12-10 (`reset_runs.py`, seeds 401–405).
- **New: 907 recordings**, mode `first_v2` like every fresh run, in `data/p2/reset_frontier/recordings/<model>/<name>/`. They hold 141,205 fresh runs and 18,940,512 problem-passes.
  - A, replicas 2–5: every recording of A again with seed $100(r+4)+k$ (600 + k to 900 + k), the same problems, order and batch size; 392 recordings.
  - B and C, replicas 1–5: every recording of B and C restricted to the runs not selected, seed $1000 + 100r + k$; 515 recordings. The runs missing per replica were Sudoku 9,831, Maze 4,177, GSM8K B 351 and C 170.
- **Seeds:** they differ from every seed used so far (100 + k, 200 + k, 300 + k, 401–405, 500 + k), and they are unique per task, $N$ and $T$ (checked by the queue).
- **`--run`** is shared by several jobs, as `reset_runs_a.py`: claims in `data/p2/reset_frontier/claims/`, queue log `data/p2/reset_frontier/queue.log`.
- **`--check`** (forked workers) runs stage 12's `verify_new` on each recording and compares its problems with its recorded run's. Every fresh run's initial tokens must differ from its recorded run's and from its other replicas'. It writes `verification.json`.

**Out-of-fold heads for A's fresh runs** (`lib/reset_frontier_heads.py`):
- **Why:** stage 14's refits saw every problem of A, and full-vector Route A overfits A by 19–95% (stage 13), so they would score A's fresh runs in sample.
- **What:** stage 13 kept its out-of-fold outputs but not its fold models, so the rules' configurations are refitted per fold at stage 13's chosen candidates:
  - base routes as stage 13's unit (trees with the grid's most trees, read at the chosen count; PCAs on the training rows; the focal fit started from the log-loss fit; Route B from the fold's per-slot model);
  - Combined and Recurrent on stage 13's saved pair logits (`parts/pairs`).
- **Check:** each fold's models must reproduce stage 13's out-of-fold outputs on the recorded rows of that fold within $10^{-5}$, or `fit()` saves nothing.
- **Scoring:** fold $f$'s fresh runs are scored with fold $f$'s models (`score_rows()`), as `p2_heads.score_configs` scores B, except that Route B reads the per-slot model of fold $f$.

**Floating point across CPU types (2026-12-12):** Sudoku's first refit (`scd02`, Intel) failed the check. Its logistic heads differed by $10^{-10}$ to 0.08 in logits and its Combined trees by up to 5.94.
- **Cause:** stage 13 had fitted Sudoku on `highmem` `scb03` (AMD EPYC 7742), but Maze and GSM8K on `scicore-fast` `scd01` (Intel), and those two refits matched (Maze bit for bit).
- **Mechanism:** on the Intel nodes numpy 1.26 uses AVX-512 code for `exp` and `log`, and OpenBLAS uses its Skylake-X kernels. L-BFGS amplifies the last-bit differences.
- **Confirmed:** the same refit of Sudoku's Route B heads on the AMD login node reproduces stage 13 exactly.
- **Rerun:** with `OPENBLAS_CORETYPE=ZEN` and numpy's AVX-512 dispatch disabled (`NPY_DISABLE_CPU_FEATURES`), one thread per process: job `36476087` (4 min 35 s) reproduces stage 13 bit for bit (0.0 for every configuration and fold). Scoring is a forward pass, which differs across CPU types only in the last bits (the reset report's check: 1.8 × 10⁻¹⁵ on Sudoku, identical flags), so it runs with the default kernels.

**Report** (the top of `reset_policies.ipynb`, after its setup cell, which imports `reset_frontier`): the section "Passes taken against accuracy". It has an intro line and two figures (`passes_against_accuracy()` over the whole range, and `passes_against_accuracy(zoom=3)` from 3 points below the full runs' accuracy). Each figure shows 3 tasks × 5 policies, one curve per rule, with the dashed line at the full runs' accuracy and a gray line at 1. Then come 6 one-line results, the legend, and two tables (`frontier_table('top')` and `frontier_table('full')`). Each table gives the accuracy minus the full runs' with its interval, in bold when it excludes 0, and the passes taken. The links cell has the frontier's links. The notebook executes in 14–23 s on the login CPU with the kernel's start.

**Decisions by the agent** (listed to Pablo):
- **Out-of-fold heads on A's fresh runs** (the refits above), so that A's recorded and fresh runs are both scored out of fold.
- **No search over heads:** the four rules keep stage 14's heads, as the reset report. A search would need every configuration's out-of-fold scores on 141,205 fresh runs (stage 13 cost 348 CPU-h for the recorded runs alone) and a criterion for heads under resets.
- **GSM8K's B and C pooled** in the figure; each is also in `results.json`.
- **A grid of 256 quantiles per score,** plus stage 15's cutoff, "never" and "always", instead of every distinct running maximum. The replay is exact at every grid pair, and the curves are the grid's staircase.
- **Corners' ties** go to the strictest pair.
- **Seeds** as above.
- **A second figure, zoomed** from 3 points below the full runs' accuracy: over the whole range, which Pablo asked for, the region around the dashed line is a sliver.
- **Intervals for the tables' two choices,** as in the rest of the reset report. The figure has no bands.

**Commands** (from the repo root after `source scripts/scicore/env.sh`; each job needed Pablo's confirmation):

```bash
.venv/bin/python experiments_pablo/settled_wrong_detection/lib/reset_frontier_runs.py [--commands] [--only-split A]  # the queue, with status
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
for i in $(seq 16); do   # 16 one-GPU jobs sharing the queue, on any A100 40 GB node
  sbatch --parsable --account=boguno0000 --partition=a100,a100-fast --qos=a100-6hours \
    --job-name=law-sw-frontier --gres=gpu:1 --cpus-per-task=16 --mem=96G --time=02:00:00 \
    scripts/scicore/queue.sbatch experiments_pablo/settled_wrong_detection/lib/reset_frontier_runs.py --run --per-gpu 3 --workers 4 --stagger 15
done
# fold refits, one CPU job per task (Sudoku with AMD-equivalent kernels, see above)
sbatch --parsable --account=boguno0000 --partition=scicore-fast --qos=fast --job-name=law-sw-frontier-folds-maze \
  --cpus-per-task=8 --mem=32G --time=03:00:00 scripts/scicore/cpu.sbatch \
  .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_frontier_heads --task maze --workers 5
sbatch --parsable --account=boguno0000 --partition=scicore-fast --qos=fast --job-name=law-sw-frontier-folds-sudoku \
  --cpus-per-task=8 --mem=64G --time=01:00:00 scripts/scicore/cpu.sbatch \
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_CORETYPE=ZEN \
  "NPY_DISABLE_CPU_FEATURES=AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL" \
  .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_frontier_heads --task sudoku --workers 5
# after the GPU jobs: the check, then per task the scores and tables, then the results
.venv/bin/python -u experiments_pablo/settled_wrong_detection/lib/reset_frontier_runs.py --check --check-workers 16
.venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_frontier --task sudoku --score --tables --workers 4
.venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_frontier --results
OMP_NUM_THREADS=1 .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_reset_frontier \
  experiments_pablo.settled_wrong_detection.lib.test_reset_frontier_heads
cd experiments_pablo/settled_wrong_detection
OMP_NUM_THREADS=2 ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace reset_policies.ipynb
```

**Outputs** in `data/p2/reset_frontier/`:
- `recordings/`, `claims/`, `queue.log` and `verification.json`;
- `fold_models/<task>.joblib` and `<task>_check.json` (`sudoku_check_scd02_intel_kernels.json`: the failed first refit);
- `scores/<task>_<split>.npz`, the fresh runs' rows and head outputs;
- `tables/<task>.npz`, the grids and every pair's correct answers and passes per policy and split;
- `results.json`: per task, rule and policy, the corners with their cutoffs and their accuracy and passes on A, B, C and B+C. It also holds the tables' two choices (`points`), replayed run by run on the test set shown, with their intervals. Per split it gives the runs, $\sum N$ and the full runs' accuracy, and it records the input hashes.

**Jobs** (Pablo's go, 2026-12-12, evening):
- **GPU:** 16 one-GPU jobs `36475818`–`36475833` (`a100,a100-fast`, QoS `a100-6hours`, 1 A100-SXM4-40GB, 16 CPUs, 96 GB, 2 h limit), submitted at 22:50 when every A100 was busy; Slurm's first estimate was 02:10.
  - Ten started between 23:03 and 23:37 on `sgc02`, `sga06`, `sgc01` and `sgc04`, and made the 907 recordings (81–96 each) with no failure by 00:31. That is 1 h 29 min of wall clock from the first start.
  - The other six started at 00:31 on an empty queue and exited after 1–1.3 min.
  - Totals: 11.713 GPU-h, 187.40 CPU-h, 2.717 CHF (estimate ~15 GPU-h, ~240 CPU-h, ≈ 3.5 CHF).
  - GSM8K's recordings at $N = 256$ took 18–20 min each against 15 estimated.
- **Storage:** the recordings take 181 GB (estimate ~150 GB), about 0.2–0.4 CHF a month on the group's share at sciCORE's storage rate.
- **CPU:** all jobs ran on `scicore-fast` with QoS `fast`, 0 GPUs.
  - **Fold refits:** `36475932`–`36475934`, plus Sudoku's rerun `36476087`, on `scd02`: 4.69 CPU-h in all.
  - **On 2026-12-13, side by side on `scd01`** from 09:56:26 to 10:17:53: the check `36497360` (16 CPUs, 32 GB, 5 min 56 s) and the scoring and tables per task, Sudoku `36497361` (8 CPUs, 64 GB, 21 min 27 s), Maze `36497362` (8 CPUs, 32 GB, 16 min 43 s) and GSM8K `36497363` (8 CPUs, 32 GB, 5 min 44 s). Together 7.44 CPU-h.
  - **The check passed** on all 1,005 recordings, the 907 new and A's 98 of replica 1: each of the 31,669 runs with fresh runs has 5, from 5 distinct starts.
  - **CPU total:** 12.12 CPU-h, 0.024 CHF (estimate ~50 CPU-h, ≈ 0.1 CHF).
- **Results** (`--results`) ran on the login CPU in 14 s and 0.9 GB. Its first run stopped at writing $+\infty$ to JSON, which is now null.
- **The whole request:** 11.713 GPU-h, 199.52 CPU-h, 2.742 CHF (estimate ≈ 3.6 CHF), with 1 h 29 min of GPU and 21 min of CPU wall clock.

**Outcome** (2026-12-13; Sudoku B, Maze B, GSM8K B and C pooled; the tables' two choices with 95% intervals):

| Test set (full run) | Most accurate pair on A: accuracy − full run, passes | Cheapest pair on A at the full runs' accuracy on A: accuracy − full run, passes |
|---|---|---|
| Sudoku B (94.45%) | +1.2 (policy 1) to +2.6 points (policy 5), all resolved; 6.5–9.0% | −1.2 to +0.3 points (10 of 20 resolved below, none under policy 1); 5.7–6.3% |
| Maze B (86.56%) | −0.6 to +0.4 points, none resolved; 65–68% (3 cases 35–37%) | −0.6 to −1.2 points (2 of 20 resolved); 11–16% |
| GSM8K B and C (56.98%) | −1.4 to +1.5 points, resolved above only for Chain under policies 4 and 5 (+1.4, +1.5); 88–104% | −2.5 to −4.7 points, all resolved; 78–85% |

- **Sudoku:** each extra reset adds 0.1–0.6 points at the top, at the same passes; the four rules coincide, and 3 cases takes 1–2 points more of the passes.
- **Maze:** no policy beats the full run, and 3 cases is the least accurate at the top.
- **GSM8K:** the choices on A do not carry over to B and C: A's full-run accuracy is 49.22% against 56.98%, and the cheapest choices that keep it on A lose 2.5–4.7 points on the test sets.

**Status:** done. Open, waiting for Pablo:
- **Dashboard refresh** of the 907 recordings, a CPU job; not coded. Scaled from A's 98 recordings by their fresh runs, it would take about 10 h on one CPU and about 190 GB in `dashboard/data/`.
- **Keep or delete the 181 GB of recordings.** The tables and `results.json` need only `scores/`.

## The reset report at the most accurate cutoffs

Pablo's request of 2026-12-13: "I want to update reset_policies.ipynb using the model cutoffs with the best accuracy. I think right now the model used is the one from report.ipynb, although I'm not sure. Make sure all the numbers and the figure at reset_policies.accuracy_and_passes() use the best-accuracy cutoffs." He also asked for a new order:
1. the two frontier figures;
2. the figure of `accuracy_and_passes()`;
3. a summary of the three figures' results;
4. the two figures of one reset of every run of A;
5. a summary of their results;
6. the legends merged into one;
7. every table, at the end.

**Which cutoffs, until then:** the figure and its tables (`reset_policies.accuracy_and_passes()`, `accuracy_table()`, `passes_table()`, `reset_runs_by_case()`) used stage 15's per-action cutoffs (`data/p2/stage15/thresholds.json`). They did not use the decisions report's keep-answer cutoffs (`data/p2/stage15_accuracy/thresholds.json`), which the reset report had replayed only as a second set until 2026-12-12. The frontier's figures already chose their own cutoffs on A, and the figures of one reset of every run of A use no cutoffs.

**Method** (`lib/reset_best_accuracy.py`):
- **Choice, per task and rule:** each policy and reference gets the pair of cutoffs with the highest accuracy on A, pooled over A's settings, on the frontier's grids. Ties go to the fewest passes on A, then to the strictest pair, done then doomed (`most_accurate()`, the first corner of `reset_frontier.corners`).
  - **Policies 1 to 5:** the frontier's most accurate pair, the right end of each curve, taken from the frontier's tables and checked against its `results.json`.
  - **Done alone, stopping at either flag, policy 1 (full run):** the same criterion on A's tables of every pair, computed here (`reference_tables()`, the replay of `reset_policies.outcomes` for all pairs at once). Done alone has only its done cutoff (doomed is ignored).
  - **Full run:** no cutoff.
  - **On A** every score is out of fold, as in the frontier.
- **Replay:** run by run on the frontier's test sets (Sudoku B, Maze B, GSM8K B and C pooled), with `reset_policies.outcomes`. The `Setting`s are built from the frontier's aligned runs (`as_settings()`), so every run has its 5 fresh runs; outcomes are averaged over the 5 starts.
- **Measures per policy:** accuracy, passes taken (a share of the full runs' passes), resets, and the runs reset by their case at the doomed flag. For those runs it also gives the answers they end with after the policy's resets, had they continued (done alone) and had they stopped, all at the policy's own cutoffs.
- **Intervals:** 95%, over the frontier's 2,000 resamples of the test set's problems (`reset_policies.DRAW_SEED`), also for the differences against the full run, done alone and stopping at either flag. Each reference is at its own cutoffs, and the differences are paired by problem.
- **Checks** (`main()` stops unless all pass):
  - **The replay path** reproduces the reset report's `data/p2/resets/results.json` at stage 15's cutoffs on B and C, for every policy and reference: accuracy and passes within $10^{-12}$, resets within $10^{-9}$, and the same runs reset.
  - **A's tables here** equal the frontier's tables at doomed = never (no reset, so every policy is done alone), and the run-by-run replay on A at every pair chosen.
  - **Policies 1 to 5** reproduce the frontier's `top` points: the same cutoffs, and accuracy, passes and both intervals within $10^{-12}$.

**Decisions by the agent** (listed to Pablo):
- **Each reference at its own most accurate cutoffs**, so that every column of the figure is "at its best accuracy". The case table's "if continued" is the counterfactual for the same runs, so it uses each policy's own cutoffs.
- **The runs reset are now per policy,** since each policy has its own cutoffs. They are counted in the case table, with a row "All runs reset", and the accuracy table lost its "Runs reset" column.
- **GSM8K's B and C pooled**, and **passes as a share of the full runs' passes** (until then in %), as in the frontier's figures.
- **Stopping at either flag is back in the figure:** at its most accurate cutoffs it is no longer far below the rest.
- **The views at stage 15's cutoffs** stay in `lib/reset_policies.py`, out of the report.

**Commands** (from the repo root after `source scripts/scicore/env.sh`):

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv/bin/python -u -m experiments_pablo.settled_wrong_detection.lib.reset_best_accuracy \
  > experiments_pablo/settled_wrong_detection/data/p2/reset_best_accuracy/evaluate.log 2>&1   # 1 min 8 s, 1.07 GB
OMP_NUM_THREADS=1 .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_reset_best_accuracy
cd experiments_pablo/settled_wrong_detection
OMP_NUM_THREADS=2 ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace reset_policies.ipynb   # 29 s
```

**Outputs** in `data/p2/reset_best_accuracy/`: `results.json` holds per task the test set, its runs, problems, $\sum N$ and full-run accuracy. Per rule and policy or reference it holds the cutoffs (null is never), A's accuracy and passes, and the test set's accuracy, passes and resets with their intervals. It also holds the differences against the references, with intervals, and the runs reset by case, plus the input hashes (the frontier's `results.json`, tables and scores, and the reset report's `results.json`). The run's log is `evaluate.log`.

**Run:** on the login CPU (no job, no cost), 1 min 8 s, 1.07 GB at most. All checks passed. Tests: the 3 new ones pass, and 28 pass in all with `test_reset_frontier`, `test_reset_policies`, `test_reset_cutoffs` and `test_reset_runs_a`.

**Report** (`reset_policies.ipynb`, 19 cells, 29 s):
- **Order:** title, setup, then the section "Passes taken against accuracy, and the most accurate cutoffs":
  - its intro line and three figures, `reset_frontier.passes_against_accuracy()`, `passes_against_accuracy(zoom=3)` and `reset_best_accuracy.accuracy_and_passes()`;
  - "Results", 5 bullets.
- **Then** "One reset of every run of A": its line, its two figures (`reset_policies.reset_by_ending()` and `reset_by_first_right()`) and "Results", 2 bullets.
- **Then** "Legend", the three legends merged into one table, and "Tables": `frontier_table('top')`, `frontier_table('full')`, then `reset_best_accuracy`'s `accuracy_table()`, `passes_table()` and `reset_runs_by_case()`.
- **Last,** the links, with the new results, code and method added.
- **Check:** the notebook executes without error. Its four unchanged figures and the frontier's two tables are byte-identical to the previous version's, once pandas' random styler ids are normalised.

**Outcome** (test sets; accuracy minus the full run's in points, passes taken as a share of the full runs'):

| Test set (full run) | Done alone | Stop at either flag | Policy 1 (full run) | Policies 1 to 5 |
|---|---|---|---|---|
| Sudoku B (94.45%) | −0.02 to −0.05; 0.071–0.075 | −0.02 to −0.05; 0.071 | +1.22 to +1.26, resolved; 0.079–0.083 | +1.24 (policy 1) to +2.57 (policy 5), all resolved; 0.065–0.090 |
| Maze B (86.56%) | −0.20 to −0.60; 0.350–0.637 | −0.20 to −0.85 (2 of 4 resolved below); 0.346–0.636 | −0.62 to +0.14; 0.362–0.649 | −0.62 to +0.37, none resolved; 0.353–0.684 |
| GSM8K B and C (56.98%) | −0.10 to −1.88 (3 cases resolved below); 0.846–0.887 | −0.10 to −1.88; 0.843–0.887 | −1.40 to +0.58; 0.888–0.913 | −1.40 to +1.48, resolved above only for Chain under policies 4 and 5; 0.883–1.044 |

- **Done alone's most accurate cutoff on A** keeps exactly the full runs' accuracy on A, for every task and rule.
- **Against done alone,** the resets gain on Sudoku under every policy (+1.3 to +2.6, resolved). The gain is resolved on GSM8K for Chain under policies 4–5 and 3 cases under 3–5 (+1.5 to +1.9), and on Maze in 3 of 24 cases (+0.3 to +0.6).
- **Policy 1 (full run)** differs from policy 1 by at most 0.31 points. Stopping at either flag never beats done alone.
- **Against stage 15's per-action cutoffs:**

  | Test set | Policies 1 to 5, stage 15's cutoffs | Policies 1 to 5, most accurate cutoffs |
  |---|---|---|
  | Sudoku B | −0.6 to +0.5 points at 6.1–6.4% of the passes | about 2 points more at similar passes |
  | Maze B | 0.7–1.6 points below the full run at 9.8–11.6% | at the full run's accuracy, at 35–68% |
  | GSM8K B and C | 0.2–2.1 points below at 81.7–94.1% | −1.4 to +1.5 at 88–104% |

**Status:** done.

## The decisions report at the most accurate cutoffs

Pablo's request of 2026-12-13: "I want to update ML-P2-LAW/experiments_pablo/settled_wrong_detection/report.ipynb to make it use the cutoffs chosen for the best accuracy possible obtained in reset_policies.ipynb. Also, I want to re-format the report a bit." His points, in order:
1. Rename it `models_report.ipynb` and update all the references to it.
2. Remove the section "Passes saved while varying done" if the agent agrees that `settled_detection.ipynb` covers it.
3. In the figures of the cases at each pass and at each stop, frame "wrong now, ends right × done" in red like the other three, and remove the Part 1 AND and 3-case argmax rows.
4. Start with a small table of the chosen heads and the rules table of "Three-way decisions at the cutoffs selected on A", explaining the flags and rules computed from the heads.
5. Then three figures like `report.confusion_at_the_first_stop()`: at the cutoffs where done and doomed both stop the run and keep its current answer, then policy 1, then policy 5.
6. Drop the figure of `report.confusion_at_each_pass()`.
7. Then the figures "By pass and by the clock" and "By $N$ and by $T$".
8. Last, the tables: no Part 1 AND or argmax rows in any figure or table, and only the tables that do not overlap with `settled_detection.ipynb` and `reset_policies.ipynb`.

**Method** (`lib/models_report.py`):
- **Cutoffs:** per task, rule and use, the reset report's most accurate pair on A, from `data/p2/reset_best_accuracy/results.json` (`reset_best_accuracy.best_results()`). The uses are its `stop` (stopping at either flag), `reset_done` (policy 1) and `resets_up_to_5` (policy 5). A null cutoff (never) becomes $+\infty$.
- **Rows:** stage 16's saved scores of B and C (`report.evaluated_rows()`, `report.case_scores()`), from the heads of `reset_policies.frozen_heads()` (stage 14's choice, refit on all of A). The test sets are the reset report's: Sudoku B, Maze B, and GSM8K B and C pooled. The problems are keyed by split and id, and the recordings are numbered across both splits (`test_rows()`).
- **Decisions:** each row's done and doomed scores against the two cutoffs (`>`), with done winning a tie (`decide()`).
- **First flags:** `p2_cutoffs.replay_actions` per split and setting (`first_flags()`). Each run counts once, at its first flag, with its case at that pass. A run with no flag counts under continue, with its case at $N$. Under the policies the figures count the recorded run only, so the doomed column is the runs reset.
- **Red frames:** a flag outside its own case: done on a run wrong now (both cases), and doomed on a run right now or ending right (`FALSE_FLAGS`).
- **Macro F1 and macro AUPRC** use `report`'s functions, as before:
  - F1 per case from the 3×3 matrix of the rows' decisions, then averaged over the cases. AUPRC per case from the rule's case scores, then averaged.
  - By pass, the rows at that grid pass count, also after the first flag. Along the clock, each run's latest grid row counts. By $N$ and $T$, every grid pass counts, with run weights.
  - A point needs at least 5 problems in each case. AND's 95% band comes from 2,000 problem resamples (seed 20261205).
- **Cutoffs as probabilities** (`cutoff_probabilities()`):
  - Done: $\tau_W = \sigma(-c)$, or $1 - e^{c}$ for 3 cases, whose flag is $p(\text{right now}) > 1 - \tau_W$.
  - Doomed: $\sigma(c)$ for AND, $e^{c}$ for Product, Chain and 3 cases.

**Checks** (`check()`, run by `setup()`; 12 s; the report stops unless all pass):
- The pooled problems and runs equal the reset report's.
- Stopping at either flag, the replays' accuracy and passes equal the reset report's within $10^{-12}$. The doomed flags equal its runs reset.
- Under policies 1 and 5, the doomed first flags by case equal its runs reset by case.
- Every row's decisions, read up to the run's first flag, give the replays' matrices.
- `test_models_report.py`: 3 CPU tests (0.07 s). Two injected bugs fail them: doomed winning a tie, and done's sign flipped.

**Decisions by the agent** (listed to Pablo):
- **Red frame:** the cell he named, wrong now and ends right × done, already had one. The done cell without a frame was wrong now and ends wrong × done. It is framed now, so every flag outside its own case has a frame.
- **"Passes saved while varying done" removed.** `settled_detection.ipynb` chooses the cutoffs on A for every target and replays them on B and C, with intervals, the oracle, truncation and the baselines. The sweep took the best savings observed on the test set itself.
- **Baselines and B1–B3 removed.** The reset report has no most accurate cutoffs for the baselines, and B1–B3 are part of B.
- **GSM8K's B and C pooled**, as in the reset report.
- **AND has one doomed cutoff again**, the reset report's. The three cutoffs stay in `lib/report.py`'s views.
- **Macro F1 has one row per use**, because its cutoffs differ (by setting, Sudoku 0.54–0.60 stopping at either flag against 0.74–0.87 under the policies). AUPRC needs no cutoff: one row.
- **Tables kept:** the cutoffs as probabilities, and the first flags by setting (folded).
- **Tables dropped:** first-stop accuracy and passes (the reset report's tables), B1–B3, the GSM8K shared baseline, the baselines' choices and the sweep's table.
- **Title kept:** "Settled and wrong detection · Part 2 decisions".
- **Renamed with `mv`, not `git mv`:** Git shows `report.ipynb` deleted and `models_report.ipynb` untracked until Pablo commits.
- **`lib/report.py` kept**, with its views, outside every notebook. Seven modules import its helpers, `models_report.py` included.
- **References:** links, commands and current descriptions name `models_report.ipynb`. Earlier bullets and sections keep the old name, and so do the research notebook (append-only), and Pablo's requests quoted in code and in frozen data.

**Commands** (from the repo root after `source scripts/scicore/env.sh`):

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.lib.test_models_report   # 3 tests, 0.07 s
cd experiments_pablo/settled_wrong_detection
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace models_report.ipynb   # 3 min 24 s, 1.2 GB
```

**Report** (`models_report.ipynb`, 21 cells, 7 figures, no data written):
- Title, intro and setup.
- "Heads and rules": `chosen_heads()`, then the routes, the rules table, and each flag's case, its three uses and the cutoffs.
- "Cases at the first flag": its bullets, then `confusion_at_the_first_flag()` for `'stop'`, `'reset_done'` and `'resets_up_to_5'`, then "Results" (3 bullets).
- "By pass and along the clock": `macro_by_pass_and_clock()` for F1 and AUPRC.
- "By $N$ and by $T$": `macro_by_n_and_t()` for F1 and AUPRC, then "Results" (3 bullets).
- "Tables": `cutoffs()` and `flags_by_setting()` (folded).
- The links.

**Outcome:**

| Test set | Runs reset under policies 1 and 5 (share wrong now and ending wrong) | Macro F1 by setting, stopping at either flag / policies | Macro AUPRC by setting |
|---|---:|---:|---:|
| Sudoku B | 596–694 (88–98%) | 0.54–0.60 / 0.74–0.87 | 0.93–0.97 |
| Maze B | 413–2,106 (28–54%) | 0.23–0.33 / 0.30–0.40 | 0.59–0.66 |
| GSM8K B and C | 260–836 (47–79%) | 0.14–0.28 / 0.26–0.49 | 0.58–0.74 |

- **Stopping at either flag, doomed is nearly off.** AND and Product flag it on 11 mazes only. Chain and 3 cases flag at most 152 runs per test set, 81–100% of them wrong now and ending wrong. On Sudoku, AND, Product and Chain leave all 610 runs that end wrong unflagged.
- **Done is rarely outside its case** (stopping at either flag): 2 of Sudoku's 10,390 stops, 104 of Maze's 2,069 and 12 of GSM8K's 119. For 3 cases: 5 of 10,323, 332 of 3,645 and 44 of 164.
- **Maze stays low** under every use. Done flags 37–38% of its runs (3 cases 66%), and 3 cases has the highest macro F1 except at the first pass under policy 5 (by under 0.01).
- **On GSM8K, AND has the lowest macro AUPRC:** 0.60 on average by $N$, against 0.67–0.72.

**Run:** on the login CPU (no job, no cost). The notebook executes in 3 min 24 s, with 1.2 GB at most.

**Status:** done.

## Paper-like report

Pablo's request of 2026-12-13: a short paper-like report of this study in LaTeX, on the final versions of `settled_detection.ipynb`, `models_report.ipynb` and `reset_policies.ipynb`. Ideally 1 page, at most 2, plus up to 4 pages of appendix (since the third refinement: at most 3 + 7). It is a first draft, a scratch he will refine. The layout follows his teammate's report, `BAIGES/interpretability/paper/`. Since the evening of 2026-12-13 it is titled *Adaptive stopping* ([refinement](#refinement-of-2026-12-13-evening)). His six points are the main text's sections, in order:
1. The objective: passes adapted to each problem.
2. The models and routes, with Route B's per-slot models and the one kept. Not the chosen heads: each part chooses its own.
3. The heads: $W$, $F$, $F \mid W$ and 3 cases.
4. The experimental setting: the split, the training and every choice on A, and how the cutoffs are chosen.
5. Settled detection, which only saves passes: its baselines (fixed truncation, the oracle), its rules, heads and cutoffs, and the notebook's figure.
6. The main part: done and doomed, resets and the policies, the heads and the cutoffs' criterion.

**Files** (`paper/`):

| File | What |
|---|---|
| `main.tex` | Preamble, header and macros, in the teammate's layout. The header carries the team's names, the course and the supervisor, as his does. Its first lines give the build commands |
| `section.tex` | The main text, 3 pages: Figure 1 (settled detection), Table 1 (passes saved and accuracy preserved on B by Chain at the 100% and 98% targets, one row each, and the oracle's passes saved; `tables/settled_main.tex`), Table 2 (the four rules of the reset part), Figure 2 (the policies' accuracy and passes), Figure 3 (passes taken against accuracy under policy 5). Small unnumbered tables, written here: Section 3's cases of $W$ and $F$ and its four heads, Section 4's runs per set and task, Section 5's three rules |
| `appendix.tex` | 5 pages: Tables A1–A12 and Figures A1–A2: the models (A1–A3), the choices made on A (A4–A8), then the results on the test sets (A9–A12, Figures A1–A2). The reset part's procedure is in notes under Table A7 (from the main text's Section 6 and `reset_policies.ipynb`'s legend). Tables A1 (the inputs: what is computed per slot, the pooling, the sizes), A2 (the ten routes; notes on fits, losses, complexity, options chosen, overfitting, settings and data) and A3 (Route B's per-slot models; labels, data, fit and choice beside the table) are written by hand from SKETCH.md, SKETCH_P2.md, PLAN_P2.md §5.2–5.10 and the code (`lib/features.py`, `lib/hidden_states.py`, `lib/p2_route_b.py`, `lib/p2_models.py`); the others are generated |
| `tables/`, `figures/` | Generated, never edit them. `lib/paper_assets.py` writes the tables and the appendix's figures (PNG) from the executed notebooks; `lib/paper_figures.py` writes Figures 1–3 (PDF) from `figures/data.json` (in git, 0.27 MB), which it exports on sciCORE |
| `main.pdf` | The built PDF, in git. Pablo builds it in place with VS Code's LaTeX Workshop (until the evening of 2026-12-13: `build/`, copied to `settled_wrong_detection.pdf`, now deleted) |
| `main.aux`, `.fdb_latexmk`, `.fls`, `.log`, `.out`, `.synctex.gz` | Build files, git-ignored (root `.gitignore`) |

**Commands** (any machine with the notebooks and TeX Live; no `data/`):

```bash
python3 experiments_pablo/settled_wrong_detection/lib/paper_assets.py
.venv/bin/python experiments_pablo/settled_wrong_detection/lib/paper_figures.py   # Figures 1-3 from figures/data.json
cd experiments_pablo/settled_wrong_detection/paper
latexmk -synctex=1 -interaction=nonstopmode -file-line-error -pdf main.tex   # LaTeX Workshop's default recipe
```

`figures/data.json` is exported again only when the notebooks' data change, on sciCORE ([Figures](#paper-figures-of-2026-12-13)).

LaTeX Workshop rebuilds on every saved `.tex` change (its default, `autoBuild.run: onFileChange`), so an agent's build in place can race it: on 2026-12-13 a simultaneous build gave undefined references and a corrupt PDF. Check builds into a scratch folder (`-outdir=<scratch>`), and make the final build in place only when `pgrep latexmk` finds none running; then check `main.log`.

**Where the numbers come from:** the three notebooks' outputs and text, and for Figures 1–3 `figures/data.json`, exported with the notebooks' functions. For stages 11, 13 and 14 (the per-slot models' AUPRC, the options chosen, the overfitting, the reset part's heads and their cross-validated log-loss) they come from PLAN_P2.md and this brief. `paper_assets.py` holds stage 14's log-losses (`CV_LOG_LOSS`), which no notebook prints.

**Decisions by the agent** (listed to Pablo):
- Labels are the notebooks': Signals, Route A with PCA, Full-vector Route A, Route B+s, Combined A, Combined B+s, Recurrent · <route>; done alone, stop at either flag, policy 1 (full run); "If continued" and "After".
- Each part gives its own heads: settled detection's (Table A4), chosen by the cross-validated area above 95%, and the reset part's (Table A7), stage 14's lowest cross-validated log-loss.
- Generated but left out of the paper: the reset report's accuracy table (`tables/reset_accuracy.tex`; Figure 2 and Table A10 give it) and, until the figures of 2026-12-13, the frontier figure (`figures/reset_frontier_zoom.png`; a note under Table A10 gives its numbers; now Figure 3). Table numbers here are the second refinement's (the first two refinements renumbered the appendix; the third did not).
- Table A6 (areas on A) keeps only the learned rules: the baselines have no cross-validated area.
- Not covered: `W_F_report.ipynb`, the per-slot models report's figures, Part 1.

**Open until the figures of 2026-12-13:** the figures were the notebooks' PNGs, with small fonts at the paper's width, and the captions of Figures 1 and 2 carried a red placeholder (`\cluster{}`). Since then Figures 1–3 are vector PDFs ([Figures](#paper-figures-of-2026-12-13)); only the appendix's Figures A1–A2 are still PNGs.

**Checks** (2026-12-13): latexmk builds the paper with no error, undefined reference or overfull box, in 6 pages (2 + 4); 8 (3 + 5) since the third refinement. Every number in the main text was checked against the notebooks' outputs and the generated tables. The same holds after the refinements below.

### Refinement of 2026-12-13 (evening)

Pablo's requests, on the first draft (he had already rewritten Section 1 and built the paper with VS Code):
- **Name:** not "settled and wrong detection" but *Adaptive stopping*: the title, the PDF's metadata and the comments; the labels' prefix is `as:` (was `sw:`).
- **Build:** in place to `main.pdf`, as VS Code's button does; the old PDF deleted; the build files git-ignored.
- **Section 2** in his words: what the small model reads at each pass (hand-made signals such as entropy or JS, LAW's hidden states, a per-slot model's predictions), that every input includes $s$, $t_s$, $N$ and $T$ so one model serves every pass, $N$ and $T$, the 20 configurations, and how they are trained and their complexity chosen; the details in the appendix.
- **Section 3:** $W$ and $F$ defined first in a small table, their combinations, then the four heads in a table.
- **Appendix:** each route explained clearly and schematically: how each input is taken, how it is pooled, which layers, Route B's per-slot models.
- Everything else unchanged, for his later refinements.

Agent's decisions (listed to Pablo):
- Section 3's first table is a 2×2 grid: its headers define $W$ and $F$ ($=1$: wrong at $s$, at $N$) and its cells name the cases; it replaced a separate definitions table so that the main text stays within 2 pages. Both tables are in `\footnotesize`.
- Section 4 still repeats the complexity rule that Section 2 now gives (left for Pablo's refinement of the rest; since the second refinement only Section 4 gives it).
- The folder, the code and the other reports keep the name `settled_wrong_detection`.

### Second refinement of 2026-12-13 (night)

Pablo's requests:
- **Section 2:** the routes' sentence made understandable; each configuration is trained once per head, the head's label being its loss's target; the complexity rule only in Section 4.
- **Section 3:** his opening sentence ("After doing a full sampling run, two labels can be defined at each pass..."); the cases named *done, can stop* ($W=0$), *on its way, continue* ($W=1$, $F=0$), *doomed, can stop* ($W=1$, $F=1$); 3 cases called a multi-class classification; the product's assumption completed ($W$ and $F$ independent given $x_s$).
- **Section 4** in his structure: the sets A and B; a table of problems × settings = runs per set and task; the configurations' complexity choice and refit; the cutoffs' search for the aim at hand; cross-validation on A's 5 folds, the test on B, the intervals.
- **Section 5** in his structure: most runs settle early, so it only stops runs whose answer is not expected to change; the three rules, each with its formula and one sentence (the full old Table 1 to the appendix, now Table A4); the share of runs right then wrong; the trade-off and the lower targets; a table of passes saved at the 100% and 98% targets (GSM8K B, not C); Figure 1. No evaluation procedure (area) in the main text.
- Every letter defined at its first use ($N$, $T$, $s$, $t_s$, $x_s$, $c$, $c_1$, $c_2$, $\tau_W$, $\tau_D$, $\theta$, $k$; in the appendix $g$, $h$, $w$, $C$).
- Main text up to 3 pages but ideally fewer, very concise; appendix up to 4.

Agent's decisions (listed to Pablo):
- Table 1 shows Chain, ranked first on A by the cross-validated area for all three tasks (the best rule on B would be a choice on the test), with the accuracy preserved on B in parentheses and the oracle at 100%. Generated by `settled_main()` in `lib/paper_assets.py`, which stops if no rule ranks first for every task.
- Section 4's table has a row C (more GSM8K questions, for the test). Section 3's sentence says "at each pass $s$ for its argmax-decoded answer".
- The case names carried into Section 6 and the appendix (generated: "on its way" in Tables A4–A5, "Doomed" in Table A12). Figure A2's image keeps its old row labels; its caption maps them.
- One sentence in Section 5 on Chain against the best baseline, one signal across settings: more passes saved on every task, resolved only on Maze ($+2.5$, the paired differences above).
- To stay at 2 + 4 pages: the main figures at 0.9 of the width, the small tables at `arraystretch` 1.0, the appendix reordered (models, choices on A, test results), its spacing tightened and its figures smaller (Figure A2's image at 0.32 of the text width).
- Table 2's caption names its cutoffs $\tau_W$, $\tau_D$, $\theta$.

**Check on sciCORE** (read-only, 2026-12-13, about 1 min on the vscode node, no job): Section 5's shares, from `metrics.npz`'s `correct_argmax` (one column per pass $1..N$) in the recordings of A, B and C, listed by `p2_rows.sources(task, split)`; per run, whether it is right at some pass before $N$, and its last pass whose correctness differs from that at $N$ (a scratch script run over ssh, not kept). Runs right at some pass before $N$ but wrong at $N$: Sudoku 0 (A, B), Maze 0.07% (A) and 0.11% (B), GSM8K 1.25% (A, B) and 1.56% (C). Runs of B ending right but wrong at pass $N/4$ or later: Sudoku 0.55%, Maze 2.82%, GSM8K 11.25%. The run counts match Section 4's table.

`figures/reset_frontier_zoom.png` changed with this regeneration (Pablo's update of `reset_policies.ipynb`, commit d8a8fb1); the paper does not use it.

**Status:** Sections 1–5 refined, Section 6 and the appendix only for consistency and layout; the rest waits for Pablo's next refinements.

### Third refinement of 2026-12-13 (late night)

Pablo's requests:
- **Table 1:** Maze's 100% cell read "91.1 (100.02)": how can passes saved exceed 100%? Not an error. 100.02 is the accuracy preserved, in parentheses, not the passes saved, and it can exceed 100%: a stop can keep an answer that is right at that pass but wrong at $N$. Maze B's full runs have 4,761 correct answers (86.56% of 5,500); Chain's stops at its 100% cutoffs keep one more, net. Table 1 now has one row per quantity (passes saved, accuracy preserved, the oracle's passes saved), and its caption says when the accuracy preserved exceeds 100% (`settled_main()` in `lib/paper_assets.py`).
- **Section 6** in his structure: saving passes is half of the objective; more passes do not help, since the runs settle, so the doomed runs need an action, most simply a reset; the two flags, defined by the rules of Table 2; done stops and keeps the answer, doomed (and not done) resets the run (what a reset is); a fresh run flagged doomed again: ignore the flag, or reset again up to a maximum; one policy per maximum, 1 to 5; the results. Not too specific: the procedure and its numbers go to the appendix.
- **His question:** after the $k$-th reset of policy $k$, doomed is ignored, not taken as done: done may still stop the fresh run, otherwise it runs to $N$ (`lib/reset_policies.py`, `reset_policies.ipynb`'s legend).
- **Pages:** at most 3 + 7 (was 2 + 4).
- **Proofread** the main text; the appendix waits for his own check. Next (his): the figures, and one more figure.

Agent's decisions (listed to Pablo):
- Section 6 keeps a short **Why** (on Sudoku 88–98% of the runs reset are doomed and a reset fixes a quarter of them, half with up to five; on Maze and GSM8K doomed also flags many runs that would end right, and a reset fixes 10–17% of the doomed ones) and the **Conclusions**.
- The references are defined where they are shown: done alone, stop at either flag and policy 1 (full run) in Figure 2's caption, the full run in Section 6's results.
- Section 6's procedure is now five notes under Table A7: flags (grid passes, first flag, done wins a tie, a doomed flag at $N$ resets), fresh runs (5 per run of A, B and C, taken in turn, outcomes averaged over the 5 starts), references, cutoffs (per task, rule and policy, the most accurate pair on A among 40,000–64,000; ties to fewer passes on A, then the strictest), passes taken.
- Proofreading, besides grammar:
  - Section 1 defines the oracle at its first use.
  - Section 2: "JS distance from the last pass" became "Jensen–Shannon (JS) divergence from the previous pass": JS is a divergence (NOTATION.md), and "last" reads as pass $N$.
  - Section 3: "the probability of on its way", "the 3-case head gives both".
  - Section 4 names the three tasks and introduces C in the text (its table row has "–" for Sudoku and Maze), says that each head's configuration is chosen on A too, and calls the intervals bootstrap intervals.
  - Section 5: the runs settle in correctness, "more passes do not change whether their answer is right", and the rules stop done or doomed runs; "the passes still taken drop by up to two thirds" at the 98% target (Sudoku 7.1 to 2.5%, Maze 8.9 to 3.0%, GSM8K 27.6 to 20.0%); the baselines are named; the rules table's 3-case row reads as a sentence.
  - Figure 1's caption defines the area above 95%, which its legends show.
  - Section 6: the cutoffs are chosen for the highest accuracy, the heads by log-loss.

**Status:** the main text refined (3 pages: page 3 holds the end of Section 6); the appendix (5 pages) waits for Pablo's check; the figures are his next step.

### Paper figures of 2026-12-13

Pablo's requests (after the third refinement):
- **All figures:** for the PDF, "clean and professional, like the ones you would find in a proper ICML paper". The cluster may be used.
- **Figure 1, settled detection:**
  - Leave GSM8K C out.
  - One plot per task, with its zoom as an inset in the bottom-left part, where the areas' legend was. His example image: a frame on the main plot, with lines joining it to the inset.
  - The areas above 95% go to an appendix table, cited by the caption.
  - Ponder whether the error bands and all the baselines are needed.
- **The reset part:**
  - Add `reset_frontier.passes_against_accuracy()` for policy 5 only, with its zoom.
  - Keep `reset_best_accuracy.accuracy_and_passes()`, restructured to fit the report.
  - These and Figure 1 are the report's three main figures.

**What was done:**
- **`lib/paper_figures.py` draws the three figures** as vector PDFs at the text width (6.77 in), in the paper's fonts (usetex, newtx): `paper/figures/settled_detection.pdf`, `reset_accuracy_and_passes.pdf` and `reset_frontier.pdf`.
- **They are drawn from `paper/figures/data.json`** (0.27 MB, in git), which `export()` wrote on sciCORE: read-only on the vscode node, 71 s, no Slurm job. The clone there (at b197dbd) lacks the module, so it was copied into its git-ignored `data/` and run from the repo root (command in the module's docstring). The JSON holds:
  - from `settled_detection.summary()`: settled detection's curves on B, with each rule's area and targets;
  - from `reset_frontier.curve()`, `settled_points()` and `full_run_accuracy()`: the frontier's curves for policies 1–5 on each test set, and settled detection's Chain points;
  - from `reset_best_accuracy`: each policy's and reference's results at its most accurate cutoffs;
  - the commit, and the sha256 of `choices.npz`, the frontier's results and `reset_best_accuracy`'s `results.json`.
- **Curves are thinned** by Ramer–Douglas–Peucker, keeping every dropped point within 0.01 points of a percent (under 0.15 pt on paper). Sudoku's curves drop from about 10,000 points to 11–1,399.
- **`lib/paper_assets.py`** no longer writes the notebooks' PNGs of these figures (deleted). It keeps the tables and the appendix's Figures A1–A2.
- **`main.tex`:** the `\cluster{}` placeholder macro is removed.

**Agent's decisions** (listed to Pablo):
- **Figure 1's lines:** Chain, one signal across settings (the best baseline), fixed truncation and the oracle.
  - Chain is the rule of the text and Table 1, ranked first on A for every task.
  - Out: 3 cases, the OR rule and one signal per setting. Table A9 gives them all, with the areas and their intervals.
- **No error bands.** The marginal bands of near curves overlap even where the paired difference is resolved (Chain against one signal across settings on Maze, $+2.5$ in the text), so they mislead more than they help.
- **Insets:**
  - Figure 1 at the lower left. x runs from 10 points before Chain or one signal first falls under 99% (rounded down to 5: Sudoku 85, Maze 80, GSM8K 60) to 100% saved. Accuracy runs from 90 to 100.6, or to the oracle's 102 on GSM8K.
  - Figure 3 at the upper left, the empty corner. x runs from 3 points below the full run's accuracy (the notebook's zoom). y covers the curves and Chain's points inside, at most 110.
- **Palette** (`COLORS` in the module):
  - The reports' four rule colors fail the dataviz checks: AND #256abf against 3 cases #783fb8 give ΔE 2.5 for deuteranopia and 13.6 for normal vision.
  - New colors: AND #3067c9, Product #d47e09, Chain #147854, 3 cases #6d278b. The worst pair is at 11.5 under color blindness and 18.1 for normal vision, with contrast at least 3.09:1 on white.
  - The rules also differ by marker: circle, square, diamond, triangle.
  - The checks are the skill's validator ported to Python, because node is missing on the laptop; the port is not kept.
- **Figure 2** keeps the notebook's layout: accuracy minus the full run's on top, passes taken below, one mark per rule with its interval, and thin lines joining policies 1–5. Added: a light rule between the references and the policies, one passes scale of 0–110% in every panel, and "Policy $k$: at most $k$ resets" under the policies.
- **Order:** Figure 2 holds Section 6's results; Figure 3 holds a new paragraph, "Cheaper cutoffs". In Figure 3, the frontier keeps the notebook's choice (cutoffs chosen on A with the fewest passes for every accuracy on A, replayed on the test sets). Settled detection's Chain is in black at its 100, 99 and 95% targets.
- **Text:**
  - Section 5's sentence names the lines shown and points to Table A9 for the others.
  - Figure 1's caption cites Table A9 for every area above 95% (until then it cited Table A4, the rules' heads and cutoffs).
  - Section 6's new paragraph: on Sudoku, policy 5 reaches the full run's accuracy with 6% of its passes, fewer than settled detection. On Maze and GSM8K it needs a quarter of them or more, while settled detection's Chain keeps 99–100% of the accuracy with 9% and 28%.

**Numbers behind the new paragraph** (data.json, policy 5, test sets):
- **Sudoku:** the full run gets 94.45%, and every rule reaches that with 5.96–6.04% of the passes. Settled detection's Chain at its 100, 99 and 95% targets: 94.41% with 7.11%, 93.2% with 2.71%, 88.87% with 2.24%.
- **Maze:** the full run gets 86.56%. Reaching it takes AND 24.6% of the passes, Product 63.7%, Chain 65.3%; 3 cases never reaches it (86.23% at most, at 28.8%). Chain at its 100% target: 86.58% with 8.88%.
- **GSM8K B and C:** the full run gets 56.98%. Reaching it takes AND 91.8%, Product 91.5%, Chain 95.2%, 3 cases 104.4%. Chain at its 100% target: 56.46% (99.1% of the accuracy) with 27.79%.

**Checks:**
- The areas in data.json equal the notebook's, for example Chain at 96.80, 94.93 and 74.93 on Sudoku, Maze and GSM8K B. The most accurate cutoffs' numbers equal Section 6's and Table A10's.
- A second export gave the same JSON as the first, apart from its date.
- The cluster clone's `git status` stayed clean.
- The paper builds with no error, undefined reference or overfull box, in 3 + 5 pages. Figures 1–3 sit at the top of pages 1–3 and were inspected at 220 dpi in the built PDF.

**Status:** the main figures done; the appendix waits for Pablo's check.
