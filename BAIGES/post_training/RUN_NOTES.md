# Maze-Hard · 13 December 2026

Submitted to EPFL RCP on the same initial seed-1 EMA checkpoint. Each job requests one A100-40GB, four CPU cores and 32 GB host RAM.

| RunAI job | Target on the 25% rollout updates |
| --- | --- |
| `topoformer-maze-reference-20261213-070821` | Stored path |
| `topoformer-maze-nearest-20261213-070821` | Nearest shortest path by cell mismatch |
| `topoformer-maze-semantic-20261213-070821` | Summed probability of all shortest paths |

The primary metric is valid solution accuracy at 800 passes. Also report exact match and the same two metrics at 4 and 16 passes. This is a single paired training seed. Use the same initial model and decoding settings to assess improvements over the starting checkpoint.

- Jacobo's recipe 36143016, 60,276 updates including 15,069 on-policy, batch 256, warmup 1,884, learning rate 0.0003, seed 1. No carry injection.
- LAW submodule `3055c55`. Checkpoint SHA-256 `6c29eb5160fdc2fa9b28446f93bcf379029490fb136914c51ceccc8eb8b0c43f`.
- Maze-Hard 20×20, minimum rating 71, seed 42. Jobs share deterministic generator chunks, deduplicate in seed order and select the first 1,000 training cases. The next examples must match the validation prefix. Validation uses 1,000 archived grids in source order with the lab's BFS tie breaking. It changes 83 archived path labels. All 1,000 labels were checked against the original reference before submission.
- Checkpoints and logs stay in scratch. Each job copies its recipes, evaluation JSON and summary CSV to its own home directory on successful completion. Run paths and identifiers are in the local deployment record under `BAIGES/_archive/deployment/maze_launch.json`.

## Interim validation at update 24,000

The separate one-GPU job `topoformer-maze-val-20261213-1214` evaluated frozen copies of all three checkpoints plus the initial released EMA (original step 80,000). The rollout jobs continued uninterrupted. We used the laboratory Maze evaluator with seed 1, batch 32, ancestral decoding, constant temperature 1 and the official 4- and 16-pass schedules. Every run had the same 1,000 ground truths and preserved all prompts. No setting was selected or changed during training.

| EMA | Solved at 4 | Solved at 16 | Exact at 4 | Exact at 16 |
| --- | ---: | ---: | ---: | ---: |
| Base | 847 | 862 | 775 | 785 |
| Reference | 841 | 858 | 763 | 776 |
| Nearest | 867 | 886 | 787 | 802 |
| Semantic | 853 | 876 | 782 | 803 |

[Summary](results/maze_validation_24000.csv) and [per-maze outcomes](results/maze_per_problem_24000.csv). Valid counts accept any shortest route with the remaining grid copied correctly. Exact counts require the stored route. The paired delta intervals in the summary use 20,000 percentile bootstrap draws over mazes (seed 433) and do not capture training or sampling seed variability. All validation grids admit multiple shortest paths. At 16 passes, Nearest gains 57 cases and loses 29 against Reference. Of the net 28 additional solutions, the increase in exact matches accounts for 26 and the increase in other valid paths accounts for two. The primary final 800-pass comparison remains pending. Raw evaluation outputs, configurations and hashes are kept separately in the private validation folder `val-20261213-1214`.

## Interim validation at update 40,000

Job `topoformer-maze-val-20261213-1548` repeated the 24,000-step protocol on one temporary A100. All three frozen EMA snapshots were at update 40,000 of 60,276. The same lab evaluator, seed, batch, data, time grids and sampler were used. We reproduced the initial model's generated boards exactly on all 1,000 problems at both budgets. All 8,000 prompts were preserved.

| EMA | Solved at 4 | Solved at 16 | Exact at 4 | Exact at 16 |
| --- | ---: | ---: | ---: | ---: |
| Base | 847 | 862 | 775 | 785 |
| Reference | 827 | 847 | 758 | 780 |
| Nearest | 852 | 875 | 782 | 802 |
| Semantic | 851 | 875 | 780 | 802 |

[Summary](results/maze_validation_40000.csv), [per-maze outcomes](results/maze_per_problem_40000.csv) and [paired changes from 24,000 to 40,000](results/maze_progress_24000_40000.csv). At 16 passes both alternatives solve 28 more mazes than Reference. The paired 95% bootstrap intervals in percentage points are [+0.9, +4.7] for Nearest and [+1.0, +4.6] for Semantic. Both gain 1.3 points over the original base, with intervals spanning zero. The two alternatives tie in aggregate but each solves 45 mazes the other misses. Nearest loses 11 net solves since update 24,000 and Semantic loses one. Neither change clearly separates from zero. All comparisons reuse a single training seed and the same validation set. The scheduled 800-pass endpoint is still pending.

## Diagnostic at update 48,000

RunAI job `topoformer-maze-val-20261213-1733` repeated the 24k and 40k validation protocol. Both original-model runs reproduced all 1,000 generated boards. All models kept the prompts intact.

| EMA | Solved at 4 | Solved at 16 | Exact at 4 | Exact at 16 |
| --- | ---: | ---: | ---: | ---: |
| Base | 847 | 862 | 775 | 785 |
| Reference | 860 | 871 | 789 | 799 |
| Nearest | 868 | 882 | 794 | 807 |
| Semantic | 858 | 874 | 787 | 803 |

[Summary](results/maze_validation_48000.csv), [per-maze outcomes](results/maze_per_problem_48000.csv) and [changes since 40k](results/maze_progress_40000_48000.csv). Reference recovered 24 solves at 16 passes. Nearest led Reference by 11 solves (44 gains and 33 losses, paired 95% bootstrap interval −0.6 to +2.8 percentage points) and the released model by 20 solves (52 gains and 32 losses, +0.2 to +3.8 points). These are exploratory comparisons on a repeated validation split.

## Fixed independent test protocol

Before observing the final checkpoint, the candidate set for each method was fixed at 24,000, 40,000 and 60,276 updates. Select the highest validation count of valid shortest solutions after 16 passes, breaking ties in favor of the earlier checkpoint. The 48k diagnostic is excluded. Separately, retain the final-update comparison on the original evaluation set for matched training budgets.

Use 5,000 fresh Maze-Hard grids generated with seed 43313, side 20, minimum rating 71 and the original wall distribution and BFS. The generator requires a nonempty first split. Discard its one example. Check that the test grids are unique and disjoint from both original splits. Evaluate selected EMA weights and the initial base with the same ancestral sampler, temperature 1, inference seed 1 and batch 32 at 4, 16 and 800 passes. Report valid-solution accuracy as primary, exact match as secondary, and paired differences. The original 800-pass comparison remains the primary full-budget endpoint. No model or budget will be selected using the fresh test set.

## Matched initial checkpoint at 800 passes

The fourth temporary GPU ran `topoformer-maze-valbase-20261213-1733` with the released EMA on the same 1,000 validation examples as the 4- and 16-pass diagnostics. At 800 passes the base solved 863 (783 exact and 80 alternative shortest paths) in 936.77 seconds of evaluation. Relative to the separately sampled 16-pass run, five boards became valid and four became invalid. The net difference of one board does not imply that 784 additional iterations repaired exactly one trajectory. Each budget starts a new run with its own time grid. A separate checker verified all 1,000 solutions using BFS distance levels and verified every result from the 48,000-update validation.

## Independent cohort

`topoformer-maze-data-20261213-1733` completed generation in approximately 45 minutes on CPU. The 5,000 test inputs are distinct, with no overlap with the original 1,000 training or 1,000 validation boards. Ratings range from 71 to 103 with median 73. SHA-256 of the ordered uint8 [5000, 800] array is `b711df9fc8ea3eedb9456cd42a52ae429e4e8eb124f8ef1bb782047a606d09aa`. The original checkpoint is fixed by hash, so its independent evaluation (`topoformer-maze-test-base-20261213-1733`) can run during the remaining training. Test scores are withheld until checkpoint selection is locked. Any breakdown by exact and alternative paths is secondary.

## Final checkpoints and budget amendment

All three training runs finished 60,276 updates. Before reading independent results, we locked all three EMA checkpoints at that last update by the predeclared validation rule.

| Method | Valid at 24k | Valid at 40k | Valid at 60,276 |
| --- | ---: | ---: | ---: |
| Reference | 858 | 847 | 885 |
| Nearest | 886 | 875 | 887 |
| Semantic | 876 | 875 | 889 |

Counts use 16 passes on the same 1,000 validation boards. [Full results at 4 and 16](results/maze_validation_60276.csv), [per-board records](results/maze_per_problem_60276.csv) and [paired budget comparison](results/maze_validation_budget_changes.csv).

On 13 December at 19:30 UTC, Roger requested a maximum of 128 inference passes. The revised comparison uses 4, 16 and 128 passes. This change was made after seeing validation results, before inspecting the independent test scores. The originally planned 800-pass endpoint is incomplete. The base test had already run, and Reference and Nearest had completed validation at 800. Only the Semantic 800-pass validation subprocess was stopped. Its parent job is marked failed by RunAI, despite having saved the complete training checkpoint and both short validations. No 800-pass result enters the common comparison. The four new jobs are named `topoformer-maze-n128-<variant>-1213`, where variant is base, reference, nearest or semantic. The original base test at 4 and 16 passes is reused.

## Independent test results

All 60,000 predictions were checked a second time by computing distances from the start, verifying a continuous path with increasing BFS depth and checking every other cell. All agreed with the laboratory scorer. Ground truths were matched to the ordered test array and all prompts were intact. All 12 evaluations had the same sampler, seed, batch size, data and model configuration at each budget. The decoding schedule varies with the pass budget, so this is a comparison of separate runs.

| EMA | 4 passes | 16 passes | 128 passes |
| --- | ---: | ---: | ---: |
| Base | 85.66% | 87.92% | 88.32% |
| Reference | 86.96% | 88.70% | 88.88% |
| Nearest | 88.68% | 90.04% | 90.38% |
| Semantic | 89.10% | 90.22% | 90.34% |

At 128 passes, Nearest and Semantic solve 75 and 73 more mazes than Reference. Their paired differences are +1.50 percentage points (95% interval +0.76 to +2.24) and +1.46 (+0.72 to +2.18). Nearest gains 52 exact matches and 23 other valid solutions. Semantic gains 42 exact and 31 other valid solutions. The direct Semantic minus Nearest contrast is −0.04 points (−0.74 to +0.64). Neither alternative is a clear winner over the other.

The cross-budget comparison is exploratory. Semantic at 16 passes solves 4,511 mazes, 67 more than Reference at 128, a difference of +1.34 points (+0.62 to +2.06). Nearest at 16 gains 58, or +1.16 points (+0.40 to +1.90). Going from 16 to 128 adds six net solves to Semantic and 17 to Nearest. Each interval is a paired percentile bootstrap over 5,000 mazes with 20,000 draws, seed 433. Intervals are pointwise, with no adjustment for multiple comparisons, and describe uncertainty over test boards for one training and decoding seed.

[Scores and paired differences](results/maze_test_5000.csv) · [Budget changes](results/maze_test_budgets_5000.csv) · [Additional contrasts](results/maze_test_contrasts_5000.csv) · [Per-board outcomes](results/maze_test_per_problem_5000.csv). The private deployment folder `holdout-20261213-1733` contains hashes, the locked selections, generation and evaluation scripts, raw predictions and scoring checks. The temporary jobs were removed after verification. The selected training checkpoints remain in the private scratch run directory.

## GSM8K revision training · 14 December 2026

Training started on RCP after a new CPU staging session. The identifiers retain the UTC
timestamp of the earlier data preparation. Each arm uses one A100-40GB with CUDA 12.8
and PyTorch 2.7.1. The same FT15k EMA export was verified by SHA-256
`25078246336f72bfaaa8e02ab3848444bcd1d6a6a8f5fde7ce6f1cd89526106d`.
The private TinyGSM copy preserves EOS 0 and sets all positions after the recorded end to
PAD 49152. The 256 validation questions are the previous GSM8K train holdout,
excluded from the 7,217 examples available for on-policy sampling.

| RunAI job | LAW | Revision N=32 | Revision N=64 | Attempts | Estimated USD limit |
|---|---:|---:|---:|---:|---:|
| topoformer-grev-02-20261213-234045 | 980 | 15 | 5 | 850 | 0.12 |
| topoformer-grev-10-20261213-234045 | 900 | 75 | 25 | 3800 | 0.53 |
| topoformer-grev-25-20261213-234045 | 750 | 188 | 62 | 9500 | 1.32 |

Seed 433, batch 64, microbatch 16, LR up to 3e-6, warmup 100, clip 1.
The first two slots are conventional in this schedule. Slot 3 exercises the full
revision procedure. Numeric matches supervise preservation. Wrong drafts are
sent to gpt-6-luna with reasoning effort none, using four concurrent requests per job.
Three synthetic sanity checks each passed with one edited token. This only tests plumbing.
Logs and compact validation artifacts go to the private home experiment directory.
Checkpoints and the private request journal stay under the matching scratch directory.

Select by EMA greedy validation accuracy at 64 passes every 100 updates, including the
starting point. Resolve ties by earlier checkpoint. Keep the same fixed 32-pass
diagnostic. Defer the 512-pass test until selection across runs. These three runs
compare revision rates with a single seed. They do not isolate the effects of the
editor, training dataset, or rollout distribution.

All three jobs reached the first revision update on 14 December around 10:47 CET.
Initial held-out greedy counts were 166/256 at 32 and 167/256 at 64 on each arm.
The restricted numerical grader and prior generation differ from the historical evaluation.
At update 3, the 2%, 10% and 25% arms accepted 17/20, 15/18 and 19/21 wrong-draft
repairs respectively. The pre-clipping gradient norms were 2.34, 2.69 and 2.74.
The first batch uses shared questions, with some different drafts across devices.
Acceptance is a filter on teacher targets, not a measurement of student improvement.

### User-requested stop · 14 December, about 10:55 CET

Stopped all three revision jobs before completion. No training pods remained.
Persistent files were left in place. Updates since the last successful checkpoint
may be unavailable. Do not treat these partial runs as a final comparison.

Of the 59 wrong numeric drafts across the three first revision batches, 51 passed
the full filter. The shared questions make these correlated observations. Among
the 56 returned programs linked exactly by normalized docstring to a question
in the sampled batch, 52 matched the reference number and four did not.
Three programs could not be linked exactly. The request journal retained hashes
and responses, so the starting code and the individual rejection reasons cannot
be reconstructed with certainty from it alone. The teacher saw only the
question and draft. Before changing training, compare correction prompts on
identical held-out training drafts, retaining explicit per-filter decisions.

## 14 December · Standalone Luna editor pilot

Frozen FT15k, no optimization. One temporary RCP GPU, now released. Sampled the
GSM8K training pool without replacement after excluding the fixed development
split. Kept 200 unique questions with eligible, numerically wrong drafts
(150 at N=32 and 50 at N=64, seed 1459). The original halted runs did not log
input drafts, so these are fresh cases. No paired comparison to the earlier prompt.

One editor, gpt-6-luna with effort none. Provided the full worked solution and answer,
asked for the calculation body only and restored the existing header and docstring.
One retry with diagnostic feedback after any non-conflict rejection. The filters
include a new conservative flag for inserting a literal equal to the target.

| Stage | Numerical match | Accepted | Wrong | Unsupported | Over 24 edits | Flagged literal |
|---|---:|---:|---:|---:|---:|---:|
| First attempt | 169 | 158 | 28 | 3 | 8 | 3 |
| After retry | 184 | 170 | 14 | 2 | 11 | 3 |

242 responses, 118151 input and 16719 output tokens. Standard rate estimate
USD 0.0201746. Accepted 129/150 at N=32 and 41/50 at N=64. No claim of
semantic equivalence or minimality from numerical verification alone.

Exploratory offline review identified three false alarms on constants (indices
29, 64, 137). Restoring blank lines only when the Python AST is unchanged
reduced distance on 103 of 184 numerical matches. Including reviewed cases
and using the shorter equivalent formatting yields 176/200 within the original
edit limit, median 6 tokens versus 8 for the initial filter. This is a post-hoc
check. No training recipe changed.

Scripts: pilot_drafts.py DATA FT15K DEST, pilot_luna.py FOLDER --report
(remove --report only for paid generation), pilot_review.py FOLDER. Local
ignored folder BAIGES/post_training/runs/luna-pilot holds drafts.jsonl,
tokenizer.json, outcomes.jsonl and audit.csv. RCP input generation used
the staged training modules on PYTHONPATH.

## Luna reasoning pilot · 14 December 2026

Same 200 wrong executable drafts, reference prompt, tokenizer and acceptance
rules as above. Ran pilot_luna.py runs/luna-pilot --effort low --escalate,
then --effort medium separately for the price comparison. Reasoning runs
allowed 3072 output tokens including reasoning. One feedback retry on each
rejection except CONFLICT. Rechecked all decisions with pilot_review.py.
Regenerate results/luna_costs.csv offline with python3 -B pilot_costs.py.
Prices from https://developers.openai.com/api/docs/models/gpt-6-luna
using logged usage. New calls cost an estimated USD 0.0811148.

Low plus retry achieved 197 numeric matches and 188 accepted repairs vs
192 and 179 for medium alone. Medium plus retry reached 200 numeric and
189 accepted (seven over edit limit, four literal flags). Three accepted
only by low and four only by medium. Median eight edits for both.
Replay rows reuse independent first answers on rejected indices without
feedback. Confirm the cheaper none-to-low cascade on fresh drafts before
scaling. This pilot measures editor output, not downstream LAW accuracy.

## 14 December 2026 · Single-attempt medium with stricter edit instructions

Used the unchanged 200 FT15k training drafts, tokenizer, reference answers and grader.
Ran pilot_luna.py runs/luna-pilot --effort medium --minimal. All 200 requests
completed. 72,010 reasoning tokens, estimated USD 0.0534945. No model training.
The previous reference-guided pilot already included the worked solution.
The revised prompt asks the teacher to verify the arithmetic, preserve equivalent
expressions and whitespace and respect 24 edits on its first attempt.

After AST-preserving whitespace restoration, the previous single attempt admitted
182/200, previous with feedback admitted 192/200, and the stricter one-shot
editor admitted 186/200. For the latter, 194 numeric matches, 4 literal flags,
4 over the edit threshold, 4 wrong, 1 unsupported and 1 conflict. Restoring format
shortened 118 edit sequences and gained one accepted target. On 176 paired
acceptances across single attempts, strict reduced positional mismatches in 38,
tied in 110 and increased them in 28. The earlier retry policy replayed with
formatting before retry would use 218 calls for 192 acceptances (USD 0.0434511).
The replay reuses previously collected responses and is not an extra charge.
Only single-attempt editing is integrated in maths.py via --editor minimal.
Reproduced filter decisions and decoded training labels offline using pilot_minimal.py.
See results/luna_minimal.csv. This is a reused development cohort, not evidence
of a gain in LAW accuracy, semantic validity for every program or minimal edits.

## GSM8K single-attempt minimal editor · 14 December 2026

RCP, private experiment gsm-minimal-20261214-103316. Three A100-SXM4-40GB
jobs (four CPUs, 32 GB host each), one per arm. Verified the previous FT15k
EMA SHA-256 and the corrected TinyGSM/GSM8K manifest before launch. Source
archive SHA-256 323cb014236893f869e16a109284ddc449fbf2b63455d1545a60231e51bd40ce.
The same experiment subfolder under /home/baiges/topoformer-experiments
holds the code, logs and compact outputs, and /scratch/baiges/topoformer-experiments
holds the private input copy, checkpoints and teacher journals. Reuses the
previous gsm-revision-20261213-234045 private environment by symlink.

| RunAI job | Standard updates | Revision 32 / 64 | API request cap | Estimated USD cap |
|---|---:|---:|---:|---:|
| topoformer-gmin-02-20261214-103316 | 980 | 15 / 5 | 900 | 0.18 |
| topoformer-gmin-10-20261214-103316 | 900 | 75 / 25 | 3,800 | 0.80 |
| topoformer-gmin-25-20261214-103316 | 750 | 188 / 62 | 9,500 | 2.00 |

1,000 updates per arm. Seed 433, batch 64, microbatch 16, peak LR 3e-6,
100 warmup updates, clip 1, T=1. Editor minimal with gpt-6-luna medium,
3072 output tokens, four concurrent requests per arm, one completion per
incorrect draft and up to three retries on transient request failures.
The initial evaluation and every 100 updates use 256 GSM8K development
questions at 32 and 64 passes, with selection by 64-pass EMA accuracy.
After update 3 and every 25 updates, dev_live uses the first 64 of these
questions at 32 passes with the same noise and current weights. It only
monitors degradation. The original 1,319 test questions stay outside this run.

Startup verified on three distinct A100s. All arms reproduced 166/256 and
167/256 on the initial 32- and 64-pass checks. The first 32-pass live subset
started at 37/64. At update 3, the 2%, 10% and 25% arms respectively accepted
18/19, 18/21 and 18/20 repairs and scored 37, 37 and 36 of 64 on this subset.
The 2% arm also retained 37/64 at update 25. The initial 32-pass revision
updates took 20.9–25.9 s compared with about 0.96 s per conventional update.
These are early diagnostics only. The CPU staging job was released.

### End of numeric-only runs · 14 December 2026

The 2% and 10% jobs finished. Cancelled the remaining 25% job on request
after update 583. The last recoverable 25% checkpoint is update 500.
Verified best.ckpt and last.pt for all three arms. Saved compact histories
and per-example dev outcomes in the previous private home directory.

| Revision fraction | Best step by dev@64 | Best @64 | Last evaluated step | Last @32 | Numerical @32 | Last @64 | Numerical @64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FT15k | 0 | 167 | 0 | 166 | 238 | 167 | 236 |
| 2% | 100 | 172 | 1000 | 152 | 206 | 165 | 231 |
| 10% | 100 | 173 | 1000 | 119 | 147 | 155 | 201 |
| 25% | 200 | 173 | 500 | 113 | 135 | 141 | 183 |

Counts out of 256. The 10% and 25% peaks both gained six net solves.
Later, the share producing a number under the restricted evaluator fell.
The previous sampler selected only drafts with a number. This may contribute
to the drop, but the data cannot identify the cause. Histories through the
recorded steps include 321/343, 1435/1547 and 1972/2124 accepted revisions,
respectively, and USD 0.884 estimated usage in total. Unfinished API calls
at cancellation may be absent.

## Revision with presampled passes · 14 December 2026

RCP gsm-all-20261214-114505. Source archive SHA-256
790e2929efb150fb6591035360161b160d5c0f9b5439bde1326e10edec0bd979.
Verified the starting FT15k EMA, copied the corrected data, then removed
741 questions that were outside all previous planned revision draws and
the 200-example editor pilot. The restricted train pool has 6,476 unique
questions. The fixed 256 dev questions are unchanged. Reserve the additional
741 for confirmation and leave the official 1,319 test questions for later.
Data manifest and logs live in /home/baiges/topoformer-experiments/gsm-all-20261214-114505.
The matching Scratch folder holds checkpoints, private teacher logs and
data including gsm8k_confirm.jsonl. Keep the original gsm-revision-20261213-234045
private environment while these jobs run.

| RCP name | Ordinary | Revisions at 32 / 64 | Estimated API limit |
|---|---:|---:|---:|
| topoformer-gall-05-20261214-114505 | 475 | 19 / 6 | $0.34 |
| topoformer-gall-10-20261214-114505 | 450 | 38 / 12 | $0.66 |
| topoformer-gall-25-20261214-114505 | 375 | 94 / 31 | $1.90 |

One A100-40GB per arm. Start from FT15k. Seed 433, 500 updates, peak LR
3e-6, warmup 100, cosine decay, gradient clipping at 1, batch 64, microbatch
16, T=1. Check accuracy with live weights at step 3 and every 25 steps.
Evaluate EMA every 50 updates at 32 and 64 passes, including the starting point.
Select by 64-pass accuracy, keeping earlier checkpoints for ties.

Sample one pass uniformly from the latter half before generating, independently
per example. Train the next pass to preserve a correct draft or predict a verified
Luna medium repair. Numeric errors keep the previous local edit filters. A draft
without a number is sent as a complete string and can be rebuilt without an AST
or a 24-edit limit. Require a verified calculation, a target that fits and
round-trips, and reject numeric constants equal to the target in these rebuilt
programs. This last check can also reject legitimate uses of the same number.
Save separate counts for missing numbers and accepted repairs. The verifier
checks numerical agreement on one instance, not general program equivalence.
Multiple protocol changes make comparisons with the previous run exploratory.

### Startup check · 14 December

All three initial evaluations reproduced FT15k on dev (166/256 at 32 passes,
167/256 at 64). The first shared batch preserved 47 correct drafts and accepted
17 repairs, including both drafts with no numeric output.

| Revision rate | Update reached | Revision batches | Accepted / wrong | Accepted / no number |
|---|---:|---:|---:|---:|
| 5% | 50 | 3 | 65/71 | 14/17 |
| 10% | 32 | 5 | 119/126 | 24/27 |
| 25% | 16 | 6 | 129/135 | 28/31 |

The last column is a subset of the preceding one. Batches can overlap across
runs. These counts measure the availability of verified training targets.
Evaluate the trained models separately on held-out questions.

## GSM8K held-out comparison · 14 December 2026

All three arms completed 500 updates without a skipped batch. Estimated total
teacher cost was $1.2204. The checkpoints below were frozen using only dev@64.

| Revision rate | Selected update | Dev correct at 64 | Final update correct at 64 |
|---|---:|---:|---:|
| Base FT15k | 0 | 167/256 | — |
| 5% | 450 | 173/256 | 171/256 |
| 10% | 200 | 175/256 | 170/256 |
| 25% | 250 | 172/256 | 168/256 |

Protocol fixed before collecting results. Rank by number correct on 741
reserved GSM8K training questions, breaking ties in favor of fewer revisions.
Only the selected arm and FT15k enter the 1,319-question test comparison.
The three selection comparisons are exploratory. The primary test is
two-sided exact McNemar at 0.05. Estimate the difference in accuracy with
100,000 paired percentile bootstrap draws over questions, seed 433.
Uncertainty is conditional on this training seed and initial sampling noise.
Earlier experiments evaluated other models on this public test set.

Use EMA weights, 64 passes, T=1, final argmax, shared CUDA noise seeded at
733 + batch start, batch size 16 and the same restricted arithmetic checker
as development. An unsupported or invalid program counts as wrong. These
are scores on the official split under our protocol. The lab's Python
execution grader accepts a wider range of programs.

RCP jobs use topoformer-gall-confirm-14v1-{0,1,2} and topoformer-gall-test-14v2-{0,1,2}.
Each shard takes every third batch across all models, preserving order and
batch boundaries. Outputs on RCP are under heldout-14v1 (confirmation) and heldout-14v2 (test) in the training home.
The first test launch stopped before inference because staging excluded the
test file. The second reads the original using the derived_from manifest.

| Confirmation | Correct | Accuracy | Gains / losses | Difference in pp (95% CI) |
|---|---:|---:|---:|---:|
| Base | 487 | 65.72% | — | — |
| 5% | 478 | 64.51% | 36 / 45 | −1.21 [−3.64, +1.21] |
| 10% | 494 | 66.67% | 33 / 26 | +0.94 [−1.08, +2.97] |
| 25% | 487 | 65.72% | 31 / 31 | 0.00 [−2.02, +2.02] |

The 10% arm at update 200 was selected before test inference. All 741
confirmation questions were unique and disjoint from dev and the revision pool
after case and whitespace normalization.

### Test result

The 10% checkpoint solved 744/1,319 (56.41%) compared with 738/1,319
(55.95%) for FT15k. The paired difference was +0.45 percentage points
(95% CI −0.99 to +1.90, exact two-sided McNemar p = 0.6063). The observed
gain is inconclusive. The experiment cannot establish equivalence either.

| FT15k outcome / 10% outcome | Correct | Wrong number | No accepted number |
|---|---:|---:|---:|
| Correct | 694 | 27 | 17 |
| Wrong number | 35 | 449 | 15 |
| No accepted number | 15 | 5 | 62 |

The candidate gained 50 and lost 44. Where both produced accepted numbers
the net was +8. Changes involving no accepted number contributed −2.
The total count without an accepted number rose from 82 to 94. A separate
grader would be needed to distinguish unsupported syntax from failed programs.
Checkpoints matched confirmation SHA-256 hashes. All 1,319 indices were
paired once. Test prompts were unique and disjoint from revision training,
development and confirmation after text normalization. The file hash matched
the original OpenAI GSM8K snapshot. An independent binomial test and direct
paired row resampling (50,000 draws, seed 999) reproduced the reported
p-value and interval endpoints. All six evaluation shards succeeded.

[Confirmation](results/gsm_confirm_summary.csv) · [Confirmation pairs](results/gsm_confirm_paired.csv)
· [Test](results/gsm_test_summary.csv) · [Test pairs](results/gsm_test_paired.csv)

## Fixed-budget replication · 14 December 2026

The original test is already observed. Keep the restricted scores above.
Regrade the stored predictions with the lab's grader behind an AST allowlist
and time limits. The filter can reject unsupported constructs. On confirmation,
FT15k gets 499, 5% gets 492, 10% gets 509 and 25% gets 504 of 741.
The test comparison becomes 764 vs 772 of 1,319, with 47 gains, 39 losses,
+0.61 pp [−0.76, +1.97], exact two-sided p=0.451. This is a sensitivity check.

### Plan before reading replication outcomes

Evaluate the same FT15k and 10% EMA checkpoints on three A100s. RCP jobs
topoformer-gsm-budget14v3-{0,1,2}. Compute one 64-pass sample and four
16-pass samples from independent initial noise per model. Share all seeds
between checkpoints and reuse the first seed across budgets. Score under
the lab's numerical semantics, with resource and syntax limits. The 64-pass
and 4 × 16-pass conditions have equal network evaluation counts. The latter
requires extra decoding, arithmetic checking and selection.

Use the old 256 + 741 as training questions for a pairwise logistic ranker,
one fit per checkpoint. Inputs are program confidence, response length, late
token changes and agreement between numeric guesses. Skip candidates that
produce no number. Never give the ranker a correct answer or problem ID at
inference. Fit before opening replication outcomes. Also report simple voting
(ties go to the first valid attempt) as a descriptive control.

Reconstruct the union of all questions sampled for revision through the three
selected checkpoints using recorded update numbers and seeds. Reserve all
3,154 unused questions from the 6,476 training pool. This is an internal
replication on the training partition. Later discarded checkpoints may have
seen these questions. The official test remains the original evaluation.
Use exact paired McNemar with Holm correction across three two-sided contrasts
at family level 0.05. Use unadjusted paired 95% bootstrap intervals.

1. 10% vs FT15k with one 64-pass sample each.
2. 10% with ranked 4 × 16 vs FT15k with one 64-pass sample.
3. 10% vs FT15k with separately fitted selectors, both at 4 × 16.

### Amendment before opening the new 3,154 outcomes

The FT15k selector fit data showed an upper bound of 673/997 with any
of the four short attempts, vs 676/997 for the long attempt. Add a
separate inference rule designed to preserve the long attempt. On the
same 64-pass trajectory, use the latest executable numeric program,
falling back from 64 down to 1 only on failed execution. Always keep
a numeric final answer, even when incorrect. No gold at inference.
This uses additional decoding and arithmetic checks, with no additional
backbone passes if intermediate argmax IDs are cached online. Our audit
replays missing trajectories because they were not cached. Use the same
lab-compatible checker throughout and require final replay equality.

Before inspecting replication results, expand Holm correction to all SIX
contrasts. Add FT15k with fallback vs FT15k, 10% with fallback vs 10%, and
10% with fallback vs FT15k with fallback. Apply the same rule on the
previously inspected test as an explicitly exploratory analysis only.

### Results of the fixed-budget replication

All three generation jobs and both replay jobs completed. The full experiment
used 4,151 questions × two checkpoints × five trajectories, with no teacher
at evaluation. The rankers were frozen on the 997 development questions.
Only 72 base and 35 revised questions supplied a correct and an incorrect
numeric candidate for supervised ranking. They yielded 200 and 105 pairs.

| Inference on 3,154 held-out training questions | FT15k | 10% at step 200 |
|---|---:|---:|
| One 64-pass answer | 2,022 (64.11%) | 2,058 (65.25%) |
| Same, restricted checker for sensitivity | 1,943 (61.60%) | 1,977 (62.68%) |
| Latest numeric answer through pass 64 | 2,026 (64.24%) | 2,064 (65.44%) |
| One 16-pass answer, mean over four seeds | 57.94% | 54.78% |
| Four 16-pass attempts, majority vote | 1,936 (61.38%) | 1,831 (58.05%) |
| Four 16-pass attempts, learned selector | 1,942 (61.57%) | 1,838 (58.28%) |
| Any of four correct, oracle upper bound | 2,023 (64.14%) | 1,895 (60.08%) |

With a single long trajectory, 118 gains and 82 losses give +1.14 pp
[+0.25, +2.03], exact p=0.0131, Holm p=0.0394. The same direction holds
with identical fallback rules (+1.20 pp, adjusted p=0.0322). Fallback alone
rescued four and six answers, respectively (adjusted p=0.125 and 0.0625).
All 195 nonnumeric replication cases reproduced the exact final code.
On the earlier public test, 3 of 74 nonnumeric replays differed and retained
their original failure. Exploratory recovery was two and four cases.

At 16 passes, executable numerical coverage falls from 88.92% to 80.37%.
Four short attempts produce no number at all on 171 vs 422 questions.
The learned selector on the revised checkpoint trails its base counterpart
by 3.30 pp (adjusted p<0.001). Even a perfect selector cannot recover
enough answers to beat the single long trajectory. An exploratory difference
in treatment effects between 64 and 16 passes is +4.30 pp [+3.09, +5.53],
resampling questions with all seeds together. These are separate time
grids. This comparison does not track pass 16 of a 64-pass trajectory.

The original 1,319-test comparison remains inconclusive. This internal
replication estimates variation across questions at a single training seed.
Question hashes matched the reconstructed training order and each recorded
protocol. Of the 3,154, 1,898 were excluded even through update 500 of all
three arms (1,212 vs 1,238 correct). The other 1,256 were encountered only
after the selected checkpoints (810 vs 820). This sensitivity check is
descriptive. Earlier pilot exposure and original pretraining cannot be ruled
out. Further ordinary training and teacher revisions are bundled in the
treatment, so their separate effects are unidentified.

[All six contrasts](results/gsm_replication.csv) · [Per-question results](results/gsm_replication_pairs.csv)
· [Coverage](results/gsm_budget_breakdown.csv) · [Budget interaction](results/gsm_budget_interaction.csv)
· [Frozen selector weights](results/gsm_ranker.json)

## Longer GSM8K inference · 14 December 2026

Two RCP jobs, topoformer-gsm-long14v4-base and topoformer-gsm-long14v4-10.
One A100 per checkpoint. Fixed FT15k and 10% EMA update 200. Use only
the 1,319 official test questions. Regrade the stored 64-pass programs and
generate separate full linear grids at 128 and 256 with the same priors
(CUDA seed 733 + batch offset, batch 16), T=1 and final argmax.
The lab-compatible grader, AST filter and resource limits stay the same.
No training or teacher calls. These follow-up analyses are exploratory
because this test split was inspected previously.

Report both new budgets, with paired two-sided exact McNemar tests between
models and Holm adjustment across the two new comparisons. Report changes
from 64 and changes in the advantage over FT15k using paired bootstrap
intervals, resampling all outcomes together at question level (100,000
draws, seed 433). Intervals are pointwise. No selection by test accuracy.

## Final report and checkpoint export · 14 December 2026

LAW_POST_TRAINING_RESULTS.md contains the compact English contribution. MODELS.md documents
the two exported checkpoints. Semantic was chosen by Maze validation (889/1,000
at 16 passes), rather than its test position relative to Nearest. Mathematics
uses the confirmation-selected 10% EMA at update 200. Checksums and CPU loading
were verified for both. The export directory is
/home/baiges/topoformer-experiments/law-selected-models-20261214.
No Hugging Face upload, permission changes or local weight download was made.
Sudoku numbers were checked against Jacobo’s official/180 summaries in
train_law/manifests/runs/sudoku-carry-eval-4090-EhWWaH/36199347/summary.json
and sudoku-75-25-report-eval-20261211/{published,36142574}/summary.json.

## Final presentation and paper check · 14 December 2026

LAW_POST_TRAINING_RESULTS.md now organizes the contribution around supervision of the
model's generated states. Main-text names describe the objectives directly.
Stored-path supervision maps to reference, closest valid-path supervision
to nearest, and all-valid-path probability to semantic. The report focuses
on 16 and 128 Maze passes and the selected Sudoku and GSM8K variants.
Official GSM8K results and internal-set provenance remain explicit.

Checked https://arxiv.org/html/2610.30068v1, sections 4.3 and D.3 and Table 10.
At T=1 and 64 NFE, the paper reports 57.4% for the 15k two-pass checkpoint
and 39.9% at 50k. The paper states a peak at 15k–20k for M=2, but no
corresponding decrease for M=4. This supports the choice of a strong early
checkpoint, not an objective-wide maximum or a guarantee that conventional
continuation cannot improve. Table 10 puts FT15k ahead of the listed methods
at 64 NFE. No global or current state-of-the-art claim is made. Our paired
scores use our actual starting weights and evaluator. The paper scores are
background context rather than a numerical baseline for our comparisons.

## GSM8K Hugging Face upload

User authorized attempting the upload and restored RCP access. Main write
returns 403, but creating and updating our own pull request succeeds.
PR https://huggingface.co/jromerodiaz/law-epfl-unibas/discussions/1 is open.
Revision refs/pr/1, verified commit
821714c0ab746c4b5731af4aeab10f662ddfc76e.
The addition contains gsm8k/model.ckpt (671,748,382 bytes), tokenizer.json,
config.yaml, README.md, model_info.json and SHA256SUMS, plus an additive
root README link. The checkpoint LFS SHA-256 matches the private export.
The tokenizer and all small payload files were downloaded and SHA-256 checked.
The tokenizer is stored as a Git file rather than LFS; the initial post-commit
verification assumed LFS for it and was corrected without a second upload.
Main and both original Sudoku/Maze checkpoint hashes are unchanged.
The RCP transfer needed a verified tail resume after kubectl truncated the
initial stream. Only the fully hash-verified checkpoint was uploaded.
The temporary local checkpoint copy was removed after remote verification.

## Direct inference check of the uploaded Sudoku

Checkpoint f29202f864b5343d4543c14bbbebba8862cb19fc6ef66c32c75930930f6d2ac1
from jromerodiaz/law-epfl-unibas at 7545b957b675c5fcdf4b256015536513ccb630a4.
Evaluated EMA with the lab Sudoku evaluator, T=1, ancestral decoding, seed 1,
batch 32. Used the first 2,000 stored hard-puzzle cases from the dynamics
experiment because the original 2,000 validation cache was unavailable.
This is not a reproduction on Jacobo's original validation set.
Results are 1,851/2,000 at 16 passes and 1,862/2,000 at 180.
The checkpoint and transfer were SHA-256 verified. Several initial attempts
stopped on missing training metadata in the trimmed base checkpoint, then on
a difference between Maze and Sudoku record formats. CPU strict loading of
the base was verified, but the final requested run evaluated the uploaded
checkpoint only. No weights or sampling settings were changed.
The GPU job topoformer-hf-sudoku-eval14f completed all outputs. The temporary
local download was removed after evaluation.

### Matched Sudoku baseline requested afterwards

Job topoformer-hf-sudoku-base14 reused base16 and evaluated base180.
Verified tensor equality of all original backbone and EMA weights against
the metadata-compatible wrapper before loading. Model outputs were scored
by the same lab evaluator with identical seed, data order, sampler and batch.
All 2,000 ground-truth strings matched the uploaded-model evaluation exactly.
Base counts are 1,884/2,000 at 16 and 1,900/2,000 at 180. The uploaded
checkpoint gets 1,851 and 1,862, respectively. Results and paired outcomes
are in results/hf_sudoku_comparison.csv and results/hf_sudoku_paired.csv.
