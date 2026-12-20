# Adaptive stopping with the Sudoku checkpoint without carry injection

Read [the first replication](../adaptive_stopping_replication/AGENTS.md) first: this study repeats it with one change. Also read [the parent study instructions](../AGENTS.md), [Pablo's notes and cluster rules](../../AGENTS.md) and the [sciCORE procedure](../../../AGENT_DOCUMENTATION.md#10-scicore-the-a100-cluster-of-the-university-of-basel). Keep the parent study's and the first replication's reports and data intact.

## What changes

Pablo asked on 2026-12-20 to replicate the adaptive stopping replication with another Sudoku checkpoint and to launch all the jobs. Only Sudoku's model changes:

| Task | Registry name | Checkpoint under `jromerodiaz/law-epfl-unibas` | Revision | Recorded here |
|---|---|---|---|---|
| Sudoku | `sudoku-persistent-8-without-injection` | `sudoku-persistent-8-without-injection/86-16327.ckpt` | `e71a4c6bd020` | yes, all of it |
| Maze | `maze-persistent-8` | `maze-persistent-8/21052-84211.ckpt` | `073ec30926fc` | no: reused |
| GSM8K | `gsm8k-correction` | `gsm8k/model.ckpt` | `073ec30926fc` | no: reused |

The new checkpoint's SHA-256 is `f311c1b4…083c0`, checked by `scripts/download.sh`. Its pickle audit lists 16 globals, all from expected modules. Its training config differs from the with-injection checkpoint's (`sudoku-persistent-8-injection`, the first replication's) only in `algo.hybrid_inject` (False here) and the W&B run name. Both were trained from scratch for 16,327 updates with seed 1, in sciCORE jobs 36327396 (this one) and 36327397. The state layout matches, and the weights differ.

**Maze and GSM8K are reused, not recorded again.** Their checkpoints, settings, seeds and per-slot bundles are the first replication's, so new recordings would repeat the same A100 work. [reuse.py](reuse.py) hard-links their five recording trees from `../adaptive_stopping_replication/data/`: first recordings, stage 12's recordings and replays, one reset of A and the frontier's fresh runs, 7,254 files in all. It copies their two per-slot bundles into `data/p2/route_b_models_reused/` and writes `data/reused.json` (source, file counts, bundle and checkpoint hashes, folds). No step rewrites a finished recording: workers skip recordings whose status is done, and every stage writes its outputs atomically elsewhere. A new file in a reused folder would not reach the first replication's folder, but an in-place rewrite of a linked file would. [slots.py](slots.py) trains the per-slot model for Sudoku only, into `data/p2/route_b_models_trained/`. It merges that model with the reused bundles into `data/p2/route_b_models/`, which the recorder reads. It also checks that Maze's and GSM8K's folds and bundle hashes equal the first replication's. Every CPU stage runs again for all three tasks: fits, cutoffs, scores, reports, audit and dashboard. So Maze's and GSM8K's results should reproduce the first replication's.

Everything else is the first replication's code with paths changed. The job prefix is `law-noinj-`, and the logs are `.cache/slurm/law-noinj-*.out`. A test job, [tests.sh](tests.sh), gates the rest. Since only Sudoku records, the A100 arrays are smaller: 2, 4 and 8 tasks for the first recordings, stage 12 and the fresh runs, against 8, 12 and 20. `test_replication.test_merge` checks the bundle merge against the first replication's own folder.

## Launch (2026-12-20)

Run from the repo root after sourcing `scripts/scicore/env.sh`:

```bash
n=experiments_pablo.settled_wrong_detection.adaptive_stopping_replication_without_injection
.venv/bin/python -m $n.reuse        # done 2026-12-20 on the login node, 26 s
.venv/bin/python experiments_pablo/settled_wrong_detection/adaptive_stopping_replication_without_injection/submit.py all
```

Before submission, a dry run on the login node found these recordings not done: Sudoku 11 of 32 first recordings, 88 of 196 for stage 12 and 440 of 980 fresh ones. Every Maze and GSM8K recording was done.

**Estimate:** about 4.7 A100-h, all Sudoku recordings and its per-slot fit, from the first replication's queue log at three recordings per GPU. Add about 75 CPU-h on the GPU jobs and about 150 CPU-h of CPU jobs. That is about CHF 1.4 at internal rates, against CHF 3.53 for the first replication.

**First submission failed (2026-12-20).** Jobs `37142164`–`37142198` stopped at the first recordings. The recorder crashed while writing `meta.json`, because a direct download's checkpoint source has no `submodule` key. The fix is in `scripts/record_trajectories.py`. The partial recordings and their claims were deleted, the failed rows were renamed `<name>-attempt1` in `data/jobs.jsonl`, and the graph was resubmitted as `37142734`–`37142771`. The tests and checkpoint check had passed and were not repeated.

## Reports

**Finished on 2026-12-20.** All 33 resubmitted jobs completed, and the audit passed. The reporting jobs wrote [models_report.ipynb](models_report.ipynb), [reset_policies.ipynb](reset_policies.ipynb) and [settled_detection.ipynb](settled_detection.ipynb) from the parent notebooks, as in the first replication. [audit.py](audit.py) wrote `data/verified.json`, and ledger job `37142771` wrote `data/accounting.json`. The study used 4.392 A100-h and 237.654 CPU-h, CHF 1.354 including the failed first attempt.

**Maze and GSM8K reproduce the first replication.** Every stage-16 score array is identical. Only the signature, fold and threshold hashes differ, because those files also cover the new Sudoku folds. Their tables in the reports and the paper are byte-identical too.

**Results on B, Sudoku without carry injection** (with carry injection in parentheses):
- Full-run accuracy is 93.59% (95.75%). Paired by puzzle, the difference is −2.16 points, 95% interval [−3.26, −1.02], and it is lower at all 11 settings.
- Settled detection: at the 100% target, Chain saves 91.5% of the passes and keeps 100.00% of the accuracy (94.0%, 100.00%). Its area above 95% is 97.28 (97.64). Its lead over one signal across settings is +1.70 [+1.04, +2.61].
- Resets: every policy beats the full run, by +0.27 to +0.31 points with one reset and up to +0.79 with five, all resolved. They use 10–20% of the passes (+0.25 to +0.54 with 7–11%). The best accuracy is 94.38% (96.29%). The runs reset are 94–96% doomed (87–92%).

[compare.py](compare.py) writes [COMPARISON_SUMMARY.md](COMPARISON_SUMMARY.md) and `data/comparison.json`, which compare the original checkpoints, the first replication and this one. Each replication is read in its own process, and the paired Sudoku comparison is included.

## Paper

[Adaptive stopping](paper/main.pdf) is the first replication's paper rebuilt with this study's data: 3 pages of main text and 5 of appendix, with every figure and table on the same page. On 2026-12-20, `build_assets --export` took 92 s on the login CPU, and pdfLaTeX ran twice with the repo-cache `TEXMF*` folders of the [first replication's Paper section](../adaptive_stopping_replication/AGENTS.md#paper). There is no latexmk on sciCORE. The generated tables differ from the first replication's only in their Sudoku rows.

The text's hand-written numbers were recomputed for Sudoku. Each method first reproduced the first replication's printed value:
- Section 5 shares, from `correct_argmax` in `data/p2/recordings/<model>/B*`.
- Lower targets cut the passes taken by up to 73%, against about two thirds.
- Chain against one signal across settings.
- Section 6 results, cheaper cutoffs and the share of reset runs that are doomed.
- Appendix: stage 13's chosen options and overfitting (`data/p2/stage13/*/cv.json`), and the per-slot AUPRC of 0.549 (`data/p2/route_b_models/training.json`).
- Appendix notes: the cheaper cutoffs (`reset_policies.ipynb`'s `frontier_table('full')`), done outside its case (`models_report.first_flags`), and the macro scores (`models_report.ipynb`).

Section 4 now says the runs use the team's checkpoints, with Sudoku's trained without carry injection; the first replication's paper still says "the lab's checkpoints". The appendix names `sudoku-persistent-8-without-injection`.

## Operation

```bash
source scripts/scicore/env.sh
n=experiments_pablo/settled_wrong_detection/adaptive_stopping_replication_without_injection
.venv/bin/python "$n/status.py"
tail -n 12 "$n/data/queue.log"
squeue -u "$USER" -o "%i %j %T %M %S %R"
```

Job IDs, arguments and dependencies are in `data/jobs.jsonl`. Resume or repair exactly as in [the first replication's Operation section](../adaptive_stopping_replication/AGENTS.md#operation). `submit.py all` skips names already in the manifest. Never delete or rewrite anything under the reused trees, since their files are shared with the first replication.
