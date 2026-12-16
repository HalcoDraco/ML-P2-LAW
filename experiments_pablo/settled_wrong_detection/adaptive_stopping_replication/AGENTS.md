# Adaptive stopping with the team's checkpoints

Read [the parent study instructions](../AGENTS.md), [Pablo's notes and cluster rules](../../AGENTS.md) and the [sciCORE procedure](../../../AGENT_DOCUMENTATION.md#10-scicore-the-a100-cluster-of-the-university-of-basel). Pablo approved the 2026-12-15 overnight run and its verification on A100s and CPUs. Keep the parent study's reports and data intact.

## Reports

All three reports finished on 2026-12-15. The final audit (Slurm job 36682366) passed at 05:06 CET. [Verification](data/verified.json) · [Allocation and cost ledger](data/accounting.json)

Open [models_report.ipynb](models_report.ipynb), [reset_policies.ipynb](reset_policies.ipynb) and [settled_detection.ipynb](settled_detection.ipynb). Templates have no outputs. The reporting jobs rebuild each notebook from the corresponding parent notebook, run the same views in a fresh kernel and publish it atomically after checking the outputs. The results paragraphs come from [summaries.py](summaries.py). Rerun [reports.py](reports.py) to refresh both the prose and the plots.

Use A for training, cross-validation and cutoff selection and B for evaluation throughout. Per split, Sudoku has 1,000 problems over 11 settings, Maze 500 over 11 and GSM8K 128 over 5. This gives 17,140 runs on each split. The optional heads report also needs stage 16's comparison, the separate signal-selection results and the keep-answer cutoffs. The optional per-slot report needs the earlier per-slot versions, losses and comparisons. Those extra experiments are outside this replication.

## Paper

[Adaptive stopping](paper/main.pdf) follows the original paper's layout and uses the new reports. [build_assets.py](paper/build_assets.py) regenerates the figures and tables from the executed notebooks and [the exported figure data](paper/figures/data.json). Run the command in [main.tex](paper/main.tex) from the repo root and add `--export` to refresh the figure data on sciCORE. Table A3 gives the B+s log-loss fit with weight decay. Dashes mark the exploratory variants without new measurements.

Build the PDF from `paper/main.tex` with LaTeX Workshop or pdfLaTeX. The sciCORE build uses New TX and CM-Super in the repo cache, with `TEXMFHOME`, `TEXMFCONFIG` and `TEXMFVAR` pointing to `.cache/law-paper/texmf`, `.cache/law-paper/config` and `.cache/law-paper/var` respectively.

## Checkpoints and isolation

The three registered models come from the team's `jromerodiaz/law-epfl-unibas` repository at revision `073ec30926fcc7e8460ac55c7e5d06bececd7f6c`. Use `scripts/download.sh <model>` to check the files under `checkpoints/law-epfl-unibas/` and download any that are missing. Audit each new checkpoint before loading it. [check_models.py](check_models.py) checks the architecture, state and EMA tensors against the old model, the shared sampling script and settings, and the loaded parameters against the saved EMA. [compatibility.json](data/compatibility.json) records the provenance and SHA-256 digests. The archived recording metadata includes the original submodule path. Replay checks compare the pinned repository, revision and file path.

| Task | New registry name | Parent model | Checkpoint under law-epfl-unibas |
|---|---|---|---|
| Sudoku | sudoku-persistent-8-injection | sudoku-hard | sudoku-persistent-8-with-injection/86-16327.ckpt |
| Maze | maze-persistent-8 | maze-hard | maze-persistent-8/21052-84211.ckpt |
| GSM8K | gsm8k-correction | gsm8k-ft50k | gsm8k/model.ckpt |

GSM8K continues the FT15k EMA with supervised program correction. Its compact export omits the usual Lightning training metadata. [law_compact.py](../../../shims/law_compact.py) loads its state strictly and uses the same EMA evaluation path. The CPU check compares the tokenizer with the supplied tokenizer and all 130 EMA parameter tensors with the team's native loader. We keep the parent experiment's full temperature and pass grid.

Run from the repo root. Source `scripts/scicore/env.sh` in every shell. In a fresh Python process import [setup_study.py](setup_study.py) before any analysis modules, since paths and splits are bound on import. The raw files, fits, logs and manifests live under the ignored `adaptive_stopping_replication/data/`. The original study supplies the problem split and code. Its metadata, where available, is used only to check the original inputs and clock.

If an existing checkout still has replication outputs under `alternative_training_new_checkpoints/data/`, move that data directory here. [dashboard.py](dashboard.py) refreshes the recording links with targets relative to the new directory.

## Dependency order

1. Stage 3, first recordings. Collect the 32 training recordings with sampled hidden states. Stage 11, per-slot models. Recompute five stratified folds and train B+s with log-loss, choosing weight decay from 0.0001, 0.1, 1 and 10 with up to 48 epochs. Fit five held-out models and one full model per task.
2. Stage 12, recordings. Replay the 32 first recordings with the new bundle, verifying trajectory hashes and pooled vectors. Record the other 164 directly. In parallel collect five fresh runs for each of the 34,280 originals. Every B run gets all five fresh starts from the frontier queue. No earlier partial selection is required. A uses seeds $500+k$ through $900+k$ at intervals of 100, B uses $1100+k$ through $1500+k$, for chunk $k$. Verify identities, shapes, decodes, inputs, EMA provenance and distinct starts. The dashboard indexes 196 originals and 980 fresh recordings under [data/dashboard](data/dashboard/index.html), independently of the repository dashboard.
3. Stage 13, model complexity. Cross-validate the 80 configurations per task. For Sudoku only, split the full-vector grid by fold, head and regularization strength, keeping both losses together for warm starts. Reuse exactly the float64 chunks the parent estimator builds. Stage 14, refits. Refit all configurations on A. Use one numerical thread per worker with the CPU settings in [job.sh](job.sh) for both the initial fits and the fold replays.
4. Stage 15, cutoffs. Freeze the per-action cutoffs on A for the grid and the independent replay check. Stage 16, test scores. Save all configurations on B. Settled detection chooses its own heads by cross-validated area on A from the saved scores and uses their stage 14 refits. It archives the 15 transformed signal scores on A so the exact cutoff comparisons reproduce across CPUs.
5. Reset policies. Refit the chosen heads on the other four folds to score fresh A runs and compare the predictions on the original fold with stage 13. Score fresh B runs with stage 14. Search the original grid on A, check the per-action replay, and evaluate the frontier and most accurate choices on B. These choices also feed the decisions report.
6. Each report runs as soon as its inputs are complete. [audit.py](audit.py) writes [verified.json](data/verified.json) only after all three pass. [status.py](status.py) records job states, node assignments, time and cost in [accounting.json](data/accounting.json) after the run, including failed attempts and tests.

## Operation

```bash
source scripts/scicore/env.sh
n=experiments_pablo/settled_wrong_detection/adaptive_stopping_replication
.venv/bin/python "$n/status.py"
tail -n 12 "$n/data/queue.log"
squeue -u "$USER" -o "%i %j %T %M %S %R"
```

Job IDs, arguments and dependencies are in `data/jobs.jsonl`. Slurm logs are under `.cache/slurm/law-new-*.out`. Use `sbatch` with [job.sh](job.sh) from the root, passing the module name without the package, e.g. `reports models_report`. [submit.py](submit.py) with `all` schedules a fresh approved run or continues a partial submission. It skips names already in the manifest. The production graph uses `afterok`, with an `afterany` accounting job. Historical failed checks are listed separately from production. Keep the same CPU settings for reporting. Tests use [tests.sh](tests.sh) in a CPU allocation.

Workers claim a recording before launching the recorder. A failed attempt is moved aside and retried up to twice. On interruption, inspect the failed worker and its claims before restarting anything. Reuse verified recordings and the signed, completed fit parts. Never release a claim while its job is running. A failed dependency cancels dependent jobs, so check the manifest and allocation states before resubmitting any affected branch. Keep all work inside this checkout and leave commits to Pablo.
