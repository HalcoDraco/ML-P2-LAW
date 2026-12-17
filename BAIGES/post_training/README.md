# LAW post-training

Team summaries: [GSM8K results and checkpoints](GSM8K_RESULTS.md) · [Maze results](MAZE_RESULTS.md).

[Compact final report section in English](LAW_POST_TRAINING_RESULTS.md) · [Two selected checkpoints and loading instructions](MODELS.md).

[Hugging Face checkpoint recommendations and matched Maze comparison](HUGGING_FACE_SELECTION.md) · [Proposed repository card](huggingface/README.md).

Run from the repository root with Python 3.11 or later. Each training command uses one
visible CUDA GPU. The scripts never submit jobs.
Use a separate output directory per configuration, preferably on scratch. RunAI should assign the GPU.
Use the lab environment for Maze (including Lightning, Hydra and the LAW dependencies).
For math use a private environment with the existing PyTorch/CUDA, the packages in
`BAIGES/interpretability/requirements-collection.txt` and `openai>=2,<3` for teacher updates. To load a private local `.env` beside `maths.py`, install `python-dotenv`. An existing OPENAI_API_KEY takes precedence.
Include `BAIGES/math_training`, `BAIGES/interpretability`, `train_law`, `github/law` and `shims`
when staging this code. No weights or credentials are bundled.

## Check locally

```bash
python -B BAIGES/post_training/test_post_training.py -v
python -B BAIGES/post_training/maze.py --output runs/maze --dry-run
python -B BAIGES/post_training/maths.py --data data --checkpoint base.ckpt --output runs/math --dry-run
```

These checks use PyTorch, NumPy, PyYAML and synthetic inputs. Dry runs print the plan only.
They do not check files, CUDA, cluster dependencies or API access. Use `--help` for all options.

## Maze

```bash
python -B BAIGES/post_training/maze.py \
  --output "$SCRATCH/maze-seed1" --cache "$SCRATCH/maze-data" \
  --checkpoint "$MAZE_CKPT" --variants reference nearest semantic
```

The command trains and evaluates the variants **sequentially**, each starting from
the same released Maze-Hard rho2 seed1 EMA. Use `--variants nearest` for a single arm.
The default is Jacobo's run 36143016, with W&B disabled and fewer checkpoints.
It uses 60,276 updates, batch 256, 1,884 warmup updates and a 25% on-policy
fraction. Keep the effective batch constant with e.g. `--batch 256 --microbatch 64`
on every arm if memory is limited. Adjust `--steps` and `--warmup` together for shorter runs.

The two-pass NELBO updates stay unchanged. Only the last-pass objective on
uniform-prior rollouts changes. All losses include the full answer board and exclude the prompt.

| Variant | Target for the on-policy update |
|---|---|
| reference | Cross-entropy against the stored solution |
| nearest | Cross-entropy against the shortest path with the fewest cell mismatches to the current argmax. Ties follow fixed predecessor order |
| semantic | Negative log probability of the set of all shortest-path boards, divided by the number of answer cells |

Two dynamic programs use the same shortest-path graph computed from the prompt.
Nearest maximizes the reduction in Hamming distance from marking open cells.
Semantic factors out the probability of the unmarked grid, then sums path/open
probability ratios over routes in log space. Neither solver runs during model inference.

Each arm gets `recipe.yaml`, Lightning checkpoints, official evaluation outputs at
4, 16 and 800 passes (override with `--eval-steps`) and `summary.csv`. Compare
`solved` (any valid shortest solution) against `exact` (the stored solution).
Repeat the command with `--resume` to reuse finished stages and the last rolling checkpoint.
Keep code, inputs and arguments unchanged.

## Mathematics

Use the corrected TinyGSM cohort from the earlier experiments. To build a **new**
one, run the following preparation once, outside the training jobs. It requires dataset
access, a SmolLM tokenizer and space for 262,144 train examples plus validation.

```bash
python -B BAIGES/math_training/prepare.py --home "$SCRATCH/law-inputs" \
  --scratch "$SCRATCH" --tokenizer "$TOKENIZER_JSON"
```

Set `DATA` to the prepared `data/` directory. For an existing cohort without
`gsm8k_train.jsonl`, pass `--gsm-train /path/to/gsm8k_train.jsonl`. Use only the
official GSM8K **train** split with question and answer fields. Use `--dev-file` for the
previous dedicated development set if available. Otherwise 256 normalized unique
questions are reserved with seed 433, independently of the training seed.
Both modes remove development questions before teacher requests. Never supply the test split.

```bash
# No API calls in the conventional control
python -B BAIGES/post_training/maths.py --data "$DATA" --checkpoint "$FT15K" \
  --output "$SCRATCH/math-control" --on-policy 0

# Paid requests. Inject OPENAI_API_KEY as a job secret only in this process.
python -B BAIGES/post_training/maths.py --data "$DATA" --checkpoint "$FT15K" \
  --output "$SCRATCH/math-minimal10" --on-policy 0.10 --steps 1000 \
  --batch 64 --microbatch 16 --nfe 32 64 --long-rate 0.25 --temperature 1 \
  --lr 3e-6 --eval-every 100 --model gpt-6-luna --editor minimal --effort medium --max-output-tokens 3072 \
  --dev-file "$DATA/gsm8k_dev.jsonl" --max-calls 3800 --max-usd 1.20 --concurrency 4 --retries 2
```

Omit `--dev-file` for a newly prepared cohort without a saved development split.
Launch additional configurations as separate jobs with distinct outputs. Choose a
positive per-run request limit before starting. This caps attempts including retries,
with a separate limit per job. For Luna, `--max-usd` estimates standard cost from returned usage at $0.10/$0.50 per million input/output tokens. This local guard cannot account for billed failures without reported usage. The default original editor sees the question and draft only.
The optional minimal editor in this example sends the question, worked training
solution and calculation body. It restores the original header and docstring.
Only transport failures are retried. Each wrong program gets one completed reply.
The minimal editor rejects new literals equal to the gold answer and restores
blank lines when the Python syntax tree is unchanged, the program fits, and
neither the edit distance nor the number of differing positions increases.
The two distances are logged for accepted repairs in the same order. The latter
compares re-encoded programs at fixed indices including unmatched trailing tokens.
Neither distance counts EOS or padding. The [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create)
uses `store=False`. Set `--effort omit` for models without reasoning controls.
Never put credentials in code, CLI flags or committed files.

- Ordinary updates use TinyGSM, the original one/two-pass mixture and NELBO,
  including distinct EOS and PAD. Revision slots form a fixed, nested subset of the schedule. All three arms share the early check at update 3.
- Revision updates sample fresh GSM8K training problems, keep the prompt fixed and
  sample a numeric draft from passes 1 through N−1. Among eligible passes, select
  rank 1 with probability 0.1, rank 2 with 0.5, and later ranks with 0.4
  distributed proportionally to log((j+1)/j). If a rank group is unavailable its
  probability goes to the last available rank. Repeated answers remain eligible.
  One detached state is retained per example. The long grid is used for approximately
  a quarter of the revision updates. Both grids use the native linear clock.
  The teacher repairs wrong drafts concurrently while the weights stay fixed.
- Numeric matches keep their own program. A repair must match the gold answer,
  use arithmetic, fit the canvas and pass a code-body similarity threshold (default 0.5).
  Both kinds of targets must round-trip exactly through SmolLM. Repairs may
  change at most 24 tokens by edit distance, including the copied question.
  This is a heuristic, not a proof of reasoning. The local interpreter handles only
  straight-line numeric Python. Unsupported drafts are skipped, with no arbitrary execution.
- Only pass m+1 gets gradients from the saved state at m. All weights are trainable.
  CE is averaged per program, including EOS, excluding prompt and padding.
  Empty revision batches skip the optimizer. There is no teacher at evaluation.
- Decoding follows the lab's GSM8K evaluation and removes special tokens across
  the whole response. Development uses EMA, greedy decoding and the same restricted grader. Its numbers
  are a diagnostic, not official GSM8K scores. Select by held-out accuracy at the longest validation grid (64). The 32-pass readout uses its own grid. Reserve the much longer 512-pass comparison for the eventual winner and the base. Check
  gains, losses, number of accepted repairs and gradient norms in `history.jsonl`.
  The base can remain `best.ckpt` if nothing improves. `final.ckpt` is the final EMA.

Use `--resume` with the same parameters to restore `last.pt`. The call cap can
increase. `teacher.jsonl` counts attempts and caches completed responses, including
rejected drafts. Keep it private and with its run. `protocol.json` records the
settings and input hashes. Preserve the same hardware, paths and code for a restart.

### Local editor pilot

The private input folder contains the fixed 200 training drafts and tokenizer.
Use `python -B BAIGES/post_training/pilot_minimal.py` to replay the saved medium
responses and training filters offline. The selective retry row discards already
logged retries that formatting would have avoided. To regenerate paid replies
for the strict single-attempt run, use `pilot_luna.py BAIGES/post_training/runs/luna-pilot --effort medium --minimal`
from the repository root with Python and the full script path. The pilot reuses
completed entries from its own journal. A changed prompt needs a fresh output folder.

Add `--quick-every 25` for a live-weight diagnostic after update 3 and
every 25 updates. It checks the first 64 dev questions at the shorter
budget against their initial outcomes with the same noise. Read
`dev_live` in history.jsonl for accuracy, baseline, numeric responses,
gains and losses. Only full EMA evaluations select the best checkpoint.

### Revision including incomplete programs

Use the mathematics command above with a new output path, replacing
`--editor minimal --steps 1000 --eval-every 100` with
`--editor all --steps 500 --eval-every 50 --quick-every 25`.
Set the revision percentage via `--on-policy`, with separate request and
cost limits per job. Supply the restricted training file if holding out an
extra confirmation set. The all editor sends the entire decoded string
for nonnumeric drafts to the API together with the question and worked
training reference. Use only the public arithmetic dataset.

This mode chooses the pass uniformly from floor(N/2) through N−1 before
inspecting any answers. Correct numeric drafts remain unchanged, incorrect
numeric drafts use the minimal editor. Nonnumeric inputs can receive full
reconstructions. They skip input AST similarity and edit cutoffs but retain
output verification, shortcut checks and tokenizer constraints. Compare
`nonnumeric_repaired` against `nonnumeric` in revision logs. The `wrong`
count in this mode includes nonnumeric drafts. Read `nonnumeric_reasons`
in validation logs to distinguish syntax, structure, missing returns and
runtime or unsupported constructs. No generated code is executed directly.

### Paired GSM8K evaluation

Use the same environment as training. ROOT contains data/, revision05/,
revision10/ and revision25/ and must retain the base path in protocol.json.
Run the following for each shard index 0, 1 and 2, saving stdout in separate
logs. Use a fresh output directory. The test command takes only the winner
from confirmation. A tie favors the smaller revision fraction.

```bash
cd BAIGES/post_training
python heldout.py "$ROOT" "$OUT" confirm "$SHARD" 3 base 05 10 25 > "confirm-$SHARD.log"
# Once all three logs are complete
python paired_gsm.py confirm confirm-{0,1,2}.log
# Repeat for all shards with WINNER set to the selected arm
python heldout.py "$ROOT" "$OUT" test "$SHARD" 3 base "$WINNER" > "test-$SHARD.log"
python paired_gsm.py test test-{0,1,2}.log --winner "$WINNER"
```

The paired CSV uses 1 for correct, 0 for a wrong number and X for a draft
without an accepted numeric result. Index is the zero-based position in
the corresponding input file. See RUN_NOTES.md for inference and statistics.

### Fixed-budget replication

See RUN_NOTES.md for the frozen models, partition and six statistical contrasts.
The scripts use the training environment on RCP, with code under BAIGES/post_training.
For each of three shards run `budget_eval.py ROOT ROOT/budget14v3 SHARD`.
Only the two selected checkpoints are loaded. The first 997 rows fit the
selector. The remaining 3,154 rows have never been used for a revision by any
selected checkpoint. Each attempt has its own linear grid and a deterministic
initial prior matched across models.

Run `replay_numeric.py HOME ROOT ARM` for base and 10 after collection.
HOME contains heldout-14v2. This replay reconstructs missing candidate
programs only for retrospective analysis. Online deployment can instead
save argmax token IDs while sampling. Retain the latest numeric result,
skipping failed evaluations. A numeric error cannot be fixed by this rule.

Use the resource-limited CPU worker `grade_budget.py HOME ROOT ARM STAGE`
from the repository root with BAIGES/post_training on PYTHONPATH.
Compress stdout as ARM-STAGE.gz for arms base and 10 and stages fit
and replicate. The separate commands with the last two arguments replaced
by audit or fallback give audit.gz and fallback.gz. These files stay private.
Use `budget_rank.py DATA fit` once, then `budget_rank.py DATA replicate`.
The saved ranker combines program length, mean and maximum negative log
probability of chosen tokens, the mean over the five least probable tokens,
the fraction changed in the last two passes, and numerical agreement.
All summaries exclude prompt, EOS and padding. A ranker compares numeric
answers only, with ties broken by attempt order. The any_correct column
is a retrospective upper bound requiring the gold label.
