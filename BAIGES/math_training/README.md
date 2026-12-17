# Mathematics: mixed LAW fine-tuning on RCP

**Status, 12 December:** the first two completed runs used **incorrect padding**
(EOS instead of the laboratory's distinct `[PAD]`). Their low accuracies are real
for those weights, but do **not** constitute a valid test of the intended training
recipe. Local preprocessing and checks have been corrected. The evaluator's
first-EOS truncation also differed from the lab's full-canvas decoding and is now
fixed. Short controlled continuations show that fixing PAD alone does not restore
accuracy. No definitive corrected full training has been launched. See `RUN_NOTES.md`.

Two full-model fine-tuning arms, each on one A100-40GB, implementing the **documented**
Jacobo mixture on the released mathematics model. His implementation is now
available in `train_law/` (commit `23fe026`); this is a separate adaptation, not
a bitwise reproduction of his Sudoku/Maze runs. The read-only lab code is reused for
the backbone, carry, EMA, sampler and DUO NELBO.

## Question and comparison

Does training on the model's own rollout states improve GSM8K execution accuracy?
Does adding correct and incorrect reference-token embeddings during training help?

| Arm | Conventional LAW updates | On-policy updates | Carry injection |
| --- | ---: | ---: | --- |
| `mixed` | 75% | 25% | None |
| `injected` | 75% | 25% | Reference / alternative tokens |

Both initialize from the **same released FT15k LAW EMA**, reset AdamW/EMA update counters,
and share the seed, training order, branch/depth draws and priors. They train all
168M parameters, not the earlier small adapters. The original model is evaluated
as a baseline. A gain over it alone cannot isolate mixture effects from additional
training; a conventional-only continuation would be the next control.

## Data and supervision

* Train: 262,144 unique TinyGSM questions; validation: 2,048 question-disjoint
  examples. The streamed cohort is fixed and its dataset revisions and file hashes
  are recorded. Hash splitting prevents repeated questions crossing the split.
* Exclude normalized exact question matches with GSM8K train/test. This does not
  establish absence of paraphrase contamination, or of exposure during the released
  checkpoint's original training.
* Input: BOS, question, the lab YAML's **literal `\n` separator**, reference Python,
  EOS; filter examples over 512 tokens. The lab adds a distinct `[PAD]` token
  (ID 49152); BOS/EOS have ID 0. The corrected preparation uses `[PAD]` for padding.
  Prompt positions remain clean; answer, EOS and padding are supervised as in the
  released TinyGSM fine-tuning script.
* GSM8K test: all 1,319 questions, only for evaluation after training and checkpoint
  selection. No test answer enters a model input or gradient.

Conventional LAW uses its 10% one-pass / 90% two-pass denoising objective, time gap
1/512 and the exact DUO NELBO function extracted from the staged upstream AST.
On-policy updates start with uniform random response tokens and sample depth
`M`: 10% one pass, 50% two passes, 40% over 3–32 with mass proportional to
`log((M+1)/M)`. They take a prefix of a fixed 32-point linear time grid 1→0.
Only the final pass gets CE supervision. Earlier predictions have stop-gradient,
while the vocabulary embedding dependency is retained, as in the lab implementation.
The two objectives are logged separately; their raw loss values are not comparable.

The carry temperature is drawn per example, equally between uniform [1/3,1] and
[1,3], and reused across that example's passes. The loss is untempered. This uses
the mathematics model's original rho=3, rather than the structured models' rho=2.
The upstream BF16 log probabilities are cast to FP32 before the NELBO arithmetic.

For `injected`, choose one carry transition when M>1 (also the conventional
two-pass branch). At recipient time t, independently replace content positions
with an alternative-token embedding with probability `.05+.05*t`, or the
reference-token embedding with probability `.10-.05*t`. The alternatives are
uniform vocabulary tokens excluding the reference token. Actions are mutually
exclusive. Prompt, EOS and padding are excluded from injection. This adapts
Jacobo's digit corruption to **program tokens**, and can disrupt syntax; unlike
Sudoku, a token differing from the reference is not necessarily semantically wrong.
These reference hints exist **only during training**, with no detector or oracle
required at inference.

## Optimization and selection

`plan.json` in the private remote experiment is frozen before launch. The target
is 5,000 optimizer updates, effective batch 64 with gradient accumulation; the
microbatch is chosen by a real GPU forward/backward test. AdamW LR 3e-5, 250-update
warmup, cosine decay to 10%, no weight decay, gradient clipping at 1. This LR is
deliberately 10× below the original 50k-update LAW adaptation's peak: this run
continues an already fine-tuned LAW model. It is not training from scratch.

Every 500 updates: validate EMA at 32 inference passes, T=1, on the same 256
held-out TinyGSM examples. Select `best.ckpt` by reference-program CE, a surrogate
that may penalize equivalent code. Preserve `final.ckpt`, plus resumable online
weights, optimizer and EMA in `last.pt`. Do not select on GSM8K accuracy.

After training, evaluate baseline, best and (if distinct) final EMA on GSM8K at
8, 32, 64 and 512 NFE, T=1, with the lab's full time grid. Both final argmax and
the lab's categorical decode are scored from the same trajectory. Per-question
priors and decoding seeds are paired across checkpoints. Generated code runs
in disposable resource-limited subprocesses using the released numeric grader.
Outputs include program text, correctness, grader status and checkpoint hashes,
so paired wins/losses and uncertainty can be computed later. A failed grader
process is counted wrong and retained in the output status.

The fixed-budget **final EMA is the primary comparison**. The validation-CE-selected
checkpoint is a secondary analysis. Do not choose between them after inspecting
GSM8K test scores: reference-token CE and executed numerical correctness can disagree.

## Files and execution

| File | Responsibility |
| --- | --- |
| `bootstrap.py`, `prepare.py` | Private venv preserving base PyTorch/CUDA; streamed bounded data |
| `objective.py` | Two branches, stop-gradient rollout and carry corruption |
| `train.py` | Accumulation, EMA, held-out validation, checkpointing and resume |
| `smoke.py`, `check.py` | CUDA gradient/overfit/roundtrip/memory checks; CPU cohort/loss checks |
| `evaluate.py`, `pipeline.py` | Automatic full evaluation after training |
| `diagnose_training.py`, `check_loss_path.py` | Matched short controls; numerical comparison with upstream loss and gradients |

The original runs staged their environment and checkpoints on EPFL RCP. The
local launcher and cluster state remain private. To rerun the study, use
`bootstrap.py` and `prepare.py` to set up the data and environment, run
`check.py` and `smoke.py` with the prepared plan, then run `pipeline.py` on an
assigned GPU. The [experiment notes](RUN_NOTES.md) describe the audited runs.

Existing EOS-padded cohorts are rejected by preparation, checks and training.
Preserve the original run directory for audit; use a new directory and initialize
again from the released model for any corrected experiment.
