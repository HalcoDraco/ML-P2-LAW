# RCP mathematics fine-tuning — 12 December 2026

**Audit status:** the initial runs used EOS as PAD, contrary to laboratory
preprocessing, and the evaluator truncated at the first EOS rather than following
the lab's full-canvas decoding. Corrected-PAD short continuations also deteriorate:
padding is not a sufficient explanation for the training failure. Historical
scores retain their original protocol; see the subsequent controls below.

## Submitted runs

| Variant | RunAI job | Resources | Updates |
| --- | --- | --- | ---: |
| 75/25 mixed | `topoformer-gsm-mixed-20261212-040630` | 1 A100-40GB, 4 CPU, 32 GiB RAM | 5,000 |
| 75/25 mixed + carry injection | `topoformer-gsm-injected-20261212-040630` | Same, separate physical GPU | 5,000 |

Project: `lts4-pathofm-baiges`, cluster `rcp-caas-prod`. Private persistent directory:
`/home/baiges/topoformer-experiments/gsm-training-20261212-040630`.
Scratch cache directory uses the same suffix under `/scratch/baiges/topoformer-experiments/`.

Checkpoint SHA256:
`25078246336f72bfaaa8e02ab3848444bcd1d6a6a8f5fde7ce6f1cd89526106d`.
Recovered export provenance identifies **FT15k**, not FT50k:
`tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/0-15000.ckpt`.
Original checkpoint SHA256 is
`ef311ecf2415ef4c55a9075aec5d24a5757a4fe95ccb3b32fd8b36db8c3a047c`.
Both runs continue that same pretrained EMA; neither starts from random weights.
Initial repository commit `00fe051`; lab snapshot `3055c55`. Exact new source
hashes, data hashes and hyperparameters are in remote `plan.json` and each run's
`protocol.json`. The source is staged before launch; original lab files are untouched.

## Checks before launch

* Private venv retains PyTorch **2.7.1+cu128** from the laboratory image.
* Cohort complete: **262,144 train + 2,048 validation**, with question-disjoint
  hash splitting, duplicate filtering, length checks and special-token checks.
* Original YAML separator is the literal backslash+n. An initial staging attempt
  used a real newline; its cohort was discarded and regenerated before either
  production training. The first microbatch-4 diagnostic is not a research result.
* Final CUDA check: conventional 1/2 passes and on-policy 1/2/8/32 passes, including
  injection, finite loss and nonzero gradients in input embedding, first block and
  output head. A fixed-batch optimization check reduced CE from 10.667 to 10.011
  in ten updates; this checks the learning graph, not task accuracy.
* Microbatch **16** fits: **14.71 GiB** maximum allocated in that diagnostic.
  Checkpoint save/reload roundtrip preserves every parameter and buffer exactly.
* The exact upstream NELBO function passes a finite-gradient CPU check; the depth
  distribution has expected rollout length **5.90858**. The numeric grader passes
  known-correct and known-incorrect program checks.

## Initial execution check

Both runs reached update **89/5,000** with finite gradients, the same data/branch
schedule and different physical A100 devices. Mean update time at that point was
**1.065 s**, with a short and not yet representative depth mixture. GPU utilization
was **97% / 99%**; training peaks were **16.12 / 16.14 GiB** allocated.
Allow roughly **1.5–2.5 hours training**, plus validation and full GSM8K evaluations;
about **4–6 hours total wall time** is a provisional estimate for the parallel jobs.
Inference/scoring speed has not yet been measured for the full evaluation.

This was the initial launch check. Completed outcomes are recorded below.

## Saved outputs and supervision

Each variant writes `history.jsonl`, `pipeline.log`, validation examples,
`progress.json`, `best.ckpt`, `final.ckpt`, resumable `last.pt`, and completion markers.
Evaluation then runs automatically for original / selected / final checkpoints at
8, 32, 64 and 512 NFE, both argmax and final categorical decode, on all 1,319 GSM8K
test questions. Identical selected/final checkpoints are evaluated once.

Local `.cluster/` contains only lightweight job references, protocol, data manifest
and smoke results; it is gitignored. Training data and weights remain on RCP.
No commit/push was made for these new files.

Monitor using the legacy RunAI client's `describe job` and `logs` commands with
`-p lts4-pathofm-baiges`. The Mac and VPN are not needed to keep submitted jobs running.

## Completed outcomes — 12 December 2026

Both jobs completed all **5,000 fixed-budget updates**, every evaluation budget,
and all 1,319 test questions. There was no convergence-based stopping criterion.
Training took **1.585 / 1.592 hours**. Including validation and evaluation, the job
durations were **3h 54m 28s / 5h 01m 40s** (mixed / injected), about **8.94 A100-hours**
combined, excluding the short staging smoke tests. Both released their GPUs.

Historical accuracy, T=1, final argmax, same per-question priors,
**legacy first-EOS truncation**, not the lab's decoding rule:

| NFE | Original model | Mixed, final EMA | Injected, final EMA |
| ---: | ---: | ---: | ---: |
| 8 | 36.16% | 1.21% | 2.12% |
| 32 | 56.79% | 4.17% | 3.18% |
| 64 | 58.68% | 5.91% | 3.03% |
| 512 | **59.67% (787/1,319)** | **8.87% (117/1,319)** | **3.94% (52/1,319)** |

The mixed best-validation checkpoint is also its final one. The injected best CE
checkpoint is update 4,000: **4.32% (57/1,319)** at 512 NFE, versus 3.94% final.
With final categorical decoding, the corresponding 512-NFE accuracies are
58.07% original, 7.35% mixed final, and 0.15% injected final. Thus decoder choice
does not rescue the fine-tuning result.

The baseline programs and correctness vectors reproduce identically in both jobs.
All 1,319 outputs per condition reached the numeric grader; there were no grader
subprocess failures. At 512 NFE, mixed final gains 7 and loses 677 problems against
the baseline; injected final gains 3 and loses 738.

Validation token CE fell from **17.4505** initially to **0.5838** mixed and
**0.6941** injected. Mixed CE changes only 0.5928→0.5838 over the last 1,000 updates;
injected reaches its minimum 0.6725 at update 4,000 and then worsens slightly.
This is a plateau in the monitored surrogate, **not evidence of improved execution
accuracy** or proof of optimization convergence under a different schedule.

Under the legacy first-EOS decoder, raw Python syntax is invalid in
**4/1,319** baseline outputs, **1,080/1,319** mixed final, and **1,045/1,319**
injected final at 512 NFE/argmax. The lab grader can salvage syntactically valid
prefixes, so parsing its extracted prefix would conceal much of this damage.
Examples contain malformed assignments and missing returns; this is not simply
a mismatch between equivalent variable names and the reference solution. These
counts depend on truncation and require the paired full-canvas decoding check
before being interpreted as full-program syntax quality.

**Interpretation, superseded by the confirmed bug below:** these particular weights
have lost program-generation quality. They are not a valid evaluation of the
intended recipe. More updates on these corrupted-target runs are not justified.
Monitoring only token CE during training was insufficient; a future run needs
held-out executable correctness and code-validity checks early in training.
Do not select checkpoints or tune remedies on GSM8K test.

Compact numeric results: [accuracy CSV](results/gsm8k_accuracy.csv) and
[validation CE CSV](results/validation_ce.csv). Detailed paired correctness and
diagnostic examples are retained locally in ignored `.cluster/`; checkpoints and
full generated programs remain on RCP. Later short diagnostic continuations are
recorded below; no definitive corrected full training has been launched.

## Confirmed preprocessing bug and targeted diagnostic

The released `github/law/dataloader.py:get_tokenizer` adds `[PAD]` when SmolLM has
none. Its ID is **49152**, with **BOS/EOS=0**. The laboratory's `pad_and_mask` then
uses `[PAD]` in unused positions and, for this checkpoint, supervises them.
Our original `prepare.py` instead appended EOS=0 in every unused position and
wrote `pad=eos` to the manifest. This was our preprocessing error, not a TinyGSM
annotation problem. The earlier check also encoded that mistaken assumption.

Across all 2,048 held-out questions, **71.27% of supervised positions are padding**.
Thus the error affected a large part of both the loss and the denoising inputs.

A short **read-only inference diagnostic**, no optimizer updates, repeated 32-NFE
validation on the first **64 TinyGSM validation examples**, holding each model's
trajectory fixed while evaluating both possible padding labels:

| Model | CE on padding with wrong EOS target | CE on padding with correct PAD target | Total CE, wrong targets | Total CE, corrected targets |
| --- | ---: | ---: | ---: | ---: |
| Released base | 20.401 | **0.333** | 17.529 | **2.742** |
| Mixed final | **0.055** | 12.709 | **0.512** | 9.836 |
| Injected final | **0.036** | 15.228 | **0.586** | 11.780 |

In this diagnostic, the base predicts PAD at **98.41%** of padding positions.
The mixed model predicts EOS at **99.51%**, the injected model at **99.37%**.
Approximately **88.09%** of the mixed model's apparent total CE improvement in
this 64-example check comes from fitting the incorrect padding labels. The loss
drop therefore was strongly misleading. This does not isolate how much of the
accuracy collapse the padding bug caused; that requires corrected controlled runs.

Local `prepare.py` now adds and uses the real PAD token. `check.py` distinguishes
EOS from PAD and rejects the old cohort; `train.py` also refuses it before model
loading. The original cohort and frozen cluster source were not overwritten.
A four-example offline CPU regression generated corrected data and compared it
with the **actual upstream `tokenize_qa` and `pad_and_mask` function bodies**:
token IDs and masks agree, and the updated checks pass. Reusing the old cohort
raises an error as intended. This is preprocessing verification, not evidence of
restored GSM8K accuracy. Corrected-PAD controls were subsequently run below.

Diagnostic job: `topoformer-gsm-pad-check-20261212-040630`. Its JSON is retained
in remote `padding_diagnostic.json` and local ignored `.cluster/`. A corrected run
must start from the released checkpoint and use a fresh, correctly padded cohort.

## Subsequent code audit and controlled training prefixes

Own repository fast-forwarded to `23fe026`, adding Jacobo's actual `train_law/`
code and recipes. Lab source matches every entry of
`train_law/manifests/law-source.sha256`; lab submodules remain unchanged.
`check_loss_path.py` compares actual upstream/Jacobo method bodies against our
loss/carry path: float32 CPU losses and gradients match exactly in six cases
(conventional M=1/2; on-policy M=1/2/8/32; maximum gradient difference 0.0).
This does not establish full Lightning, optimizer, RNG or CUDA equivalence.
Inspected EMA reset, AdamW betas/epsilon, clipping and weight decay match.

Remaining protocol differences: Jacobo's multinomial mixture always uses two
denoising passes; ours retains 10/90 one/two. His shuffled branch counts are
exact; ours draws Bernoulli (124 on-policy updates in the first 500). His highest
Sudoku FT score uses 30% carry replacement; ours used 15%, extended to arbitrary
program vocabulary tokens. These are adaptations, not identical experiments.
His 97.65% Sudoku FT result (`36199347`) must not be conflated with the later
from-scratch pairs: on-policy 94.15/94.60%, persistent 94.40/96.25% (injection off/on).

All 4,096 seeded training references checked, and all 2,048 validation references,
parse and contain the expected function and a return. This checks structure,
not the numerical correctness of every reference program.

Private audit directory:
`/home/baiges/topoformer-experiments/gsm-causal-audit-20261212-132836`.
Three controls reuse the same initial FT15k EMA, source examples, batch 64,
microbatch 16, LR prefix, temperatures, priors and seed. `PaddingView` changes
only slots at/after recorded sequence length; data files and true EOS stay intact.
Development set: **256 GSM8K train questions**, selected with a fixed seed and
question-hash-disjoint from both TinyGSM cohorts. GSM8K test is not used here.

Historical first-EOS decoder scores at 32 NFE, final argmax:

| Updates | EOS-padded 75/25 | Correct-PAD 75/25 | Correct-PAD conventional LAW |
| ---: | ---: | ---: | ---: |
| 0 | 172/256 (67.19%) | 172/256 (67.19%) | 172/256 (67.19%) |
| 100 | 170/256 (66.41%) | 171/256 (66.80%) | 171/256 (66.80%) |
| 250 | 116/256 (45.31%) | 91/256 (35.55%) | 158/256 (61.72%) |
| 500 | 85/256 (33.20%) | 51/256 (19.92%) | 153/256 (59.77%) |

Mixed arms were stopped adaptively after the completed update-500 evaluation;
553/554 updates actually ran before cancellation, but saved/evaluated checkpoints
are exactly step 500. The conventional-only control completed 500 updates.
These are exploratory single-seed controls, not a final test-set comparison.
Correct PAD alone does not restore the method. The extra rollout/CE component
hurts more on this prefix; state distribution and loss effects are not separated.
Conventional-only deterioration also leaves optimization/data changes unresolved.

## Additional evaluator mismatch

`github/law/main.py:_sample_gsm8k` decodes every generated slot using
`skip_special_tokens=True`. Our evaluator used `native.decode`, which truncates
at the first EOS. `evaluate.py:decode_program` now matches the lab; resume guards
reject results from another decoding protocol. A real-tokenizer regression inserts
EOS before a valid return: the lab decoder preserves it; the old decoder drops it.
The sampler and its generated states are unchanged.

Paired comparisons score both texts from the **same generation**: 32 NFE on all
256 dev questions; 512 NFE on the fixed first 64. The 32-NFE check also includes
the original 5,000-update weights. Both comparisons completed. All grader calls
succeeded. **Neither decoder changes the number of correct responses in any
condition checked**, for either final argmax or categorical sampling. Text and
syntax sometimes differ, but this second implementation mismatch does not explain
the observed accuracy collapse on these cohorts.

Final argmax, laboratory decoding; all short-training checkpoints are update 500:

| Model | 32 NFE, all 256 dev | 32 NFE, same first 64 | 512 NFE, same first 64 |
| --- | ---: | ---: | ---: |
| FT15k base | 172/256 (67.19%) | 42/64 (65.63%) | 44/64 (68.75%) |
| Correct-PAD conventional LAW | 153/256 (59.77%) | 35/64 (54.69%) | 42/64 (65.63%) |
| Correct-PAD 75/25 | 51/256 (19.92%) | 14/64 (21.88%) | 23/64 (35.94%) |
| EOS-padded 75/25 | 85/256 (33.20%) | 18/64 (28.13%) | 34/64 (53.13%) |

The original 5,000-update mixed/injected weights score 20/256 (7.81%) and
19/256 (7.42%) on this dev set at 32 NFE with laboratory decoding. These are not
directly comparable to the earlier full-test/512-NFE scores because both the
cohort and budget differ.

More passes recover much of the conventional-only control's short-budget decline,
but do not restore the mixed control on the 64-example check. No significant
base/control difference at 512 NFE is claimed from this small subset (control:
3 paired gains, 5 losses). The corrected-PAD mixture instead has 3 gains and
24 losses against base at 512 NFE. This is evidence of a failure of this particular
GSM8K adaptation, not proof that on-policy training cannot help LAW. The controls
match optimizer updates rather than total forwards; the mixture costs more per
update. Loss paths, objective design, data and optimization must not be conflated.

Compact results: [causal_audit.csv](results/causal_audit.csv). Detailed paired
correctness, source checkpoint provenance, histories and the reference-code check
are retained in local ignored `.cluster/`; generated programs and weights remain
in the private RCP audit directory. No definitive long training was submitted.
