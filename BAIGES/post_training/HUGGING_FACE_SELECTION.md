# Checkpoint selection notes from December 14

The upload and replacement suggestions below record the state of the repository at the time of those evaluations. For current download links and checkpoint identities, see the [checkpoint guide](MODELS.md).

Repository reviewed at revision `33b768302b2c5d22d83f32977a2ce6047ad4c208` of [jromerodiaz/law-epfl-unibas](https://huggingface.co/jromerodiaz/law-epfl-unibas). This is a proposed deployment selection. No existing remote checkpoints have been renamed or deleted. The GSM8K checkpoint has now been added in [PR #1](https://huggingface.co/jromerodiaz/law-epfl-unibas/discussions/1), with all weights and metadata verified. Main still contains the original two models.

## What is currently uploaded

| Task | Uploaded method | Training | Reported evaluation |
|---|---|---|---|
| Sudoku | Rollout training, without state corruption | From scratch, job 36327394 | 1,883/2,000 (94.15%) at 180 passes |
| Maze | Persistent states across 8 steps | From scratch, job 36327400 | 899/1,000 (89.90%) at 800 passes |

The uploaded models are different from the fine-tuned models evaluated in our post-training report. In particular, the uploaded Sudoku is not the 97.65% state-recovery model. The reported Maze score uses a different dataset and budget from the 5,000-maze comparison, so a matched evaluation is required before choosing a replacement.

## One stable entry per task

Use task names as the canonical paths. Explain the training method in the card and configuration, so the entry can stay stable if the checkpoint changes.

```text
README.md
models.json
sudoku/model.ckpt
sudoku/config.yaml
sudoku/README.md
maze/model.ckpt
maze/config.yaml
maze/README.md
gsm8k/model.ckpt
gsm8k/tokenizer.json
gsm8k/config.yaml
gsm8k/README.md
```

Suggested display names are **LAW Sudoku**, **LAW Maze** and **LAW GSM8K**. The method descriptions are **intermediate-state recovery**, **all-valid-path probability** and **verified program correction** for our currently selected checkpoints. If the persistent-state model wins the matched Maze comparison, its method description should remain **persistent-state refinement**.

## Recommended final three entries

- **Sudoku.** Replace the 94.15% scratch model with Jacobo’s 97.65% state-recovery model, job 36199347, update 12,056. This recommendation uses the recorded summaries, not a new inference run. Its source checkpoint is `runs/sudoku-mixed-multinomial-carry/36199347-sudoku-denoise75-prior25-linear32-carry-wrong-correct-total30/checkpoints/64-12056.ckpt` on sciCORE. The actual file must be obtained and hash-verified before publishing. It is not in our RCP export.
- **Maze.** Keep the uploaded persistent-state model based on the matched 16-pass comparison. The existing export is `/home/baiges/topoformer-experiments/law-selected-models-20261214/maze-semantic-step60276.ckpt`. The matched evaluation at 16 passes gives 4,560/5,000 (91.20%) for the uploaded persistent-state model versus 4,511/5,000 (90.22%) for all-valid-path supervision. The persistent-state model also leads at validation (898 vs 889 of 1,000) and at 128 test passes (4,574 vs 4,517 of 5,000). Retain it as the canonical Maze checkpoint.
- **GSM8K.** Add the 10% correction model, update 200, from `/home/baiges/topoformer-experiments/law-selected-models-20261214/gsm8k-10pct-step200.ckpt`, plus `gsm8k-tokenizer.json`. It scores 58.53% on the official test at 64 passes and 65.25% on the additional 3,154-question internal evaluation. The official-test gain is inconclusive. This is the best selected correction checkpoint, not a guarantee of superiority at every sampling budget.

Preserve the repository history when replacing paths. Update the card, checkpoint hash, initialization, selection criterion and benchmark together. The old files can be removed from the main branch in the same eventual commit, after verifying all three replacements. Until the Sudoku replacement is available, keep the current entry identifiable as the scratch model.

## Short-budget selection matters

The proposed Sudoku replacement optimizes final accuracy at 180 passes. Jacobo’s persistent-state Sudoku job 36280759 has higher accuracy at 16 passes (96.35% vs 94.95%) but lower accuracy at 180 (96.60% vs 97.65%). For a single canonical Sudoku entry, choose the recovery model for its highest final accuracy and publish both budget scores.

The proposed GSM8K checkpoint is selected for 64 passes. The released FT15k model performs better in our 128-pass official evaluation (779 vs 772 correct). This prevents interpreting the canonical revision entry as uniformly superior.

[Matched Maze comparison](results/hf_maze_comparison.csv). These are follow-up comparisons on an already evaluated test set, conditional on one sampling seed.

## Completed matched Maze evaluation

| Checkpoint | Validation, 16 passes | Test, 16 passes | Test, 128 passes |
|---|---:|---:|---:|
| Uploaded persistent-state model | 898/1,000 | 4,560/5,000 (91.20%) | 4,574/5,000 (91.48%) |
| Our all-valid-path model | 889/1,000 | 4,511/5,000 (90.22%) | 4,517/5,000 (90.34%) |
| Our closest-valid-path model | 887/1,000 | 4,502/5,000 (90.04%) | 4,519/5,000 (90.38%) |

Against all-valid-path supervision, the persistent checkpoint gains +0.98 pp [0.08, 1.88] at 16 passes and +1.14 pp [0.24, 2.04] at 128 passes. These are pointwise paired bootstrap intervals. Multiple exploratory comparisons and different training histories prevent attributing the gains to persistence alone. The dataset, sampler, temperature 1, seed 1 and batch size 32 were matched. The checkpoint SHA-256 was verified before loading. Both models were trained on the original 1,000-maze training split; our continuation starts from released weights, whereas the uploaded model starts from random initialization.

Only one short GPU evaluation job completed successfully; the first job stopped at checkpoint download before inference. The duplicate local download was removed after the verified Scratch transfer. The original main branch remains unchanged. The GSM8K addition is available in the open PR noted above.
