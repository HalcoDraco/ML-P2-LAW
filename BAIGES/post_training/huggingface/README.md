---
tags:
- law
- self-conditioning
- sudoku
- maze
- gsm8k
- pytorch-lightning
---

# LAW checkpoints for adaptive stopping research

Team checkpoints for the EPFL CS-433 project with Andrea Miele, by Roger Baiges Trilla, Pablo González Monfort and Jacobo Romero Díaz. These models refine an internal continuous state and produce a final answer after a configurable number of passes. They can be used to study stopping, confidence and error detection.

This local card is a draft. The final three-entry selection, exact file paths and checkpoint hashes must be verified before upload. The current public repository still contains the original scratch Sudoku and persistent-state Maze checkpoints.

| Task | Proposed checkpoint | Method | Available result |
|---|---|---|---|
| Sudoku | Jacobo’s update-12,056 recovery checkpoint | Fine-tuning with generated states and carry corruption | 97.65% on 2,000 puzzles at 180 passes |
| Maze | Uploaded update-84,211 checkpoint | Persistent-state refinement across 8 steps | 91.20% at 16 passes and 91.48% at 128 on the matched 5,000-maze test |
| GSM8K | Correction checkpoint at update 200 | Supervised revision of generated programs | 58.53% on the 1,319-question official test at 64 passes |

No teacher or external solver is used during inference. Sudoku and Maze use temperature 1 with ancestral final decoding in the reported evaluations. GSM8K uses temperature 1 and final argmax. The mathematical model requires its original tokenizer, literal backslash-n prompt separator, and distinct EOS and PAD tokens.

The two exported models were initialized from released LAW checkpoints. They are continuations of pretrained weights. For math, the reported improvement is statistically inconclusive on the official split and positive on an additional internal evaluation. Scores across different datasets and budgets are not interchangeable.

The final per-task cards should include an executable load example, source checkpoint, SHA-256, backbone configuration, tokenizer, sampling defaults and per-problem evaluation evidence. The original Lightning checkpoint format is not an `AutoModel.from_pretrained` interface. Cite the upstream LAW paper and the team’s report, and preserve applicable upstream license terms.
