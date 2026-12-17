# LAW Sudoku

Proposed replacement for the currently uploaded scratch model. This checkpoint continues the released Sudoku-Hard seed-1 model using a 75/25 mixture of conventional and generated-state updates, with carry corruption during training. No correctness signal is supplied at inference.

| Evaluation on 2,000 puzzles | Correct | Accuracy |
|---|---:|---:|
| Official schedule, 16 passes | 1,899 | 94.95% |
| Official schedule, 180 passes | 1,953 | 97.65% |

Task vocabulary 12, sequence length 180, eight DiT blocks and width 512. Sampling uses temperature 1 and ancestral final decoding, seed 1. The configuration is in config.yaml. This is Jacobo’s job 36199347, update 12,056. The checkpoint file and hash must be supplied before this proposed entry is uploaded. The existing 94.15% file belongs to another run and must not be relabeled with these scores.
