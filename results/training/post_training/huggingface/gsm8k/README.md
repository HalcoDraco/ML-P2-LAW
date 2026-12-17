# LAW GSM8K

The selected correction checkpoint, continuing the released FT15k EMA. It combines conventional TinyGSM training with supervised corrections of its own intermediate programs. Checkpoint selection used development data and a reserved confirmation set, at 64 passes. The selected update is 200.

| Evaluation at 64 passes | Correct | Accuracy |
|---|---:|---:|
| Official GSM8K test | 772/1,319 | 58.53% |
| Additional internal evaluation | 2,058/3,154 | 65.25% |

The internal set excludes questions used for revisions by the selected checkpoints. Its gain is +1.14 percentage points, with a paired 95% bootstrap interval [0.25, 2.03]. The official-test gain is +0.61 points [−0.76, 1.97]. At 128 passes the released FT15k baseline scores higher, so the revision model is not uniformly superior across budgets.

Use the exact tokenizer.json with 49,153 tokens, distinct PAD 49152 and EOS 0, length 512 and the literal backslash-n separator. Reported inference uses temperature 1, a linear time grid and final argmax. No teacher is required at inference. The checkpoint is `gsm8k/model.ckpt` of the team's Hugging Face repository, pinned with its SHA-256 as `gsm8k-correction` in `configs/models.toml`. The tested loader is `law_refinement.interpretability.native`; this is a Lightning checkpoint, not a Transformers AutoModel export.
