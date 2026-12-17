# LAW checkpoints for reproduction

## Public models

The [team's Hugging Face repository](https://huggingface.co/jromerodiaz/law-epfl-unibas) includes the [GSM8K correction model, tokenizer, and inference configuration](https://huggingface.co/jromerodiaz/law-epfl-unibas/tree/073ec30926fcc7e8460ac55c7e5d06bececd7f6c/gsm8k). The checkpoint matches the SHA-256 of the evaluated 200-update export below. [GitHub's model registry](../../models.toml) pins the GSM8K model and the two persistent-state checkpoints used in the adaptive-stopping replication. The Maze path-supervision continuation below is a separate checkpoint.

## Original exports

The two validation-selected checkpoints are stored privately on EPFL RCP under

```text
/home/baiges/topoformer-experiments/law-selected-models-20261214/
```

| File | Selection | Bytes |
|---|---|---:|
| `maze-semantic-step60276.ckpt` | Best Maze variant by validation at 16 passes | 128,338,417 |
| `gsm8k-10pct-step200.ckpt` | Best GSM8K variant on confirmation at 64 passes | 671,748,382 |
| `gsm8k-tokenizer.json` | Tokenizer used for GSM8K training and evaluation | 3,522,837 |

`SHA256SUMS` and `format.json` accompany the files. The private copies were verified by SHA-256 after export. Both EMA models were loaded successfully on CPU with the architectures below, yielding vocabularies of 6 and 49,153. Access to these original exports requires an authorized RCP account. The GSM8K checkpoint and tokenizer are also available through the public link above.

## Verify after downloading

```bash
cd /path/to/law-selected-models-20261214
shasum -a 256 -c SHA256SUMS
```

```text
94c283ae746674e9f3c891a9bee9b17e8d110995c08821e4bf302e1a7d8db900  gsm8k-10pct-step200.ckpt
5c1343e2a4e46c1016a92d4e83d626b52a9bff1f1611da2cbb534211a93829d8  maze-semantic-step60276.ckpt
6b472e47d81d7f0d014614226e11eee213757dc807542e38490da0321f872991  gsm8k-tokenizer.json
```

## Load the models

Use this repository with lab submodule revision `3055c55d42ef9ad2964fc500a95f6d416648bb16` and the dependencies in [requirements-collection.txt](../interpretability/requirements-collection.txt) installed alongside PyTorch. The recorded cluster environment uses PyTorch 2.7.1 with CUDA 12.8. An authorized RunAI job should assign the GPU.

The example loads the EMA weights on CPU through the existing checkpoint reader. Set `MODEL_DIR` to the downloaded directory and run from the repository root.

```python
from pathlib import Path
from BAIGES.interpretability import native

root = Path("/path/to/law-selected-models-20261214")
backbone, sampler_type = native.import_law()

maze = native.Model(
    native.read_checkpoint(root / "maze-semantic-step60276.ckpt"),
    backbone, model_config="maze-loop", num_tokens=800,
)
math = native.Model(
    native.read_checkpoint(root / "gsm8k-10pct-step200.ckpt"),
    backbone, model_config="small-loop", num_tokens=512,
)
tokenizer = native.Tokenizer.from_file(str(root / "gsm8k-tokenizer.json"))
assert maze.vocab_size == 6
assert math.vocab_size == 49153
assert tokenizer.token_to_id("[PAD]") == 49152
```

For inference, move only the intended model to the assigned CUDA device and use the laboratory LAW sampler. Maze uses temperature 1 and ancestral final decoding. GSM8K uses temperature 1 and final argmax with the original literal `\n` separator. Its strongest demonstrated internal result uses 64 passes. The original [GSM8K evaluation code](heldout.py) expects an experiment directory with its data and protocol files. This example only loads the exported weights.

These files preserve the original checkpoint format. Evaluation of the exported checkpoints requires no external teacher.
