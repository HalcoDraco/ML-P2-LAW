# ML-P2-LAW

Our team's working repo for the LAW research project with the lab. Our own code, notebooks, notes and results live here and are pushed to our private GitHub repo (`HalcoDraco/ML-P2-LAW`).

## `hf/law/`: the lab's Hugging Face repo (read-only)

`hf/law/` is a git submodule of https://huggingface.co/nadjushenka12/law, which holds the lab's checkpoints for the paper *Loopholing All the Way* (LAW). The lab's training and sampling code is a separate repo: https://github.com/ilievanadezhda/law. Our repo does not store the files in `hf/law/`. It only records which commit of the HF repo we are pinned to, so every version bump appears in our history.

- **Read-only.** Never edit, commit or push inside `hf/law/`, because nobody else can see commits made there. Its push URL is disabled. To change something, copy it into our own folders or write code that loads it.
- **The `.ckpt` files in `hf/law/` are Git LFS pointers** (tiny text stubs), not weights. The real checkpoints are about 2.5 GB each, about 249 GB in total. That is too big for GitHub, so they are never committed here.
- **To get real checkpoints**, run `scripts/hf.sh download <path>...`. The file lands at `checkpoints/<same path>` (gitignored), at the exact revision `hf/law` is pinned to. Load weights from `checkpoints/`, not from `hf/law/`.

## Commands

```bash
# First time, after cloning (plain `git clone`, no --recurse-submodules):
scripts/hf.sh init

# Check whether the lab updated the HF repo and see what changed:
scripts/hf.sh update        # then commit the bump as it suggests, in its own commit

# Download checkpoints (needs: pip install -U huggingface_hub):
scripts/hf.sh download owt/baselines/ar-400000.ckpt
scripts/hf.sh download --include "owt/law/*/19-308000.ckpt"
```

## Rules

- Never commit checkpoints or other large binaries. GitHub rejects files over 100 MB, and `.gitignore` blocks `*.ckpt`, `*.pt`, `*.pth` and `*.safetensors`.
- Bumping `hf/law` changes the version for the whole team, so give it its own commit.
- If you install git-lfs after setup, re-run `scripts/hf.sh init`. It stops git-lfs from auto-downloading all 249 GB into `hf/law/`.
