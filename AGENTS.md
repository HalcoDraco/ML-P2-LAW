# ML-P2-LAW

Our team's working repo for the LAW research project with the lab (paper: *Loopholing All the Way*). Our own code, notebooks, notes and results live here and are pushed to our private GitHub repo (`HalcoDraco/ML-P2-LAW`). [README.md](README.md) has the team-facing version of this file.

## Layout

| Path | What | Editable |
|---|---|---|
| `hf/law/` | Submodule of https://huggingface.co/nadjushenka12/law: the lab's checkpoints and per-run READMEs | No (read-only) |
| `github/law/` | Submodule of https://github.com/ilievanadezhda/law: the lab's training, sampling and evaluation code | No (read-only) |
| `checkpoints/` | Real checkpoints downloaded on demand, mirroring the `hf/law/` layout (gitignored) | Local only |
| `scripts/lab.sh` | Helper: `init`, `update`, `download` | Yes |
| `related_work/` | PDFs of related-work papers, kept for reference (named by arXiv ID / ACL Anthology ID) and some auxiliary diagrams | Yes |
| everything else | Our own work | Yes |

## Rules

- **The lab folders are read-only.** Never edit, commit or push inside `hf/law/` or `github/law/`. Their push URLs are disabled, and nobody else can see commits made there. To change lab code, copy it into our own folders and edit the copy.
- Our repo only records which commit of each lab repo is used. Bump a version only with `scripts/lab.sh update`, then commit the bump on its own.
- **The `.ckpt` files in `hf/law/` are Git LFS pointers** (tiny text stubs), not weights. The real files are about 2.5 GB each, about 249 GB in total. Download only the ones needed with `scripts/lab.sh download <path>`; they land at `checkpoints/<same path>`. Load weights from `checkpoints/`.
- **The lab's scripts write inside `github/law/` by default.** Always override their paths with absolute paths into our repo: `CKPT_PATH=$PWD/checkpoints/...`, `OUTPUT_DIR=$PWD/...` and `CACHE_DIR=$PWD/data_cache`.
- Never commit checkpoints or other large binaries. GitHub rejects files over 100 MB, and `.gitignore` blocks `*.ckpt`, `*.pt`, `*.pth`, `*.safetensors`, `checkpoints/` and `data_cache/`.
- Clone with plain `git clone`, then run `scripts/lab.sh init`. If git-lfs is installed later, re-run `init`, which stops git-lfs from auto-downloading all 249 GB into `hf/law/`.

## Commands

```bash
scripts/lab.sh init                                      # first time, after cloning
scripts/lab.sh update                                    # pull the lab's updates and show what changed
scripts/lab.sh download owt/baselines/ar-400000.ckpt     # needs: pip install -U huggingface_hub

# Run a lab script against our folders:
CKPT_PATH=$PWD/checkpoints/owt/baselines/ar-400000.ckpt \
OUTPUT_DIR=$PWD/eval_runs/owt/baselines/ar \
CACHE_DIR=$PWD/data_cache \
  github/law/scripts/sample/owt/baselines/ar.sh
```
