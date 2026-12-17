# LAW Maze

The checkpoint uploaded as `maze-persistent-8/21052-84211.ckpt` in the team's Hugging Face repository. It was trained from random initialization with 75% conventional updates and 25% updates using persistent generated states over eight steps. It is the team's Persistent States run (`law_refinement.training`), update 84,211.

A new matched evaluation on the same 5,000 mazes used for the post-training study gives 4,560 valid shortest paths (91.20%) at 16 passes. Validation at 16 passes gives 898/1,000. The original 899/1,000 score uses 800 passes and must be labeled separately. At 128 passes, it solves 4,574/5,000 (91.48%, 95% bootstrap interval [90.70, 92.24]). The 16-pass interval is [90.40, 91.98].

The model uses a six-token vocabulary, 800 positions, eight DiT blocks and width 256. Sampling uses the original LAW sampler, temperature 1, ancestral final decoding, seed 1 and batch 32. The configuration is in config.yaml; the checkpoint's SHA-256 is pinned as `maze-persistent-8` in `configs/models.toml`. No path solver is used during inference.
