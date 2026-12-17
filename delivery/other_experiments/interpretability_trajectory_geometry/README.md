# Trajectory geometry on the older 128-problem cohort

Part of the interpretability study ([its README](../../src/law_refinement/interpretability/README.md)), by Roger. The report does not use it: its structure results use the 1,000-problem replacements (full-width coordination maps and population dimensions) in the package.

**Question.** How do hidden states move across passes? Temporal dimension and participation ratio, PCA of trajectories, CKA between layers, mixtures of token embeddings in the next state, clock alignment when the budget doubles, stability across seeds, and a CPU vs. GPU (bf16) counterfactual, on 128 problems per task (TinyGSM, Sudoku, Maze).

**Outcome.** Kept as controls. Late in the trajectory the participation ratio is close to 1 (1.02 to 1.11), and runs with double the budget align by clock value, not by pass index ([interpretability_controls](../interpretability_controls/README.md) summarizes both).

| File | What |
|---|---|
| `older_geometry/collect.py`, `measure.py`, `summarize.py`, `datasets.py` | Native collector of the 128-problem cohort and its reduction (GPU) |
| `older_geometry/deep_geometry.py`, `embedding_summary.py`, `relevant_layer_geometry.py`, `strict_structure.py`, `archive.py` | Reductions of the retained raw shards (temporal dimension, embedding mixtures, CKA, structure, archive) |
| `data/*.csv` | Compact summaries (accuracy, PCA, CKA, stability, clock alignment, time counterfactual); `manifest.json` holds their sha256 |
| `test_older_geometry.py` | Test of the spectrum code |

**Rerun.** On a GPU, from the repository root, with the collection packages of the interpretability README and `PYTHONPATH=src:other_experiments/interpretability_trajectory_geometry`:
1. Collect: `python -m older_geometry.collect --help`.
2. Reduce the retained shards in `<root>` (create `<root>/reports/final` and `<root>/reports/compact_data` first), in this order: `python -m law_refinement.interpretability.geometry.extract_core <root>`, then `python -m older_geometry.deep_geometry <root>`, `older_geometry.embedding_summary`, `older_geometry.relevant_layer_geometry`, `law_refinement.interpretability.geometry.structural_analysis`, `older_geometry.strict_structure`, `older_geometry.archive` (each with `<root>`).
3. Test: `cd other_experiments/interpretability_trajectory_geometry && PYTHONPATH=../../src:. python -m unittest test_older_geometry`.
