# When Is Another Pass Worth It? Learning to Stop and Refine in LAW

[Read the report](law-stop-and-refine.pdf) · [Standalone LaTeX sources for Overleaf](LAW-paper-source.zip)

The paper ends on page 4. Ethical risks, references, experimental details and the AI disclosure follow. This version is available for team review alongside the [shared manuscript](../../report/).

## Build

Open the ZIP as an Overleaf project with pdfLaTeX and main.tex as the root document. The source archive includes the figures, tables and ICML style dependencies. It needs no training data or model weights.

From this directory in the repository, use TeX Live with latexmk.

~~~sh
TEXINPUTS=.:../../report: latexmk -pdf -jobname=law-stop-and-refine -interaction=nonstopmode -halt-on-error main.tex
~~~

To rebuild the plots from recorded results, run `python3 figures.py` with NumPy and Matplotlib installed. A full training or sampling run is unnecessary. The original team's trajectory plots and reset tables are snapshotted in the original directory. The two shared interpretation figures and five shared tables resolve through the report directory when building from Git.

## Evidence and scope

| Manuscript location | Results |
|---|---|
| Section 2, Appendices A–C | [Original stopping and reset experiments](../../experiments_pablo/settled_wrong_detection/paper/section.tex) and [curves](../../experiments_pablo/settled_wrong_detection/paper/figures/data.json) |
| Section 3, Appendices D–E | [Representation measurements](../interpretability/METRICS.md) and [paired prompt edits](../interpretability/results/tables/contrasts.csv) |
| Section 4, Appendix F | [Time and temperature](../../SCHEDULE_ABLATIONS_RESULTS.md), [training strategies](../../TRAINING_STRATEGIES_RESULTS.md) and [curriculum controls](../../experiments_pablo/settled_wrong_detection/pass_curriculum_checkpoints/accuracy_comparison.md) |
| Section 4, Appendix G | [Maze study](../post_training/MAZE_RESULTS.md) and [per-problem outcomes](../post_training/results/maze_test_per_problem_5000.csv) |
| Section 4, Appendix H | [Program repair](../post_training/GSM8K_RESULTS.md), [official test](../post_training/results/gsm_official_lab.csv), [paired outcomes on the larger evaluation](../post_training/results/gsm_replication_pairs.csv) and [selection protocol](../post_training/RUN_NOTES.md) |
| Appendix H.2 | [Separate stopping replication on team checkpoints](../../experiments_pablo/settled_wrong_detection/adaptive_stopping_replication/COMPARISON_SUMMARY.md) |

The main stopping study uses the lab's original weights, including FT50k on GSM8K. The program-repair comparison starts from FT15k. The larger math evaluation was reconstructed from training questions and is reported separately from the public test. The six paired Maze tests use the annotated-path continuation as the control. The different training protocols and sampling budgets are separate comparisons.

## Checkpoints

The [team's Hugging Face repository](https://huggingface.co/jromerodiaz/law-epfl-unibas) contains the [GSM8K program-repair checkpoint and tokenizer](https://huggingface.co/jromerodiaz/law-epfl-unibas/tree/073ec30926fcc7e8460ac55c7e5d06bececd7f6c/gsm8k) and the [Sudoku and Maze persistent-state checkpoints used in the stopping replication](https://huggingface.co/jromerodiaz/law-epfl-unibas/tree/073ec30926fcc7e8460ac55c7e5d06bececd7f6c). See the [checkpoint guide](../post_training/MODELS.md) for loading instructions and the availability of the separate Maze path-supervision experiments.
