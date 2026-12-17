# LAW interpretability

Final contribution to the CS-433 project: internal coordination, representation
geometry and adaptation after changing a solved problem.

- [Report](interpretability/paper/interpretability.pdf): one main page and one appendix.
- [Editable report text](interpretability/paper/section.tex) and [appendix](interpretability/paper/appendix.tex).
- [Code and reproduction instructions](interpretability/README.md).
- [Metric definitions](interpretability/METRICS.md).

From the repository root, with the analysis dependencies and `latexmk` installed:

```bash
python BAIGES/run.py
```

This regenerates the tables, figures and PDF from the bundled evidence, then
checks the results. It runs locally without loading model weights.

`python BAIGES/run.py --help` lists the individual stages and collection commands.
`interpretability/` is the self-contained final package. `_archive/` holds earlier
pilots, logs and personal cluster launchers; it is excluded from Git and can be
removed without affecting the final package.

## Post-training

- [Combined report for team review](report_draft/law-stop-and-refine.pdf) and [editable LaTeX sources](report_draft/LAW-paper-source.zip)
- [Post-training results and paired intervals](post_training/LAW_POST_TRAINING_RESULTS.md)
- [GSM8K evaluation and result files](post_training/GSM8K_RESULTS.md) and [Maze-Hard evaluation and result files](post_training/MAZE_RESULTS.md)
- [Earlier GSM8K training controls and diagnostics](math_training/README.md)
- [Checkpoint guide](post_training/MODELS.md) and [team models on Hugging Face](https://huggingface.co/jromerodiaz/law-epfl-unibas)

See the [Maze and GSM8K experiments](post_training/README.md) for training
options, offline checks and how to resume a run. These experiments are
independent of the report build.
