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
