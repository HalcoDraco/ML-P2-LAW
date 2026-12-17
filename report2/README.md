# LAW report and appendix

Open **main.pdf** for the full report. It has four pages of main text, one page for the disclosure, ethics and references, and nine appendix pages. **appendix.pdf** contains the same supplement on its own.

- Edit the manuscript in **sections/** and the supplement in **appendices/**.
- Figures and table sources live in **figs/** and **tables/**. The detailed cutoffs and policy grids remain available in the table sources.
- On Overleaf, select **main.tex** or **appendix.tex** as the main document and use pdfLaTeX.

Run the following from this directory for a local build.

~~~sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error appendix.tex
~~~

Keep the cross-reference labels when merging revisions. The adaptive checkpoint comparison, the matched Maze continuation and the retrospective GSM8K analysis use distinct evaluation protocols.
