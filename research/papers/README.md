# Papers

Write-ups of completed experiments. Each one cites only results recorded in
`research/results/`.

| Paper | Status | Data | Links |
|---|---|---|---|
| [NeuroWeave: A Verified, Reproducible NumPy Framework for Dynamic Sparse Training, with a Pilot Comparison of SET and RigL](neuroweave-tech-report/) | Technical report, December 2026 (not peer reviewed) | [`2026-12-22-digits-pilot`](../results/2026-12-22-digits-pilot/) | [ResearchGate](https://www.researchgate.net/publication/419678223_NeuroWeave_A_Verified_Reproducible_NumPy_Framework_for_Dynamic_Sparse_Training_with_a_Pilot_Comparison_of_SET_and_RigL_Technical_Report) · [PDF](neuroweave-tech-report/main.pdf) |

## Rebuilding the technical report

From `engine/`, regenerate the figures and tables from the recorded runs (this also reruns
the gradient checks reported in the paper), then compile with any LaTeX distribution
(the PDF was built with [Tectonic](https://tectonic-typesetting.github.io/)):

```bash
cd engine
uv run --with matplotlib python ../research/papers/neuroweave-tech-report/make_assets.py
cd ../research/papers/neuroweave-tech-report
tectonic main.tex        # or: latexmk -pdf main.tex
```
