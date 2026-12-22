# Results

This directory contains only recorded outputs of real runs, each with:

* the exact command and git commit,
* the configuration and seeds,
* the raw JSON/CSV produced by the experiment script,
* the environment (hardware, OS, Python, NumPy),
* a short interpretation that includes limitations and negative findings.

The Digits example (`examples/digits_mlp.py`) is a smoke test of the dense engine, not a
research result, so its outputs are not stored here.

## Runs

| Date | Study | Write-up |
|---|---|---|
| 2026-12-22 | [Digits pilot](2026-12-22-digits-pilot/): dense, static sparse, SET, RigL; densities 0.1/0.2/0.4; seeds 0–9 (130 runs) | [Technical report](../papers/neuroweave-tech-report/) |
