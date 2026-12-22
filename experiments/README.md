# Experiments

**Phase 4, not started.** This directory will hold experiment drivers and serialized
configurations:

| Directory | Purpose |
|---|---|
| `configurations/` | JSON configurations (one per run family), committed before running |
| `mnist/`, `fashion_mnist/` | dataset-specific drivers |
| `ablations/` | ablation studies (e.g. ALCB utility signals, temperature, smoothing) |

Every driver must write a JSON/CSV record with the configuration, seed, git commit,
environment, and all tracked metrics. See `research/methodology/`.
