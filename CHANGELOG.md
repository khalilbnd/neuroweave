# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow
[Semantic Versioning](https://semver.org/) once it reaches 1.0.

## [Unreleased]

### Added (pilot study and technical report)
- `experiments/digits_pilot.py`: 130-run pilot (dense, static sparse, SET, SET with equal
  budget, RigL; densities 0.1/0.2/0.4; seeds 0–9) with paired t-tests, Holm correction and
  Wilcoxon checks. Recorded outputs and the pre-specified protocol are in
  `research/results/2026-12-22-digits-pilot/`.
- Technical report (LaTeX source, figure/table generator and PDF) in
  `research/papers/neuroweave-tech-report/`, published on ResearchGate.
- Digits example: `set_final_prune` option (equal-budget SET) and a measured
  inference-latency field.

### Added (Phase 2: sparse neural networks)
- `SparseDense` layer: connectivity mask, masked forward and gradient, unmasked
  `dense_weight_grad`, exactly-zero inactive weights, validated `rewire`.
- `neuroweave.topology`: exact-count random masks; uniform and Erdős–Rényi layer-wise
  densities; largest-remainder integer budget allocation; magnitude and SET signed
  pruning; random and gradient regrowth; cosine-decay and interval schedules.
- `neuroweave.algorithms`: `SET` and `RigL` as training callbacks, with per-update
  `TopologyUpdate` history. Deviations from the papers are documented.
- Training callbacks (`Callback`, `TrainState`, `fit(..., callbacks=...)`) and a
  `DensityMonitor`.
- `Optimizer.reset_state` (momentum reset for pruned and regrown connections).
- `neuroweave.metrics.sparsity_report` and `count_active_parameters`.
- Digits example: `--algorithm {dense,static,set,rigl}` and `--density`.
- Docs: sparse connectivity math, SET and RigL pages with deviation tables.

### Changed
- `Dense` exposes `_effective_weight` / `_store_weight_grad` hooks (no numerical change;
  the dense Digits result is bit-identical).

### Added (Phases 0-1)
- Monorepo structure: `engine/`, `studio/`, `experiments/`, `research/`, `docs/`,
  `examples/`, `scripts/`.
- Python packaging with a `uv.lock` lockfile; Ruff, strict mypy, pytest configuration.
- `neuroweave` engine (NumPy-only):
  - `Parameter`, seeded RNG helpers, input validation.
  - `Dense` layer with Glorot, He and LeCun initializers.
  - `ReLU`, `Sigmoid`, `Tanh` and `Softmax` layers with stable functional forms.
  - `MSELoss` and `CrossEntropyLoss` (from logits or probabilities; hard or soft targets).
  - `Sequential` model with manual backpropagation, `predict`, `state_dict`.
  - `SGD` with momentum and L2 weight decay.
  - Finite-difference gradient checking (`check_layer_gradients`, `check_model_gradients`).
  - `fit` / `evaluate` training loops, stratified splitting, mini-batching, standardization.
  - Accuracy and confusion-matrix metrics.
  - Pickle-free `.npz` state serialization with JSON metadata.
- Reproducible Digits MLP example (`examples/digits_mlp.py`).
- Test suite (110 tests), including gradient checks for every layer, loss and composite model.
- MkDocs documentation with mathematical derivations.
- Research scaffolding: literature review (first pass, unverified), hypotheses,
  methodology draft.
- Studio TypeScript toolchain (strict `tsconfig`, typecheck script). No UI yet.
- GitHub Actions CI, Dependabot, issue and PR templates, community files.
