# Roadmap

Status key: **Done**, verified and tested · **Planned**, not started.

## Phase 0: repository foundation (Done)
Monorepo layout, Python packaging with a lockfile, Ruff, strict mypy, pytest, TypeScript
tooling for the studio, GitHub Actions CI, MkDocs documentation, community files and
research scaffolding.

## Phase 1: dense engine (Done)
Dense layer, ReLU/Sigmoid/Tanh/Softmax, MSE and cross-entropy, manual backpropagation,
SGD (momentum, weight decay), deterministic initialization, finite-difference gradient
checking, training/evaluation loops, metrics, pickle-free serialization, and a
reproducible Digits example.

## Phase 2: sparse neural networks (Done)
`SparseDense` (masked weights and gradients, with the dense gradient kept for regrowth),
exact-count random masks, uniform and Erdős–Rényi layer-wise allocation with exact
integer budgets, magnitude and SET-style signed pruning, random and gradient regrowth,
cosine/interval schedules, active-parameter counting, layer-wise density monitoring,
training callbacks, and SET and RigL as independently tested algorithms. Deviations from
the papers are listed in the [SET](algorithms/set.md) and [RigL](algorithms/rigl.md) pages.

Masks are dense boolean arrays, and computation uses dense NumPy kernels on $W \odot M$.
Sparsity therefore reduces theoretical operation counts only. Whether SciPy sparse
kernels give measured speed-ups at these sizes is deferred to the Phase 4 benchmarks.

## Phase 3: ALCB research algorithm (Planned)
Adaptive Layer-Wise Connectivity Budgeting: layer utility signals, EMA smoothing,
softmax budget allocation with min/max density constraints, exact global budget
preservation under integer rounding, and stability constraints. **It is a hypothesis, not
an established method.** See `research/hypotheses/` and the related-work notes, which show
that DSR and SNFS already redistribute parameters across layers.

## Phase 4: experimental research (Planned)
Controlled comparison of dense, static sparse, SET, RigL and ALCB across multiple seeds,
on Digits, MNIST and Fashion-MNIST, with configuration serialization, CSV/JSON exports,
ablations and statistical tests.

## Phase 5: Research Studio (Planned)
React + TypeScript interface (Experiment Lab, Network Observatory, Learning Analytics,
Benchmark Explorer). It will talk to the engine through an optional local FastAPI +
WebSocket API, which will be documented before the UI is built.
