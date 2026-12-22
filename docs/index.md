# NeuroWeave

NeuroWeave is a neural network engine written from scratch in Python and NumPy. It is a
research codebase for studying **adaptive sparse connectivity**: whether a network can
reorganize its connections during training and stay competitive with fewer active
parameters.

!!! warning "Project status: pre-alpha (v0.1.0.dev0)"
    Only the **dense engine** (Phase 1) is implemented and verified. Sparse training (SET,
    RigL), the ALCB research algorithm, the experiment suite and the Research Studio are
    *planned* and listed on the [roadmap](roadmap.md). No research results exist yet.

## What is implemented

| Component | Status |
|---|---|
| Dense layer, ReLU / Sigmoid / Tanh / Softmax | Implemented, gradient-checked |
| MSE and cross-entropy (logits or probabilities) | Implemented, gradient-checked |
| Manual backpropagation through `Sequential` models | Implemented, gradient-checked end to end |
| SGD with momentum and L2 weight decay | Implemented, tested against hand computation |
| Deterministic initialization (Glorot, He, LeCun) | Implemented, tested |
| Finite-difference gradient checker | Implemented, and tested on known-wrong gradients |
| Training loop, evaluation, metrics, `.npz` state files | Implemented, tested |
| Reproducible Digits example | Implemented |

## Design principles

* **Every derivative is written by hand and verified numerically.** See
  [gradient checking](math/gradient-checking.md).
* **NumPy only in the core.** No PyTorch, TensorFlow, JAX or Keras. scikit-learn is used
  only to *load* datasets in examples.
* **Explicit randomness.** Every stochastic step takes a seeded `numpy.random.Generator`,
  and the same seed reproduces training bit for bit on the same platform.
* **No fabricated results.** Numbers appear in this project only when they come from a
  recorded, reproducible run.
