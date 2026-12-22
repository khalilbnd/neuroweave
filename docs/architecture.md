# Architecture

## Repository layout

```
engine/            Python package (NumPy-only core), tests, benchmarks
  neuroweave/
    tensor/        Parameter, dtypes, seeded RNGs, input validation
    autograd/      finite-difference gradient checking (manual backprop lives in layers)
    layers/        Layer contract, Dense, SparseDense, Sequential, initializers
    activations/   stable functional forms + activation layers
    losses/        MSE, cross-entropy
    optimizers/    SGD
    training/      fit / evaluate loops, callbacks, monitors, splitting, batching
    metrics/       accuracy, confusion matrix, sparsity reports
    serialization/ pickle-free .npz state files
    topology/      masks, layer-wise budget allocation, pruning, regrowth, schedules
    algorithms/    SET, RigL as training callbacks (ALCB planned, Phase 3)
studio/            TypeScript Research Studio (Phase 5; tooling only)
experiments/       experiment configurations and drivers (Phase 4)
research/          literature review, hypotheses, methodology, results, papers
examples/          runnable examples (Digits MLP)
docs/              this documentation (MkDocs)
scripts/           developer scripts
```

The engine has **no dependency on the studio**. The studio will reach the engine only
through a documented local HTTP/WebSocket API (planned). That API will live in a separate
optional module, so importing `neuroweave` never pulls in a web framework.

## Core contracts

### `Parameter`
A `Parameter` holds a `value` array and a `grad` array of the same shape. Both are updated
**in place**, so references held by optimizers (and, later, connectivity masks) never go
stale.

### `Layer`
```text
forward(x)          -> y        caches what backward needs
backward(dL/dy)     -> dL/dx    writes dL/dθ into each Parameter.grad (overwrite)
parameters()        -> [Parameter]
```
Gradients are **overwritten, not accumulated**. That removes a whole class of stale-gradient
bugs, at the cost of forbidding weight sharing inside a model: `Sequential` rejects
duplicate layer instances. If weight sharing becomes necessary, accumulation semantics will
be added explicitly.

### `Loss`
```text
forward(predictions, targets) -> float
backward()                    -> dL/dpredictions
```
Every loss averages over the batch, so learning rates do not depend on batch size.

### `Optimizer`
`step()` reads `Parameter.grad` and updates `Parameter.value` in place.
`reset_state(param, where)` clears per-element state such as momentum. Sparse training
calls it for pruned and regrown connections.

### `Callback`
`fit` calls `on_train_begin`, `on_step_end` (after each optimizer step),
`on_epoch_end` and `on_train_end`. Dynamic sparse algorithms are callbacks, so the
training loop knows nothing about sparsity, and a static sparse model is simply
`SparseDense` layers trained without a callback.

### `SparseDense`
A `Dense` subclass with a boolean `mask`. The forward pass uses $W \odot M$, the weight
gradient is masked, and the unmasked $X^\top G$ is kept as `dense_weight_grad` for
gradient-based regrowth. Inactive weights are held at exactly 0. Topology changes go
through `rewire(drop, grow, values)`, which validates before mutating.

## Why manual backpropagation rather than a tape-based autograd?

For Phase 1 each layer implements its own vector-Jacobian product. This keeps every
derivative explicit, documented next to its formula, and individually gradient-checked.
Sparse training (Phase 2) needs direct control over weight gradients anyway: RigL, for
example, needs the gradient of *inactive* connections, which is \(X^\top G\) before
masking. A general tape-based autograd remains possible later in `neuroweave.autograd` if a
use case appears. It is deliberately not built speculatively.

## Numerical conventions

* Default dtype is `float64`. `float32` parameters are supported, but gradient checks
  require `float64`.
* Batches are row-major: the first axis indexes samples, and `Dense` computes \(XW + b\)
  with \(W \in \mathbb{R}^{n_\text{in} \times n_\text{out}}\).
* Every formula has exactly one implementation. For example, the softmax layer and the
  cross-entropy loss share `activations.functional`.
