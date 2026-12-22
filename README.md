# NeuroWeave

**A from-scratch NumPy neural network engine for research on adaptive sparse connectivity.**

[![CI](https://github.com/khalilbnd/neuroweave/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/khalilbnd/neuroweave/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-pre--alpha-orange)

NeuroWeave implements neural network training from first principles: hand-derived
backpropagation verified against finite differences, with no deep learning framework
underneath. It is built to investigate one question:

> **Can a neural network dynamically reorganize its connectivity during training to
> maintain competitive predictive performance while reducing active parameters and
> computational requirements?**

The proposed research direction, *Adaptive Layer-Wise Connectivity Budgeting (ALCB)*, is
an **untested hypothesis**. Closely related methods already exist (notably DSR and Sparse
Momentum, which also reallocate parameters across layers). No novelty or superiority is
claimed. See [`research/`](research/).

## Status

| Area | State |
|---|---|
| **Implemented and verified** | Dense layer · ReLU, Sigmoid, Tanh, Softmax · MSE, cross-entropy · manual backpropagation · SGD (momentum, weight decay) · Glorot/He/LeCun initialization · finite-difference gradient checking · training loop with callbacks, metrics, `.npz` serialization · **sparse training:** `SparseDense` masks, uniform/Erdős–Rényi allocation with exact budgets, pruning and regrowth, active-parameter and layer-density tracking, **SET** and **RigL** (deviations documented) · reproducible Digits example (dense, static sparse, SET, RigL) |
| **Planned** | ALCB (Phase 3) · multi-seed experiment suite on MNIST/Fashion-MNIST (Phase 4) · local API and React Research Studio (Phase 5) |
| **Experimental research** | Hypotheses and protocol drafted in [`research/`](research/). **No experiments run, no results.** |

## Quick start

```bash
cd engine
uv sync                     # locked environment: NumPy + dev tools
uv run pytest               # full suite, including gradient checks
uv run python ../examples/digits_mlp.py --seed 0
```

```python
import numpy as np
import neuroweave as nw

model = nw.Sequential([nw.Dense(64, 64, rng=0), nw.ReLU(), nw.Dense(64, 10, rng=1)])
loss = nw.CrossEntropyLoss()
opt = nw.SGD(model.parameters(), lr=0.05, momentum=0.9)
history = nw.fit(model, loss, opt, x_train, y_train, epochs=30, batch_size=32, rng=2)

# Every derivative can be checked against central finite differences:
for result in nw.check_model_gradients(model, loss, x_train[:8], y_train[:8]):
    print(result)
```

Sparse training uses the same loop. A dynamic sparse algorithm is a callback:

```python
from neuroweave.algorithms import RigL

l1, l2 = nw.SparseDense(64, 64, rng=0, density=0.2), nw.SparseDense(64, 10, rng=1, density=0.2)
model = nw.Sequential([l1, nw.ReLU(), l2])
opt = nw.SGD(model.parameters(), lr=0.05, momentum=0.9)
rigl = RigL([l1, l2], opt, drop_fraction=0.3, update_interval=100)
nw.fit(model, loss, opt, x_train, y_train, epochs=30, batch_size=32, rng=2, callbacks=[rigl])
```

See [installation](docs/installation.md), the [quick start](docs/quickstart.md), and the
[SET](docs/algorithms/set.md) and [RigL](docs/algorithms/rigl.md) pages.

## Principles

* **Mathematics implemented, not imported.** Core training uses NumPy only. PyTorch,
  TensorFlow, JAX and Keras are not dependencies. scikit-learn is used only to load
  datasets in examples.
* **Every derivative is verified.** Each layer, loss and composite model is checked against
  central differences (float64, relative error ≤ 1e-6; typically ~1e-10). The checker is
  itself tested on deliberately wrong gradients.
* **Reproducible by construction.** No global random state; seeded, independent streams;
  a locked dependency set. The same seed gives bit-identical training on a given platform.
* **Honest reporting.** No fabricated or illustrative numbers presented as measurements.
  Theoretical operation counts and measured runtimes are reported separately.
* **CPU-first.** Designed for a 6-core desktop CPU and 16 GB RAM. A GPU is never required.

## Repository layout

```
engine/       Python package `neuroweave` (NumPy-only core), tests, benchmarks
studio/       TypeScript Research Studio (Phase 5; toolchain only for now)
experiments/  experiment drivers and configurations (Phase 4)
research/     literature review, hypotheses, methodology, results, papers
examples/     runnable examples
docs/         MkDocs documentation, including mathematical derivations
scripts/      developer scripts
```

Details: [architecture](docs/architecture.md).

## Documentation

The mathematical documentation covers [forward propagation](docs/math/forward-propagation.md),
[backpropagation and the chain rule](docs/math/backpropagation.md),
[activations](docs/math/activations.md), [losses](docs/math/losses.md),
[initialization](docs/math/initialization.md), [optimization](docs/math/optimization.md)
[gradient checking](docs/math/gradient-checking.md) and
[sparse connectivity](docs/math/sparse-connectivity.md). Build the site locally with:

```bash
cd engine && uv sync --group docs && uv run mkdocs build --strict -f ../mkdocs.yml
```

## Contributing

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and the
[code of conduct](CODE_OF_CONDUCT.md). Security issues: [SECURITY.md](SECURITY.md).

Suggested GitHub topics: `deep-learning`, `neural-networks`, `machine-learning`,
`sparse-neural-networks`, `backpropagation`, `numpy`, `research`, `optimization`, `python`,
`typescript`.

## License

[MIT](LICENSE)
