# SET: Sparse Evolutionary Training

> D. C. Mocanu, E. Mocanu, P. Stone, P. H. Nguyen, M. Gibescu, A. Liotta. *Scalable
> training of artificial neural networks with adaptive sparse connectivity inspired by
> network science.* Nature Communications, 2018. doi:10.1038/s41467-018-04316-3,
> [arXiv:1707.04780](https://arxiv.org/abs/1707.04780).

The description below was checked against the arXiv v2 preprint (accepted version,
June 2018) on 2026-12-22. The published Nature version was not accessible for comparison.

## Published method

Each fully connected layer is replaced by a sparse layer with an Erdős–Rényi topology,
where each connection is present with probability

$$
p(W^k_{ij}) = \frac{\varepsilon\,(n^k + n^{k-1})}{n^k\, n^{k-1}} .
$$

The paper uses $\varepsilon = 20$ for MLPs. After **each training epoch** $e$, every sparse
layer is evolved (Algorithm 1 of the paper):

1. remove a fraction $\zeta$ of the smallest positive weights;
2. remove a fraction $\zeta$ of the largest negative weights;
3. **if $e$ is not the last epoch**, add new random connections, as many as were removed.

The paper uses $\zeta = 0.3$. After training, "we keep the topology … obtained after the
last weight removal step, without adding new random connections". **The final network
therefore has fewer connections than during training.**

## NeuroWeave implementation

```python
from neuroweave.algorithms import SET

layers = [SparseDense(784, 1000, rng=0, density=0.04), ...]
algo = SET(layers, optimizer, rng=1, zeta=0.3)
fit(model, loss, optimizer, x, y, epochs=..., batch_size=..., rng=2, callbacks=[algo])
```

| Aspect | Paper | NeuroWeave | Status |
|---|---|---|---|
| Update timing | after every epoch | `on_epoch_end` | faithful |
| Removal | ζ of smallest positive and ζ of largest negative weights | `signed_prune_indices`, per sign class, counts rounded to nearest integer | faithful. Exact zeros count as positive (not addressed by the paper) |
| Regrowth | random, same number as removed | uniform without replacement among inactive positions (just-removed ones included) | faithful |
| Last epoch | removal without regrowth | same (default `prune_after_last_epoch=True`) | faithful |
| Initial topology | ER graph: independent edges, so the edge count is random | exact count, uniform placement (`SparseDense(density=...)`); ER *densities* via `erdos_renyi_densities_from_epsilon` | **deviation**, to keep budgets exact |
| New weight values | not stated | drawn from the layer's initializer (default He-normal, dense fan) | **unspecified in the paper; NeuroWeave choice** |
| Momentum of changed weights | not stated | reset to 0 | **unspecified in the paper; NeuroWeave choice** |
| Equal-budget mode | n/a | `prune_after_last_epoch=False` skips the final update | **extension**, for Phase 4 comparisons |
| Activation, dropout | SReLU, dropout 0.3 | not implemented (ReLU etc.; no dropout yet) | **out of scope** for now |

## Verification

`engine/tests/test_algorithms.py` checks:
- per-layer connection counts are preserved during training;
- the last epoch prunes without regrowing;
- regrown weights are non-zero random values;
- inactive weights stay exactly 0 under momentum and weight decay;
- determinism given the seed.

`engine/tests/test_topology.py` checks the signed pruning rule on hand-constructed weights.
It includes a case where SET's rule and magnitude pruning disagree.
