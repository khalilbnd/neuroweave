# RigL: Rigged Lottery

> U. Evci, T. Gale, J. Menick, P. S. Castro, E. Elsen. *Rigging the Lottery: Making All
> Tickets Winners.* Proceedings of the 37th International Conference on Machine Learning
> (ICML 2020), pp. 471–481. [arXiv:1911.11134](https://arxiv.org/abs/1911.11134).

The description below was checked against Section 3 and Algorithm 1 of the arXiv v3 HTML
version on 2026-12-22.

## Published method

At every step $t$ with $t \bmod \Delta T = 0$ and $t < T_\text{end}$, for each sparse
layer $l$ with sparsity $s^l$ and $N^l$ potential connections:

$$
k = f_\text{decay}(t)\,(1-s^l)\,N^l,\qquad
f_\text{decay}(t;\alpha,T_\text{end}) = \frac{\alpha}{2}\Big(1+\cos\frac{t\pi}{T_\text{end}}\Big)
$$

$$
I_\text{drop} = \operatorname{ArgTopK}(-|\theta^l|, k),\qquad
I_\text{grow} = \operatorname{ArgTopK}_{i\,\notin\,\theta^l\setminus I_\text{drop}}\big(|\nabla_{\Theta^l} L_t|, k\big)
$$

* $(1-s^l)N^l$ is the layer's active count, so $k$ is a fraction of the *active*
  connections, and drop and grow use the same $k$. Per-layer counts are preserved.
* Grow candidates are every position not still active after the drop, which includes
  just-dropped connections.
* $\nabla_{\Theta^l} L_t$ is the **dense** gradient on the current mini-batch.
* "Newly activated connections are initialized to zero and therefore don't affect the
  output of the network."
* Defaults in the paper's experiments: $\alpha = 0.3$, $\Delta T = 100$, $T_\text{end}$
  ≈ 3/4 of training.
* Sparsity distributions: *uniform* (the paper keeps the first layer dense in this
  setting) and *ERK*.

## NeuroWeave implementation

```python
from neuroweave.algorithms import RigL

algo = RigL(sparse_layers, optimizer, drop_fraction=0.3, update_interval=100, end_fraction=0.75)
fit(model, loss, optimizer, x, y, epochs=..., batch_size=..., rng=0, callbacks=[algo])
```

| Aspect | Paper | NeuroWeave | Status |
|---|---|---|---|
| Schedule | $f_\text{decay}$ cosine, every $\Delta T$ steps, $t < T_\text{end}$ | `cosine_decay_fraction`, `is_update_step` | faithful |
| $T_\text{end}$ | ≈ 3/4 of training | `floor(end_fraction · total_steps)`, or an explicit `end_step` | faithful |
| Drop | $k$ smallest $\lvert\theta\rvert$ | `magnitude_prune_indices` | faithful |
| Grow | $k$ largest dense $\lvert\nabla\rvert$ among non-active-after-drop | `gradient_regrow_indices` on `SparseDense.dense_weight_grad` | faithful |
| Grown values | 0 | 0 | faithful |
| Rounding of $k$ | not stated | nearest integer | **unspecified in the paper; NeuroWeave choice** |
| Gradient timing | gradient of $L_t$ | $X^\top G$ from step $t$'s backward pass (before step $t$'s optimizer update); magnitudes for the drop are read after the update | **minor ordering detail**, documented |
| Momentum of changed weights | not stated | reset to 0 | **unspecified in the paper; NeuroWeave choice** |
| Layer selection | uniform: first layer dense; ERK: all layers | the caller chooses which layers are `SparseDense`; allocation helpers in `neuroweave.topology` | equivalent; ERK for dense layers = ER |
| ERK normalisation | "scales with" (constant not given) | `erdos_renyi_densities`: iterative capping at density 1 | **unspecified in the paper; NeuroWeave choice** |

## Verification

`engine/tests/test_algorithms.py` checks:
- updates happen exactly at multiples of $\Delta T$ before $T_\text{end}$;
- the drop count follows the cosine schedule;
- the largest-gradient inactive connection is grown, at value 0;
- momentum of changed connections is reset;
- per-layer counts are preserved;
- inactive weights stay exactly 0.

Mutation checks confirmed these tests fail when the momentum reset or the gradient masking
is removed.
