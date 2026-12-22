# Sparse connectivity

## Masks, density and active parameters

A sparse dense layer keeps a binary **mask** $M \in \{0,1\}^{n_\text{in}\times n_\text{out}}$
next to its weights $W$. Only connections with $M_{ij} = 1$ are *active*.

| Quantity | Definition |
|---|---|
| active connections | $k = \lVert M\rVert_0 = \sum_{ij} M_{ij}$ |
| density | $d = k / (n_\text{in} n_\text{out})$ |
| sparsity | $s = 1 - d$ |
| active parameters (model) | $\sum_\text{sparse layers} k_l + \sum_\text{other params} \lvert\theta\rvert$ |

Biases are never sparsified, following SET and RigL, and they count fully as active
parameters. `neuroweave.metrics.sparsity_report(model)` returns all of these per layer.

## Forward and backward with a mask

With effective weights $\tilde W = W \odot M$:

$$
Y = X\tilde W + \mathbf{1}b^\top,\qquad
\frac{\partial L}{\partial W} = (X^\top G)\odot M,\qquad
\frac{\partial L}{\partial X} = G\tilde W^\top .
$$

This follows from the dense derivation in [backpropagation](backpropagation.md) with
$\partial \tilde w_{ij}/\partial w_{ij} = M_{ij}$.

The unmasked product $X^\top G$ is $\partial L / \partial \tilde W$. It is the sensitivity
of the loss to **every potential connection**, including inactive ones. An inactive
connection has value 0 and does not affect $Y$, yet its gradient is generally non-zero, and
that tells us how useful it would be to activate it. RigL's regrowth criterion is exactly
this quantity, so `SparseDense` stores it as `dense_weight_grad`. Computing it costs
nothing extra, because the dense kernel computes $X^\top G$ anyway.

### The zero invariant

Inactive weights are kept at exactly $0$:

* the mask zeroes the weight gradient, so plain SGD never changes an inactive weight;
* weight decay on a zero weight is zero;
* when a connection is pruned, its weight is set to $0$ **and its momentum is reset**.
  Without the reset, leftover momentum would keep moving the pruned weight;
* the forward pass multiplies by $M$ anyway, so the output stays correct even if the
  invariant were violated. A test does this on purpose.

## Initial masks

`random_mask(shape, k, rng)` places exactly $k$ active entries uniformly at random. Every
subset of size $k$ is equally likely. This differs from an Erdős–Rényi *graph*, where each
edge is present independently with probability $p$, so the edge count is itself random
(binomial). Exact counts keep connection budgets exact, which equal-budget comparisons
require.

## Layer-wise budget allocation

Given layers with $N_l = n^{l-1}n^l$ potential connections and a global density $D$:

* **Uniform**: $d_l = D$ for every layer.
* **Erdős–Rényi** (Mocanu et al., 2018):
  $d_l = \min\!\big(1, \varepsilon\,\tfrac{n^{l-1}+n^l}{n^{l-1}n^l}\big)$. Small layers get
  higher density. SET fixes $\varepsilon$ directly (e.g. $\varepsilon = 20$ for its MLPs);
  `erdos_renyi_densities_from_epsilon` implements that form. RigL instead scales the
  densities to meet a global $D$ but does not state the normalisation.
  `erdos_renyi_densities` solves $\sum_l d_l N_l = D\sum_l N_l$ for $\varepsilon$. Any layer
  whose density would exceed 1 is made dense and $\varepsilon$ is re-solved for the
  remaining layers. That procedure is NeuroWeave's choice.

### Integer allocation

Real targets $t_l = d_l N_l$ must become integers $k_l$ with $\sum_l k_l = K$ exactly and
$0 \le k_l \le N_l$. `allocate_integer_budget` uses the **largest-remainder (Hamilton)
method**:

1. $k_l \leftarrow \min(\lfloor t_l\rfloor, N_l)$;
2. while $\sum k_l < K$: give one unit to the layer with the largest remainder $t_l - k_l$
   that still has capacity (ties go to the lower layer index).

When the targets respect the capacities and sum to $K$, every $|k_l - t_l| < 1$. The tests
check the exact-total and capacity invariants on 200 random cases. ALCB (Phase 3) will
reuse this routine for its budget reallocation.

## Pruning and regrowth criteria

All criteria return flat indices and break ties by index, so they are deterministic.

| Criterion | Rule | Used by |
|---|---|---|
| `magnitude_prune_indices` | the $k$ active weights with smallest $\lvert w\rvert$ | RigL |
| `signed_prune_indices` | fraction $\zeta$ of the smallest positive weights, plus fraction $\zeta$ of the negative weights closest to 0, chosen separately | SET |
| `random_regrow_indices` | $k$ inactive positions, uniform without replacement | SET |
| `gradient_regrow_indices` | the $k$ inactive positions with largest $\lvert (X^\top G)_{ij}\rvert$ | RigL |

Regrowth candidates are the positions inactive **after** the prune step, so a connection
can be pruned and regrown in the same update. RigL's Algorithm 1 defines its candidates
this way. The `regrown_same` field of every `TopologyUpdate` counts these no-op swaps.

## Theoretical versus measured cost

A layer at density $d$ needs $d\,N n_\text{in} n_\text{out}$ multiply-accumulates in the
forward pass *in theory*. NeuroWeave still runs dense NumPy kernels on $W\odot M$, so
**measured** time does not fall with $d$ (it rises slightly because of the masking). The
two are always reported separately. Whether sparse kernels (for example SciPy CSR) pay off
at these sizes is a Phase 4 measurement question.

## Implementation

* `neuroweave/layers/sparse_dense.py`: the masked layer
* `neuroweave/topology/`: masks, allocation, pruning, regrowth, schedules
* `neuroweave/metrics/sparsity.py`: active-parameter counting and layer-wise density
* Tests: `test_sparse_dense.py`, `test_topology.py`, `test_callbacks.py`
