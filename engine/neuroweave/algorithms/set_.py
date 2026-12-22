r"""Sparse Evolutionary Training (SET).

Mocanu, Mocanu, Stone, Nguyen, Gibescu, Liotta. *Scalable training of artificial neural
networks with adaptive sparse connectivity inspired by network science.* Nature
Communications 9, 2383 (2018). doi:10.1038/s41467-018-04316-3, arXiv:1707.04780.

Published procedure (Algorithm 1 of the paper), applied to each sparse layer after every
training epoch :math:`e`:

1. remove a fraction :math:`\zeta` of the smallest positive weights,
2. remove a fraction :math:`\zeta` of the largest negative weights,
3. if :math:`e` is not the last epoch, add new random connections, as many as were removed.

The paper uses :math:`\zeta = 0.3` for MLPs. After the last epoch it keeps the topology
from the final removal **without** regrowth, so the final network has fewer connections
than during training.

Deviations and unspecified details (see ``docs/algorithms/set.md``):

* **Initial topology.** SET samples an Erdős–Rényi graph in which every edge is present
  independently. NeuroWeave places an *exact* number of edges uniformly at random. The ER
  per-layer *density* is available through
  :func:`neuroweave.topology.erdos_renyi_densities_from_epsilon`.
* **Values of regrown weights** are not stated in the paper. NeuroWeave draws them from
  the layer's own initializer (default He-normal over the dense fan-in/fan-out).
* **Momentum of changed connections** is reset (not stated in the paper).
* ``prune_after_last_epoch=False`` skips the final update entirely, which keeps the
  connection budget fixed. Phase 4 needs this for equal-budget comparisons; it is not
  part of the published method.
"""

from collections.abc import Sequence

import numpy as np

from neuroweave.algorithms.base import DynamicSparseAlgorithm
from neuroweave.layers.initializers import get_initializer
from neuroweave.layers.sparse_dense import SparseDense
from neuroweave.optimizers.base import Optimizer
from neuroweave.tensor.random import SeedLike, make_rng
from neuroweave.tensor.types import FloatArray, IntArray
from neuroweave.topology.pruning import signed_prune_indices
from neuroweave.topology.regrowth import random_regrow_indices
from neuroweave.training.callbacks import TrainState


class SET(DynamicSparseAlgorithm):
    def __init__(
        self,
        layers: Sequence[SparseDense],
        optimizer: Optimizer,
        *,
        rng: SeedLike,
        zeta: float = 0.3,
        prune_after_last_epoch: bool = True,
    ) -> None:
        super().__init__(layers, optimizer)
        if not 0.0 < zeta < 1.0:
            raise ValueError(f"zeta must lie in (0, 1), got {zeta}")
        self.zeta = zeta
        self.prune_after_last_epoch = prune_after_last_epoch
        self.rng = make_rng(rng)

    def on_epoch_end(self, state: TrainState) -> None:
        last = state.is_last_epoch
        if last and not self.prune_after_last_epoch:
            return
        for i, layer in enumerate(self.layers):
            drop = signed_prune_indices(layer.weight.value, layer.mask, self.zeta)
            grow: IntArray
            values: FloatArray
            if last:
                grow = np.empty(0, dtype=np.int64)
                values = np.empty(0)
            else:
                after_drop = layer.mask.copy()
                np.put(after_drop, drop, False)
                grow = random_regrow_indices(after_drop, len(drop), self.rng)
                init = get_initializer(layer.weight_init)
                fresh = init(
                    self.rng, layer.in_features, layer.out_features, layer.weight.value.dtype
                )
                values = fresh.ravel()[grow]
            self._rewire(i, drop, grow, values, state)

    def __repr__(self) -> str:
        return f"SET(zeta={self.zeta}, layers={len(self.layers)})"
