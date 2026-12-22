r"""Rigged Lottery (RigL).

Evci, Gale, Menick, Castro, Elsen. *Rigging the Lottery: Making All Tickets Winners.*
ICML 2020, pp. 471-481. arXiv:1911.11134.

Published procedure (Algorithm 1 of the paper). At every step :math:`t` with
:math:`t \bmod \Delta T = 0` and :math:`t < T_\text{end}`, for each sparse layer :math:`l`:

.. math::
    k = f_\text{decay}(t)\,(1 - s^l) N^l, \qquad
    I_\text{drop} = \operatorname{ArgTopK}(-|\theta^l|, k), \qquad
    I_\text{grow} = \operatorname{ArgTopK}_{i \notin \theta^l \setminus I_\text{drop}}(|\nabla_{\Theta^l} L_t|, k)

with :math:`f_\text{decay}(t) = \frac{\alpha}{2}(1 + \cos(t\pi / T_\text{end}))`. Newly
grown connections start at **zero**. Per-layer counts are preserved, and grow candidates
include just-dropped connections. Defaults follow the paper's experiments: :math:`\alpha =
0.3`, :math:`\Delta T = 100`, :math:`T_\text{end} \approx 3/4` of training.

Implementation notes (see ``docs/algorithms/rigl.md``):

* :math:`\nabla_{\Theta^l} L_t` is the dense mini-batch gradient :math:`X^\top G` from the
  step that just completed (``SparseDense.dense_weight_grad``). It is computed before that
  step's optimizer update, and the magnitudes used for dropping are read after it.
* :math:`k` is rounded to the nearest integer. The paper does not specify the rounding.
* Momentum of changed connections is reset (not stated in the paper).
"""

import math
from collections.abc import Sequence

import numpy as np

from neuroweave.algorithms.base import DynamicSparseAlgorithm
from neuroweave.layers.sparse_dense import SparseDense
from neuroweave.optimizers.base import Optimizer
from neuroweave.topology.pruning import magnitude_prune_indices
from neuroweave.topology.regrowth import gradient_regrow_indices
from neuroweave.topology.schedule import cosine_decay_fraction, is_update_step
from neuroweave.training.callbacks import TrainState


class RigL(DynamicSparseAlgorithm):
    def __init__(
        self,
        layers: Sequence[SparseDense],
        optimizer: Optimizer,
        *,
        drop_fraction: float = 0.3,
        update_interval: int = 100,
        end_fraction: float = 0.75,
        end_step: int | None = None,
    ) -> None:
        super().__init__(layers, optimizer)
        if not 0.0 < drop_fraction < 1.0:
            raise ValueError(f"drop_fraction must lie in (0, 1), got {drop_fraction}")
        if update_interval <= 0:
            raise ValueError(f"update_interval must be positive, got {update_interval}")
        if not 0.0 < end_fraction <= 1.0:
            raise ValueError(f"end_fraction must lie in (0, 1], got {end_fraction}")
        if end_step is not None and end_step <= 0:
            raise ValueError(f"end_step must be positive, got {end_step}")
        self.drop_fraction = drop_fraction
        self.update_interval = update_interval
        self.end_fraction = end_fraction
        self.end_step = end_step

    def on_train_begin(self, state: TrainState) -> None:
        if self.end_step is None:
            self.end_step = max(1, math.floor(self.end_fraction * state.total_steps))

    def on_step_end(self, state: TrainState) -> None:
        if self.end_step is None:
            raise RuntimeError("RigL.end_step is unset; pass end_step or train with fit()")
        if not is_update_step(state.step, self.update_interval, self.end_step):
            return
        fraction = cosine_decay_fraction(state.step, self.drop_fraction, self.end_step)
        for i, layer in enumerate(self.layers):
            if layer.dense_weight_grad is None:
                raise RuntimeError(f"{layer!r} has no dense gradient; run backward() first")
            k = round(fraction * layer.num_active)
            drop = magnitude_prune_indices(layer.weight.value, layer.mask, k)
            after_drop = layer.mask.copy()
            np.put(after_drop, drop, False)
            grow = gradient_regrow_indices(layer.dense_weight_grad, after_drop, k)
            self._rewire(i, drop, grow, np.zeros(k), state)

    def __repr__(self) -> str:
        return (
            f"RigL(drop_fraction={self.drop_fraction}, update_interval={self.update_interval}, "
            f"end_step={self.end_step}, layers={len(self.layers)})"
        )
