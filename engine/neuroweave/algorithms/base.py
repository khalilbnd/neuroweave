"""Shared machinery for dynamic sparse training algorithms.

An algorithm is a training :class:`~neuroweave.training.Callback` that owns a list of
:class:`~neuroweave.layers.SparseDense` layers and periodically rewires them. Every
rewiring goes through :meth:`DynamicSparseAlgorithm._rewire`, which:

1. applies the drop/grow to the layer (mask and weights),
2. clears the optimizer state (momentum) of every changed connection. Neither SET nor
   RigL specifies this; NeuroWeave resets so that a pruned weight stays exactly 0 and a
   regrown weight starts without inherited momentum,
3. appends a :class:`TopologyUpdate` record to ``history``.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt

from neuroweave.layers.sparse_dense import SparseDense
from neuroweave.optimizers.base import Optimizer
from neuroweave.tensor.types import IntArray
from neuroweave.training.callbacks import Callback, TrainState


@dataclass(frozen=True)
class TopologyUpdate:
    """One rewiring of one layer."""

    step: int
    epoch: int
    layer: int  # index into the algorithm's layer list
    pruned: int
    grown: int
    regrown_same: int  # connections dropped and regrown in the same update (net no-op)
    active_after: int
    density_after: float


class DynamicSparseAlgorithm(Callback):
    def __init__(self, layers: Sequence[SparseDense], optimizer: Optimizer) -> None:
        if not layers:
            raise ValueError("at least one SparseDense layer is required")
        for layer in layers:
            if not isinstance(layer, SparseDense):
                raise TypeError(f"expected SparseDense layers, got {type(layer).__name__}")
        if len({id(layer) for layer in layers}) != len(layers):
            raise ValueError("the same layer appears more than once")
        managed = {id(p) for p in optimizer.params}
        for layer in layers:
            if id(layer.weight) not in managed:
                raise ValueError(f"{layer!r}: its weight is not managed by the optimizer")
        self.layers: list[SparseDense] = list(layers)
        self.optimizer = optimizer
        self.history: list[TopologyUpdate] = []

    def _rewire(
        self,
        index: int,
        drop: IntArray,
        grow: IntArray,
        grow_values: npt.ArrayLike,
        state: TrainState,
    ) -> None:
        layer = self.layers[index]
        layer.rewire(drop, grow, grow_values)
        changed = np.zeros(layer.mask.size, dtype=np.bool_)
        changed[drop] = True
        changed[grow] = True
        self.optimizer.reset_state(layer.weight, changed.reshape(layer.mask.shape))
        self.history.append(
            TopologyUpdate(
                step=state.step,
                epoch=state.epoch,
                layer=index,
                pruned=len(drop),
                grown=len(grow),
                regrown_same=int(np.intersect1d(drop, grow).size),
                active_after=layer.num_active,
                density_after=layer.density,
            )
        )

    def history_dicts(self) -> list[dict[str, float | int]]:
        return [asdict(u) for u in self.history]
