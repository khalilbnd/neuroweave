"""Dynamic sparse training algorithms, implemented as training callbacks.

* :class:`SET`: Sparse Evolutionary Training (Mocanu et al., 2018)
* :class:`RigL`: Rigged Lottery (Evci et al., 2020)

A *static* sparse baseline needs no algorithm: train ``SparseDense`` layers without a
callback and their masks never change.

ALCB (Phase 3) is not implemented yet.
"""

from neuroweave.algorithms.base import DynamicSparseAlgorithm, TopologyUpdate
from neuroweave.algorithms.rigl import RigL
from neuroweave.algorithms.set_ import SET

__all__ = ["SET", "DynamicSparseAlgorithm", "RigL", "TopologyUpdate"]
