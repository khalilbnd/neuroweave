r"""Connection pruning criteria. Every function returns *flat* indices into the weight matrix.

* :func:`magnitude_prune_indices`: the :math:`k` active connections with the smallest
  :math:`|w|`, as in RigL's drop step.
* :func:`signed_prune_indices`: SET's rule. Remove a fraction :math:`\zeta` of the
  smallest *positive* weights and, separately, a fraction :math:`\zeta` of the largest
  (closest to zero) *negative* weights.

Ties are broken by flat index (stable sort), so results are deterministic.
"""

import numpy as np

from neuroweave.tensor.types import FloatArray, IntArray
from neuroweave.topology.masks import BoolArray


def _smallest(values: FloatArray, candidates: IntArray, k: int) -> IntArray:
    """The ``k`` candidates with the smallest ``values``; ties go to the lower index."""
    order = np.argsort(values[candidates], kind="stable")
    out: IntArray = candidates[order[:k]]
    return out


def magnitude_prune_indices(weight: FloatArray, mask: BoolArray, k: int) -> IntArray:
    if weight.shape != mask.shape:
        raise ValueError("weight and mask shapes differ")
    active = np.flatnonzero(mask)
    if not 0 <= k <= active.size:
        raise ValueError(f"cannot prune {k} of {active.size} active connections")
    return _smallest(np.abs(weight).ravel(), active, k)


def signed_prune_indices(weight: FloatArray, mask: BoolArray, fraction: float) -> IntArray:
    """SET pruning. ``round(fraction * n_pos)`` of the active weights ``>= 0`` with the
    smallest value, plus ``round(fraction * n_neg)`` of the active weights ``< 0`` with
    the largest value. Exact zeros count as positive (the paper does not address them)."""
    if weight.shape != mask.shape:
        raise ValueError("weight and mask shapes differ")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must lie in [0, 1], got {fraction}")
    w = weight.ravel()
    active = np.flatnonzero(mask)
    positive = active[w[active] >= 0]
    negative = active[w[active] < 0]
    drop_pos = _smallest(w, positive, round(fraction * positive.size))
    drop_neg = _smallest(-w, negative, round(fraction * negative.size))
    out: IntArray = np.sort(np.concatenate([drop_pos, drop_neg]))
    return out
