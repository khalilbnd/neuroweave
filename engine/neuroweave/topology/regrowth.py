r"""Connection regrowth criteria. Every function returns *flat* indices of currently inactive
connections, given the mask **after** the prune step.

* :func:`random_regrow_indices`: uniform without replacement (SET).
* :func:`gradient_regrow_indices`: the :math:`k` inactive connections with the largest
  :math:`|\partial L / \partial w|` of the dense gradient (RigL).

Connections pruned in the same update are inactive after the prune step, so both criteria
may regrow them. That follows RigL's Algorithm 1, where candidates are
:math:`i \notin \theta \setminus I_\text{drop}`. SET's description ("add randomly new
connections") does not exclude them either.
"""

import numpy as np

from neuroweave.tensor.types import FloatArray, IntArray
from neuroweave.topology.masks import BoolArray


def _inactive(mask: BoolArray, k: int) -> IntArray:
    inactive = np.flatnonzero(~mask)
    if not 0 <= k <= inactive.size:
        raise ValueError(f"cannot regrow {k} of {inactive.size} inactive connections")
    return inactive


def random_regrow_indices(mask: BoolArray, k: int, rng: np.random.Generator) -> IntArray:
    inactive = _inactive(mask, k)
    out: IntArray = np.sort(rng.choice(inactive, size=k, replace=False))
    return out


def gradient_regrow_indices(dense_grad: FloatArray, mask: BoolArray, k: int) -> IntArray:
    if dense_grad.shape != mask.shape:
        raise ValueError("gradient and mask shapes differ")
    inactive = _inactive(mask, k)
    scores = np.abs(dense_grad).ravel()[inactive]
    # Largest scores first; the stable sort on the negated scores sends ties to the lower index.
    order = np.argsort(-scores, kind="stable")
    out: IntArray = inactive[order[:k]]
    return out
