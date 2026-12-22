r"""Connectivity masks.

A mask :math:`M \in \{0, 1\}^{n_\text{in} \times n_\text{out}}` marks which connections of a
weight matrix are *active*. The density is :math:`d = \lVert M \rVert_0 / (n_\text{in} n_\text{out})`
and the sparsity is :math:`s = 1 - d`.
"""

from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

BoolArray: TypeAlias = npt.NDArray[np.bool_]


def random_mask(shape: tuple[int, ...], num_active: int, rng: np.random.Generator) -> BoolArray:
    """A mask with exactly ``num_active`` active entries, placed uniformly at random.

    Every subset of size ``num_active`` is equally likely (sampling without replacement).
    Note the difference from SET's Erdős–Rényi graph, where each edge is present
    *independently*, so the edge count itself is random: an exact count keeps budgets exact.
    """
    size = int(np.prod(shape))
    if not 0 <= num_active <= size:
        raise ValueError(f"num_active must lie in [0, {size}], got {num_active}")
    mask = np.zeros(size, dtype=np.bool_)
    mask[rng.choice(size, size=num_active, replace=False)] = True
    return mask.reshape(shape)


def validate_mask(mask: npt.ArrayLike, shape: tuple[int, ...], name: str = "mask") -> BoolArray:
    """Return ``mask`` as an owned boolean array of ``shape``, or raise."""
    arr: np.ndarray[Any, Any] = np.asarray(mask)
    if arr.dtype != np.bool_:
        raise TypeError(f"{name} must have boolean dtype, got {arr.dtype}")
    if arr.shape != shape:
        raise ValueError(f"{name} has shape {arr.shape}, expected {shape}")
    return np.array(arr, dtype=np.bool_, copy=True)


def density(mask: BoolArray) -> float:
    return float(np.count_nonzero(mask)) / mask.size if mask.size else 0.0
