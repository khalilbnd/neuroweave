r"""Layer-wise allocation of a global connection budget.

Given layers with :math:`N_l = n^{l-1} n^l` possible connections and a global density
:math:`D`, an allocation chooses per-layer active counts :math:`k_l` with

.. math:: \sum_l k_l = K = \operatorname{round}\Big(D \sum_l N_l\Big), \qquad 0 \le k_l \le N_l .

* **Uniform**: every layer gets density :math:`D`.
* **Erdős–Rényi (ER)** (Mocanu et al., 2018): :math:`d_l = \min(1, \varepsilon\,(n^{l-1}+n^l)/(n^{l-1} n^l))`.
  Small layers get higher density. SET specifies :math:`\varepsilon` directly; RigL scales
  it to meet a global density. The normalisation used here (iteratively capping layers
  at :math:`d_l = 1`) is NeuroWeave's choice, since RigL does not state it.

Real-valued targets are turned into integers by :func:`allocate_integer_budget`, which
preserves the global total exactly. ALCB will reuse it.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

LayerShape = tuple[int, int]


def _sizes(shapes: Sequence[LayerShape]) -> list[int]:
    if not shapes:
        raise ValueError("at least one layer shape is required")
    for s in shapes:
        if len(s) != 2 or s[0] <= 0 or s[1] <= 0:
            raise ValueError(f"layer shapes must be positive (n_in, n_out) pairs, got {s}")
    return [s[0] * s[1] for s in shapes]


def _check_density(d: float) -> None:
    if not 0.0 <= d <= 1.0:
        raise ValueError(f"density must lie in [0, 1], got {d}")


def allocate_integer_budget(
    targets: npt.ArrayLike, total: int, capacities: Sequence[int]
) -> list[int]:
    r"""Round real ``targets`` to integers that sum to exactly ``total``, within capacities.

    Largest-remainder method (Hamilton apportionment). Start from
    :math:`\min(\lfloor t_l \rfloor, c_l)`, then hand out the remaining units one at a time
    to the layers with the largest fractional remainder :math:`t_l - k_l` that still have
    capacity. Ties go to the lower index, so the result is deterministic. Each
    :math:`k_l` differs from :math:`t_l` by less than 1 whenever the targets themselves
    respect the capacities and sum to ``total``.
    """
    t = np.asarray(targets, dtype=np.float64)
    caps = np.asarray(capacities, dtype=np.int64)
    if t.ndim != 1 or t.shape != caps.shape:
        raise ValueError("targets and capacities must be 1-D sequences of equal length")
    if np.any(t < 0) or not np.all(np.isfinite(t)):
        raise ValueError("targets must be finite and non-negative")
    if np.any(caps < 0):
        raise ValueError("capacities must be non-negative")
    if not 0 <= total <= int(caps.sum()):
        raise ValueError(f"total {total} must lie in [0, sum(capacities)={int(caps.sum())}]")

    counts = np.minimum(np.floor(t).astype(np.int64), caps)
    remaining = total - int(counts.sum())
    while remaining != 0:
        frac = t - counts
        if remaining > 0:
            eligible = np.flatnonzero(counts < caps)
            order = eligible[np.lexsort((eligible, -frac[eligible]))]
            chosen = order[:remaining]
            counts[chosen] += 1
        else:
            eligible = np.flatnonzero(counts > 0)
            order = eligible[np.lexsort((eligible, frac[eligible]))]
            chosen = order[:-remaining]
            counts[chosen] -= 1
        remaining = total - int(counts.sum())
    return [int(c) for c in counts]


def densities_to_counts(shapes: Sequence[LayerShape], densities: Sequence[float]) -> list[int]:
    """Integer active counts for per-layer ``densities``, preserving the rounded global total."""
    sizes = _sizes(shapes)
    if len(densities) != len(sizes):
        raise ValueError("one density per layer is required")
    for d in densities:
        _check_density(d)
    targets = [d * n for d, n in zip(densities, sizes, strict=True)]
    return allocate_integer_budget(targets, round(sum(targets)), sizes)


def uniform_densities(shapes: Sequence[LayerShape], density: float) -> list[float]:
    _sizes(shapes)
    _check_density(density)
    return [density] * len(shapes)


def erdos_renyi_densities_from_epsilon(shapes: Sequence[LayerShape], epsilon: float) -> list[float]:
    r"""SET's parametrisation: :math:`d_l = \min(1, \varepsilon (n^{l-1}+n^l)/(n^{l-1}n^l))`."""
    _sizes(shapes)
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    return [min(1.0, epsilon * (a + b) / (a * b)) for a, b in shapes]


def erdos_renyi_densities(shapes: Sequence[LayerShape], density: float) -> list[float]:
    r"""ER densities scaled so that :math:`\sum_l d_l N_l = D \sum_l N_l`.

    Solves for :math:`\varepsilon`. Any layer whose density would exceed 1 is made dense and
    removed from the problem, and :math:`\varepsilon` is re-solved for the rest.
    """
    sizes = _sizes(shapes)
    _check_density(density)
    raw = [(a + b) / (a * b) for a, b in shapes]
    budget = density * sum(sizes)
    dense: set[int] = set()
    while True:
        free = [i for i in range(len(shapes)) if i not in dense]
        remaining = budget - sum(sizes[i] for i in dense)
        denom = sum(raw[i] * sizes[i] for i in free)
        eps = remaining / denom if denom > 0 else 0.0
        overflow = {i for i in free if eps * raw[i] > 1.0}
        if not overflow:
            break
        dense |= overflow
    return [1.0 if i in dense else eps * raw[i] for i in range(len(shapes))]
