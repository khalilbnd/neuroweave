"""Deterministic randomness.

NeuroWeave never touches NumPy's global random state. Every stochastic component
(initialization, shuffling, splitting) takes an explicit ``numpy.random.Generator``, so an
experiment is reproducible from its seed alone.
"""

from typing import TypeAlias

import numpy as np

#: Default floating-point type. float64 is used so that finite-difference gradient checks
#: are meaningful; see ``docs/math/gradient-checking.md``.
DEFAULT_DTYPE = np.float64

SeedLike: TypeAlias = int | np.random.Generator


def make_rng(seed: SeedLike) -> np.random.Generator:
    """Return a ``Generator`` for ``seed``.

    An existing ``Generator`` is returned unchanged (shared, not copied), so callers can
    thread one stream through several components. An ``int`` creates a new PCG64 stream.
    """
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int or numpy.random.Generator, got {type(seed)!r}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return np.random.default_rng(int(seed))
