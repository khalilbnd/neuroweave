r"""Deterministic weight initializers.

For a weight matrix :math:`W \in \mathbb{R}^{n_\text{in} \times n_\text{out}}`:

=================  ==========================================================
``glorot_uniform``  :math:`U(-a, a)`, :math:`a = \sqrt{6 / (n_\text{in} + n_\text{out})}`
``glorot_normal``   :math:`\mathcal{N}(0, \sigma^2)`, :math:`\sigma = \sqrt{2 / (n_\text{in} + n_\text{out})}`
``he_uniform``      :math:`U(-a, a)`, :math:`a = \sqrt{6 / n_\text{in}}`
``he_normal``       :math:`\mathcal{N}(0, \sigma^2)`, :math:`\sigma = \sqrt{2 / n_\text{in}}`
``lecun_normal``    :math:`\mathcal{N}(0, \sigma^2)`, :math:`\sigma = \sqrt{1 / n_\text{in}}`
``zeros``           all zeros
=================  ==========================================================

Normal variants are *untruncated*. References: Glorot & Bengio (2010), He et al. (2015),
LeCun et al. (1998). See ``docs/math/initialization.md``.
"""

from collections.abc import Callable
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from neuroweave.tensor.types import FloatArray

Initializer: TypeAlias = Callable[[np.random.Generator, int, int, npt.DTypeLike], FloatArray]


def _check_fans(fan_in: int, fan_out: int) -> None:
    if fan_in <= 0 or fan_out <= 0:
        raise ValueError(f"fan_in and fan_out must be positive, got {fan_in}, {fan_out}")


def glorot_uniform(
    rng: np.random.Generator, fan_in: int, fan_out: int, dtype: npt.DTypeLike = np.float64
) -> FloatArray:
    _check_fans(fan_in, fan_out)
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(dtype, copy=False)


def glorot_normal(
    rng: np.random.Generator, fan_in: int, fan_out: int, dtype: npt.DTypeLike = np.float64
) -> FloatArray:
    _check_fans(fan_in, fan_out)
    std = np.sqrt(2.0 / (fan_in + fan_out))
    return rng.normal(0.0, std, size=(fan_in, fan_out)).astype(dtype, copy=False)


def he_uniform(
    rng: np.random.Generator, fan_in: int, fan_out: int, dtype: npt.DTypeLike = np.float64
) -> FloatArray:
    _check_fans(fan_in, fan_out)
    limit = np.sqrt(6.0 / fan_in)
    return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(dtype, copy=False)


def he_normal(
    rng: np.random.Generator, fan_in: int, fan_out: int, dtype: npt.DTypeLike = np.float64
) -> FloatArray:
    _check_fans(fan_in, fan_out)
    std = np.sqrt(2.0 / fan_in)
    return rng.normal(0.0, std, size=(fan_in, fan_out)).astype(dtype, copy=False)


def lecun_normal(
    rng: np.random.Generator, fan_in: int, fan_out: int, dtype: npt.DTypeLike = np.float64
) -> FloatArray:
    _check_fans(fan_in, fan_out)
    std = np.sqrt(1.0 / fan_in)
    return rng.normal(0.0, std, size=(fan_in, fan_out)).astype(dtype, copy=False)


def zeros(
    rng: np.random.Generator, fan_in: int, fan_out: int, dtype: npt.DTypeLike = np.float64
) -> FloatArray:
    del rng  # deterministic; signature kept uniform with the other initializers
    _check_fans(fan_in, fan_out)
    return np.zeros((fan_in, fan_out), dtype=dtype)


INITIALIZERS: dict[str, Initializer] = {
    "glorot_uniform": glorot_uniform,
    "glorot_normal": glorot_normal,
    "he_uniform": he_uniform,
    "he_normal": he_normal,
    "lecun_normal": lecun_normal,
    "zeros": zeros,
}


def get_initializer(name: str) -> Initializer:
    try:
        return INITIALIZERS[name]
    except KeyError:
        known = ", ".join(sorted(INITIALIZERS))
        raise ValueError(f"unknown initializer {name!r}; expected one of: {known}") from None
