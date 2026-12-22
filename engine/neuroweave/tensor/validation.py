"""Input validation helpers shared by layers, losses and training utilities."""

from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from neuroweave.tensor.types import FloatArray


def as_float_array(
    x: npt.ArrayLike,
    name: str,
    *,
    ndim: int | None = None,
    dtype: npt.DTypeLike | None = None,
) -> FloatArray:
    """Convert ``x`` to a floating-point ndarray and validate its rank.

    Integer and boolean inputs are converted to ``float64``. Existing floating arrays keep
    their dtype unless ``dtype`` is given. No copy is made when none is needed.
    """
    arr: np.ndarray[Any, Any] = np.asarray(x) if dtype is None else np.asarray(x, dtype=dtype)
    if not np.issubdtype(arr.dtype, np.floating):
        if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
            arr = arr.astype(np.float64)
        else:
            raise TypeError(f"{name} must be numeric, got dtype {arr.dtype}")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got shape {arr.shape}")
    return arr


def check_finite(x: FloatArray, name: str) -> None:
    """Raise ``FloatingPointError`` if ``x`` contains NaN or infinity."""
    if not np.all(np.isfinite(x)):
        raise FloatingPointError(f"{name} contains NaN or infinite values")


T = TypeVar("T")


def require_cache(value: T | None, owner: object) -> T:
    """Return a value cached by ``forward``, or fail clearly if ``forward`` was never called."""
    if value is None:
        raise RuntimeError(f"{type(owner).__name__}.backward() called before forward()")
    return value
