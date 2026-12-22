"""Dataset utilities: deterministic splitting, mini-batching, standardization, one-hot.

Dataset *loading* (Digits, MNIST, ...) lives in examples and experiments, so the engine
never depends on a dataset library.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from neuroweave.tensor.random import SeedLike, make_rng
from neuroweave.tensor.types import FloatArray, IntArray
from neuroweave.tensor.validation import as_float_array


def one_hot(labels: npt.ArrayLike, num_classes: int) -> FloatArray:
    y = np.asarray(labels)
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("labels must be a 1-D integer array")
    if y.size and (y.min() < 0 or y.max() >= num_classes):
        raise ValueError(f"labels must lie in [0, {num_classes})")
    out = np.zeros((y.size, num_classes), dtype=np.float64)
    out[np.arange(y.size), y] = 1.0
    return out


def iterate_minibatches(
    n: int, batch_size: int, rng: np.random.Generator | None = None, drop_last: bool = False
) -> Iterator[IntArray]:
    """Yield index arrays that partition ``range(n)`` into mini-batches.

    With ``rng`` the order is a fresh random permutation; without it, sequential order.
    Each index appears exactly once per pass (the last batch may be smaller unless
    ``drop_last``).
    """
    if n <= 0 or batch_size <= 0:
        raise ValueError(f"n and batch_size must be positive, got {n}, {batch_size}")
    order = rng.permutation(n) if rng is not None else np.arange(n)
    stop = n - n % batch_size if drop_last else n
    for start in range(0, stop, batch_size):
        yield order[start : start + batch_size]


@dataclass(frozen=True)
class Split:
    x_train: FloatArray
    y_train: npt.NDArray[np.generic]
    x_val: FloatArray
    y_val: npt.NDArray[np.generic]
    x_test: FloatArray
    y_test: npt.NDArray[np.generic]


def train_val_test_split(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    *,
    val_fraction: float,
    test_fraction: float,
    rng: SeedLike,
    stratify: bool = True,
) -> Split:
    """Shuffle and split a dataset into train / validation / test subsets.

    With ``stratify=True`` (requires 1-D integer labels) each class is split separately
    in the same proportions, so class frequencies are preserved in every subset up to
    rounding. Subset sizes per class are ``round(n_c * fraction)``.
    """
    x_arr = as_float_array(x, "x")
    y_arr = np.asarray(y)
    if len(x_arr) != len(y_arr):
        raise ValueError(f"x and y have different lengths: {len(x_arr)} vs {len(y_arr)}")
    if not (0 <= val_fraction < 1 and 0 <= test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("fractions must be in [0, 1) and sum to less than 1")
    gen = make_rng(rng)

    if stratify:
        if y_arr.ndim != 1 or not np.issubdtype(y_arr.dtype, np.integer):
            raise ValueError("stratify=True requires 1-D integer labels")
        groups = [np.flatnonzero(y_arr == c) for c in np.unique(y_arr)]
    else:
        groups = [np.arange(len(y_arr))]

    parts: tuple[list[IntArray], list[IntArray], list[IntArray]] = ([], [], [])
    for group in groups:
        idx = gen.permutation(group)
        n_test = round(len(idx) * test_fraction)
        n_val = round(len(idx) * val_fraction)
        parts[2].append(idx[:n_test])
        parts[1].append(idx[n_test : n_test + n_val])
        parts[0].append(idx[n_test + n_val :])
    train, val, test = (gen.permutation(np.concatenate(p)) for p in parts)
    return Split(x_arr[train], y_arr[train], x_arr[val], y_arr[val], x_arr[test], y_arr[test])


class Standardizer:
    """Per-feature standardization ``(x - mean) / std`` fitted on training data only.

    Features with zero variance (e.g. always-blank pixels) get ``std = 1`` so they map to 0
    instead of producing NaN.
    """

    def __init__(self) -> None:
        self.mean: FloatArray | None = None
        self.std: FloatArray | None = None

    def fit(self, x: npt.ArrayLike) -> "Standardizer":
        x_arr = as_float_array(x, "x", ndim=2)
        if len(x_arr) == 0:
            raise ValueError("cannot fit Standardizer on an empty array")
        self.mean = x_arr.mean(axis=0)
        std = x_arr.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)
        return self

    def transform(self, x: npt.ArrayLike) -> FloatArray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Standardizer.transform() called before fit()")
        x_arr = as_float_array(x, "x", ndim=2)
        out: FloatArray = (x_arr - self.mean) / self.std
        return out

    def fit_transform(self, x: npt.ArrayLike) -> FloatArray:
        return self.fit(x).transform(x)
