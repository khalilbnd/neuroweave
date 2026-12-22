"""Classification metrics."""

import numpy as np
import numpy.typing as npt

from neuroweave.tensor.types import IntArray


def _labels(x: npt.ArrayLike, name: str) -> IntArray:
    arr = np.asarray(x)
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"{name} must be a 1-D array of integer labels, got {arr.dtype} {arr.shape}"
        )
    return arr


def predicted_labels(scores: npt.ArrayLike) -> IntArray:
    """Arg-max class per row of a ``(N, K)`` score/logit/probability matrix."""
    s = np.asarray(scores)
    if s.ndim != 2:
        raise ValueError(f"scores must be 2-D (N, K), got shape {s.shape}")
    out: IntArray = np.argmax(s, axis=1)
    return out


def accuracy(targets: npt.ArrayLike, predictions: npt.ArrayLike) -> float:
    """Fraction of predicted labels equal to the target labels."""
    t = _labels(targets, "targets")
    p = _labels(predictions, "predictions")
    if t.shape != p.shape:
        raise ValueError(f"targets {t.shape} and predictions {p.shape} differ in shape")
    if t.size == 0:
        raise ValueError("accuracy is undefined for an empty set")
    return float(np.mean(t == p))


def confusion_matrix(
    targets: npt.ArrayLike, predictions: npt.ArrayLike, num_classes: int
) -> IntArray:
    """``C[i, j]`` counts samples with true class ``i`` predicted as class ``j``."""
    t = _labels(targets, "targets")
    p = _labels(predictions, "predictions")
    if t.shape != p.shape:
        raise ValueError(f"targets {t.shape} and predictions {p.shape} differ in shape")
    for name, arr in (("targets", t), ("predictions", p)):
        if arr.size and (np.min(arr) < 0 or np.max(arr) >= num_classes):
            raise ValueError(f"{name} contain labels outside [0, {num_classes})")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (t, p), 1)
    return cm
