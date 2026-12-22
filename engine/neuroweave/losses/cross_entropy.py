r"""Categorical cross-entropy.

Targets :math:`T \in \mathbb{R}^{N\times K}` are probability rows (one-hot or soft labels);
integer class labels of shape ``(N,)`` are converted to one-hot rows.

**From logits** (default, recommended). With :math:`P = \mathrm{softmax}(Z)` row-wise:

.. math::
    L = -\frac{1}{N}\sum_{i,k} t_{ik} \log p_{ik}, \qquad
    \frac{\partial L}{\partial z_{ik}} = \frac{1}{N}(p_{ik} - t_{ik})

The log-probabilities come from a stable log-softmax, so the loss is finite for any finite
logits. The simple gradient needs :math:`\sum_k t_{ik} = 1`, which is validated.

**From probabilities** (``from_logits=False``), for use after an explicit ``Softmax`` layer:

.. math::
    L = -\frac{1}{N}\sum_{i,k} t_{ik} \log \tilde p_{ik}, \qquad
    \frac{\partial L}{\partial p_{ik}} = -\frac{t_{ik}}{N \tilde p_{ik}},
    \qquad \tilde p = \max(p, \varepsilon)

The clipping at :math:`\varepsilon` avoids :math:`\log 0`. The reported gradient is exact
wherever :math:`p_{ik} > \varepsilon`.

Derivation: ``docs/math/losses.md``.
"""

import numpy as np
import numpy.typing as npt

from neuroweave.activations.functional import log_softmax
from neuroweave.losses.base import Loss
from neuroweave.tensor.types import FloatArray
from neuroweave.tensor.validation import as_float_array, require_cache

_ROW_SUM_TOL = 1e-6


def targets_to_distribution(targets: npt.ArrayLike, num_classes: int, n: int) -> FloatArray:
    """Validate targets and return them as an ``(n, num_classes)`` float matrix."""
    t = np.asarray(targets)
    if t.ndim == 1:
        if not np.issubdtype(t.dtype, np.integer):
            raise TypeError(f"1-D targets must be integer class labels, got dtype {t.dtype}")
        if t.shape[0] != n:
            raise ValueError(f"expected {n} labels, got {t.shape[0]}")
        if t.size and (t.min() < 0 or t.max() >= num_classes):
            raise ValueError(f"labels must lie in [0, {num_classes}), got [{t.min()}, {t.max()}]")
        dist = np.zeros((n, num_classes), dtype=np.float64)
        dist[np.arange(n), t] = 1.0
        return dist
    if t.ndim == 2:
        probs = as_float_array(t, "targets")
        if probs.shape != (n, num_classes):
            raise ValueError(f"targets shape {probs.shape} != predictions shape {(n, num_classes)}")
        if np.any(probs < 0):
            raise ValueError("target probabilities must be non-negative")
        if not np.allclose(probs.sum(axis=1), 1.0, atol=_ROW_SUM_TOL, rtol=0.0):
            raise ValueError("each target row must sum to 1")
        return probs
    raise ValueError(f"targets must be 1-D labels or 2-D probabilities, got shape {t.shape}")


class CrossEntropyLoss(Loss):
    """Mean categorical cross-entropy over a batch.

    Args:
        from_logits: if ``True`` (default) predictions are unnormalized logits; otherwise
            they are probabilities (e.g. the output of a ``Softmax`` layer).
        eps: lower clipping bound for probabilities when ``from_logits=False``.
    """

    def __init__(self, from_logits: bool = True, eps: float = 1e-12) -> None:
        if not 0.0 < eps < 1.0:
            raise ValueError(f"eps must lie in (0, 1), got {eps}")
        self.from_logits = from_logits
        self.eps = eps
        self._cache: tuple[FloatArray, FloatArray] | None = None

    def forward(self, predictions: FloatArray, targets: npt.ArrayLike) -> float:
        pred = as_float_array(predictions, "predictions", ndim=2)
        n, k = pred.shape
        if n == 0:
            raise ValueError("CrossEntropyLoss received an empty batch")
        t = targets_to_distribution(targets, k, n)
        if self.from_logits:
            log_p = log_softmax(pred, axis=1)
            self._cache = (np.exp(log_p), t)
        else:
            if np.any(pred < 0) or np.any(pred > 1):
                raise ValueError(
                    "probabilities must lie in [0, 1]; pass from_logits=True for logits"
                )
            clipped = np.maximum(pred, self.eps)
            log_p = np.log(clipped)
            self._cache = (clipped, t)
        return float(-np.sum(t * log_p) / n)

    def backward(self) -> FloatArray:
        p, t = require_cache(self._cache, self)
        n = p.shape[0]
        out: FloatArray = (p - t) / n if self.from_logits else -t / (n * p)
        return out

    def __repr__(self) -> str:
        return f"CrossEntropyLoss(from_logits={self.from_logits})"
