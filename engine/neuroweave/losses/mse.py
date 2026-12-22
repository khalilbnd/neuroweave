r"""Mean squared error.

For predictions and targets :math:`\hat Y, Y \in \mathbb{R}^{N \times K}`, averaged over
*all* :math:`NK` elements:

.. math::
    L = \frac{1}{NK} \sum_{i,k} (\hat y_{ik} - y_{ik})^2, \qquad
    \frac{\partial L}{\partial \hat y_{ik}} = \frac{2}{NK} (\hat y_{ik} - y_{ik})
"""

import numpy as np
import numpy.typing as npt

from neuroweave.losses.base import Loss
from neuroweave.tensor.types import FloatArray
from neuroweave.tensor.validation import as_float_array, require_cache


class MSELoss(Loss):
    def __init__(self) -> None:
        self._diff: FloatArray | None = None

    def forward(self, predictions: FloatArray, targets: npt.ArrayLike) -> float:
        pred = as_float_array(predictions, "predictions")
        tgt = as_float_array(targets, "targets")
        if pred.shape != tgt.shape:
            raise ValueError(f"predictions {pred.shape} and targets {tgt.shape} differ in shape")
        if pred.size == 0:
            raise ValueError("MSELoss received an empty batch")
        self._diff = pred - tgt
        return float(np.mean(self._diff * self._diff))

    def backward(self) -> FloatArray:
        diff = require_cache(self._diff, self)
        out: FloatArray = (2.0 / diff.size) * diff
        return out
