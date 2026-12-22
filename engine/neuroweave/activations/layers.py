r"""Element-wise and softmax activation layers.

Each ``backward`` is the vector-Jacobian product :math:`J^\top g` for upstream gradient
:math:`g = \partial L / \partial y`:

==========  ==============================  =================================================
Layer       Forward                         Backward
==========  ==============================  =================================================
ReLU        :math:`\max(x, 0)`              :math:`g \odot \mathbb{1}[x > 0]` (0 at x = 0)
Sigmoid     :math:`\sigma(x)`               :math:`g \odot y (1 - y)`
Tanh        :math:`\tanh(x)`                :math:`g \odot (1 - y^2)`
Softmax     :math:`s = \mathrm{softmax}(x)` :math:`s \odot (g - \langle g, s \rangle)`
==========  ==============================  =================================================

Derivations: ``docs/math/activations.md``.
"""

import numpy as np
import numpy.typing as npt

from neuroweave.activations.functional import relu, sigmoid, softmax
from neuroweave.layers.base import Layer, check_grad_shape, require_cache
from neuroweave.tensor.types import FloatArray
from neuroweave.tensor.validation import as_float_array


class ReLU(Layer):
    """Rectified linear unit. The derivative at exactly 0 is taken to be 0."""

    def __init__(self) -> None:
        super().__init__()
        self._mask: npt.NDArray[np.bool_] | None = None

    def forward(self, x: FloatArray) -> FloatArray:
        x = as_float_array(x, "ReLU input")
        self._mask = x > 0
        return relu(x)

    def backward(self, grad_output: FloatArray) -> FloatArray:
        mask = require_cache(self._mask, self)
        check_grad_shape(grad_output, mask.shape, self)
        out: FloatArray = grad_output * mask
        return out


class Sigmoid(Layer):
    """Logistic sigmoid."""

    def __init__(self) -> None:
        super().__init__()
        self._y: FloatArray | None = None

    def forward(self, x: FloatArray) -> FloatArray:
        self._y = sigmoid(as_float_array(x, "Sigmoid input"))
        return self._y

    def backward(self, grad_output: FloatArray) -> FloatArray:
        y = require_cache(self._y, self)
        check_grad_shape(grad_output, y.shape, self)
        out: FloatArray = grad_output * y * (1.0 - y)
        return out


class Tanh(Layer):
    """Hyperbolic tangent."""

    def __init__(self) -> None:
        super().__init__()
        self._y: FloatArray | None = None

    def forward(self, x: FloatArray) -> FloatArray:
        self._y = np.tanh(as_float_array(x, "Tanh input"))
        return self._y

    def backward(self, grad_output: FloatArray) -> FloatArray:
        y = require_cache(self._y, self)
        check_grad_shape(grad_output, y.shape, self)
        out: FloatArray = grad_output * (1.0 - y * y)
        return out


class Softmax(Layer):
    """Softmax over ``axis`` (default: the last axis, i.e. over classes).

    For classification training prefer ``CrossEntropyLoss(from_logits=True)`` on raw
    logits: it fuses log-softmax and the loss, which is more stable and cheaper.
    """

    def __init__(self, axis: int = -1) -> None:
        super().__init__()
        self.axis = axis
        self._s: FloatArray | None = None

    def forward(self, x: FloatArray) -> FloatArray:
        self._s = softmax(as_float_array(x, "Softmax input"), axis=self.axis)
        return self._s

    def backward(self, grad_output: FloatArray) -> FloatArray:
        s = require_cache(self._s, self)
        check_grad_shape(grad_output, s.shape, self)
        dot = np.sum(grad_output * s, axis=self.axis, keepdims=True)
        out: FloatArray = s * (grad_output - dot)
        return out

    def __repr__(self) -> str:
        return f"Softmax(axis={self.axis})"
