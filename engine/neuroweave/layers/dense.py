r"""Fully connected (dense) layer.

Forward, for a batch :math:`X \in \mathbb{R}^{N \times n_\text{in}}`:

.. math:: Y = X W + \mathbf{1} b^\top, \qquad W \in \mathbb{R}^{n_\text{in}\times n_\text{out}},\ b \in \mathbb{R}^{n_\text{out}}

Backward, given :math:`G = \partial L / \partial Y`:

.. math::
    \frac{\partial L}{\partial W} = X^\top G, \qquad
    \frac{\partial L}{\partial b} = G^\top \mathbf{1}, \qquad
    \frac{\partial L}{\partial X} = G W^\top

Derivation: ``docs/math/backpropagation.md``.
"""

import numpy as np
import numpy.typing as npt

from neuroweave.layers.base import Layer, check_grad_shape, require_cache
from neuroweave.layers.initializers import get_initializer
from neuroweave.tensor.parameter import Parameter
from neuroweave.tensor.random import DEFAULT_DTYPE, SeedLike, make_rng
from neuroweave.tensor.types import FloatArray
from neuroweave.tensor.validation import as_float_array


class Dense(Layer):
    """Affine map ``y = x @ W + b``.

    Args:
        in_features: input width :math:`n_\\text{in}`.
        out_features: output width :math:`n_\\text{out}`.
        rng: seed or generator for weight initialization (required: no hidden randomness).
        weight_init: name of an initializer in :mod:`neuroweave.layers.initializers`.
        bias: whether to include the bias vector (initialized to zero).
        dtype: floating dtype of the parameters.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rng: SeedLike,
        weight_init: str = "he_normal",
        bias: bool = True,
        dtype: npt.DTypeLike = DEFAULT_DTYPE,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"in_features and out_features must be positive, got {in_features}, {out_features}"
            )
        if not np.issubdtype(np.dtype(dtype), np.floating):
            raise TypeError(f"dtype must be floating, got {dtype}")
        self.in_features = in_features
        self.out_features = out_features
        self.weight_init = weight_init
        init = get_initializer(weight_init)
        self.weight = Parameter(init(make_rng(rng), in_features, out_features, dtype), "weight")
        self.bias: Parameter | None = (
            Parameter(np.zeros(out_features, dtype=dtype), "bias") if bias else None
        )
        self._x: FloatArray | None = None
        self._w: FloatArray | None = None

    def forward(self, x: FloatArray) -> FloatArray:
        x = as_float_array(x, "Dense input", ndim=2)
        if x.shape[1] != self.in_features:
            raise ValueError(
                f"Dense expected input with {self.in_features} features, got shape {x.shape}"
            )
        self._x = x
        self._w = self._effective_weight()
        y: FloatArray = x @ self._w
        if self.bias is not None:
            y = y + self.bias.value
        return y

    def backward(self, grad_output: FloatArray) -> FloatArray:
        x = require_cache(self._x, self)
        w = require_cache(self._w, self)
        check_grad_shape(grad_output, (x.shape[0], self.out_features), self)
        self._store_weight_grad(x.T @ grad_output)
        if self.bias is not None:
            np.sum(grad_output, axis=0, out=self.bias.grad)
        grad_input: FloatArray = grad_output @ w.T
        return grad_input

    # Extension points used by SparseDense -------------------------------------------
    def _effective_weight(self) -> FloatArray:
        """The weight matrix used in the forward pass (``W`` here, ``W ⊙ M`` when masked)."""
        return self.weight.value

    def _store_weight_grad(self, full_grad: FloatArray) -> None:
        """Write ``∂L/∂W = Xᵀ G`` into ``weight.grad``."""
        self.weight.grad[...] = full_grad

    def parameters(self) -> list[Parameter]:
        return [self.weight] if self.bias is None else [self.weight, self.bias]

    def __repr__(self) -> str:
        return (
            f"Dense({self.in_features}, {self.out_features}, "
            f"bias={self.bias is not None}, weight_init={self.weight_init!r})"
        )
