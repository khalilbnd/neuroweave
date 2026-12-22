"""Trainable parameters."""

import numpy as np
import numpy.typing as npt

from neuroweave.tensor.types import FloatArray
from neuroweave.tensor.validation import as_float_array


class Parameter:
    """A trainable array with a gradient buffer of the same shape and dtype.

    ``value`` and ``grad`` are always updated *in place*. Code that holds a reference to
    ``value`` (an optimizer, or later a connectivity mask) keeps seeing the live array.

    Gradient semantics: a layer's ``backward`` *overwrites* ``grad`` with the gradient of
    the current mini-batch. Gradients are not accumulated across calls, so ``zero_grad`` is
    only needed when a caller deliberately wants to clear stale values.
    """

    __slots__ = ("grad", "name", "value")

    def __init__(self, value: npt.ArrayLike, name: str) -> None:
        if not name:
            raise ValueError("Parameter name must be a non-empty string")
        arr = as_float_array(value, f"Parameter {name!r}")
        # Own the memory so in-place updates never alias a caller's array.
        self.value: FloatArray = np.array(arr, copy=True)
        self.grad: FloatArray = np.zeros_like(self.value)
        self.name = name

    @property
    def shape(self) -> tuple[int, ...]:
        return self.value.shape

    @property
    def size(self) -> int:
        return int(self.value.size)

    def zero_grad(self) -> None:
        self.grad.fill(0.0)

    def __repr__(self) -> str:
        return f"Parameter(name={self.name!r}, shape={self.shape}, dtype={self.value.dtype})"
