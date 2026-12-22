"""The ``Layer`` contract.

A layer is a differentiable map ``y = f(x; θ)`` that operates on a mini-batch whose first
axis indexes samples. Backpropagation is manual: ``forward`` caches whatever ``backward``
needs, and ``backward`` receives ``∂L/∂y`` and returns ``∂L/∂x`` while writing ``∂L/∂θ``
into each parameter's ``grad`` (overwriting, never accumulating).

See ``docs/math/backpropagation.md`` for the derivation of this contract.
"""

from abc import ABC, abstractmethod

from neuroweave.tensor.parameter import Parameter
from neuroweave.tensor.types import FloatArray
from neuroweave.tensor.validation import require_cache

__all__ = ["Layer", "check_grad_shape", "require_cache"]


class Layer(ABC):
    """Base class for all layers."""

    def __init__(self) -> None:
        self.training = True

    @abstractmethod
    def forward(self, x: FloatArray) -> FloatArray:
        """Compute the layer output and cache the values needed by ``backward``."""

    @abstractmethod
    def backward(self, grad_output: FloatArray) -> FloatArray:
        """Given ``∂L/∂y`` for the last ``forward`` call, return ``∂L/∂x``."""

    def parameters(self) -> list[Parameter]:
        """Trainable parameters of this layer, in a stable order."""
        return []

    def train(self, mode: bool = True) -> None:
        self.training = mode

    def eval(self) -> None:
        self.train(False)

    def __call__(self, x: FloatArray) -> FloatArray:
        return self.forward(x)

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def check_grad_shape(grad_output: FloatArray, expected: tuple[int, ...], layer: Layer) -> None:
    if grad_output.shape != expected:
        raise ValueError(
            f"{type(layer).__name__}.backward(): grad_output has shape {grad_output.shape}, "
            f"expected {expected} (the shape of the last forward output)"
        )
