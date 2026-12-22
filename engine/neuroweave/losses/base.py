"""The ``Loss`` contract.

A loss maps a batch of predictions and targets to a scalar. ``forward`` caches what
``backward`` needs; ``backward`` returns ``∂L/∂predictions`` with the shape of the
predictions. All NeuroWeave losses average over the batch, so the gradient carries a
``1/N`` factor and the learning rate is independent of batch size.
"""

from abc import ABC, abstractmethod

import numpy.typing as npt

from neuroweave.tensor.types import FloatArray


class Loss(ABC):
    @abstractmethod
    def forward(self, predictions: FloatArray, targets: npt.ArrayLike) -> float:
        """Return the scalar loss and cache intermediates for ``backward``."""

    @abstractmethod
    def backward(self) -> FloatArray:
        """Return ``∂L/∂predictions`` for the last ``forward`` call."""

    def __call__(self, predictions: FloatArray, targets: npt.ArrayLike) -> float:
        return self.forward(predictions, targets)

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
