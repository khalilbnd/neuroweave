"""The ``Optimizer`` contract: update parameters in place from their ``grad`` buffers."""

from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from neuroweave.tensor.parameter import Parameter


class Optimizer(ABC):
    def __init__(self, params: Iterable[Parameter]) -> None:
        self.params: list[Parameter] = list(params)
        if not self.params:
            raise ValueError("optimizer received an empty parameter list")
        if len({id(p) for p in self.params}) != len(self.params):
            raise ValueError("optimizer received the same Parameter more than once")

    @abstractmethod
    def step(self) -> None:
        """Apply one update using the current gradients."""

    def reset_state(self, param: Parameter, where: npt.NDArray[np.bool_]) -> None:
        """Clear per-element optimizer state (e.g. momentum) of ``param`` where ``where`` is True.

        Sparse training calls this for pruned and regrown connections so that stale momentum
        cannot move a pruned weight away from zero or kick a regrown weight. Optimizers
        without per-element state need not override it.
        """
        del param, where

    def _index_of(self, param: Parameter) -> int:
        for i, p in enumerate(self.params):
            if p is param:
                return i
        raise ValueError(f"{param!r} is not managed by this optimizer")

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()
