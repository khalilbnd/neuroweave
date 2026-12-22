"""The ``Optimizer`` contract: update parameters in place from their ``grad`` buffers."""

from abc import ABC, abstractmethod
from collections.abc import Iterable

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

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()
