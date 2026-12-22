r"""Stochastic gradient descent with optional momentum and L2 weight decay.

For each parameter :math:`\theta` with mini-batch gradient :math:`g_t`:

.. math::
    \tilde g_t = g_t + \lambda \theta_{t}, \qquad
    v_{t} = \mu v_{t-1} + \tilde g_t, \qquad
    \theta_{t+1} = \theta_t - \eta\, v_t, \qquad v_0 = 0

With :math:`\mu = 0` this is plain SGD, :math:`\theta_{t+1} = \theta_t - \eta \tilde g_t`.
This is the "heavy-ball" form used by PyTorch. For a constant learning rate it is
equivalent to the textbook form :math:`u_t = \mu u_{t-1} - \eta \tilde g_t`,
:math:`\theta_{t+1} = \theta_t + u_t` (substitute :math:`u_t = -\eta v_t`).

Weight decay is applied to every parameter passed in, biases included. Pass the bias
parameters to a separate optimizer if that is unwanted.
"""

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from neuroweave.optimizers.base import Optimizer
from neuroweave.tensor.parameter import Parameter
from neuroweave.tensor.types import FloatArray


class SGD(Optimizer):
    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params)
        if not (np.isfinite(lr) and lr > 0):
            raise ValueError(f"lr must be a positive finite number, got {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must lie in [0, 1), got {momentum}")
        if not (np.isfinite(weight_decay) and weight_decay >= 0):
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay}")
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self._velocity: list[FloatArray] | None = (
            [np.zeros_like(p.value) for p in self.params] if momentum > 0 else None
        )

    def step(self) -> None:
        for i, p in enumerate(self.params):
            g = p.grad + self.weight_decay * p.value if self.weight_decay else p.grad
            if self._velocity is not None:
                v = self._velocity[i]
                v *= self.momentum
                v += g
                g = v
            p.value -= self.lr * g

    def reset_state(self, param: Parameter, where: npt.NDArray[np.bool_]) -> None:
        index = self._index_of(param)
        if where.shape != param.shape:
            raise ValueError(f"where has shape {where.shape}, parameter has {param.shape}")
        if self._velocity is not None:
            self._velocity[index][where] = 0.0

    def __repr__(self) -> str:
        return f"SGD(lr={self.lr}, momentum={self.momentum}, weight_decay={self.weight_decay})"
