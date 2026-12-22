r"""Finite-difference gradient checking.

The central difference

.. math:: \frac{\partial f}{\partial x_j} \approx \frac{f(x + h e_j) - f(x - h e_j)}{2h}

has truncation error :math:`O(h^2)` and floating-point round-off error of roughly
:math:`O(\epsilon_\text{mach} |f| / h)`. In float64 (:math:`\epsilon_\text{mach} \approx 2.2\times10^{-16}`)
with :math:`h = 10^{-6}` both are around :math:`10^{-10}` relative to the gradient scale,
so analytical and numerical gradients of a correct implementation agree to about
:math:`10^{-8}` or better. NeuroWeave therefore uses:

* comparison metric: :math:`r = \lVert a - n \rVert_2 / (\lVert a \rVert_2 + \lVert n \rVert_2)`
  (0 when both are 0);
* default tolerance: :math:`r \le 10^{-6}`, *or* an absolute error
  :math:`\max_j |a_j - n_j| \le 10^{-10}` for gradients that are essentially zero.

Checks are only meaningful in float64 and away from non-differentiable points (for example
ReLU at 0), so callers must choose inputs accordingly. See ``docs/math/gradient-checking.md``.

To check a layer in isolation, the scalar objective is the random projection
:math:`f(x) = \sum_{ij} R_{ij}\, \mathrm{layer}(x)_{ij}`, whose upstream gradient is exactly
:math:`R`. A fixed random :math:`R` exercises every output.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from neuroweave.layers.base import Layer
from neuroweave.layers.sequential import Sequential
from neuroweave.losses.base import Loss
from neuroweave.tensor.parameter import Parameter
from neuroweave.tensor.random import SeedLike, make_rng
from neuroweave.tensor.types import FloatArray

DEFAULT_EPS = 1e-6
DEFAULT_RTOL = 1e-6
DEFAULT_ATOL = 1e-10


@dataclass(frozen=True)
class GradCheckResult:
    """Comparison of one analytical gradient with its numerical estimate."""

    name: str
    relative_error: float
    max_abs_error: float
    rtol: float
    atol: float

    @property
    def passed(self) -> bool:
        return self.relative_error <= self.rtol or self.max_abs_error <= self.atol

    def __str__(self) -> str:
        status = "ok" if self.passed else "FAIL"
        return (
            f"[{status}] {self.name}: rel={self.relative_error:.3e} "
            f"abs={self.max_abs_error:.3e} (rtol={self.rtol:.0e}, atol={self.atol:.0e})"
        )


def numerical_gradient(
    f: Callable[[], float], x: FloatArray, eps: float = DEFAULT_EPS
) -> FloatArray:
    """Central-difference gradient of the scalar ``f()`` with respect to the array ``x``.

    ``x`` is perturbed **in place**, one element at a time, and always restored, even if
    ``f`` raises. ``f`` must read ``x`` (by closure) rather than a copy.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        original = x[idx]
        try:
            x[idx] = original + eps
            f_plus = f()
            x[idx] = original - eps
            f_minus = f()
        finally:
            x[idx] = original
        grad[idx] = (f_plus - f_minus) / (2.0 * eps)
    return grad


def compare_gradients(
    name: str,
    analytical: npt.ArrayLike,
    numerical: npt.ArrayLike,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> GradCheckResult:
    a = np.asarray(analytical, dtype=np.float64)
    n = np.asarray(numerical, dtype=np.float64)
    if a.shape != n.shape:
        raise ValueError(f"{name}: shapes differ, {a.shape} vs {n.shape}")
    diff = float(np.linalg.norm(a - n))
    scale = float(np.linalg.norm(a) + np.linalg.norm(n))
    rel = 0.0 if scale == 0.0 else diff / scale
    max_abs = float(np.max(np.abs(a - n))) if a.size else 0.0
    return GradCheckResult(name, rel, max_abs, rtol, atol)


def _require_float64(arrays: dict[str, FloatArray]) -> None:
    for name, arr in arrays.items():
        if arr.dtype != np.float64:
            raise TypeError(f"gradient checks require float64; {name} has dtype {arr.dtype}")


def _named_parameters(layer: Layer) -> list[tuple[str, Parameter]]:
    if isinstance(layer, Sequential):
        return list(layer.named_parameters())
    return [(p.name, p) for p in layer.parameters()]


def _check(
    objective: Callable[[], float],
    x: FloatArray,
    analytical: dict[str, FloatArray],
    params: list[tuple[str, Parameter]],
    *,
    eps: float,
    rtol: float,
    atol: float,
) -> list[GradCheckResult]:
    results = [
        compare_gradients(
            "input", analytical["input"], numerical_gradient(objective, x, eps), rtol, atol
        )
    ]
    for name, p in params:
        numeric = numerical_gradient(objective, p.value, eps)
        results.append(compare_gradients(name, analytical[name], numeric, rtol, atol))
    return results


def check_layer_gradients(
    layer: Layer,
    x: npt.ArrayLike,
    *,
    rng: SeedLike = 0,
    eps: float = DEFAULT_EPS,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> list[GradCheckResult]:
    """Check ``∂f/∂x`` and ``∂f/∂θ`` of ``layer`` for ``f = Σ R ⊙ layer(x)``."""
    x_arr = np.array(x, dtype=np.float64, copy=True)
    params = _named_parameters(layer)
    _require_float64({name: p.value for name, p in params})

    projection = make_rng(rng).standard_normal(layer.forward(x_arr).shape)

    def objective() -> float:
        return float(np.sum(projection * layer.forward(x_arr)))

    layer.forward(x_arr)
    analytical = {"input": layer.backward(projection.copy()).copy()}
    analytical |= {name: p.grad.copy() for name, p in params}
    return _check(objective, x_arr, analytical, params, eps=eps, rtol=rtol, atol=atol)


def check_model_gradients(
    model: Layer,
    loss: Loss,
    x: npt.ArrayLike,
    targets: npt.ArrayLike,
    *,
    eps: float = DEFAULT_EPS,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> list[GradCheckResult]:
    """Check the gradients of ``loss(model(x), targets)`` end to end."""
    x_arr = np.array(x, dtype=np.float64, copy=True)
    params = _named_parameters(model)
    _require_float64({name: p.value for name, p in params})

    def objective() -> float:
        return loss.forward(model.forward(x_arr), targets)

    objective()
    analytical = {"input": model.backward(loss.backward()).copy()}
    analytical |= {name: p.grad.copy() for name, p in params}
    return _check(objective, x_arr, analytical, params, eps=eps, rtol=rtol, atol=atol)
