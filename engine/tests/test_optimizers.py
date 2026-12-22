import numpy as np
import pytest

from neuroweave.optimizers import SGD
from neuroweave.tensor import Parameter


def _param(value: list[float], grad: list[float]) -> Parameter:
    p = Parameter(np.array(value), "p")
    p.grad[...] = grad
    return p


def test_plain_sgd_step() -> None:
    p = _param([1.0, -2.0], [0.5, -1.0])
    SGD([p], lr=0.1).step()
    np.testing.assert_allclose(p.value, [0.95, -1.9])


def test_update_is_in_place() -> None:
    p = _param([1.0], [1.0])
    ref = p.value
    SGD([p], lr=0.1).step()
    assert p.value is ref


def test_momentum_two_steps_by_hand() -> None:
    p = _param([1.0], [1.0])
    opt = SGD([p], lr=0.1, momentum=0.9)
    opt.step()  # v1 = 1.0,               θ = 1 - 0.1 * 1.0   = 0.9
    np.testing.assert_allclose(p.value, [0.9])
    p.grad[...] = 2.0
    opt.step()  # v2 = 0.9 * 1 + 2 = 2.9,  θ = 0.9 - 0.1 * 2.9 = 0.61
    np.testing.assert_allclose(p.value, [0.61])


def test_weight_decay_by_hand() -> None:
    p = _param([2.0], [0.0])
    SGD([p], lr=0.5, weight_decay=0.1).step()  # g = 0 + 0.1 * 2 = 0.2; θ = 2 - 0.1
    np.testing.assert_allclose(p.value, [1.9])


def test_sgd_minimizes_quadratic() -> None:
    # f(θ) = ½‖θ - c‖², ∇f = θ - c. Gradient descent converges to c for 0 < lr < 2.
    c = np.array([3.0, -1.0, 0.5])
    p = Parameter(np.zeros(3), "theta")
    opt = SGD([p], lr=0.3, momentum=0.5)
    for _ in range(200):
        p.grad[...] = p.value - c
        opt.step()
    np.testing.assert_allclose(p.value, c, atol=1e-10)


def test_zero_grad() -> None:
    p = _param([1.0], [3.0])
    SGD([p], lr=0.1).zero_grad()
    assert p.grad[0] == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": 0.0},
        {"lr": -1.0},
        {"lr": float("nan")},
        {"lr": 0.1, "momentum": 1.0},
        {"lr": 0.1, "momentum": -0.1},
        {"lr": 0.1, "weight_decay": -1.0},
    ],
)
def test_invalid_hyperparameters(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must"):
        SGD([_param([1.0], [0.0])], **kwargs)


def test_invalid_parameter_lists() -> None:
    with pytest.raises(ValueError, match="empty"):
        SGD([], lr=0.1)
    p = _param([1.0], [0.0])
    with pytest.raises(ValueError, match="more than once"):
        SGD([p, p], lr=0.1)
