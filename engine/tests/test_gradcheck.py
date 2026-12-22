"""Tests of the gradient checker itself: it must accept correct and reject wrong gradients."""

import numpy as np
import pytest

from neuroweave.autograd import check_layer_gradients, compare_gradients, numerical_gradient
from neuroweave.layers import Dense
from neuroweave.tensor import FloatArray


def test_numerical_gradient_of_known_function() -> None:
    x = np.array([0.5, -1.0, 2.0])
    grad = numerical_gradient(lambda: float(np.sum(x**3)), x)
    np.testing.assert_allclose(grad, 3 * np.array([0.5, -1.0, 2.0]) ** 2, rtol=1e-8)


def test_numerical_gradient_restores_input_even_on_error() -> None:
    x = np.array([1.0, 2.0])
    original = x.copy()
    numerical_gradient(lambda: float(np.sum(x)), x)
    np.testing.assert_array_equal(x, original)

    def boom() -> float:
        raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        numerical_gradient(boom, x)
    np.testing.assert_array_equal(x, original)


def test_compare_gradients_metric() -> None:
    assert compare_gradients("z", np.zeros(3), np.zeros(3)).relative_error == 0.0
    r = compare_gradients("a", np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert r.relative_error == pytest.approx(np.sqrt(2) / 2)
    assert not r.passed
    tiny = compare_gradients("t", np.array([1e-14]), np.array([-1e-14]))
    assert tiny.passed  # passes via the absolute tolerance
    with pytest.raises(ValueError, match="shapes"):
        compare_gradients("s", np.zeros(2), np.zeros(3))


class _BuggyDense(Dense):
    """Dense layer whose weight gradient is deliberately off by a factor of two."""

    def backward(self, grad_output: FloatArray) -> FloatArray:
        grad_input = super().backward(grad_output)
        self.weight.grad *= 2.0
        return grad_input


def test_checker_detects_a_wrong_gradient(rng: np.random.Generator) -> None:
    results = {
        r.name: r for r in check_layer_gradients(_BuggyDense(3, 2, rng=0), rng.normal(size=(4, 3)))
    }
    assert not results["weight"].passed
    assert results["bias"].passed
    assert results["input"].passed


def test_checker_requires_float64() -> None:
    layer = Dense(2, 2, rng=0, dtype=np.float32)
    with pytest.raises(TypeError, match="float64"):
        check_layer_gradients(layer, np.ones((1, 2)))


def test_invalid_eps() -> None:
    with pytest.raises(ValueError, match="eps"):
        numerical_gradient(lambda: 0.0, np.zeros(1), eps=0.0)
