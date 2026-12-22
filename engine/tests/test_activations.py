import numpy as np
import pytest

from neuroweave.activations import ReLU, Sigmoid, Softmax, Tanh, log_softmax, sigmoid, softmax
from neuroweave.autograd import check_layer_gradients
from neuroweave.layers import Layer

from .helpers import assert_gradients_ok, away_from_zero


def test_relu_values_and_subgradient_at_zero() -> None:
    layer = ReLU()
    x = np.array([[-2.0, 0.0, 3.0]])
    np.testing.assert_array_equal(layer.forward(x), [[0.0, 0.0, 3.0]])
    np.testing.assert_array_equal(layer.backward(np.ones_like(x)), [[0.0, 0.0, 1.0]])


def test_sigmoid_known_values_and_stability() -> None:
    np.testing.assert_allclose(sigmoid(np.array([0.0])), [0.5])
    np.testing.assert_allclose(sigmoid(np.array([np.log(3.0)])), [0.75])
    with np.errstate(over="raise"):  # the stable formulation must never overflow
        out = sigmoid(np.array([-1000.0, 1000.0]))
    np.testing.assert_array_equal(out, [0.0, 1.0])
    x = np.linspace(-20, 20, 41)
    np.testing.assert_allclose(sigmoid(x) + sigmoid(-x), 1.0, atol=1e-15)


def test_tanh_matches_definition() -> None:
    x = np.array([[-1.0, 0.0, 2.0]])
    expected = (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))
    np.testing.assert_allclose(Tanh().forward(x), expected)


def test_softmax_properties() -> None:
    z = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    s = softmax(z)
    np.testing.assert_allclose(s.sum(axis=1), 1.0)
    np.testing.assert_allclose(s[1], [1 / 3] * 3)
    np.testing.assert_allclose(softmax(z + 100.0), s)  # shift invariance
    with np.errstate(over="raise"):
        big = softmax(np.array([[1000.0, 0.0]]))
    np.testing.assert_allclose(big, [[1.0, 0.0]])
    np.testing.assert_allclose(np.exp(log_softmax(z)), s)
    assert np.all(np.isfinite(log_softmax(np.array([[1000.0, -1000.0]]))))


def test_softmax_axis_zero() -> None:
    z = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(Softmax(axis=0).forward(z).sum(axis=0), 1.0)


@pytest.mark.parametrize(
    "layer_factory", [ReLU, Sigmoid, Tanh, Softmax, lambda: Softmax(axis=0)], ids=str
)
def test_activation_gradients(rng: np.random.Generator, layer_factory: type[Layer]) -> None:
    x = away_from_zero(rng.normal(scale=2.0, size=(5, 4)))
    assert_gradients_ok(check_layer_gradients(layer_factory(), x, rng=3))


@pytest.mark.parametrize("layer_factory", [ReLU, Sigmoid, Tanh, Softmax])
def test_backward_before_forward(layer_factory: type[Layer]) -> None:
    with pytest.raises(RuntimeError, match="before forward"):
        layer_factory().backward(np.ones((1, 2)))


def test_grad_shape_mismatch() -> None:
    layer = Tanh()
    layer.forward(np.ones((2, 2)))
    with pytest.raises(ValueError, match="grad_output"):
        layer.backward(np.ones((2, 3)))
