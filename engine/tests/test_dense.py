import numpy as np
import pytest

from neuroweave.autograd import check_layer_gradients
from neuroweave.layers import Dense

from .helpers import assert_gradients_ok


def _hand_layer() -> Dense:
    layer = Dense(2, 3, rng=0)
    layer.weight.value[...] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert layer.bias is not None
    layer.bias.value[...] = [0.5, -0.5, 1.0]
    return layer


def test_forward_matches_hand_computation() -> None:
    layer = _hand_layer()
    x = np.array([[1.0, 0.0], [2.0, -1.0]])
    expected = np.array([[1.5, 1.5, 4.0], [-1.5, -1.5, 1.0]])
    np.testing.assert_allclose(layer.forward(x), expected)


def test_backward_matches_hand_computation() -> None:
    layer = _hand_layer()
    x = np.array([[1.0, 0.0], [2.0, -1.0]])
    g = np.array([[1.0, 0.0, -1.0], [0.5, 2.0, 0.0]])
    layer.forward(x)
    grad_x = layer.backward(g)
    # dW = x^T g, db = sum_i g_i, dx = g W^T
    np.testing.assert_allclose(layer.weight.grad, [[2.0, 4.0, -1.0], [-0.5, -2.0, 0.0]])
    assert layer.bias is not None
    np.testing.assert_allclose(layer.bias.grad, [1.5, 2.0, -1.0])
    np.testing.assert_allclose(grad_x, [[-2.0, -2.0], [4.5, 12.0]])


def test_backward_overwrites_rather_than_accumulates() -> None:
    layer = _hand_layer()
    x = np.ones((1, 2))
    g = np.ones((1, 3))
    layer.forward(x)
    layer.backward(g)
    first = layer.weight.grad.copy()
    layer.forward(x)
    layer.backward(g)
    np.testing.assert_array_equal(layer.weight.grad, first)


@pytest.mark.parametrize("bias", [True, False])
def test_gradients_match_finite_differences(rng: np.random.Generator, bias: bool) -> None:
    layer = Dense(5, 4, rng=1, bias=bias, weight_init="glorot_normal")
    x = rng.normal(size=(6, 5))
    results = check_layer_gradients(layer, x, rng=2)
    assert len(results) == (3 if bias else 2)
    assert_gradients_ok(results)


def test_same_seed_same_weights() -> None:
    np.testing.assert_array_equal(Dense(4, 3, rng=9).weight.value, Dense(4, 3, rng=9).weight.value)


def test_float32_parameters() -> None:
    layer = Dense(3, 2, rng=0, dtype=np.float32)
    assert layer.weight.value.dtype == np.float32
    assert layer.forward(np.ones((2, 3), dtype=np.float32)).dtype == np.float32


def test_input_validation() -> None:
    layer = Dense(3, 2, rng=0)
    with pytest.raises(ValueError, match="3 features"):
        layer.forward(np.ones((2, 4)))
    with pytest.raises(ValueError, match="2-dimensional"):
        layer.forward(np.ones(3))
    with pytest.raises(RuntimeError, match="before forward"):
        Dense(3, 2, rng=0).backward(np.ones((1, 2)))
    layer.forward(np.ones((2, 3)))
    with pytest.raises(ValueError, match="grad_output"):
        layer.backward(np.ones((3, 2)))
    with pytest.raises(ValueError, match="positive"):
        Dense(0, 2, rng=0)
    with pytest.raises(TypeError, match="floating"):
        Dense(2, 2, rng=0, dtype=np.int32)
