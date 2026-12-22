import numpy as np
import pytest

from neuroweave.activations import Tanh
from neuroweave.autograd import check_layer_gradients, check_model_gradients
from neuroweave.layers import Dense, Sequential, SparseDense
from neuroweave.losses import CrossEntropyLoss

from .helpers import assert_gradients_ok


def test_construction_variants() -> None:
    a = SparseDense(10, 8, rng=0, density=0.25)
    assert a.num_active == 20
    assert a.density == 0.25
    assert SparseDense(10, 8, rng=0, num_active=7).num_active == 7
    mask = np.zeros((10, 8), dtype=bool)
    mask[0, :3] = True
    c = SparseDense(10, 8, rng=0, mask=mask)
    np.testing.assert_array_equal(c.mask, mask)
    assert np.count_nonzero(c.weight.value) == 3


def test_same_seed_gives_masked_copy_of_dense_weights() -> None:
    dense = Dense(6, 5, rng=3)
    sparse = SparseDense(6, 5, rng=3, density=0.5)
    np.testing.assert_array_equal(sparse.weight.value, dense.weight.value * sparse.mask)


def test_forward_equals_dense_with_masked_weights(rng: np.random.Generator) -> None:
    sparse = SparseDense(6, 4, rng=0, density=0.4)
    dense = Dense(6, 4, rng=99)
    dense.weight.value[...] = sparse.weight.value * sparse.mask
    assert sparse.bias is not None
    assert dense.bias is not None
    dense.bias.value[...] = sparse.bias.value
    x = rng.normal(size=(5, 6))
    np.testing.assert_allclose(sparse.forward(x), dense.forward(x))


def test_forward_ignores_values_at_inactive_positions(rng: np.random.Generator) -> None:
    layer = SparseDense(6, 4, rng=0, density=0.4)
    x = rng.normal(size=(3, 6))
    before = layer.forward(x)
    layer.weight.value[~layer.mask] = 123.0  # violate the invariant on purpose
    np.testing.assert_allclose(layer.forward(x), before)


def test_backward_masks_weight_grad_and_keeps_dense_grad(rng: np.random.Generator) -> None:
    layer = SparseDense(5, 3, rng=0, density=0.4)
    x, g = rng.normal(size=(4, 5)), rng.normal(size=(4, 3))
    layer.forward(x)
    layer.backward(g)
    assert layer.dense_weight_grad is not None
    np.testing.assert_allclose(layer.dense_weight_grad, x.T @ g)
    np.testing.assert_allclose(layer.weight.grad, (x.T @ g) * layer.mask)
    assert not layer.weight.grad[~layer.mask].any()


@pytest.mark.parametrize("density", [0.0, 0.3, 1.0])
def test_gradients_match_finite_differences(rng: np.random.Generator, density: float) -> None:
    layer = SparseDense(5, 4, rng=1, density=density)
    assert_gradients_ok(check_layer_gradients(layer, rng.normal(size=(6, 5)), rng=2))


def test_end_to_end_sparse_model_gradients(rng: np.random.Generator) -> None:
    model = Sequential(
        [SparseDense(6, 8, rng=0, density=0.3), Tanh(), SparseDense(8, 3, rng=1, density=0.5)]
    )
    x, y = rng.normal(size=(5, 6)), np.array([0, 1, 2, 1, 0])
    assert_gradients_ok(check_model_gradients(model, CrossEntropyLoss(), x, y))


def test_rewire() -> None:
    mask = np.array([[True, True, False], [False, False, True]])
    layer = SparseDense(2, 3, rng=0, mask=mask)
    layer.rewire(np.array([0]), np.array([0, 3]), [0.0, 2.5])  # drop and regrow 0, grow 3
    np.testing.assert_array_equal(layer.mask, [[True, True, False], [True, False, True]])
    assert layer.weight.value[0, 0] == 0.0
    assert layer.weight.value[1, 0] == 2.5
    assert layer.num_active == 4


def test_rewire_validation_does_not_mutate() -> None:
    mask = np.array([[True, False], [False, True]])
    layer = SparseDense(2, 2, rng=0, mask=mask)
    before = (layer.mask.copy(), layer.weight.value.copy())
    with pytest.raises(ValueError, match="inactive"):
        layer.rewire(np.array([1]), np.array([], dtype=int), [])
    with pytest.raises(ValueError, match="active after the drop"):
        layer.rewire(np.array([0]), np.array([3]), [1.0])
    with pytest.raises(ValueError, match="duplicates"):
        layer.rewire(np.array([0, 0]), np.array([], dtype=int), [])
    with pytest.raises(ValueError, match="out of range"):
        layer.rewire(np.array([], dtype=int), np.array([4]), [1.0])
    np.testing.assert_array_equal(layer.mask, before[0])
    np.testing.assert_array_equal(layer.weight.value, before[1])


def test_set_mask_zeroes_newly_inactive() -> None:
    layer = SparseDense(3, 3, rng=0, density=1.0)
    new = np.eye(3, dtype=bool)
    layer.set_mask(new)
    assert np.count_nonzero(layer.weight.value) <= 3
    assert not layer.weight.value[~new].any()


def test_construction_validation() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        SparseDense(3, 3, rng=0)
    with pytest.raises(ValueError, match="exactly one"):
        SparseDense(3, 3, rng=0, density=0.5, num_active=2)
    with pytest.raises(ValueError, match="density"):
        SparseDense(3, 3, rng=0, density=1.5)
    with pytest.raises(ValueError, match="num_active"):
        SparseDense(3, 3, rng=0, num_active=10)
    with pytest.raises(TypeError, match="boolean"):
        SparseDense(3, 3, rng=0, mask=np.ones((3, 3)))
