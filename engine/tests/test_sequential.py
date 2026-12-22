import numpy as np
import pytest

from neuroweave.activations import ReLU, Sigmoid, Softmax, Tanh
from neuroweave.autograd import check_layer_gradients, check_model_gradients
from neuroweave.layers import Dense, Sequential
from neuroweave.losses import CrossEntropyLoss, MSELoss

from .helpers import assert_gradients_ok


def _mlp(seed: int = 0) -> Sequential:
    return Sequential([Dense(4, 6, rng=seed), Tanh(), Dense(6, 3, rng=seed + 1)])


def test_parameter_names_and_count() -> None:
    model = _mlp()
    names = [n for n, _ in model.named_parameters()]
    assert names == ["0.weight", "0.bias", "2.weight", "2.bias"]
    assert model.num_parameters() == 4 * 6 + 6 + 6 * 3 + 3


def test_nested_sequential_names() -> None:
    inner = Sequential([Dense(2, 2, rng=0)])
    outer = Sequential([inner, Tanh(), Dense(2, 1, rng=1)])
    assert [n for n, _ in outer.named_parameters()] == [
        "0.0.weight",
        "0.0.bias",
        "2.weight",
        "2.bias",
    ]


def test_end_to_end_gradients_tanh_sigmoid_mse(rng: np.random.Generator) -> None:
    model = Sequential([Dense(3, 5, rng=0), Tanh(), Dense(5, 2, rng=1), Sigmoid()])
    x, y = rng.normal(size=(7, 3)), rng.uniform(size=(7, 2))
    assert_gradients_ok(check_model_gradients(model, MSELoss(), x, y))


def test_end_to_end_gradients_relu_cross_entropy(rng: np.random.Generator) -> None:
    # A seed whose pre-activations stay away from the ReLU kink at 0 (verified by the check).
    model = Sequential([Dense(4, 8, rng=2), ReLU(), Dense(8, 3, rng=3)])
    x, y = rng.normal(size=(6, 4)), np.array([0, 1, 2, 2, 1, 0])
    assert_gradients_ok(check_model_gradients(model, CrossEntropyLoss(), x, y))


def test_end_to_end_gradients_softmax_layer_probability_ce(rng: np.random.Generator) -> None:
    model = Sequential([Dense(3, 4, rng=0), Tanh(), Dense(4, 3, rng=1), Softmax()])
    x, y = rng.normal(size=(5, 3)), np.array([2, 0, 1, 1, 0])
    assert_gradients_ok(check_model_gradients(model, CrossEntropyLoss(from_logits=False), x, y))


def test_sequential_as_layer_gradients(rng: np.random.Generator) -> None:
    assert_gradients_ok(check_layer_gradients(_mlp(), rng.normal(size=(3, 4))))


def test_predict_batched_equals_unbatched_and_restores_mode(rng: np.random.Generator) -> None:
    model = _mlp()
    x = rng.normal(size=(10, 4))
    full = model.predict(x)
    np.testing.assert_allclose(model.predict(x, batch_size=3), full)
    assert model.training
    model.eval()
    model.predict(x)
    modes = [model.training] + [layer.training for layer in model.layers]
    assert not any(modes)
    with pytest.raises(ValueError, match="batch_size"):
        model.predict(x, batch_size=0)


def test_state_dict_round_trip() -> None:
    a, b = _mlp(0), _mlp(10)
    b.load_state_dict(a.state_dict())
    x = np.ones((2, 4))
    np.testing.assert_array_equal(a.forward(x), b.forward(x))


def test_state_dict_is_a_copy() -> None:
    model = _mlp()
    state = model.state_dict()
    state["0.weight"][...] = 0.0
    assert model.layers[0].parameters()[0].value.any()


def test_load_state_dict_validation() -> None:
    model = _mlp()
    state = model.state_dict()
    before = model.state_dict()
    bad = dict(state)
    bad["2.bias"] = np.zeros(5)
    bad["0.weight"] = np.zeros((4, 6))
    with pytest.raises(ValueError, match="shape mismatch"):
        model.load_state_dict(bad)
    # Nothing was modified by the failed load.
    for k, v in model.state_dict().items():
        np.testing.assert_array_equal(v, before[k])
    with pytest.raises(KeyError, match="missing"):
        model.load_state_dict({k: v for k, v in state.items() if k != "0.bias"})


def test_construction_validation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Sequential([])
    shared = Dense(2, 2, rng=0)
    with pytest.raises(ValueError, match="more than once"):
        Sequential([shared, Tanh(), shared])
    with pytest.raises(TypeError):
        Sequential([lambda x: x])  # type: ignore[list-item]
