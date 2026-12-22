import numpy as np
import pytest

from neuroweave.activations import ReLU, Tanh
from neuroweave.layers import Dense, Sequential
from neuroweave.losses import CrossEntropyLoss, MSELoss
from neuroweave.optimizers import SGD
from neuroweave.training import (
    Standardizer,
    evaluate,
    fit,
    iterate_minibatches,
    one_hot,
    train_val_test_split,
)


def _xor() -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    return x, np.array([0, 1, 1, 0])


def _blobs(seed: int = 0, n: int = 150) -> tuple[np.ndarray, np.ndarray]:
    g = np.random.default_rng(seed)
    centers = np.array([[2.0, 0.0], [-1.0, 1.7], [-1.0, -1.7]])
    y = np.arange(n) % 3
    return centers[y] + 0.5 * g.normal(size=(n, 2)), y


def test_loss_decreases_on_xor() -> None:
    x, y = _xor()
    model = Sequential(
        [Dense(2, 8, rng=0, weight_init="glorot_uniform"), Tanh(), Dense(8, 2, rng=1)]
    )
    history = fit(
        model,
        CrossEntropyLoss(),
        SGD(model.parameters(), lr=0.5),
        x,
        y,
        epochs=300,
        batch_size=4,
        rng=0,
    )
    losses = history.train_loss
    assert losses[-1] < 0.1 * losses[0]
    assert evaluate(model, CrossEntropyLoss(), x, y).accuracy == 1.0


def test_regression_loss_decreases() -> None:
    g = np.random.default_rng(0)
    x = g.uniform(-1, 1, size=(64, 1))
    y = np.sin(3 * x)
    model = Sequential([Dense(1, 16, rng=0), Tanh(), Dense(16, 1, rng=1)])
    history = fit(
        model,
        MSELoss(),
        SGD(model.parameters(), lr=0.1, momentum=0.9),
        x,
        y,
        epochs=200,
        batch_size=16,
        rng=0,
    )
    assert history.train_loss[-1] < 0.05 * history.train_loss[0]
    assert evaluate(model, MSELoss(), x, y).accuracy is None


def _train_once(seed: int) -> tuple[list[float], dict[str, np.ndarray]]:
    x, y = _blobs()
    model = Sequential([Dense(2, 16, rng=seed), ReLU(), Dense(16, 3, rng=seed + 1)])
    history = fit(
        model,
        CrossEntropyLoss(),
        SGD(model.parameters(), lr=0.1, momentum=0.9),
        x,
        y,
        epochs=5,
        batch_size=32,
        rng=seed,
        validation_data=(x, y),
    )
    return history.train_loss, model.state_dict()


def test_training_is_bitwise_reproducible() -> None:
    loss_a, state_a = _train_once(3)
    loss_b, state_b = _train_once(3)
    assert loss_a == loss_b
    for k in state_a:
        np.testing.assert_array_equal(state_a[k], state_b[k])
    loss_c, _ = _train_once(4)
    assert loss_a != loss_c


def test_history_records_validation() -> None:
    x, y = _blobs()
    model = Sequential([Dense(2, 8, rng=0), ReLU(), Dense(8, 3, rng=1)])
    h = fit(
        model,
        CrossEntropyLoss(),
        SGD(model.parameters(), lr=0.1),
        x,
        y,
        epochs=2,
        batch_size=50,
        rng=0,
        validation_data=(x, y),
    )
    assert [r.epoch for r in h.records] == [1, 2]
    assert all(r.val_accuracy is not None and 0 <= r.val_accuracy <= 1 for r in h.records)
    assert h.to_dict()["records"][0]["epoch"] == 1
    assert model.training


def test_divergence_is_reported() -> None:
    x, y = _blobs()
    x = x * 1e3
    model = Sequential([Dense(2, 8, rng=0), Dense(8, 3, rng=1)])
    with pytest.raises(FloatingPointError, match="non-finite"), np.errstate(all="ignore"):
        fit(
            model,
            MSELoss(),
            SGD(model.parameters(), lr=10.0),
            x,
            one_hot(y, 3),
            epochs=50,
            batch_size=150,
            rng=0,
        )


def test_fit_validation() -> None:
    x, y = _blobs()
    model = Sequential([Dense(2, 3, rng=0)])
    opt = SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="positive"):
        fit(model, CrossEntropyLoss(), opt, x, y, epochs=0, batch_size=8, rng=0)
    with pytest.raises(ValueError, match="length"):
        fit(model, CrossEntropyLoss(), opt, x, y[:-1], epochs=1, batch_size=8, rng=0)
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(FloatingPointError):
        fit(model, CrossEntropyLoss(), opt, bad, y, epochs=1, batch_size=8, rng=0)


# ------------------------------------------------------------------ data utilities
def test_minibatches_partition_indices() -> None:
    batches = list(iterate_minibatches(10, 3, np.random.default_rng(0)))
    assert [len(b) for b in batches] == [3, 3, 3, 1]
    assert sorted(np.concatenate(batches).tolist()) == list(range(10))
    assert [len(b) for b in iterate_minibatches(10, 3, drop_last=True)] == [3, 3, 3]
    np.testing.assert_array_equal(next(iter(iterate_minibatches(5, 5))), np.arange(5))
    with pytest.raises(ValueError, match="positive"):
        list(iterate_minibatches(0, 3))


def test_stratified_split() -> None:
    x = np.arange(200, dtype=float).reshape(100, 2)
    y = np.repeat([0, 1], [80, 20])
    s = train_val_test_split(x, y, val_fraction=0.1, test_fraction=0.2, rng=0)
    assert (len(s.x_train), len(s.x_val), len(s.x_test)) == (70, 10, 20)
    assert np.sum(s.y_test == 1) == 4
    assert np.sum(s.y_val == 1) == 2
    all_rows = np.concatenate([s.x_train, s.x_val, s.x_test])[:, 0]
    assert sorted(all_rows.tolist()) == sorted(x[:, 0].tolist())  # a partition
    s2 = train_val_test_split(x, y, val_fraction=0.1, test_fraction=0.2, rng=0)
    np.testing.assert_array_equal(s.x_train, s2.x_train)


def test_split_validation() -> None:
    x, y = np.ones((10, 2)), np.zeros(10, dtype=int)
    with pytest.raises(ValueError, match="fractions"):
        train_val_test_split(x, y, val_fraction=0.6, test_fraction=0.5, rng=0)
    with pytest.raises(ValueError, match="lengths"):
        train_val_test_split(x, y[:5], val_fraction=0.1, test_fraction=0.1, rng=0)
    with pytest.raises(ValueError, match="integer"):
        train_val_test_split(x, y.astype(float), val_fraction=0.1, test_fraction=0.1, rng=0)
    s = train_val_test_split(
        x, y.astype(float), val_fraction=0.2, test_fraction=0.2, rng=0, stratify=False
    )
    assert len(s.x_test) == 2


def test_standardizer() -> None:
    x = np.array([[1.0, 5.0], [3.0, 5.0]])
    st = Standardizer()
    z = st.fit_transform(x)
    np.testing.assert_allclose(z, [[-1.0, 0.0], [1.0, 0.0]])  # constant column -> 0, not NaN
    with pytest.raises(RuntimeError):
        Standardizer().transform(x)
    with pytest.raises(ValueError, match="empty"):
        Standardizer().fit(np.ones((0, 2)))


def test_one_hot() -> None:
    np.testing.assert_array_equal(one_hot(np.array([1, 0]), 3), [[0, 1, 0], [1, 0, 0]])
    with pytest.raises(ValueError, match="lie in"):
        one_hot(np.array([3]), 3)
