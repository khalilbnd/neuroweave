import numpy as np
import pytest

from neuroweave.activations import ReLU
from neuroweave.algorithms import SET, RigL
from neuroweave.layers import Dense, Sequential, SparseDense
from neuroweave.losses import CrossEntropyLoss
from neuroweave.optimizers import SGD
from neuroweave.training import TrainState, fit


def _data(n: int = 120, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    g = np.random.default_rng(seed)
    centers = g.normal(scale=3.0, size=(3, 8))
    y = np.arange(n) % 3
    return centers[y] + g.normal(size=(n, 8)), y


def _model(density: float = 0.3) -> tuple[Sequential, list[SparseDense]]:
    l1 = SparseDense(8, 16, rng=0, density=density)
    l2 = SparseDense(16, 3, rng=1, density=density)
    return Sequential([l1, ReLU(), l2]), [l1, l2]


def _opt(model: Sequential) -> SGD:
    return SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-3)


# ------------------------------------------------------------------ static sparse
def test_static_sparse_training_keeps_mask_and_zeros() -> None:
    x, y = _data()
    model, layers = _model()
    masks = [lr.mask.copy() for lr in layers]
    fit(model, CrossEntropyLoss(), _opt(model), x, y, epochs=5, batch_size=16, rng=0)
    for layer, m in zip(layers, masks, strict=True):
        np.testing.assert_array_equal(layer.mask, m)
        assert not layer.weight.value[~layer.mask].any()  # momentum + decay never leak


# ------------------------------------------------------------------ SET
def test_set_preserves_counts_and_changes_topology() -> None:
    x, y = _data()
    model, layers = _model()
    counts = [lr.num_active for lr in layers]
    masks = [lr.mask.copy() for lr in layers]
    algo = SET(layers, opt := _opt(model), rng=7, prune_after_last_epoch=False)
    fit(model, CrossEntropyLoss(), opt, x, y, epochs=4, batch_size=16, rng=0, callbacks=[algo])
    assert [lr.num_active for lr in layers] == counts
    assert any(not np.array_equal(lr.mask, m) for lr, m in zip(layers, masks, strict=True))
    # Updates after epochs 1..3 only (the last epoch is skipped entirely in this mode).
    assert sorted({u.epoch for u in algo.history}) == [1, 2, 3]
    assert all(u.pruned == u.grown for u in algo.history)
    for layer in layers:
        assert not layer.weight.value[~layer.mask].any()


def test_set_published_final_prune_without_regrowth() -> None:
    x, y = _data()
    model, layers = _model()
    counts = [lr.num_active for lr in layers]
    algo = SET(layers, opt := _opt(model), rng=7)  # prune_after_last_epoch=True (paper)
    fit(model, CrossEntropyLoss(), opt, x, y, epochs=3, batch_size=16, rng=0, callbacks=[algo])
    last = [u for u in algo.history if u.epoch == 3]
    assert len(last) == 2
    assert all(u.grown == 0 and u.pruned > 0 for u in last)
    assert [lr.num_active for lr in layers] == [
        c - u.pruned for c, u in zip(counts, last, strict=True)
    ]


def test_set_regrown_weights_come_from_the_initializer() -> None:
    model, layers = _model(density=0.5)
    opt = _opt(model)
    algo = SET(layers[:1], opt, rng=3, zeta=0.5)
    layer = layers[0]
    before = layer.mask.copy()
    algo.on_epoch_end(TrainState(epochs=5, steps_per_epoch=1, step=1, epoch=1))
    new = layer.mask & ~before
    assert new.any()
    assert np.count_nonzero(layer.weight.value[new]) == new.sum()  # random, not zero


def test_set_is_deterministic() -> None:
    def run() -> list[np.ndarray]:
        x, y = _data()
        model, layers = _model()
        algo = SET(layers, opt := _opt(model), rng=11)
        fit(model, CrossEntropyLoss(), opt, x, y, epochs=3, batch_size=16, rng=0, callbacks=[algo])
        return [lr.mask.copy() for lr in layers]

    for a, b in zip(run(), run(), strict=True):
        np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------------ RigL
def test_rigl_update_schedule_and_counts() -> None:
    x, y = _data()  # 120 samples / 16 -> 8 steps per epoch; 10 epochs -> 80 steps
    model, layers = _model()
    counts = [lr.num_active for lr in layers]
    algo = RigL(layers, opt := _opt(model), drop_fraction=0.3, update_interval=10)
    fit(model, CrossEntropyLoss(), opt, x, y, epochs=10, batch_size=16, rng=0, callbacks=[algo])
    assert algo.end_step == 60  # floor(0.75 * 80)
    assert sorted({u.step for u in algo.history}) == [10, 20, 30, 40, 50]
    assert [lr.num_active for lr in layers] == counts
    assert all(u.pruned == u.grown for u in algo.history)
    for layer in layers:
        assert not layer.weight.value[~layer.mask].any()


def test_rigl_drop_count_follows_cosine_schedule() -> None:
    model, layers = _model()
    algo = RigL(layers, _opt(model), drop_fraction=0.3, update_interval=10, end_step=40)
    x, y = _data(16)
    loss = CrossEntropyLoss()
    loss.forward(model.forward(x), y)
    model.backward(loss.backward())
    algo.on_step_end(TrainState(epochs=1, steps_per_epoch=40, step=20))
    n = layers[0].num_active
    assert algo.history[0].pruned == round(0.15 * n)  # f(20; 0.3, 40) = 0.15


def test_rigl_grows_highest_gradient_connections_at_zero() -> None:
    mask = np.zeros((3, 2), dtype=bool)
    mask[0, 0] = mask[1, 1] = True
    layer = SparseDense(3, 2, rng=0, mask=mask)
    layer.weight.value[0, 0], layer.weight.value[1, 1] = 0.01, 5.0
    model = Sequential([layer])
    algo = RigL(
        [layer], SGD(model.parameters(), lr=0.1), drop_fraction=0.5, update_interval=1, end_step=100
    )
    layer.dense_weight_grad = np.array([[0.0, 0.1], [0.2, 0.0], [-9.0, 0.3]])
    algo.on_step_end(TrainState(epochs=1, steps_per_epoch=100, step=1))
    # f(1) ~ 0.5 -> k = round(0.4999 * 2) = 1: drop |0.01|, grow the |-9.0| connection.
    expected = np.zeros((3, 2), dtype=bool)
    expected[1, 1] = expected[2, 0] = True
    np.testing.assert_array_equal(layer.mask, expected)
    assert layer.weight.value[2, 0] == 0.0
    assert layer.weight.value[1, 1] == 5.0


def test_rigl_resets_momentum_of_changed_connections() -> None:
    mask = np.array([[True, False], [False, True]])
    layer = SparseDense(2, 2, rng=0, mask=mask, bias=False)
    layer.weight.value[...] = [[0.01, 0.0], [0.0, 1.0]]
    opt = SGD([layer.weight], lr=0.1, momentum=0.9)
    layer.weight.grad[...] = [[1.0, 0.0], [0.0, 1.0]]
    opt.step()
    algo = RigL([layer], opt, drop_fraction=0.5, update_interval=1, end_step=1000)
    layer.dense_weight_grad = np.array([[0.0, 5.0], [0.0, 0.0]])
    algo.on_step_end(TrainState(epochs=1, steps_per_epoch=1000, step=1))
    assert layer.mask[0, 1]
    assert not layer.mask[0, 0]
    layer.weight.grad[...] = 0.0
    opt.step()  # with zero gradient, only the surviving connection's momentum moves it
    assert layer.weight.value[0, 0] == 0.0
    assert layer.weight.value[0, 1] == 0.0
    assert layer.weight.value[1, 1] != pytest.approx(1.0 - 0.1)


# ------------------------------------------------------------------ validation
def test_algorithm_validation() -> None:
    model, layers = _model()
    opt = _opt(model)
    with pytest.raises(ValueError, match="at least one"):
        SET([], opt, rng=0)
    with pytest.raises(TypeError, match="SparseDense"):
        SET([Dense(2, 2, rng=0)], opt, rng=0)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="more than once"):
        RigL([layers[0], layers[0]], opt)
    other = SparseDense(2, 2, rng=0, density=0.5)
    with pytest.raises(ValueError, match="not managed"):
        RigL([other], opt)
    with pytest.raises(ValueError, match="zeta"):
        SET(layers, opt, rng=0, zeta=0.0)
    with pytest.raises(ValueError, match="drop_fraction"):
        RigL(layers, opt, drop_fraction=1.0)
    with pytest.raises(ValueError, match="update_interval"):
        RigL(layers, opt, update_interval=0)
    with pytest.raises(RuntimeError, match="end_step"):
        RigL(layers, opt).on_step_end(TrainState(epochs=1, steps_per_epoch=1, step=1))
    with pytest.raises(RuntimeError, match="dense gradient"):
        RigL([other], SGD(other.parameters(), lr=0.1), update_interval=1, end_step=10).on_step_end(
            TrainState(epochs=1, steps_per_epoch=10, step=1)
        )
