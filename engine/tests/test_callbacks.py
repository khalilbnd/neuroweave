import numpy as np
import pytest

from neuroweave.layers import Dense, Sequential, SparseDense
from neuroweave.losses import CrossEntropyLoss
from neuroweave.metrics import count_active_parameters, sparsity_report
from neuroweave.optimizers import SGD
from neuroweave.tensor import Parameter
from neuroweave.training import Callback, DensityMonitor, TrainState, fit


class Recorder(Callback):
    def __init__(self) -> None:
        self.events: list[tuple[str, int, int]] = []

    def on_train_begin(self, state: TrainState) -> None:
        self.events.append(("begin", state.step, state.epoch))

    def on_step_end(self, state: TrainState) -> None:
        self.events.append(("step", state.step, state.epoch))

    def on_epoch_end(self, state: TrainState) -> None:
        self.events.append(("epoch", state.step, state.epoch))

    def on_train_end(self, state: TrainState) -> None:
        self.events.append(("end", state.step, state.epoch))


def test_callback_order_and_counters() -> None:
    x = np.random.default_rng(0).normal(size=(10, 2))
    y = np.arange(10) % 2
    model = Sequential([Dense(2, 2, rng=0)])
    rec = Recorder()
    fit(
        model,
        CrossEntropyLoss(),
        SGD(model.parameters(), lr=0.1),
        x,
        y,
        epochs=2,
        batch_size=4,
        rng=0,
        callbacks=[rec],
    )
    # 10 samples / batch 4 -> 3 steps per epoch.
    assert rec.events == [
        ("begin", 0, 0),
        ("step", 1, 0), ("step", 2, 0), ("step", 3, 0), ("epoch", 3, 1),
        ("step", 4, 1), ("step", 5, 1), ("step", 6, 1), ("epoch", 6, 2),
        ("end", 6, 2),
    ]  # fmt: skip


def test_train_state_properties() -> None:
    s = TrainState(epochs=3, steps_per_epoch=5)
    assert s.total_steps == 15
    assert not s.is_last_epoch
    s.epoch = 3
    assert s.is_last_epoch


def test_sgd_reset_state_clears_momentum_only_where_requested() -> None:
    p = Parameter(np.zeros(3), "w")
    opt = SGD([p], lr=1.0, momentum=0.9)
    p.grad[...] = 1.0
    opt.step()  # v = [1, 1, 1], w = [-1, -1, -1]
    opt.reset_state(p, np.array([True, False, False]))
    p.grad[...] = 0.0
    opt.step()  # v = [0, 0.9, 0.9]
    np.testing.assert_allclose(p.value, [-1.0, -1.9, -1.9])
    with pytest.raises(ValueError, match="shape"):
        opt.reset_state(p, np.array([True]))
    with pytest.raises(ValueError, match="not managed"):
        opt.reset_state(Parameter(np.zeros(3), "other"), np.ones(3, dtype=bool))
    SGD([p], lr=0.1).reset_state(p, np.ones(3, dtype=bool))  # no momentum: no-op


def test_sparsity_report_and_active_count() -> None:
    model = Sequential([SparseDense(10, 5, rng=0, num_active=12), Dense(5, 2, rng=1)])
    report = sparsity_report(model)
    assert [(lr.name, lr.active, lr.total) for lr in report.layers] == [
        ("0", 12, 50),
        ("1", 10, 10),
    ]
    assert report.active_parameters == 12 + 5 + 10 + 2
    assert report.total_parameters == 50 + 5 + 10 + 2
    assert report.weight_density == pytest.approx(22 / 60)
    assert count_active_parameters(model) == 29
    assert report.to_dict()["layers"][0]["density"] == pytest.approx(0.24)  # type: ignore[index]


def test_density_monitor_records_each_epoch() -> None:
    x = np.random.default_rng(0).normal(size=(8, 4))
    y = np.arange(8) % 2
    model = Sequential([SparseDense(4, 2, rng=0, density=0.5)])
    monitor = DensityMonitor(model)
    fit(
        model,
        CrossEntropyLoss(),
        SGD(model.parameters(), lr=0.1),
        x,
        y,
        epochs=3,
        batch_size=8,
        rng=0,
        callbacks=[monitor],
    )
    assert [e for e, _ in monitor.reports] == [0, 1, 2, 3]
    assert all(r.layers[0].active == 4 for _, r in monitor.reports)  # static mask
