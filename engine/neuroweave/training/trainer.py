"""Mini-batch training and evaluation loops.

One optimization step on mini-batch :math:`B`:

1. ``y = model.forward(x_B)``
2. ``L = loss.forward(y, t_B)``
3. ``model.backward(loss.backward())`` writes every ``Parameter.grad``
4. ``optimizer.step()``

The reported training loss of an epoch is the sample-weighted mean of the mini-batch
losses *during* the epoch (parameters change between batches). The validation loss is
computed after the epoch with fixed parameters.
"""

import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from neuroweave.layers.sequential import Sequential
from neuroweave.losses.base import Loss
from neuroweave.metrics.classification import accuracy, predicted_labels
from neuroweave.optimizers.base import Optimizer
from neuroweave.tensor.random import SeedLike, make_rng
from neuroweave.tensor.types import FloatArray
from neuroweave.tensor.validation import as_float_array, check_finite
from neuroweave.training.callbacks import Callback, TrainState
from neuroweave.training.data import iterate_minibatches


@dataclass(frozen=True)
class EvalResult:
    loss: float
    accuracy: float | None  # None when targets are not integer class labels


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train_loss: float
    val_loss: float | None
    val_accuracy: float | None
    seconds: float


@dataclass
class History:
    records: list[EpochRecord] = field(default_factory=list)

    @property
    def train_loss(self) -> list[float]:
        return [r.train_loss for r in self.records]

    @property
    def val_loss(self) -> list[float | None]:
        return [r.val_loss for r in self.records]

    def to_dict(self) -> dict[str, Any]:
        return {"records": [asdict(r) for r in self.records]}


def _is_label_vector(y: npt.NDArray[Any]) -> bool:
    return y.ndim == 1 and np.issubdtype(y.dtype, np.integer)


def evaluate(
    model: Sequential,
    loss_fn: Loss,
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    batch_size: int | None = None,
) -> EvalResult:
    """Loss (and accuracy, for integer labels) of ``model`` on a dataset, in eval mode."""
    y_arr = np.asarray(y)
    outputs = model.predict(x, batch_size=batch_size)
    loss = loss_fn.forward(outputs, y_arr)
    acc = accuracy(y_arr, predicted_labels(outputs)) if _is_label_vector(y_arr) else None
    return EvalResult(loss=loss, accuracy=acc)


def train_epoch(
    model: Sequential,
    loss_fn: Loss,
    optimizer: Optimizer,
    x: FloatArray,
    y: npt.NDArray[Any],
    *,
    batch_size: int,
    rng: np.random.Generator,
    callbacks: Sequence[Callback] = (),
    state: TrainState | None = None,
) -> float:
    """One pass over shuffled mini-batches; returns the sample-weighted mean batch loss.

    If ``state`` is given, ``state.step`` is advanced and ``on_step_end`` is called on every
    callback after each optimizer step.
    """
    model.train()
    total, count = 0.0, 0
    for idx in iterate_minibatches(len(x), batch_size, rng):
        outputs = model.forward(x[idx])
        batch_loss = loss_fn.forward(outputs, y[idx])
        if not np.isfinite(batch_loss):
            raise FloatingPointError(
                f"non-finite training loss {batch_loss}; lower the learning rate"
            )
        model.backward(loss_fn.backward())
        optimizer.step()
        if state is not None:
            state.step += 1
            for cb in callbacks:
                cb.on_step_end(state)
        total += batch_loss * len(idx)
        count += len(idx)
    return total / count


def fit(
    model: Sequential,
    loss_fn: Loss,
    optimizer: Optimizer,
    x_train: npt.ArrayLike,
    y_train: npt.ArrayLike,
    *,
    epochs: int,
    batch_size: int,
    rng: SeedLike,
    validation_data: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
    callbacks: Sequence[Callback] = (),
) -> History:
    """Train ``model`` for ``epochs`` epochs; deterministic given ``rng`` and the model's init.

    ``callbacks`` are invoked as described in :mod:`neuroweave.training.callbacks`.
    """
    if epochs <= 0 or batch_size <= 0:
        raise ValueError(f"epochs and batch_size must be positive, got {epochs}, {batch_size}")
    x = as_float_array(x_train, "x_train")
    check_finite(x, "x_train")
    y = np.asarray(y_train)
    if len(x) != len(y):
        raise ValueError(f"x_train and y_train differ in length: {len(x)} vs {len(y)}")
    gen = make_rng(rng)
    history = History()
    state = TrainState(epochs=epochs, steps_per_epoch=math.ceil(len(x) / batch_size))
    for cb in callbacks:
        cb.on_train_begin(state)
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_loss = train_epoch(
            model,
            loss_fn,
            optimizer,
            x,
            y,
            batch_size=batch_size,
            rng=gen,
            callbacks=callbacks,
            state=state,
        )
        state.epoch = epoch
        for cb in callbacks:
            cb.on_epoch_end(state)
        val = evaluate(model, loss_fn, *validation_data) if validation_data is not None else None
        history.records.append(
            EpochRecord(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=None if val is None else val.loss,
                val_accuracy=None if val is None else val.accuracy,
                seconds=time.perf_counter() - start,
            )
        )
    for cb in callbacks:
        cb.on_train_end(state)
    model.train()
    return history
