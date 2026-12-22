"""Training callbacks.

A callback observes, and may modify, training at fixed points of the loop. Dynamic sparse
training algorithms (SET, RigL, ALCB) are callbacks: they rewire connectivity between
optimization steps without the training loop needing to know about sparsity.

Call order inside :func:`neuroweave.training.fit`::

    on_train_begin(state)
    for each epoch:
        for each mini-batch:
            forward, backward, optimizer.step()
            state.step += 1
            on_step_end(state)          # Parameter.grad still holds this step's gradient
        on_epoch_end(state)             # before validation is evaluated
    on_train_end(state)
"""

from dataclasses import dataclass


@dataclass
class TrainState:
    """Progress counters shared with callbacks. ``step`` and ``epoch`` are 1-based once
    the first step/epoch has completed (0 before)."""

    epochs: int
    steps_per_epoch: int
    step: int = 0
    epoch: int = 0

    @property
    def total_steps(self) -> int:
        return self.epochs * self.steps_per_epoch

    @property
    def is_last_epoch(self) -> bool:
        return self.epoch == self.epochs


class Callback:
    """Base class with no-op hooks; override the ones you need."""

    def on_train_begin(self, state: TrainState) -> None:
        """Called once before the first step."""

    def on_step_end(self, state: TrainState) -> None:
        """Called after every optimizer step."""

    def on_epoch_end(self, state: TrainState) -> None:
        """Called after the last step of every epoch, before validation."""

    def on_train_end(self, state: TrainState) -> None:
        """Called once after the last epoch."""
