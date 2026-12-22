"""Monitoring callbacks."""

from neuroweave.layers.base import Layer
from neuroweave.metrics.sparsity import SparsityReport, sparsity_report
from neuroweave.training.callbacks import Callback, TrainState


class DensityMonitor(Callback):
    """Records a :class:`~neuroweave.metrics.SparsityReport` before training and after every
    epoch, i.e. after any topology update made in ``on_epoch_end`` by callbacks listed
    *before* this one."""

    def __init__(self, model: Layer) -> None:
        self.model = model
        self.reports: list[tuple[int, SparsityReport]] = []  # (epoch, report)

    def on_train_begin(self, state: TrainState) -> None:
        del state
        self.reports.append((0, sparsity_report(self.model)))

    def on_epoch_end(self, state: TrainState) -> None:
        self.reports.append((state.epoch, sparsity_report(self.model)))
