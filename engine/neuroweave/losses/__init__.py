"""Loss functions with analytical gradients."""

from neuroweave.losses.base import Loss
from neuroweave.losses.cross_entropy import CrossEntropyLoss, targets_to_distribution
from neuroweave.losses.mse import MSELoss

__all__ = ["CrossEntropyLoss", "Loss", "MSELoss", "targets_to_distribution"]
