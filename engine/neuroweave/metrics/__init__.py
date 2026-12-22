"""Evaluation metrics: classification quality and sparsity statistics."""

from neuroweave.metrics.classification import accuracy, confusion_matrix, predicted_labels
from neuroweave.metrics.sparsity import (
    LayerDensity,
    SparsityReport,
    count_active_parameters,
    sparsity_report,
)

__all__ = [
    "LayerDensity",
    "SparsityReport",
    "accuracy",
    "confusion_matrix",
    "count_active_parameters",
    "predicted_labels",
    "sparsity_report",
]
