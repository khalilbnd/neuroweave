import numpy as np
import pytest

from neuroweave.metrics import accuracy, confusion_matrix, predicted_labels


def test_accuracy() -> None:
    assert accuracy(np.array([0, 1, 2, 1]), np.array([0, 2, 2, 1])) == 0.75


def test_predicted_labels() -> None:
    np.testing.assert_array_equal(predicted_labels(np.array([[0.1, 0.9], [2.0, -1.0]])), [1, 0])
    with pytest.raises(ValueError, match="2-D"):
        predicted_labels(np.array([1.0, 2.0]))


def test_confusion_matrix() -> None:
    cm = confusion_matrix(np.array([0, 0, 1, 2, 2]), np.array([0, 1, 1, 2, 0]), num_classes=3)
    np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 1, 0], [1, 0, 1]])
    assert cm.sum() == 5
    assert np.trace(cm) / cm.sum() == accuracy(np.array([0, 0, 1, 2, 2]), np.array([0, 1, 1, 2, 0]))


def test_metric_validation() -> None:
    with pytest.raises(ValueError, match="integer"):
        accuracy(np.array([0.0]), np.array([0]))
    with pytest.raises(ValueError, match="shape"):
        accuracy(np.array([0, 1]), np.array([0]))
    with pytest.raises(ValueError, match="empty"):
        accuracy(np.array([], dtype=int), np.array([], dtype=int))
    with pytest.raises(ValueError, match="outside"):
        confusion_matrix(np.array([0, 3]), np.array([0, 1]), num_classes=3)
