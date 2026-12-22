import numpy as np
import pytest

from neuroweave.activations import softmax
from neuroweave.autograd import compare_gradients, numerical_gradient
from neuroweave.losses import CrossEntropyLoss, Loss, MSELoss
from neuroweave.training import one_hot

from .helpers import GRAD_RTOL


def _check_loss_gradient(loss: Loss, pred: np.ndarray, target: np.ndarray) -> None:
    pred = pred.copy()
    loss.forward(pred, target)
    analytical = loss.backward()
    numeric = numerical_gradient(lambda: loss.forward(pred, target), pred)
    result = compare_gradients("pred", analytical, numeric, rtol=GRAD_RTOL)
    assert result.passed, str(result)


# ------------------------------------------------------------------ MSE
def test_mse_value_and_gradient_by_hand() -> None:
    loss = MSELoss()
    pred = np.array([[1.0, 2.0], [3.0, 4.0]])
    target = np.array([[0.0, 2.0], [5.0, 4.0]])
    assert loss.forward(pred, target) == pytest.approx((1 + 0 + 4 + 0) / 4)
    np.testing.assert_allclose(loss.backward(), [[0.5, 0.0], [-1.0, 0.0]])


def test_mse_gradient_check(rng: np.random.Generator) -> None:
    _check_loss_gradient(MSELoss(), rng.normal(size=(4, 3)), rng.normal(size=(4, 3)))


def test_mse_validation() -> None:
    with pytest.raises(ValueError, match="shape"):
        MSELoss().forward(np.ones((2, 2)), np.ones((2, 3)))
    with pytest.raises(ValueError, match="empty"):
        MSELoss().forward(np.ones((0, 2)), np.ones((0, 2)))
    with pytest.raises(RuntimeError):
        MSELoss().backward()


# ------------------------------------------------------------------ cross-entropy
def test_ce_uniform_logits_give_log_k() -> None:
    loss = CrossEntropyLoss()
    assert loss.forward(np.zeros((3, 4)), np.array([0, 1, 3])) == pytest.approx(np.log(4))


def test_ce_hand_computed_value_and_gradient() -> None:
    z = np.array([[2.0, 0.0]])
    p = np.exp(z) / np.exp(z).sum()
    loss = CrossEntropyLoss()
    assert loss.forward(z, np.array([1])) == pytest.approx(-np.log(p[0, 1]))
    np.testing.assert_allclose(loss.backward(), p - [[0.0, 1.0]])


def test_ce_labels_equal_one_hot(rng: np.random.Generator) -> None:
    z = rng.normal(size=(5, 3))
    y = np.array([0, 2, 1, 1, 0])
    a, b = CrossEntropyLoss(), CrossEntropyLoss()
    assert a.forward(z, y) == pytest.approx(b.forward(z, one_hot(y, 3)))
    np.testing.assert_allclose(a.backward(), b.backward())


def test_ce_from_probs_matches_from_logits(rng: np.random.Generator) -> None:
    z = rng.normal(size=(4, 3))
    y = np.array([0, 1, 2, 1])
    assert CrossEntropyLoss(from_logits=False).forward(softmax(z), y) == pytest.approx(
        CrossEntropyLoss().forward(z, y)
    )


@pytest.mark.parametrize("from_logits", [True, False])
def test_ce_gradient_check(rng: np.random.Generator, from_logits: bool) -> None:
    z = rng.normal(size=(5, 4))
    pred = z if from_logits else softmax(z)
    soft_targets = softmax(rng.normal(size=(5, 4)))
    _check_loss_gradient(CrossEntropyLoss(from_logits=from_logits), pred, soft_targets)
    _check_loss_gradient(CrossEntropyLoss(from_logits=from_logits), pred, np.array([0, 3, 1, 2, 2]))


def test_ce_extreme_logits_stay_finite() -> None:
    loss = CrossEntropyLoss()
    value = loss.forward(np.array([[1000.0, -1000.0]]), np.array([1]))
    assert value == pytest.approx(2000.0)
    assert np.all(np.isfinite(loss.backward()))


def test_ce_validation() -> None:
    loss = CrossEntropyLoss()
    with pytest.raises(ValueError, match="labels must lie"):
        loss.forward(np.zeros((2, 3)), np.array([0, 3]))
    with pytest.raises(TypeError, match="integer"):
        loss.forward(np.zeros((2, 3)), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="sum to 1"):
        loss.forward(np.zeros((1, 2)), np.array([[0.5, 0.6]]))
    with pytest.raises(ValueError, match="non-negative"):
        loss.forward(np.zeros((1, 2)), np.array([[1.5, -0.5]]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        CrossEntropyLoss(from_logits=False).forward(np.array([[2.0, -1.0]]), np.array([0]))
    with pytest.raises(ValueError, match="eps"):
        CrossEntropyLoss(eps=0.0)
