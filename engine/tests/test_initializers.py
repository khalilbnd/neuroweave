import numpy as np
import pytest

from neuroweave.layers import INITIALIZERS, get_initializer


@pytest.mark.parametrize("name", sorted(INITIALIZERS))
def test_initializers_are_deterministic_and_shaped(name: str) -> None:
    init = get_initializer(name)
    a = init(np.random.default_rng(3), 7, 5, np.float64)
    b = init(np.random.default_rng(3), 7, 5, np.float64)
    assert a.shape == (7, 5)
    assert a.dtype == np.float64
    assert np.array_equal(a, b)


@pytest.mark.parametrize(
    ("name", "expected_std"),
    [
        ("glorot_uniform", np.sqrt(2.0 / (400 + 300))),  # Var U(-a,a) = a^2/3
        ("glorot_normal", np.sqrt(2.0 / (400 + 300))),
        ("he_uniform", np.sqrt(2.0 / 400)),
        ("he_normal", np.sqrt(2.0 / 400)),
        ("lecun_normal", np.sqrt(1.0 / 400)),
    ],
)
def test_initializer_variance_matches_definition(name: str, expected_std: float) -> None:
    w = get_initializer(name)(np.random.default_rng(0), 400, 300, np.float64)
    # 120k samples: the sample std is within ~0.5% of the true std with overwhelming probability.
    assert w.std() == pytest.approx(expected_std, rel=0.02)
    assert abs(w.mean()) < 0.05 * expected_std


def test_uniform_bounds() -> None:
    w = get_initializer("glorot_uniform")(np.random.default_rng(0), 10, 6, np.float64)
    assert np.all(np.abs(w) <= np.sqrt(6.0 / 16))


def test_zeros_and_float32() -> None:
    w = get_initializer("zeros")(np.random.default_rng(0), 3, 2, np.float32)
    assert w.dtype == np.float32
    assert not w.any()


def test_unknown_initializer_and_bad_fans() -> None:
    with pytest.raises(ValueError, match="unknown initializer"):
        get_initializer("nope")
    with pytest.raises(ValueError, match="positive"):
        get_initializer("he_normal")(np.random.default_rng(0), 0, 3, np.float64)
