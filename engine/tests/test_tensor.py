import numpy as np
import pytest

from neuroweave.tensor import Parameter, as_float_array, check_finite, make_rng
from neuroweave.tensor.validation import require_cache


def test_make_rng_is_deterministic() -> None:
    assert np.array_equal(make_rng(7).normal(size=5), make_rng(7).normal(size=5))
    assert not np.array_equal(make_rng(7).normal(size=5), make_rng(8).normal(size=5))


def test_make_rng_passes_generator_through() -> None:
    g = np.random.default_rng(0)
    assert make_rng(g) is g


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True, None])
def test_make_rng_rejects_invalid_seeds(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        make_rng(bad)  # type: ignore[arg-type]


def test_parameter_owns_its_memory() -> None:
    source = np.ones((2, 3))
    p = Parameter(source, "w")
    source[0, 0] = 5.0
    assert p.value[0, 0] == 1.0
    assert p.grad.shape == (2, 3)
    assert np.all(p.grad == 0)
    assert p.size == 6


def test_parameter_zero_grad_is_in_place() -> None:
    p = Parameter(np.ones(3), "b")
    grad_ref = p.grad
    p.grad += 2.0
    p.zero_grad()
    assert p.grad is grad_ref
    assert np.all(p.grad == 0)


def test_parameter_requires_name() -> None:
    with pytest.raises(ValueError, match="name"):
        Parameter(np.ones(1), "")


def test_as_float_array_converts_ints_and_checks_rank() -> None:
    assert as_float_array([1, 2], "x").dtype == np.float64
    f32 = np.ones(2, dtype=np.float32)
    assert as_float_array(f32, "x").dtype == np.float32
    with pytest.raises(ValueError, match="2-dimensional"):
        as_float_array([1.0, 2.0], "x", ndim=2)
    with pytest.raises(TypeError):
        as_float_array(np.array(["a"]), "x")


def test_check_finite() -> None:
    check_finite(np.ones(2), "x")
    with pytest.raises(FloatingPointError):
        check_finite(np.array([1.0, np.nan]), "x")


def test_require_cache() -> None:
    assert require_cache(3, object()) == 3
    with pytest.raises(RuntimeError, match="before forward"):
        require_cache(None, object())
