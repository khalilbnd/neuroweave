import math

import numpy as np
import pytest

from neuroweave.topology import (
    allocate_integer_budget,
    cosine_decay_fraction,
    densities_to_counts,
    density,
    erdos_renyi_densities,
    erdos_renyi_densities_from_epsilon,
    gradient_regrow_indices,
    is_update_step,
    magnitude_prune_indices,
    random_mask,
    random_regrow_indices,
    signed_prune_indices,
    uniform_densities,
    validate_mask,
)


# ------------------------------------------------------------------ masks
def test_random_mask_exact_count_and_determinism() -> None:
    m = random_mask((10, 7), 23, np.random.default_rng(0))
    assert m.dtype == np.bool_
    assert m.shape == (10, 7)
    assert m.sum() == 23
    np.testing.assert_array_equal(m, random_mask((10, 7), 23, np.random.default_rng(0)))
    assert density(m) == pytest.approx(23 / 70)
    assert random_mask((3, 3), 0, np.random.default_rng(0)).sum() == 0
    assert random_mask((3, 3), 9, np.random.default_rng(0)).all()


def test_random_mask_is_uniform() -> None:
    # Each of 20 positions should be active in ~25% of 4000 draws of 5-of-20 masks.
    g = np.random.default_rng(1)
    freq = np.mean([random_mask((4, 5), 5, g) for _ in range(4000)], axis=0)
    np.testing.assert_allclose(freq, 0.25, atol=0.035)  # > 5 standard errors


def test_mask_validation() -> None:
    with pytest.raises(ValueError, match="num_active"):
        random_mask((2, 2), 5, np.random.default_rng(0))
    with pytest.raises(TypeError, match="boolean"):
        validate_mask(np.ones((2, 2)), (2, 2))
    with pytest.raises(ValueError, match="shape"):
        validate_mask(np.ones((2, 3), dtype=bool), (2, 2))
    src = np.ones((2, 2), dtype=bool)
    out = validate_mask(src, (2, 2))
    src[0, 0] = False
    assert out[0, 0]  # owned copy


# ------------------------------------------------------------------ integer allocation
def test_largest_remainder_hand_example() -> None:
    # floors (3, 2, 1) = 6; remainders .7, .5, .8 -> 2 more units go to index 2 then 0.
    assert allocate_integer_budget([3.7, 2.5, 1.8], 8, [10, 10, 10]) == [4, 2, 2]


def test_allocation_respects_caps_and_total() -> None:
    assert allocate_integer_budget([5.0, 5.0], 8, [2, 10]) == [2, 6]
    g = np.random.default_rng(0)
    for _ in range(200):
        caps = g.integers(0, 50, size=6)
        total = int(g.integers(0, int(caps.sum()) + 1))
        targets = g.uniform(0, 1, size=6) * caps
        targets = targets / targets.sum() * total if targets.sum() > 0 else targets
        counts = allocate_integer_budget(targets, total, caps.tolist())
        assert sum(counts) == total
        assert all(0 <= c <= int(cap) for c, cap in zip(counts, caps, strict=True))


def test_allocation_is_close_to_targets_when_feasible() -> None:
    targets = [10.4, 20.3, 30.3]
    counts = allocate_integer_budget(targets, 61, [100, 100, 100])
    assert all(abs(c - t) < 1 for c, t in zip(counts, targets, strict=True))


def test_allocation_validation() -> None:
    with pytest.raises(ValueError, match="total"):
        allocate_integer_budget([1.0], 5, [3])
    with pytest.raises(ValueError, match="non-negative"):
        allocate_integer_budget([-1.0], 0, [3])
    with pytest.raises(ValueError, match="equal length"):
        allocate_integer_budget([1.0, 2.0], 1, [3])


# ------------------------------------------------------------------ layer-wise densities
SHAPES = [(784, 300), (300, 100), (100, 10)]


def test_uniform_counts_preserve_global_budget() -> None:
    counts = densities_to_counts(SHAPES, uniform_densities(SHAPES, 0.1))
    total = sum(a * b for a, b in SHAPES)
    assert sum(counts) == round(0.1 * total)
    for c, (a, b) in zip(counts, SHAPES, strict=True):
        assert abs(c - 0.1 * a * b) < 1


def test_erdos_renyi_meets_budget_and_favours_small_layers() -> None:
    d = erdos_renyi_densities(SHAPES, 0.1)
    sizes = [a * b for a, b in SHAPES]
    assert sum(di * n for di, n in zip(d, sizes, strict=True)) == pytest.approx(0.1 * sum(sizes))
    assert d[0] < d[1] < d[2] <= 1.0
    # ER shape: density proportional to (n_in + n_out) / (n_in n_out) among uncapped layers.
    ratio = [di / ((a + b) / (a * b)) for di, (a, b) in zip(d, SHAPES, strict=True) if di < 1]
    np.testing.assert_allclose(ratio, ratio[0])


def test_erdos_renyi_caps_dense_layers() -> None:
    d = erdos_renyi_densities([(1000, 1000), (10, 2)], 0.5)
    assert d[1] == 1.0
    assert d[0] * 1e6 + 20 == pytest.approx(0.5 * (1e6 + 20))
    assert erdos_renyi_densities(SHAPES, 1.0) == [1.0, 1.0, 1.0]


def test_erdos_renyi_from_epsilon_matches_set_formula() -> None:
    d = erdos_renyi_densities_from_epsilon([(784, 1000), (10, 10)], 20)
    assert d[0] == pytest.approx(20 * (784 + 1000) / (784 * 1000))
    assert d[1] == 1.0  # 20 * 20 / 100 > 1 -> capped


def test_density_validation() -> None:
    with pytest.raises(ValueError, match="density"):
        uniform_densities(SHAPES, 1.5)
    with pytest.raises(ValueError, match="positive"):
        uniform_densities([(0, 3)], 0.5)
    with pytest.raises(ValueError, match="epsilon"):
        erdos_renyi_densities_from_epsilon(SHAPES, 0)
    with pytest.raises(ValueError, match="one density"):
        densities_to_counts(SHAPES, [0.1])


# ------------------------------------------------------------------ pruning
def test_magnitude_prune_picks_smallest_active() -> None:
    w = np.array([[0.1, -0.05, 3.0], [-2.0, 0.01, 0.5]])
    mask = np.array([[True, True, True], [True, False, True]])  # 0.01 is inactive
    np.testing.assert_array_equal(np.sort(magnitude_prune_indices(w, mask, 2)), [0, 1])
    assert magnitude_prune_indices(w, mask, 0).size == 0
    with pytest.raises(ValueError, match="cannot prune"):
        magnitude_prune_indices(w, mask, 6)


def test_magnitude_prune_tie_break_is_by_index() -> None:
    w = np.full((2, 2), 0.5)
    mask = np.ones((2, 2), dtype=bool)
    np.testing.assert_array_equal(magnitude_prune_indices(w, mask, 2), [0, 1])


def test_signed_prune_follows_set_rule() -> None:
    # Positives 0.1 0.2 0.3 0.4 0.5 0.6 -> 30% = round(1.8) = 2 smallest: 0.1, 0.2.
    # Negatives -0.1 -0.2 -0.3 -0.4 -> 30% = round(1.2) = 1 largest (closest to 0): -0.1.
    w = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.1, -0.2, -0.3, -0.4]).reshape(2, 5)
    drop = signed_prune_indices(w, np.ones_like(w, dtype=bool), 0.3)
    np.testing.assert_array_equal(drop, [0, 1, 6])
    # Inactive entries are ignored.
    mask = np.ones_like(w, dtype=bool)
    mask.ravel()[0] = False
    np.testing.assert_array_equal(signed_prune_indices(w, mask, 0.3), [1, 2, 6])


def test_signed_prune_differs_from_magnitude_prune() -> None:
    # Magnitude pruning would remove the four tiny positives; SET removes per sign class.
    w = np.array([[0.01, 0.02, 0.03, 0.04, -5.0, -6.0, -7.0, -8.0]])
    mask = np.ones_like(w, dtype=bool)
    assert set(signed_prune_indices(w, mask, 0.25).tolist()) == {0, 4}
    assert set(magnitude_prune_indices(w, mask, 2).tolist()) == {0, 1}


# ------------------------------------------------------------------ regrowth
def test_random_regrow_only_inactive_and_deterministic() -> None:
    mask = random_mask((6, 6), 10, np.random.default_rng(0))
    grow = random_regrow_indices(mask, 7, np.random.default_rng(1))
    assert len(set(grow.tolist())) == 7
    assert not mask.ravel()[grow].any()
    np.testing.assert_array_equal(grow, random_regrow_indices(mask, 7, np.random.default_rng(1)))
    with pytest.raises(ValueError, match="cannot regrow"):
        random_regrow_indices(mask, 27, np.random.default_rng(0))


def test_gradient_regrow_picks_largest_inactive_gradients() -> None:
    grad = np.array([[9.0, -8.0, 0.1], [-0.2, 7.0, 0.3]])
    mask = np.array([[True, False, False], [False, False, False]])  # 9.0 is already active
    np.testing.assert_array_equal(gradient_regrow_indices(grad, mask, 2), [1, 4])
    np.testing.assert_array_equal(
        gradient_regrow_indices(np.zeros((2, 2)), np.zeros((2, 2), dtype=bool), 2), [0, 1]
    )


# ------------------------------------------------------------------ schedules
def test_cosine_decay_matches_rigl_formula() -> None:
    assert cosine_decay_fraction(0, 0.3, 1000) == pytest.approx(0.3)
    assert cosine_decay_fraction(500, 0.3, 1000) == pytest.approx(0.15)
    assert cosine_decay_fraction(250, 0.3, 1000) == pytest.approx(
        0.15 * (1 + math.cos(math.pi / 4))
    )
    assert cosine_decay_fraction(1000, 0.3, 1000) == 0.0
    assert cosine_decay_fraction(2000, 0.3, 1000) == 0.0
    with pytest.raises(ValueError, match="end_step"):
        cosine_decay_fraction(1, 0.3, 0)


def test_is_update_step() -> None:
    assert [s for s in range(0, 450) if is_update_step(s, 100, 350)] == [100, 200, 300]
    assert is_update_step(500, 100)
    with pytest.raises(ValueError, match="interval"):
        is_update_step(1, 0)
