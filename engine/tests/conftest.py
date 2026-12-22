"""Shared fixtures. All randomness in tests flows from fixed seeds."""

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)
