"""Test helpers shared across modules."""

from collections.abc import Sequence

import numpy as np

from neuroweave.autograd import GradCheckResult
from neuroweave.tensor import FloatArray

# Tolerance used for gradient checks in tests (see docs/math/gradient-checking.md).
GRAD_RTOL = 1e-6


def assert_gradients_ok(results: Sequence[GradCheckResult]) -> None:
    failures = [str(r) for r in results if not r.passed]
    assert not failures, "gradient check failed:\n" + "\n".join(failures)


def away_from_zero(x: FloatArray, margin: float = 0.05) -> FloatArray:
    """Push values out of (-margin, margin) so ReLU kinks are never crossed by h = 1e-6."""
    out: FloatArray = np.where(np.abs(x) < margin, np.sign(x + 1e-12) * margin, x)
    return out
