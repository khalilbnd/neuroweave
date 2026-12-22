"""Gradient computation utilities.

Phase 1 uses *manual* reverse-mode differentiation: every layer and loss implements its own
vector-Jacobian product (see :mod:`neuroweave.layers.base`). This package holds the tools
that verify those hand-written derivatives against finite differences.
"""

from neuroweave.autograd.gradcheck import (
    GradCheckResult,
    check_layer_gradients,
    check_model_gradients,
    compare_gradients,
    numerical_gradient,
)

__all__ = [
    "GradCheckResult",
    "check_layer_gradients",
    "check_model_gradients",
    "compare_gradients",
    "numerical_gradient",
]
