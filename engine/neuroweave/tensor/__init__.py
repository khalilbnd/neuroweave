"""Array primitives: trainable parameters, dtypes, random generators and input validation.

NeuroWeave uses plain ``numpy.ndarray`` objects as tensors. This package holds the small
amount of shared machinery around them rather than a wrapper tensor class.
"""

from neuroweave.tensor.parameter import Parameter
from neuroweave.tensor.random import DEFAULT_DTYPE, SeedLike, make_rng
from neuroweave.tensor.types import FloatArray, IntArray
from neuroweave.tensor.validation import as_float_array, check_finite

__all__ = [
    "DEFAULT_DTYPE",
    "FloatArray",
    "IntArray",
    "Parameter",
    "SeedLike",
    "as_float_array",
    "check_finite",
    "make_rng",
]
