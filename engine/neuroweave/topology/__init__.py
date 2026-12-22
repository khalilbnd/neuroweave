"""Sparse connectivity primitives: masks, budget allocation, pruning, regrowth, schedules.

These are pure functions on arrays. The masked layer is
:class:`neuroweave.layers.SparseDense`, the algorithms that combine these primitives live
in :mod:`neuroweave.algorithms`, and density statistics are in
:mod:`neuroweave.metrics.sparsity`.
"""

from neuroweave.topology.allocation import (
    allocate_integer_budget,
    densities_to_counts,
    erdos_renyi_densities,
    erdos_renyi_densities_from_epsilon,
    uniform_densities,
)
from neuroweave.topology.masks import BoolArray, density, random_mask, validate_mask
from neuroweave.topology.pruning import magnitude_prune_indices, signed_prune_indices
from neuroweave.topology.regrowth import gradient_regrow_indices, random_regrow_indices
from neuroweave.topology.schedule import cosine_decay_fraction, is_update_step

__all__ = [
    "BoolArray",
    "allocate_integer_budget",
    "cosine_decay_fraction",
    "densities_to_counts",
    "density",
    "erdos_renyi_densities",
    "erdos_renyi_densities_from_epsilon",
    "gradient_regrow_indices",
    "is_update_step",
    "magnitude_prune_indices",
    "random_mask",
    "random_regrow_indices",
    "signed_prune_indices",
    "uniform_densities",
    "validate_mask",
]
