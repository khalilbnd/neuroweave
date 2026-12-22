r"""Dense layer with a connectivity mask.

With mask :math:`M \in \{0,1\}^{n_\text{in}\times n_\text{out}}` and effective weights
:math:`\tilde W = W \odot M`:

.. math::
    Y = X\tilde W + \mathbf{1}b^\top, \qquad
    \frac{\partial L}{\partial W} = (X^\top G) \odot M, \qquad
    \frac{\partial L}{\partial X} = G \tilde W^\top

The unmasked product :math:`X^\top G` is the gradient with respect to *every* potential
connection, including inactive ones (a connection with value 0 contributes nothing to
:math:`Y`, but the loss is still sensitive to it). It is kept as ``dense_weight_grad``
because RigL's regrowth criterion needs it.

**Invariant.** Inactive weights are exactly 0. The mask is applied in the forward pass as
well, so the layer stays correct even if something writes to an inactive weight.

**Cost.** The computation still uses dense NumPy kernels, so at this stage sparsity
reduces *theoretical* operation counts, not measured runtime. Experiments report the two
separately.
"""

import numpy as np
import numpy.typing as npt

from neuroweave.layers.dense import Dense
from neuroweave.tensor.random import DEFAULT_DTYPE, SeedLike, make_rng
from neuroweave.tensor.types import FloatArray, IntArray
from neuroweave.topology.masks import BoolArray, random_mask, validate_mask


class SparseDense(Dense):
    """A ``Dense`` layer whose weights are restricted to an explicit set of connections.

    Exactly one of ``density``, ``num_active`` or ``mask`` must be given. A random mask
    (exact count, uniform placement) is drawn from ``rng`` *after* the weights, so a
    ``SparseDense`` and a ``Dense`` built from the same integer seed start from the same
    dense weights before masking.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rng: SeedLike,
        density: float | None = None,
        num_active: int | None = None,
        mask: npt.ArrayLike | None = None,
        weight_init: str = "he_normal",
        bias: bool = True,
        dtype: npt.DTypeLike = DEFAULT_DTYPE,
    ) -> None:
        if sum(arg is not None for arg in (density, num_active, mask)) != 1:
            raise ValueError("specify exactly one of density, num_active or mask")
        gen = make_rng(rng)
        super().__init__(
            in_features, out_features, rng=gen, weight_init=weight_init, bias=bias, dtype=dtype
        )
        shape = (in_features, out_features)
        if mask is None:
            if density is not None:
                if not 0.0 <= density <= 1.0:
                    raise ValueError(f"density must lie in [0, 1], got {density}")
                num_active = round(density * in_features * out_features)
            assert num_active is not None
            mask = random_mask(shape, num_active, gen)
        self.mask: BoolArray = validate_mask(mask, shape)
        self.weight.value[~self.mask] = 0.0
        self.dense_weight_grad: FloatArray | None = None

    # ------------------------------------------------------------------ Dense hooks
    def _effective_weight(self) -> FloatArray:
        w: FloatArray = self.weight.value * self.mask
        return w

    def _store_weight_grad(self, full_grad: FloatArray) -> None:
        self.dense_weight_grad = full_grad
        np.multiply(full_grad, self.mask, out=self.weight.grad)

    # ------------------------------------------------------------------ topology
    @property
    def num_active(self) -> int:
        return int(np.count_nonzero(self.mask))

    @property
    def num_connections(self) -> int:
        return self.in_features * self.out_features

    @property
    def density(self) -> float:
        return self.num_active / self.num_connections

    def set_mask(self, mask: npt.ArrayLike) -> None:
        """Replace the mask. Newly inactive weights are zeroed; newly active ones keep their
        stored value, which is 0 under the invariant."""
        self.mask = validate_mask(mask, self.mask.shape)
        self.weight.value[~self.mask] = 0.0

    def rewire(self, drop: IntArray, grow: IntArray, grow_values: npt.ArrayLike) -> None:
        """Deactivate the flat indices ``drop``, then activate ``grow`` with ``grow_values``.

        ``drop`` must be active and ``grow`` must be inactive *after* the drop, so a
        connection may be dropped and regrown in the same update. Validation happens
        before any mutation.
        """
        drop = np.asarray(drop, dtype=np.int64)
        grow = np.asarray(grow, dtype=np.int64)
        values = np.broadcast_to(np.asarray(grow_values, dtype=self.weight.value.dtype), grow.shape)
        flat_mask = self.mask.ravel()
        for name, idx in (("drop", drop), ("grow", grow)):
            if idx.ndim != 1 or np.unique(idx).size != idx.size:
                raise ValueError(f"{name} indices must be a 1-D array without duplicates")
            if idx.size and (np.min(idx) < 0 or np.max(idx) >= flat_mask.size):
                raise ValueError(f"{name} indices out of range")
        if not np.all(flat_mask[drop]):
            raise ValueError("drop contains inactive connections")
        after_drop = flat_mask.copy()
        after_drop[drop] = False
        if np.any(after_drop[grow]):
            raise ValueError("grow contains connections that are active after the drop")

        np.put(self.weight.value, drop, 0.0)
        np.put(self.weight.value, grow, values)
        after_drop[grow] = True
        self.mask = after_drop.reshape(self.mask.shape)

    def __repr__(self) -> str:
        return (
            f"SparseDense({self.in_features}, {self.out_features}, "
            f"active={self.num_active}/{self.num_connections}, density={self.density:.4f})"
        )
