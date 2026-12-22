r"""Topology update schedules.

RigL (Evci et al., 2020) updates every :math:`\Delta T` steps while :math:`t < T_\text{end}`,
and changes a fraction of the active connections given by cosine annealing:

.. math:: f_\text{decay}(t; \alpha, T_\text{end}) = \frac{\alpha}{2}\left(1 + \cos\frac{t\pi}{T_\text{end}}\right)

SET (Mocanu et al., 2018) updates once per epoch with a constant fraction :math:`\zeta`.
"""

import math


def cosine_decay_fraction(step: int, initial: float, end_step: int) -> float:
    """RigL's :math:`f_\\text{decay}`. Returns 0 for ``step >= end_step``."""
    if not 0.0 <= initial <= 1.0:
        raise ValueError(f"initial fraction must lie in [0, 1], got {initial}")
    if end_step <= 0:
        raise ValueError(f"end_step must be positive, got {end_step}")
    if step >= end_step:
        return 0.0
    return initial / 2.0 * (1.0 + math.cos(step * math.pi / end_step))


def is_update_step(step: int, interval: int, end_step: int | None = None) -> bool:
    """True at positive multiples of ``interval`` strictly before ``end_step`` (if given)."""
    if interval <= 0:
        raise ValueError(f"interval must be positive, got {interval}")
    if step <= 0 or step % interval != 0:
        return False
    return end_step is None or step < end_step
