r"""Numerically stable activation functions (stateless).

These are the single implementations of each formula; the activation layers and the
losses both call them, so no formula is duplicated.

* ``sigmoid``: :math:`\sigma(x) = 1 / (1 + e^{-x})`, evaluated as
  :math:`e^{x} / (1 + e^{x})` for :math:`x < 0` so that ``exp`` never overflows.
* ``softmax``: :math:`\mathrm{softmax}(z)_k = e^{z_k - m} / \sum_j e^{z_j - m}` with
  :math:`m = \max_j z_j`. Subtracting :math:`m` leaves the result unchanged but keeps
  every exponent :math:`\le 0`.
* ``log_softmax``: :math:`z_k - m - \log \sum_j e^{z_j - m}` (log-sum-exp trick).
"""

import numpy as np

from neuroweave.tensor.types import FloatArray


def relu(x: FloatArray) -> FloatArray:
    out: FloatArray = np.maximum(x, 0.0)
    return out


def sigmoid(x: FloatArray) -> FloatArray:
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def softmax(z: FloatArray, axis: int = -1) -> FloatArray:
    shifted = z - np.max(z, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    out: FloatArray = exp / np.sum(exp, axis=axis, keepdims=True)
    return out


def log_softmax(z: FloatArray, axis: int = -1) -> FloatArray:
    shifted = z - np.max(z, axis=axis, keepdims=True)
    out: FloatArray = shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return out
