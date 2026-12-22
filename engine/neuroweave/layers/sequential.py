r"""Sequential composition of layers.

For :math:`f = f_L \circ \dots \circ f_1`, the forward pass applies the layers in order and
the backward pass applies their vector-Jacobian products in reverse order (the chain rule):

.. math:: \frac{\partial L}{\partial x} = J_{f_1}^\top \cdots J_{f_L}^\top \frac{\partial L}{\partial y}
"""

from collections.abc import Iterator, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from neuroweave.layers.base import Layer
from neuroweave.tensor.parameter import Parameter
from neuroweave.tensor.types import FloatArray
from neuroweave.tensor.validation import as_float_array


class Sequential(Layer):
    """A chain of layers that is itself a layer.

    Parameters are named ``"<layer index>.<parameter name>"`` (for example ``"0.weight"``);
    these names are the keys of :meth:`state_dict`.

    The same layer instance may not appear twice: because ``backward`` overwrites parameter
    gradients, weight sharing would silently lose gradient contributions.
    """

    def __init__(self, layers: Sequence[Layer]) -> None:
        super().__init__()
        if len(layers) == 0:
            raise ValueError("Sequential requires at least one layer")
        for layer in layers:
            if not isinstance(layer, Layer):
                raise TypeError(f"expected Layer instances, got {type(layer)!r}")
        if len({id(layer) for layer in layers}) != len(layers):
            raise ValueError("the same layer instance appears more than once in Sequential")
        self.layers: list[Layer] = list(layers)

    def forward(self, x: FloatArray) -> FloatArray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad_output: FloatArray) -> FloatArray:
        for layer in reversed(self.layers):
            grad_output = layer.backward(grad_output)
        return grad_output

    def parameters(self) -> list[Parameter]:
        return [p for _, p in self.named_parameters()]

    def named_parameters(self) -> Iterator[tuple[str, Parameter]]:
        for index, layer in enumerate(self.layers):
            if isinstance(layer, Sequential):
                for name, param in layer.named_parameters():
                    yield f"{index}.{name}", param
            else:
                for param in layer.parameters():
                    yield f"{index}.{param.name}", param

    def num_parameters(self) -> int:
        return sum(p.size for p in self.parameters())

    def train(self, mode: bool = True) -> None:
        super().train(mode)
        for layer in self.layers:
            layer.train(mode)

    def predict(self, x: npt.ArrayLike, batch_size: int | None = None) -> FloatArray:
        """Forward pass in evaluation mode, optionally in mini-batches.

        The previous training/eval mode is restored afterwards.
        """
        x_arr = as_float_array(x, "predict input")
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        was_training = self.training
        self.eval()
        try:
            if batch_size is None or batch_size >= len(x_arr):
                return self.forward(x_arr)
            chunks = [
                self.forward(x_arr[i : i + batch_size]) for i in range(0, len(x_arr), batch_size)
            ]
            return np.concatenate(chunks, axis=0)
        finally:
            self.train(was_training)

    def state_dict(self) -> dict[str, FloatArray]:
        """Copies of all parameter values, keyed by parameter name."""
        return {name: p.value.copy() for name, p in self.named_parameters()}

    def load_state_dict(self, state: Mapping[str, npt.ArrayLike]) -> None:
        """Copy values into the existing parameters (in place). Keys and shapes must match."""
        params = dict(self.named_parameters())
        missing = params.keys() - state.keys()
        unexpected = state.keys() - params.keys()
        if missing or unexpected:
            raise KeyError(
                f"state_dict mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        arrays = {name: np.asarray(value) for name, value in state.items()}
        for name, value in arrays.items():
            if value.shape != params[name].shape:
                raise ValueError(
                    f"shape mismatch for {name!r}: expected {params[name].shape}, got {value.shape}"
                )
        # Validate everything before mutating anything.
        for name, value in arrays.items():
            params[name].value[...] = value

    def __repr__(self) -> str:
        inner = "\n".join(f"  ({i}): {layer!r}" for i, layer in enumerate(self.layers))
        return f"Sequential(\n{inner}\n)"
