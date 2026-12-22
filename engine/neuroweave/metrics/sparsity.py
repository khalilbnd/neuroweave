"""Active-parameter counting and layer-wise density statistics.

*Active parameters* count every trainable scalar that can affect the output: the active
entries of masked weight matrices, plus every entry of unmasked parameters (dense
weights and all biases, which are never sparsified, following SET and RigL).
"""

from dataclasses import dataclass

from neuroweave.layers.base import Layer
from neuroweave.layers.sequential import Sequential
from neuroweave.layers.sparse_dense import SparseDense


@dataclass(frozen=True)
class LayerDensity:
    name: str
    active: int
    total: int

    @property
    def density(self) -> float:
        return self.active / self.total if self.total else 0.0


@dataclass(frozen=True)
class SparsityReport:
    layers: tuple[LayerDensity, ...]  # one entry per weight matrix (Dense or SparseDense)
    active_parameters: int  # all parameters, biases included
    total_parameters: int

    @property
    def weight_density(self) -> float:
        """Density over weight matrices only (biases excluded)."""
        total = sum(layer.total for layer in self.layers)
        return sum(layer.active for layer in self.layers) / total if total else 0.0

    @property
    def weight_sparsity(self) -> float:
        return 1.0 - self.weight_density

    def to_dict(self) -> dict[str, object]:
        return {
            "layers": [
                {"name": lr.name, "active": lr.active, "total": lr.total, "density": lr.density}
                for lr in self.layers
            ],
            "active_parameters": self.active_parameters,
            "total_parameters": self.total_parameters,
            "weight_density": self.weight_density,
        }


def _named_layers(layer: Layer, prefix: str = "") -> list[tuple[str, Layer]]:
    if isinstance(layer, Sequential):
        out: list[tuple[str, Layer]] = []
        for i, child in enumerate(layer.layers):
            out.extend(_named_layers(child, f"{prefix}{i}."))
        return out
    return [(prefix.rstrip("."), layer)]


def sparsity_report(model: Layer) -> SparsityReport:
    entries: list[LayerDensity] = []
    active = total = 0
    for name, layer in _named_layers(model):
        for param in layer.parameters():
            total += param.size
            if isinstance(layer, SparseDense) and param is layer.weight:
                active += layer.num_active
                entries.append(LayerDensity(name, layer.num_active, param.size))
            else:
                active += param.size
                if param.name == "weight":
                    entries.append(LayerDensity(name, param.size, param.size))
    return SparsityReport(tuple(entries), active, total)


def count_active_parameters(model: Layer) -> int:
    return sparsity_report(model).active_parameters
