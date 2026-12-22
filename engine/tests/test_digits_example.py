"""Integration test: the Digits example trains end to end and is reproducible."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("sklearn")

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "digits_mlp.py"


def _load_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("digits_mlp", EXAMPLE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["digits_mlp"] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.mark.integration
def test_digits_example_learns_and_is_reproducible() -> None:
    example = _load_example()
    config = example.DigitsConfig(seed=0, epochs=5)
    first = example.run(config, verbose=False)
    second = example.run(config, verbose=False)

    losses = [r["train_loss"] for r in first["history"]]
    assert losses[-1] < losses[0]
    # A weak, regression-guarding threshold: 10 balanced classes give 0.1 at chance.
    assert first["test"]["accuracy"] > 0.8
    assert (
        first["dataset"]["n_train"] + first["dataset"]["n_val"] + first["dataset"]["n_test"] == 1797
    )
    assert losses == [r["train_loss"] for r in second["history"]]
    assert first["test"] == second["test"]


@pytest.mark.integration
@pytest.mark.parametrize("algorithm", ["static", "set", "rigl"])
def test_sparse_variants_train(algorithm: str) -> None:
    example = _load_example()
    config = example.DigitsConfig(
        seed=0, epochs=4, algorithm=algorithm, density=0.2, update_interval=20
    )
    result = example.run(config, verbose=False)
    assert result["test"]["accuracy"] > 0.6  # chance is 0.1
    layers = result["sparsity"]["layers"]
    assert [lr["active"] for lr in layers][1] <= round(0.2 * 640)
    updates = result["topology_updates"]
    if algorithm == "static":
        assert updates == []
    else:
        assert updates, "dynamic algorithms must rewire at least once"


def test_unknown_algorithm_is_rejected() -> None:
    example = _load_example()
    with pytest.raises(ValueError, match="algorithm"):
        example.run(example.DigitsConfig(algorithm="nope"), verbose=False)
