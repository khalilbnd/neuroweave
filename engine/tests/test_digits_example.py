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
