from pathlib import Path

import numpy as np
import pytest

from neuroweave.layers import Dense, Sequential
from neuroweave.serialization import load_state, save_state
from neuroweave.serialization.state import METADATA_KEY


def test_round_trip_with_metadata(tmp_path: Path) -> None:
    model = Sequential([Dense(3, 2, rng=0)])
    path = save_state(tmp_path / "sub" / "model.npz", model.state_dict(), {"seed": 0, "note": "x"})
    state, meta = load_state(path)
    assert meta["seed"] == 0
    assert meta["note"] == "x"
    assert meta["format_version"] == 1
    clone = Sequential([Dense(3, 2, rng=99)])
    clone.load_state_dict(state)
    np.testing.assert_array_equal(clone.state_dict()["0.weight"], model.state_dict()["0.weight"])


def test_rejects_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\.npz"):
        save_state(tmp_path / "m.bin", {"a": np.ones(1)})
    with pytest.raises(TypeError, match="non-numeric"):
        save_state(tmp_path / "m.npz", {"a": np.array([object()])})
    with pytest.raises(ValueError, match="reserved"):
        save_state(tmp_path / "m.npz", {METADATA_KEY: np.ones(1)})


def test_rejects_foreign_npz_and_pickles(tmp_path: Path) -> None:
    foreign = tmp_path / "foreign.npz"
    np.savez(foreign, a=np.ones(1))
    with pytest.raises(ValueError, match="not a NeuroWeave"):
        load_state(foreign)
    pickled = tmp_path / "pickled.npz"
    arrays = {
        "a": np.array([{"x": 1}], dtype=object),
        METADATA_KEY: np.array('{"format_version": 1}'),
    }
    np.savez(pickled, **arrays)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="allow_pickle"):  # object arrays need pickle: disabled
        load_state(pickled)
