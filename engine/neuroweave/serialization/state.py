"""Save and load parameter dictionaries as ``.npz`` archives.

Archives are written and read with ``allow_pickle=False``, so loading an untrusted file
cannot execute code. Metadata (JSON-serializable) is stored as a JSON string under the
reserved key ``__metadata__``.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from neuroweave.tensor.types import FloatArray

METADATA_KEY = "__metadata__"
FORMAT_VERSION = 1


def save_state(
    path: str | Path,
    state: Mapping[str, npt.ArrayLike],
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``state`` (name -> numeric array) and optional ``metadata`` to ``path``."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError(f"state files must use the .npz extension, got {path.name!r}")
    if METADATA_KEY in state:
        raise ValueError(f"{METADATA_KEY!r} is a reserved key")
    arrays: dict[str, np.ndarray[Any, Any]] = {}
    for name, value in state.items():
        arr = np.asarray(value)
        if not np.issubdtype(arr.dtype, np.number):
            raise TypeError(f"state entry {name!r} has non-numeric dtype {arr.dtype}")
        arrays[name] = arr
    meta = {"format_version": FORMAT_VERSION, **(metadata or {})}
    arrays[METADATA_KEY] = np.array(json.dumps(meta, sort_keys=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)  # type: ignore[arg-type]
    return path


def load_state(path: str | Path) -> tuple[dict[str, FloatArray], dict[str, Any]]:
    """Read a file written by :func:`save_state`. Returns ``(state, metadata)``."""
    with np.load(Path(path), allow_pickle=False) as archive:
        if METADATA_KEY not in archive.files:
            raise ValueError(f"{path} is not a NeuroWeave state file (no metadata)")
        metadata: dict[str, Any] = json.loads(str(archive[METADATA_KEY]))
        version = metadata.get("format_version")
        if version != FORMAT_VERSION:
            raise ValueError(f"unsupported state format version {version!r}")
        state = {name: archive[name] for name in archive.files if name != METADATA_KEY}
    return state, metadata
