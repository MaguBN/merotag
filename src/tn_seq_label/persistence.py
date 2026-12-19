"""Saving and loading of model parameters in JSON, NumPy, and safetensors files."""
from __future__ import annotations

import io
import json
import os
from typing import Any, Dict, Union

import numpy as np

PathLike = Union[str, "os.PathLike[str]"]

MODEL_EXTENSIONS = (".json", ".npz", ".safetensors")
_META = "__meta__"


def _extension(path: PathLike) -> str:
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if ext not in MODEL_EXTENSIONS:
        raise ValueError(
            f"{os.fspath(path)}: unsupported model extension {ext!r}; "
            f"expected one of {', '.join(MODEL_EXTENSIONS)}"
        )
    return ext


def _safetensors() -> Any:
    try:
        import safetensors.numpy as module
    except ImportError as exc:
        raise ImportError(
            "the .safetensors format requires: pip install tn-seq-label[safetensors]"
        ) from exc
    return module


def state_to_json(state: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``state`` with arrays as nested lists."""
    return {
        k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in state.items()
    }


def save_state(path: PathLike, state: Dict[str, Any]) -> None:
    """Save a dict of arrays and JSON-safe values; the extension sets the format."""
    ext = _extension(path)
    if ext == ".json":
        content = json.dumps(state_to_json(state)).encode("utf-8")
    else:
        arrays = {
            k: np.ascontiguousarray(v)
            for k, v in state.items()
            if isinstance(v, np.ndarray)
        }
        meta = {k: v for k, v in state.items() if k not in arrays}
        arrays[_META] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        if ext == ".npz":
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)  # type: ignore[arg-type]
            content = buffer.getvalue()
        else:
            content = _safetensors().save(arrays)
    # The file is opened only after the whole content is ready
    with open(path, "wb") as f:
        f.write(content)


def load_state(path: PathLike, expected_format: str) -> Dict[str, Any]:
    """Load a file written by ``save_state`` and check its ``format`` value."""
    ext = _extension(path)
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
    else:
        if ext == ".npz":
            with np.load(path, allow_pickle=False) as data:
                state = {k: data[k] for k in data.files}
        else:
            with open(path, "rb") as f:
                state = dict(_safetensors().load(f.read()))
        if _META not in state:
            raise ValueError(f"{os.fspath(path)}: not a tn-seq-label model file")
        state.update(json.loads(state.pop(_META).tobytes().decode("utf-8")))
    found = state.get("format") if isinstance(state, dict) else None
    if found != expected_format:
        raise ValueError(
            f"{os.fspath(path)}: expected format {expected_format!r}, found {found!r}"
        )
    return state
