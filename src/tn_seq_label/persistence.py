"""Saving and loading of model parameters in JSON, NumPy, and safetensors files."""
from __future__ import annotations

import errno
import io
import json
import os
import zipfile
from contextlib import contextmanager
from functools import partial
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

PathLike = Union[str, "os.PathLike[str]"]

MODEL_EXTENSIONS = (".json", ".npz", ".safetensors")
_META = "__meta__"
_MAX_SMALL_META = 1 << 27  # 128 MiB

_Check = Callable[[Tuple[int, ...], np.dtype], None]
_ReadArray = Callable[[str, _Check], np.ndarray]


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


class ModelFile:
    """Content of a model file. Every value is checked when it is read.

    Arrays have the shape that the names in the file require. ``read_array`` checks
    it before it decompresses anything, so a small file cannot fill the memory.
    """

    def __init__(self, meta: Dict[str, Any], read_array: _ReadArray):
        self._meta = meta
        self._read_array = read_array

    def names(self, key: str) -> List[str]:
        """Return a list of different strings."""
        names = self._meta[key]
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError(f"{key} must be a list of strings")
        if len(set(names)) != len(names):
            raise ValueError(f"{key} has repeated values")
        return names

    def labels(self) -> List[str]:
        labels = self.names("labels")
        if not labels:
            raise ValueError("labels must not be empty")
        return labels

    def options(self, key: str) -> Dict[str, Any]:
        """Return a dict of hyperparameters."""
        options = self._meta[key]
        if not isinstance(options, dict):
            raise ValueError(f"{key} must be a dict")
        return options

    def weights(self, key: str, shape: Tuple[int, ...]) -> np.ndarray:
        """Return an array of finite numbers."""

        def check(found: Tuple[int, ...], dtype: np.dtype) -> None:
            empty = 0 in shape and 0 in found  # JSON does not keep the other sizes
            if (found != shape and not empty) or dtype.kind not in "iuf":
                raise ValueError(f"{key} must be numbers of shape {shape}, found {found}")

        array = self._read_array(key, check).astype(float, copy=False).reshape(shape)
        if not np.isfinite(array).all():
            raise ValueError(f"{key} has values that are not finite")
        return array

    def integers(
        self, key: str, shape: Tuple[int, ...], below: Optional[int] = None
    ) -> np.ndarray:
        """Return an array of integers from 0, and below a limit if it is given.

        The size may be smaller than ``shape`` if it has one dimension.
        """

        def check(found: Tuple[int, ...], dtype: np.dtype) -> None:
            shorter = len(shape) == len(found) == 1 and found < shape
            if (found != shape and not shorter) or dtype.kind not in "iu":
                raise ValueError(f"{key} must be integers of shape {shape}, found {found}")

        array = self._read_array(key, check).astype(np.int64, copy=False)
        if (array < 0).any() or (below is not None and (array >= below).any()):
            raise ValueError(f"{key} has values out of range")
        return array


def _read_npz_array(archive: zipfile.ZipFile, key: str, check: _Check) -> np.ndarray:
    """Read an array after checking the shape and type in its header."""
    with archive.open(f"{key}.npy") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, _, dtype = np.lib.format.read_array_header_2_0(f)
        check(shape, dtype)
    with archive.open(f"{key}.npy") as f:
        return np.lib.format.read_array(f, allow_pickle=False)


def _check_meta(shape: Tuple[int, ...], dtype: np.dtype) -> None:
    if len(shape) != 1 or dtype != np.uint8:
        raise ValueError(f"{_META} must be bytes")


@contextmanager
def _open_content(path: PathLike, ext: str) -> Iterator[Tuple[Any, _ReadArray]]:
    """Open a file and return its JSON content and the function that reads arrays."""

    def reader(arrays: Dict[str, Any]) -> _ReadArray:
        def read_array(key: str, check: _Check) -> np.ndarray:
            array = np.asarray(arrays[key])
            check(array.shape, array.dtype)
            return array

        return read_array

    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
        yield meta, reader(meta)
        return
    if ext == ".safetensors":
        load_file = _safetensors().load_file
        if os.path.getsize(path) == 0:  # some systems cannot map an empty file
            raise ValueError("the file is empty")
        arrays = load_file(os.fspath(path))
        if _META not in arrays:
            raise ValueError("not a tn-seq-label model file")
        read = reader(arrays)
        yield json.loads(read(_META, _check_meta).tobytes()), read
        return
    with open(path, "rb") as file:
        try:
            with zipfile.ZipFile(file) as archive:
                if f"{_META}.npy" not in archive.namelist():
                    raise ValueError("not a tn-seq-label model file")
                info = archive.getinfo(f"{_META}.npy")
                # Different names cannot be compressed this much
                if info.file_size > max(_MAX_SMALL_META, 100 * info.compress_size):
                    raise ValueError(f"{_META} is too large for the size of the file")
                meta = json.loads(_read_npz_array(archive, _META, _check_meta).tobytes())
                yield meta, partial(_read_npz_array, archive)
        except OSError as exc:
            if exc.errno != errno.EINVAL:
                raise
            # A damaged file can give a position before the start of the file
            raise ValueError("wrong position of an array") from exc


@contextmanager
def open_state(path: PathLike, expected_format: str) -> Iterator[ModelFile]:
    """Open a file written by ``save_state`` and check its ``format`` value.

    Any invalid content, also if it is found inside the ``with`` block, raises
    ``ValueError`` with the path.
    """
    ext = _extension(path)
    try:
        with _open_content(path, ext) as (meta, read_array):
            found = meta.get("format") if isinstance(meta, dict) else None
            if found != expected_format:
                raise ValueError(f"expected format {expected_format!r}, found {found!r}")
            yield ModelFile(meta, read_array)
    except (ImportError, MemoryError, OSError):
        raise
    except Exception as exc:
        reason = f"missing {exc}" if isinstance(exc, KeyError) else exc
        raise ValueError(f"{os.fspath(path)}: invalid model file: {reason}") from exc
