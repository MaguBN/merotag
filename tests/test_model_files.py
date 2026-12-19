"""Tests for damaged or malicious model files: they must raise ValueError."""
import io
import json
import random
import tracemalloc
import zipfile

import numpy as np
import pytest

from tn_seq_label import HMM, MEMM, FeatureConfig, LinearChainCRF

MODELS = [HMM, MEMM, LinearChainCRF]
X = [["the", "dog", "barks"], ["she", "sees", "a", "cat"], ["it", "sleeps"]]
Y = [["DET", "NOUN", "VERB"], ["PRON", "VERB", "DET", "NOUN"], ["PRON", "VERB"]]
FITTED = {cls: cls().fit(X, Y) for cls in MODELS}


def _set(*keys, value):
    def change(state):
        for key in keys[:-1]:
            state = state[key]
        state[keys[-1]] = value

    return change


def _copy_first(key):
    return lambda state: state[key].__setitem__(1, state[key][0])


def _transpose(key):
    return lambda state: state.update({key: np.transpose(state[key]).tolist()})


def _drop_last(key):
    return lambda state: state[key].pop()


WRONG = [
    *[(cls, _copy_first("labels"), "labels has repeated") for cls in MODELS],
    *[(cls, _set("labels", value=[]), "labels must not be empty") for cls in MODELS],
    *[(cls, _set("labels", 0, value=5), "labels must be a list of strings") for cls in MODELS],
    *[(cls, lambda state: state.pop("labels"), "missing 'labels'") for cls in MODELS],
    (HMM, _copy_first("vocabulary"), "vocabulary has repeated"),
    (HMM, _set("config", value=[1]), "config must be a dict"),
    (HMM, _set("config", "alpha", value=-1), "alpha must be positive"),
    (HMM, _drop_last("start_counts"), "different sizes"),
    (HMM, _drop_last("transition_counts"), "transition_counts must be integers of shape"),
    (HMM, _drop_last("emission_counts"), "different sizes"),
    (HMM, _set("start_counts", 0, value=-1), "start_counts has values out of range"),
    (HMM, _set("start_counts", 0, value=0.5), "start_counts must be integers"),
    (HMM, _set("transition_counts", 0, 0, value=-1), "transition_counts has values out"),
    (HMM, _set("emission_counts", 0, value=-5), "emission_counts has values out of range"),
    (HMM, _set("emission_counts", 0, value=float("nan")), "emission_counts must be integers"),
    (HMM, _set("emission_counts", 0, value=10**30), "emission_counts must be integers"),
    (HMM, _set("emission_tokens", 0, value=-1), "emission_tokens has values out of range"),
    (HMM, _set("emission_tokens", 0, value=99), "emission_tokens has values out of range"),
    (HMM, _set("emission_labels", 0, value=-1), "emission_labels has values out of range"),
    (HMM, _copy_first("emission_tokens"), "repeated values"),
    (HMM, lambda state: state["labels"].reverse(), "labels must be sorted"),
    *[(cls, _copy_first("attributes"), "attributes has repeated") for cls in (MEMM, LinearChainCRF)],
    *[(cls, _transpose("W"), "W must be numbers of shape") for cls in (MEMM, LinearChainCRF)],
    *[
        (cls, _set("W", 0, 0, value=value), message)
        for cls in (MEMM, LinearChainCRF)
        for value, message in [
            (float("nan"), "W has values that are not finite"),
            (float("inf"), "W has values that are not finite"),
            ("1.0", "W must be numbers"),
            (None, "W must be numbers"),
        ]
    ],
    (MEMM, _drop_last("b"), "b must be numbers of shape"),
    (MEMM, _set("b", value=[[0.0] * 4]), "b must be numbers of shape"),
    (MEMM, _drop_last("P"), "P must be numbers of shape"),
    (MEMM, _set("config", "solver", value="x"), "solver must be"),
    (MEMM, _set("config", "features", "new", value=1), "unknown feature options: \\['new'\\]"),
    (LinearChainCRF, _set("s", 0, value=float("-inf")), "s has values that are not finite"),
    (LinearChainCRF, _drop_last("e"), "e must be numbers of shape"),
    (LinearChainCRF, _set("features", "new", value=1), "unknown feature options"),
    (LinearChainCRF, _set("features", "word_tracking", value=5), "word_tracking must be"),
    (LinearChainCRF, _set("features", "line_flow", value="no"), "line_flow must be True or"),
    (LinearChainCRF, _set("features", "window", value="2"), "cannot be interpreted as"),
    (LinearChainCRF, _set("hyper", "c2", value=-1), "c2 must not be negative"),
]


@pytest.mark.parametrize("model_cls, change, message", WRONG)
def test_wrong_content_is_rejected(tmp_path, model_cls, change, message):
    state = json.loads(json.dumps(FITTED[model_cls].to_dict()))
    change(state)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"model\.json: invalid model file: .*{message}"):
        model_cls.load(path)


def test_a_crf_file_sets_only_its_hyperparameters(tmp_path):
    state = FITTED[LinearChainCRF].to_dict()
    state["hyper"].update(verbose=True, backend="python", other=1)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(state), encoding="utf-8")
    model = LinearChainCRF.load(path)
    assert model.verbose is False and not hasattr(model, "other")
    assert model.backend == LinearChainCRF().backend


def test_the_backend_is_not_an_error_of_the_file(tmp_path):
    FITTED[HMM].save(tmp_path / "model.json")
    with pytest.raises(ValueError, match="^backend must be"):
        HMM.load(tmp_path / "model.json", backend="x")


def _npz(path, model, meta=None, **arrays):
    """Save a model with other content."""
    model.save(path)
    with np.load(path) as data:
        content = {**data, **arrays}
    if meta is not None:
        content["__meta__"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez_compressed(path, **content)
    return path


def test_files_that_are_not_npz(tmp_path):
    path = tmp_path / "model.npz"
    np.save(tmp_path / "array.npy", np.ones(3))
    for content in ((tmp_path / "array.npy").read_bytes(), b"", b"text"):
        path.write_bytes(content)
        with pytest.raises(ValueError, match=r"model\.npz: invalid model file"):
            HMM.load(path)


def test_json_content_of_npz_files(tmp_path):
    model, path = FITTED[LinearChainCRF], tmp_path / "model.npz"
    for meta in ([1], "text", None, 5):
        _npz(path, model, **{"__meta__": np.frombuffer(json.dumps(meta).encode(), np.uint8)})
        with pytest.raises(ValueError, match="expected format"):
            LinearChainCRF.load(path)
    with pytest.raises(ValueError, match="__meta__ must be bytes"):
        LinearChainCRF.load(_npz(path, model, **{"__meta__": np.ones(3)}))
    # It cannot replace an array
    _npz(path, model, None)
    with np.load(path) as data:
        meta = json.loads(data["__meta__"].tobytes())
    loaded = LinearChainCRF.load(_npz(path, model, {**meta, "W": [[0.0] * 4] * len(model.index)}))
    assert np.array_equal(loaded.W, model.W)


def test_objects_in_npz_files_are_not_loaded(tmp_path):
    path = _npz(tmp_path / "model.npz", FITTED[MEMM], b=np.array([print] * 4, dtype=object))
    with pytest.raises(ValueError, match="b must be numbers"):
        MEMM.load(path)


@pytest.mark.parametrize(
    "model_cls, name", [(MEMM, "W"), (HMM, "emission_tokens"), (HMM, "__meta__"), (HMM, "extra")]
)
def test_a_small_file_cannot_fill_the_memory(tmp_path, model_cls, name):
    """An array of 400 MB that takes 400 KB in the file is not decompressed."""
    path = tmp_path / "model.npz"
    FITTED[model_cls].save(path)
    with zipfile.ZipFile(path) as archive:
        content = {n: archive.read(n) for n in archive.namelist()}
    size, dtype = 400 << 20, "|u1"
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header, {"descr": dtype, "fortran_order": False, "shape": (size,)}
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for n, data in content.items():
            if n != f"{name}.npy":
                archive.writestr(n, data)
        with archive.open(f"{name}.npy", "w") as f:
            f.write(header.getvalue())
            for _ in range(size >> 20):
                f.write(bytes(1 << 20))
    assert path.stat().st_size < 1 << 20
    tracemalloc.start()
    if name == "extra":  # never read
        model_cls.load(path)
    else:
        with pytest.raises(ValueError, match=f"{name} (must be|is too large)"):
            model_cls.load(path)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 20 << 20


@pytest.mark.parametrize("model_cls", MODELS)
def test_safetensors_files_are_closed_after_loading(tmp_path, model_cls):
    pytest.importorskip("safetensors")
    path = tmp_path / "model.safetensors"
    FITTED[model_cls].save(path)
    model = model_cls.load(path)
    path.unlink()  # Windows refuses to delete an open file
    assert model.predict(X) == Y
    assert model.update(X, Y).predict(X) == Y
    with pytest.raises(FileNotFoundError):
        model_cls.load(path)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("ext", ["json", "npz", "safetensors"])
@pytest.mark.parametrize("model_cls", MODELS)
def test_damaged_files_raise_only_value_error(tmp_path, model_cls, ext):
    if ext == "safetensors":
        pytest.importorskip("safetensors")
    path = tmp_path / f"model.{ext}"
    FITTED[model_cls].save(path)
    content, rng = path.read_bytes(), random.Random(0)
    errors = 0
    for k in range(150):
        damaged = bytearray(content)
        if k % 3 == 0:
            del damaged[rng.randrange(len(damaged)) :]
        for _ in range(k % 3):
            damaged[rng.randrange(len(damaged))] = rng.randrange(256)
        path.write_bytes(damaged)
        try:
            model = model_cls.load(path)
        except ValueError:
            errors += 1
        else:
            assert len(model.predict(X)) == 3
    assert errors > 50


def test_damaged_positions_in_npz_files(tmp_path):
    """Each byte of the zip directory, which has the position of every array."""
    path = tmp_path / "model.npz"
    FITTED[HMM].save(path)
    content = path.read_bytes()
    for k in range(content.index(b"PK\x01\x02"), len(content)):
        for value in (0, 255):
            path.write_bytes(content[:k] + bytes([value]) + content[k + 1 :])
            try:
                HMM.load(path)
            except ValueError:
                pass


@pytest.mark.parametrize("ext", ["json", "npz", "safetensors"])
def test_empty_and_missing_files(tmp_path, ext):
    if ext == "safetensors":
        pytest.importorskip("safetensors")
    path = tmp_path / f"model.{ext}"
    with pytest.raises(FileNotFoundError):
        HMM.load(path)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="invalid model file"):
        HMM.load(path)


def test_feature_options_have_the_right_type():
    for options in ({"window": 1.5}, {"affixes": ("2",)}, {"line_bag": 1}, {"word_tracking": None}):
        with pytest.raises(TypeError):
            FeatureConfig(**options)
    config = FeatureConfig(window=np.int64(1), affixes=np.array([2]))
    assert json.loads(json.dumps(config.to_dict()))["affixes"] == [2]


def test_a_model_without_features_can_be_saved(tmp_path):
    for cls in (MEMM, LinearChainCRF):
        model = cls(min_count=100).fit(X, Y)
        assert len(model.index) == 0
        for ext in ("json", "npz"):
            model.save(tmp_path / f"model.{ext}")
            assert cls.load(tmp_path / f"model.{ext}").predict(X) == model.predict(X)
