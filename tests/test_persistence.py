"""Tests for model files and for training on top of a fitted model."""
import json

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import check_grad

from tn_seq_label import HMM, MEMM, FeatureConfig, LinearChainCRF, load_data
from tn_seq_label import crf as crf_module, memm as memm_module

MODELS = [HMM, MEMM, LinearChainCRF]
EXTENSIONS = ["json", "npz", "safetensors"]
ARRAYS = {
    HMM: {
        "start_counts", "transition_counts",
        "emission_tokens", "emission_labels", "emission_counts",
    },
    MEMM: {"W", "P", "b"},
    LinearChainCRF: {"W", "U", "s", "e"},
}
X = [["the", "dog", "barks"], ["she", "sees", "a", "cat"], ["it", "sleeps"]]
Y = [["DET", "NOUN", "VERB"], ["PRON", "VERB", "DET", "NOUN"], ["PRON", "VERB"]]
NEW_X = [["old", "dog", "runs"], ["she", "runs", "quickly"]]
NEW_Y = [["ADJ", "NOUN", "VERB"], ["PRON", "VERB", "ADV"]]
PROBE = X + NEW_X + [["unseen", "é", "cat"]]


def _path(tmp_path, ext):
    if ext == "safetensors":
        pytest.importorskip("safetensors")
    return tmp_path / f"model.{ext}"


def _assert_same_state(a, b):
    a, b = a._state(), b._state()
    assert a.keys() == b.keys()
    for key, value in a.items():
        if isinstance(value, np.ndarray):
            assert value.dtype == b[key].dtype and np.array_equal(value, b[key]), key
        else:
            assert value == b[key], key


@pytest.mark.parametrize("ext", EXTENSIONS)
@pytest.mark.parametrize("model_cls", MODELS)
def test_round_trip_keeps_parameters_and_predictions(tmp_path, model_cls, ext):
    path = _path(tmp_path, ext)
    model = model_cls().fit(X, Y)
    model.save(path)
    loaded = model_cls.load(str(path))
    _assert_same_state(model, loaded)
    assert loaded.config == model.config
    assert loaded.predict(PROBE) == model.predict(PROBE)


@pytest.mark.parametrize("model_cls", MODELS)
def test_files_hold_the_arrays_of_each_model(tmp_path, model_cls):
    path = tmp_path / "model.npz"
    model_cls().fit(X, Y).save(path)
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == ARRAYS[model_cls] | {"__meta__"}


@pytest.mark.parametrize("ext", EXTENSIONS)
@pytest.mark.parametrize("model_cls", MODELS)
def test_update_after_loading_equals_update_in_memory(tmp_path, model_cls, ext):
    path = _path(tmp_path, ext)
    model = model_cls().fit(X, Y)
    model.save(path)
    loaded = model_cls.load(path).update(NEW_X, NEW_Y)
    _assert_same_state(model.update(NEW_X, NEW_Y), loaded)
    assert {"ADJ", "ADV"} <= set(loaded.labels)
    loaded.save(path)
    assert model_cls.load(path).predict(PROBE) == loaded.predict(PROBE)


def test_hmm_update_equals_training_on_all_data():
    updated = HMM().fit(X, Y).update(NEW_X, NEW_Y)
    _assert_same_state(updated, HMM().fit(X + NEW_X, Y + NEW_Y))
    assert np.array_equal(updated.trans, HMM().fit(X + NEW_X, Y + NEW_Y).trans)


def _accuracy(model, tokens, labels):
    pairs = [p for pred, y in zip(model.predict(tokens), labels) for p in zip(pred, y)]
    return np.mean([a == b for a, b in pairs])


@pytest.mark.parametrize("make", [lambda: MEMM(C=10.0), lambda: LinearChainCRF(c2=0.1)])
def test_update_learns_new_data_and_keeps_old_knowledge(make):
    updated = make().fit(X, Y).update(NEW_X, NEW_Y)
    only_new = make().fit(NEW_X, NEW_Y)
    assert updated.predict(NEW_X) == NEW_Y
    assert _accuracy(updated, X, Y) >= 0.8
    assert _accuracy(updated, X, Y) > _accuracy(only_new, X, Y)


@pytest.mark.parametrize("model_cls", [MEMM, LinearChainCRF])
def test_update_penalises_the_change_from_previous_parameters(model_cls):
    option = {"C": 1e-8} if model_cls is MEMM else {"c2": 1e8}
    model = model_cls().fit(X, Y)
    before, n_attrs = model.W.copy(), len(model.index)
    for name, value in option.items():
        setattr(model, name, value)
    model.update(NEW_X, NEW_Y)
    assert np.allclose(model.W[:n_attrs, : before.shape[1]], before, atol=1e-5)
    assert model.W.shape == (len(model.index), len(model.labels))


def test_memm_objective_gradient():
    model = MEMM(features=FeatureConfig(identity_only=True)).fit(X, Y)
    feats, previous, targets = model._examples(model._labelled(load_data(X, Y)), model.labels)
    matrix = sparse.hstack([model.index.transform(feats), previous]).tocsr()
    n = len(model.labels)
    rng = np.random.default_rng(0)
    theta, center = rng.normal(size=(2, (matrix.shape[1] + 1) * n))
    args = (matrix, np.array(targets), center, n)
    error = check_grad(
        lambda t: model._objective(t, *args)[0],
        lambda t: model._objective(t, *args)[1],
        theta,
    )
    assert error < 1e-4


@pytest.mark.parametrize("model_cls", MODELS)
def test_update_and_save_need_a_fitted_model(tmp_path, model_cls):
    with pytest.raises(RuntimeError, match="before it is updated"):
        model_cls().update(X, Y)
    with pytest.raises(RuntimeError, match="before serialisation"):
        model_cls().save(tmp_path / "model.npz")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("model_cls", MODELS)
def test_failed_update_keeps_the_model(model_cls):
    model = model_cls().fit(X, Y)
    before = model_cls().fit(X, Y)
    with pytest.raises(ValueError, match="no labelled tokens"):
        model.update([["the", "dog"]])
    _assert_same_state(model, before)


@pytest.mark.parametrize(
    "model_cls, method",
    [(MEMM, "update"), (LinearChainCRF, "update"), (LinearChainCRF, "fit")],
)
def test_interrupted_training_keeps_the_model(monkeypatch, model_cls, method):
    model, before = model_cls().fit(X, Y), model_cls().fit(X, Y)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    for module in (crf_module, memm_module):
        monkeypatch.setattr(module, "minimize", interrupt)
    with pytest.raises(KeyboardInterrupt):
        getattr(model, method)(NEW_X, NEW_Y)
    _assert_same_state(model, before)
    assert model.predict(PROBE) == before.predict(PROBE)


@pytest.mark.parametrize("method", ["fit", "update"])
@pytest.mark.parametrize(
    "model_cls, name, value",
    [(HMM, "alpha", 0.0), (MEMM, "C", 0.0), (MEMM, "C", -1.0), (LinearChainCRF, "c2", -1.0)],
)
def test_invalid_regularisation_keeps_the_model(model_cls, name, value, method):
    model, before = model_cls().fit(X, Y), model_cls().fit(X, Y)
    valid = getattr(model, name)
    setattr(model, name, value)
    with pytest.raises(ValueError, match=f"{name} must"):
        getattr(model, method)(NEW_X, NEW_Y)
    setattr(model, name, valid)
    _assert_same_state(model, before)
    assert model.predict(PROBE) == before.predict(PROBE)


@pytest.mark.parametrize("model_cls", [MEMM, LinearChainCRF])
def test_update_applies_min_count_to_the_new_data_only(model_cls):
    tokens, labels = [["the", "dog"], ["the", "cat"]], [["DET", "NOUN"]] * 2
    options = {"min_count": 2, "features": FeatureConfig(identity_only=True)}
    model = model_cls(**options).fit(tokens, labels)
    known = set(model.index.attr2id)
    model.update([["the", "dog"]], [["DET", "NOUN"]])  # "dog" occurs once more
    assert set(model.index.attr2id) == known
    model.update([["the", "dog"], ["a", "dog"]], [["DET", "NOUN"]] * 2)
    assert set(model.index.attr2id) - known == {"w=dog"}


def test_wrong_files_are_rejected(tmp_path):
    model = HMM().fit(X, Y)
    for name in ("model.bin", "model"):
        with pytest.raises(ValueError, match="unsupported model extension"):
            model.save(tmp_path / name)
    for ext in ("json", "npz"):
        model.save(tmp_path / f"hmm.{ext}")
        with pytest.raises(ValueError, match="expected format 'tn-seq-label-crf/1'"):
            LinearChainCRF.load(tmp_path / f"hmm.{ext}")
    (tmp_path / "list.json").write_text(json.dumps([1]), encoding="utf-8")
    with pytest.raises(ValueError, match="expected format"):
        HMM.load(tmp_path / "list.json")
    np.savez(tmp_path / "other.npz", W=np.ones(2))
    with pytest.raises(ValueError, match="not a tn-seq-label model file"):
        HMM.load(tmp_path / "other.npz")
