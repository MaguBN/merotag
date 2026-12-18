"""Tests for supervised MEMM training, decoding, and joblib persistence."""
import warnings

import numpy as np
import pytest

from tn_seq_label import MEMM, MEMMConfig, Sequence, parse_ann_text
from tn_seq_label import memm as memm_module


def _toy_sequences():
    return [
        parse_ann_text("the::DET dog::NOUN barks::VERB\nit::PRON runs::VERB"),
        parse_ann_text("a::DET cat::NOUN sleeps::VERB\nshe::PRON sees::VERB it::PRON"),
        parse_ann_text("she::PRON sees::VERB the::DET cat::NOUN"),
        parse_ann_text("the::DET old::ADJ dog::NOUN sleeps::VERB"),
    ]


@pytest.mark.parametrize("sparse_mode", [False, True])
def test_memm_fit_and_predict(sparse_mode):
    seqs = _toy_sequences()
    cfg = MEMMConfig(C=2.0, max_iter=300, sparse=sparse_mode)
    model = MEMM(config=cfg).fit(seqs)
    preds = model.predict(seqs)
    assert len(preds) == len(seqs)
    assert all(len(p) == len(s) for p, s in zip(preds, seqs))
    assert model.predict_one(Sequence([])) == []


def test_memm_save_load_roundtrip(tmp_path):
    seqs = _toy_sequences()
    cfg = MEMMConfig(C=1.5, class_weight=None, prob_floor=1e-5)
    model = MEMM(config=cfg).fit(seqs)
    oov = parse_ann_text("unseen_token the another_unseen")
    before_oov = model.predict_one(oov)
    before_train = model.predict(seqs)

    path = tmp_path / "memm.joblib"
    model.save(path)
    loaded = MEMM.load(path)

    assert loaded.config == model.config
    assert loaded.labels == model.labels
    assert loaded.predict_one(oov) == before_oov
    assert loaded.predict(seqs) == before_train


def test_memm_errors_on_empty_or_unfitted():
    model = MEMM()
    with pytest.raises(RuntimeError):
        model.predict_one(parse_ann_text("the dog"))
    with pytest.raises(ValueError):
        model.fit([parse_ann_text("the dog")])


def test_memm_fit_has_no_deprecation_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        MEMM(C=2.0).fit(_toy_sequences())


def test_memm_regularisation_argument(monkeypatch):
    class Old:
        def __init__(self, C=1.0):
            pass

    class New:
        def __init__(self, alpha=1.0, C="deprecated"):
            pass

    monkeypatch.setattr(memm_module, "LogisticRegression", Old)
    assert memm_module._regularisation(4.0) == {"C": 4.0}
    monkeypatch.setattr(memm_module, "LogisticRegression", New)
    assert memm_module._regularisation(4.0) == {"alpha": 0.25}


@pytest.mark.parametrize("C", [0.0, -1.0, float("nan")])
def test_memm_rejects_non_positive_c(C):
    with pytest.raises(ValueError, match="C must be positive"):
        MEMM(C=C).fit(_toy_sequences())


@pytest.mark.parametrize("cells", [1, 2**22])
def test_memm_batched_prediction_matches_single_predictions(monkeypatch, cells):
    monkeypatch.setattr(memm_module, "_MAX_BATCH_CELLS", cells)
    model = MEMM().fit(_toy_sequences())
    model.predict([["the", "unseen", "dog"], [], ["she"]])
    assert ("she", "START") in model._cache
    for (obs, prev), logp in model._cache.items():
        probs = model.model.predict_proba([{"obs": obs, "prev_label": prev}])[0]
        expected = np.log(np.maximum(probs, model.prob_floor))
        assert np.allclose(logp, expected, rtol=0, atol=1e-12)


def test_memm_predict_batches_model_calls(monkeypatch):
    model = MEMM().fit(_toy_sequences())
    calls = []
    original = model.model.predict_proba
    monkeypatch.setattr(
        model.model, "predict_proba", lambda X: calls.append(len(X)) or original(X)
    )
    model.predict(_toy_sequences())
    assert len(calls) == 1
