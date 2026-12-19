"""Tests for supervised MEMM training, decoding, and JSON persistence."""
import itertools
import json
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from tn_seq_label import (
    MEMM,
    FeatureConfig,
    MEMMConfig,
    Sequence,
    parse_ann_text,
    sequence_features,
)
from tn_seq_label import memm as memm_module
from tn_seq_label.kernels import _normalise


def _toy_sequences():
    return [
        parse_ann_text("the::DET dog::NOUN barks::VERB\nit::PRON runs::VERB"),
        parse_ann_text("a::DET cat::NOUN sleeps::VERB\nshe::PRON sees::VERB it::PRON"),
        parse_ann_text("she::PRON sees::VERB the::DET cat::NOUN"),
        parse_ann_text("the::DET old::ADJ dog::NOUN sleeps::VERB"),
    ]


def _record_fit(monkeypatch):
    """Keep the arguments of the last ``LogisticRegression.fit`` call."""
    fitted = {}
    original = LogisticRegression.fit

    def fit(self, X, y):
        fitted.update(X=X, model=self)
        return original(self, X, y)

    monkeypatch.setattr(LogisticRegression, "fit", fit)
    return fitted


def test_memm_fit_and_predict():
    seqs = _toy_sequences()
    cfg = MEMMConfig(C=2.0, max_iter=300)
    model = MEMM(config=cfg).fit(seqs)
    preds = model.predict(seqs)
    assert len(preds) == len(seqs)
    assert all(len(p) == len(s) for p, s in zip(preds, seqs))
    assert model.predict_one(Sequence([])) == []


def test_memm_save_load_roundtrip(tmp_path):
    seqs = _toy_sequences()
    cfg = MEMMConfig(C=1.5, class_weight=None, prob_floor=1e-5, min_count=2)
    model = MEMM(config=cfg).fit(seqs)
    oov = parse_ann_text("unseen_token the another_unseen")
    before_oov = model.predict_one(oov)
    before_train = model.predict(seqs)

    path = tmp_path / "memm.json"
    model.save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["labels"] == model.labels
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


@pytest.mark.parametrize("n_labels", [2, 4])
def test_memm_log_probs_match_scikit_learn(monkeypatch, n_labels):
    seqs = _toy_sequences()
    if n_labels == 2:
        seqs = [parse_ann_text("the::DET dog::NOUN\na::DET cat::NOUN old::NOUN")]
    fitted = _record_fit(monkeypatch)
    model = MEMM(prob_floor=1e-300).fit(seqs)
    n = len(model.index)
    X = fitted["X"]
    scores = X[:, :n] @ model.W + X[:, n:] @ model.P + model.b
    expected = fitted["model"].predict_proba(X)
    assert expected.shape[1] == len(model.labels) >= n_labels
    assert np.allclose(np.exp(_normalise(scores, np.log(model.prob_floor))), expected, atol=1e-12)


def test_memm_viterbi_vs_brute_force():
    model = MEMM().fit(_toy_sequences())
    tokens = ["she", "unseen", "the", "dog"]
    X = model.index.transform(sequence_features(Sequence([tokens]), model.cfg))
    base = X @ model.W + model.b
    n = len(model.labels)

    def score(path):
        previous = (n,) + path[:-1]
        return sum(
            _normalise(base[t] + model.P[p], np.log(model.prob_floor))[k]
            for t, (p, k) in enumerate(zip(previous, path))
        )

    best = max(itertools.product(range(n), repeat=len(tokens)), key=score)
    assert model.predict_one(tokens) == [model.labels[k] for k in best]


def test_memm_features_are_configurable():
    seqs = _toy_sequences()
    identity = MEMM(features=FeatureConfig(identity_only=True)).fit(seqs)
    assert all(a == "bias" or a.startswith("w=") for a in identity.index.attr2id)
    full = MEMM(features=FeatureConfig(word_tracking=True)).fit(seqs)
    assert {"suf2=ks", "word_seen=False"} <= set(full.index.attr2id)
    assert len(MEMM(min_count=2).fit(seqs).index) < len(MEMM().fit(seqs).index)


def test_memm_missing_label_is_not_a_sequence_start(monkeypatch):
    fitted = _record_fit(monkeypatch)
    model = MEMM().fit([["the", "dog", "barks", "it"]], [["DET", None, "VERB", "PRON"]])
    previous = fitted["X"].toarray()[:, len(model.index) :]
    # Columns: DET, PRON, VERB, start of sequence
    assert previous.tolist() == [[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 1, 0]]


def test_memm_rejects_unsupported_solver():
    with pytest.raises(ValueError, match="solver must be one of"):
        MEMM(solver="liblinear")


@pytest.mark.filterwarnings("ignore:The max_iter was reached")
@pytest.mark.parametrize("solver", ["lbfgs", "newton-cg", "sag", "saga"])
def test_training_again_gives_the_same_model(solver):
    X = [["the", "dog", "barks"], ["a", "cat", "sleeps"], ["it", "runs"]] * 5
    y = [["DET", "NOUN", "VERB"], ["DET", "NOUN", "VERB"], ["PRON", "VERB"]] * 5
    a, b = (MEMM(solver=solver, max_iter=3).fit(X, y) for _ in range(2))
    assert np.array_equal(a.W, b.W)
