"""Tests for supervised HMM training, decoding, and JSON persistence."""
import math

import numpy as np
import pytest

from tn_seq_label import HMM, HMMConfig, Sequence, parse_ann_text


def _toy_sequences():
    return [
        parse_ann_text("the::DET dog::NOUN barks::VERB\nit::PRON runs::VERB"),
        parse_ann_text("a::DET cat::NOUN sleeps::VERB\nshe::PRON sees::VERB it::PRON"),
        parse_ann_text("she::PRON sees::VERB the::DET cat::NOUN"),
    ]


def test_hmm_fit_and_predict():
    seqs = _toy_sequences()
    model = HMM(alpha=0.5).fit(seqs)
    preds = model.predict(seqs)
    assert len(preds) == len(seqs)
    assert all(len(p) == len(s) for p, s in zip(preds, seqs))
    assert model.predict_one(Sequence([])) == []


def test_hmm_save_load_roundtrip_preserves_oov_predictions(tmp_path):
    seqs = _toy_sequences()
    model = HMM(config=HMMConfig(alpha=0.25)).fit(seqs)
    oov = parse_ann_text("unseen_token the unseen_two")
    before_oov = model.predict_one(oov)
    before_train = model.predict(seqs)

    path = tmp_path / "hmm.json"
    model.save(path)
    loaded = HMM.load(path)

    assert loaded.config == model.config
    assert loaded.labels == model.labels
    assert loaded.predict_one(oov) == before_oov
    assert loaded.predict(seqs) == before_train


def test_hmm_errors_on_empty_or_unfitted():
    model = HMM()
    with pytest.raises(RuntimeError):
        model.predict_one(parse_ann_text("the dog"))
    with pytest.raises(ValueError):
        model.fit([parse_ann_text("the dog")])


def test_hmm_cached_emissions_match_counts_and_reset_on_fit():
    seqs = _toy_sequences()
    model = HMM(alpha=0.5).fit(seqs)
    model.predict([["the", "unseen", "cat"]])
    assert set(model._emissions) == {"the", "cat"}
    for obs in ("the", "cat", "unseen"):
        expected = [
            math.log((model.emit[a][obs] + 0.5) / den)
            for a, den in zip(model.labels, model.den)
        ]
        assert model._emission(obs).tolist() == expected
    model.fit(seqs[:1])
    assert model._emissions == {}


def test_hmm_skips_unknown_labels():
    tokens = [["the", "dog", "barks", "it"], ["unseen", "cat"]]
    labels = [["DET", None, "VERB", "PRON"], [None, "NOUN"]]
    model = HMM(alpha=1.0).fit(tokens, labels)
    assert model.labels == ["DET", "NOUN", "PRON", "VERB"]
    assert {a: dict(c) for a, c in model.emit.items()} == {
        "DET": {"the": 1}, "VERB": {"barks": 1}, "PRON": {"it": 1}, "NOUN": {"cat": 1}
    }
    # One counted start (DET) and one counted transition (VERB to PRON)
    assert np.allclose(np.exp(model.start), [2 / 5, 1 / 5, 1 / 5, 1 / 5])
    expected = np.full((4, 4), 1 / 4)
    expected[3] = [1 / 5, 1 / 5, 2 / 5, 1 / 5]
    assert np.allclose(np.exp(model.trans), expected)
