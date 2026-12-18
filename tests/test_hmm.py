"""Tests for supervised HMM training, decoding, and JSON persistence."""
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
