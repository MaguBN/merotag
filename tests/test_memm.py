"""Tests for supervised MEMM training, decoding, and joblib persistence."""
import pytest

from tn_seq_label import MEMM, MEMMConfig, Sequence, parse_ann_text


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
