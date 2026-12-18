"""Tests for supervised MEMM training, decoding, and joblib persistence."""
import pytest

from tn_seq_label import MEMM, MEMMConfig, Sequence, parse_ann_text


def _toy_sequences():
    return [
        parse_ann_text("GET::taint var::taint\nmysql_query::und var::taint"),
        parse_ann_text("POST::taint var::taint\necho::und var::taint"),
        parse_ann_text("const::ntaint var::ntaint\nprint::und var::ntaint"),
        parse_ann_text("escape::san var::ntaint\necho::und var::ntaint"),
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
    oov = parse_ann_text("unseen_token GET another_unseen")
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
        model.predict_one(parse_ann_text("GET var"))
    with pytest.raises(ValueError):
        model.fit([parse_ann_text("GET var")])
