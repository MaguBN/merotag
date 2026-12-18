"""Tests for sequence I/O, label validation, and prediction alignment."""
import pytest

from tn_seq_label import (
    AnnotationError,
    load_ann_dir,
    load_ann_file,
    load_csv,
    natural_predictions,
    parse_ann_text,
)

TAINT_LABELS = ("taint", "ntaint", "san", "und")


def test_parse_reverse_and_custom_label_set():
    s = parse_ann_text("a::x b::w\nc::y d::z", reverse_lines=True)
    assert s.tokens == ["b", "a", "d", "c"]
    assert s.y == ["w", "x", "z", "y"]
    s2 = parse_ann_text("a::x b::y", label_set=("x", "y"))
    assert s2.y == ["x", "y"]


def test_natural_predictions_restores_original_order():
    seq = parse_ann_text("a::und b::taint c::san\nd::ntaint e::und", reverse_lines=True)
    assert seq.tokens == ["c", "b", "a", "e", "d"]
    restored = natural_predictions(seq, ["san", "taint", "und", "und", "ntaint"])
    assert restored == ["und", "taint", "san", "ntaint", "und"]
    with pytest.raises(ValueError):
        natural_predictions(seq, ["san"])


@pytest.mark.parametrize(
    "text",
    [
        "var::taint GET::tainted",
        "var::taint GET::?",
        "var::taint GET::",
        "var::taint GET",
        "var::ta?int GET::taint",
    ],
)
def test_invalid_labels_raise(text):
    with pytest.raises(AnnotationError):
        parse_ann_text(text, name="f.ann", label_set=TAINT_LABELS)


def test_invalid_label_error_message():
    with pytest.raises(
        AnnotationError,
        match=r"f\.ann:2: token 'GET::bad'.*'bad'.*expected",
    ):
        parse_ann_text("var::taint\nGET::bad", name="f.ann", label_set=TAINT_LABELS)


def test_legacy_trailing_question_mark_stripped_with_warning():
    with pytest.warns(UserWarning, match="legacy trailing"):
        s = parse_ann_text(
            "var::taint? GET::taint\necho::und var::ntaint?",
            label_set=TAINT_LABELS,
        )
    assert s.y == ["taint", "taint", "und", "ntaint"]


def test_ann_file_and_dir_loaders(tmp_path):
    unlabelled = tmp_path / "plain.ann"
    unlabelled.write_text("var GET\n", encoding="utf-8")
    with pytest.raises(AnnotationError):
        load_ann_file(str(unlabelled))
    assert parse_ann_text("var GET").labels is None

    ann_dir = tmp_path / "ann"
    ann_dir.mkdir()
    (ann_dir / "b.ann").write_text("x::A y::B\nz::A\n", encoding="utf-8")
    (ann_dir / "a.ann").write_text("p::B q::A\n", encoding="utf-8")

    seqs = load_ann_dir(str(ann_dir), meta={"split": "train"})
    assert [s.name for s in seqs] == ["a.ann", "b.ann"]
    assert all(s.meta["split"] == "train" for s in seqs)

    per_line = load_ann_file(str(ann_dir / "b.ann"), per_line=True)
    assert len(per_line) == 2
    assert per_line[0].tokens == ["x", "y"]
    assert per_line[1].tokens == ["z"]


def test_csv_loader(tmp_path):
    p = tmp_path / "data.csv"
    p.write_text(
        'id,il_code,labels\n'
        '1,"var1 GET\necho var1","taint taint\nund taint"\n'
        '2,"var1 POST",\n',
        encoding="utf-8",
    )
    seqs = load_csv(str(p), code_col="il_code", label_set=TAINT_LABELS)
    assert seqs[0].tokens == ["var1", "GET", "echo", "var1"]
    assert seqs[0].y == ["taint", "taint", "und", "taint"]
    assert seqs[1].labels is None

    bad = tmp_path / "bad.csv"
    bad.write_text('id,il_code,labels\n1,"var1 GET","taint ?"\n', encoding="utf-8")
    with pytest.raises(AnnotationError):
        load_csv(str(bad), code_col="il_code", label_set=TAINT_LABELS)
