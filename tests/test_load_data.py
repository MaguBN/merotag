"""Tests for input formats, separators, and model training from data sources."""
import json

import pytest

from tn_seq_label import (
    HMM,
    MEMM,
    AnnotationError,
    LinearChainCRF,
    Sequence,
    as_sequence,
    load_csv,
    load_data,
    parse_ann_text,
)

TOKENS = ["the", "dog", "barks"]
LABELS = ["DET", "NOUN", "VERB"]
PAIRS = list(zip(TOKENS, LABELS))

CONLLU = (
    "# text = the dog barks\n"
    "1-2\tthedog\t_\t_\t_\t_\t_\t_\t_\t_\n"
    "1\tthe\tthe\tDET\t_\t_\t2\tdet\t_\t_\n"
    "2\tdog\tdog\tNOUN\t_\t_\t3\tnsubj\t_\t_\n"
    "2.1\tempty\t_\tX\t_\t_\t_\t_\t_\t_\n"
    "3\tbarks\tbark\tVERB\t_\t_\t0\troot\t_\t_\n"
)

FILES = {
    "a.ann": "the::DET dog::NOUN barks::VERB\n",
    "b.txt": "the::DET dog::NOUN barks::VERB\n",
    "c.csv": "text,labels\nthe dog barks,DET NOUN VERB\n",
    "d.tsv": "text\tlabels\nthe dog barks\tDET NOUN VERB\n",
    "e.json": json.dumps([{"tokens": TOKENS, "labels": LABELS}]),
    "f.jsonl": json.dumps({"text": "the dog barks", "labels": LABELS}) + "\n\n",
    "g.conll": "-DOCSTART- -X- O\n\nthe DT DET\ndog NN NOUN\nbarks VBZ VERB\n",
    "h.conllu": CONLLU,
}


def _write(folder, files=FILES):
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return [folder / name for name in files]


@pytest.mark.parametrize("name", sorted(FILES))
def test_each_format_loads_the_same_sequence(tmp_path, name):
    (path,) = _write(tmp_path, {name: FILES[name]})
    (seq,) = load_data(path)
    assert seq.tokens == TOKENS and seq.y == LABELS
    assert seq.meta["source"] == str(path)


@pytest.mark.parametrize("model_cls", [HMM, MEMM, LinearChainCRF])
def test_models_accept_files_directories_and_memory(tmp_path, model_cls):
    paths = _write(tmp_path)
    (tmp_path / "notes.md").write_text("ignored", encoding="utf-8")
    expected = model_cls().fit([as_sequence(PAIRS)] * len(paths)).predict_one(TOKENS)
    for source in (paths, tmp_path, [PAIRS] * len(paths)):
        model = model_cls().fit(source)
        assert model.labels == sorted(LABELS)
        assert model.predict_one(TOKENS) == expected
        assert model.predict(paths) == [expected] * len(paths)
    assert model.predict([TOKENS]) == [expected]


@pytest.mark.parametrize("model_cls", [HMM, MEMM, LinearChainCRF])
def test_models_accept_custom_separator(tmp_path, model_cls):
    path = tmp_path / "train.txt"
    path.write_text("the/DET dog/NOUN barks/VERB\n", encoding="utf-8")
    model = model_cls().fit(path, sep="/")
    assert model.labels == sorted(LABELS)
    assert len(model.predict(path, sep="/")[0]) == 3
    with pytest.raises(ValueError, match="no labelled tokens"):
        model_cls().fit(path)


@pytest.mark.parametrize("sep", ["::", "/", "|", "_", "##"])
def test_label_follows_last_separator(sep):
    seq = parse_ann_text(f"1{sep}2{sep}NUM cups{sep}NOUN", sep=sep)
    assert seq.tokens == [f"1{sep}2", "cups"]
    assert seq.y == ["NUM", "NOUN"]


@pytest.mark.parametrize("sep", ["", " ", "\t", None])
def test_invalid_separator(sep):
    with pytest.raises(ValueError, match="sep must be"):
        parse_ann_text("the::DET", sep=sep)
    with pytest.raises(ValueError, match="sep must be"):
        load_data([PAIRS], sep=sep)


def test_missing_label_error_names_the_separator():
    with pytest.raises(AnnotationError, match="missing /LABEL"):
        parse_ann_text("the/DET dog", sep="/")


def test_separator_inside_unlabelled_tokens():
    assert parse_ann_text("1/2 cup", sep="/", annotated=False).tokens == ["1/2", "cup"]
    with pytest.raises(AnnotationError):
        parse_ann_text("the dog", annotated=True)


def test_separate_labels_keep_tokens_unchanged(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("text,labels\n1/2 cup,NUM NOUN\n", encoding="utf-8")
    record = {"text": "1/2 cup", "labels": "NUM NOUN"}
    for source in (path, record):
        (seq,) = load_data(source, sep="/")
        assert seq.tokens == ["1/2", "cup"] and seq.y == ["NUM", "NOUN"]


def test_custom_columns_and_inline_labels(tmp_path):
    files = {
        "x.csv": "id,words,tags\ns1,the dog,DET NOUN\ns2,a/DET cat/NOUN,\n",
        "y.json": json.dumps({"id": "s3", "words": ["a", "cat"], "tags": [1, 2]}),
    }
    paths = _write(tmp_path, files)
    seqs = load_data(paths, sep="/", text_col="words", label_col="tags")
    assert [s.name for s in seqs] == ["s1", "s2", "s3"]
    assert [s.tokens for s in seqs] == [["the", "dog"], ["a", "cat"], ["a", "cat"]]
    assert [s.y for s in seqs] == [["DET", "NOUN"], ["DET", "NOUN"], ["1", "2"]]
    for path in paths:
        with pytest.raises(ValueError, match="'text' not found"):
            load_data(path)


def test_json_record_shapes(tmp_path):
    path = tmp_path / "x.json"
    records = [
        "the::DET dog::NOUN",
        [["the", "DET"], ["dog", "NOUN"]],
        ["the", "dog"],
        {"tokens": [["the"], ["dog"]], "labels": [["DET"], [None]]},
    ]
    path.write_text(json.dumps(records), encoding="utf-8")
    seqs = load_data(path)
    assert all(s.tokens == ["the", "dog"] for s in seqs)
    assert [s.y for s in seqs] == [["DET", "NOUN"]] * 2 + [None, ["DET", None]]
    assert seqs[3].lines == [["the"], ["dog"]]


def test_conll_sentences_and_unlabelled(tmp_path):
    path = tmp_path / "x.conll"
    path.write_text("the DET\ndog NOUN\n\n\nit PRON\n", encoding="utf-8")
    assert [s.y for s in load_data(path)] == [["DET", "NOUN"], ["PRON"]]
    path.write_text("the\ndog\n", encoding="utf-8")
    assert load_data(path)[0].y is None
    path.write_text("the DET\ndog\n", encoding="utf-8")
    with pytest.raises(AnnotationError, match="missing label column"):
        load_data(path)


def test_per_line_and_reverse_lines(tmp_path):
    path = tmp_path / "x.ann"
    path.write_text("the::DET dog::NOUN\nit::PRON runs::VERB\n", encoding="utf-8")
    assert len(load_data(path)) == 1
    seqs = load_data(path, per_line=True, reverse_lines=True)
    assert [s.tokens for s in seqs] == [["dog", "the"], ["runs", "it"]]
    assert [s.y for s in seqs] == [["NOUN", "DET"], ["VERB", "PRON"]]
    path.write_text("the dog\nit runs\n", encoding="utf-8")
    assert [s.y for s in load_data(path, per_line=True)] == [None, None]


def test_label_set_is_checked_in_every_source(tmp_path):
    for source in _write(tmp_path) + [[PAIRS]]:
        with pytest.raises(AnnotationError, match="'DET'"):
            load_data(source, label_set=("NOUN", "VERB"))


def test_csv_with_byte_order_mark(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("text,labels\nthe,DET\n", encoding="utf-8-sig")
    assert load_csv(path)[0].y == ["DET"]


def test_invalid_sources(tmp_path):
    with pytest.raises(FileNotFoundError, match="read as paths"):
        load_data("the::DET dog::NOUN")
    with pytest.raises(ValueError, match="no supported data files"):
        load_data(tmp_path)
    other = tmp_path / "x.md"
    other.write_text("the::DET", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported file extension"):
        load_data(other)
    with pytest.raises(ValueError, match="1 labels for 2 tokens"):
        load_data({"tokens": ["the", "dog"], "labels": ["DET"]})
    with pytest.raises(TypeError, match="use parse_ann_text"):
        as_sequence("the dog")


def test_sequence_objects_are_returned_unchanged():
    seq = Sequence([["the"]], [["DET"]])
    assert load_data(seq)[0] is seq
    assert load_data(s for s in [seq])[0] is seq
