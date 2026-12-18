"""Tests for tables, arrays, separate labels, and one-token-per-row data."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from tn_seq_label import (
    HMM,
    MEMM,
    AnnotationError,
    LinearChainCRF,
    Sequence,
    load_data,
)

MODELS = [HMM, MEMM, LinearChainCRF]
X = [["the", "dog", "barks"], ["she", "sleeps"]]
Y = [["DET", "NOUN", "VERB"], ["PRON", "VERB"]]
TEXT_TABLE = {
    "text": [" ".join(x) for x in X],
    "labels": [" ".join(y) for y in Y],
}
LIST_TABLE = {"tokens": X, "labels": Y}
LONG_TABLE = {
    "sentence_id": [1, 1, 1, 2, 2],
    "token": [t for x in X for t in x],
    "label": [lab for y in Y for lab in y],
}
LONG = {"group_col": "sentence_id", "text_col": "token", "label_col": "label"}


class FakeDataset:
    """Minimal stand-in for the Hugging Face ``Dataset`` interface."""

    def __init__(self, rows, features):
        self.rows, self.features = rows, features
        self.column_names = list(rows[0])

    def __iter__(self):
        return iter(self.rows)


def _check(seqs):
    assert [s.tokens for s in seqs] == X
    assert [s.y for s in seqs] == Y


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_dataframes(library):
    lib = pytest.importorskip(library)
    _check(load_data(lib.DataFrame(TEXT_TABLE)))
    _check(load_data(lib.DataFrame(LIST_TABLE)))
    _check(load_data(lib.DataFrame(LONG_TABLE), **LONG))
    frame = lib.DataFrame(TEXT_TABLE)
    assert len(load_data([frame, frame])) == 4
    with pytest.raises(ValueError, match="'words' not found"):
        load_data(frame, text_col="words")


@pytest.mark.parametrize("library", ["pandas", "polars"])
@pytest.mark.parametrize("model_cls", MODELS)
def test_models_train_and_predict_on_dataframes(library, model_cls):
    lib = pytest.importorskip(library)
    expected = model_cls().fit(X, Y)
    model = model_cls().fit(lib.DataFrame(LONG_TABLE), **LONG)
    assert model.labels == expected.labels
    preds = model.predict(lib.DataFrame({"tokens": X}))
    assert preds == expected.predict(X)


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_series_as_tokens_and_labels(library):
    lib = pytest.importorskip(library)
    _check(load_data(lib.Series(X), lib.Series(Y)))


def test_pandas_missing_values():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"text": ["the dog", "a cat"], "labels": ["DET NOUN", None]})
    assert [s.y for s in load_data(frame)] == [["DET", "NOUN"], None]
    for missing in (None, float("nan"), pd.NA):
        frame = pd.DataFrame(
            {
                "sentence_id": [1, missing, 2],
                "token": ["the", "dog", "she"],
                "label": [0, missing, 1],
            },
            dtype=object,
        )
        seqs = load_data(frame, **LONG)
        assert [s.tokens for s in seqs] == [["the", "dog"], ["she"]]
        assert [s.y for s in seqs] == [["0", None], ["1"]]
    frame = pd.DataFrame({"sentence_id": [1], "token": [None], "label": ["DET"]})
    with pytest.raises(AnnotationError, match="missing token"):
        load_data(frame, **LONG)


def test_pandas_integer_columns_read_as_float():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {
            "sentence_id": [1, None, 2],
            "token": ["the", "dog", "she"],
            "label": [0, 1, None],
        }
    )
    seqs = load_data(frame, **LONG)
    assert [s.name for s in seqs] == ["1", "2"]
    assert [s.y for s in seqs] == [["0", "1"], None]


def test_dataset_label_names():
    names = ["DET", "NOUN"]
    rows = [{"id": "s1", "tokens": ["the", "dog", "?"], "tags": [0, 1, -100]}]
    class_label = SimpleNamespace(names=names)
    for feature in (SimpleNamespace(feature=class_label), [class_label]):
        data = FakeDataset(rows, {"tokens": None, "tags": feature})
        (seq,) = load_data(data, label_col="tags")
        assert seq.name == "s1" and seq.y == ["DET", "NOUN", None]
    data = FakeDataset(rows, None)
    assert load_data(data, label_col="tags")[0].y == ["0", "1", "-100"]
    bad = FakeDataset([{"tokens": ["a"], "tags": [5]}], {"tags": class_label})
    with pytest.raises(AnnotationError, match="out of range"):
        load_data(bad, label_col="tags")


def test_numpy_text_arrays():
    tokens = np.array([["the", "dog"], ["a", "cat"]])
    labels = np.array([["DET", "NOUN"], ["DET", "NOUN"]])
    seqs = load_data(tokens, labels)
    assert [s.tokens for s in seqs] == tokens.tolist()
    assert [s.y for s in seqs] == labels.tolist()
    assert load_data(tokens, np.array([[0, 1], [0, 1]]))[0].y == ["0", "1"]
    (seq,) = load_data([np.array([["the", "DET"], ["dog", "NOUN"]])])
    assert seq.y == ["DET", "NOUN"]
    (seq,) = load_data({"tokens": tokens[0], "labels": labels[0]})
    assert seq.y == ["DET", "NOUN"]


@pytest.mark.parametrize(
    "matrix", [np.ones((2, 3)), np.ones((2, 3), dtype=int), sparse.eye(3).tocsr()]
)
def test_numeric_matrices_are_rejected(matrix):
    with pytest.raises(TypeError, match="numeric matrices"):
        load_data(matrix)
    with pytest.raises(TypeError, match="numeric matrices"):
        HMM().fit(matrix, Y)


@pytest.mark.parametrize("model_cls", MODELS)
def test_fit_with_separate_labels(model_cls):
    pairs = [list(zip(x, y)) for x, y in zip(X, Y)]
    model = model_cls().fit(X, Y)
    assert model.labels == sorted({lab for y in Y for lab in y})
    assert model.predict(X) == model_cls().fit(pairs).predict(X)


def test_separate_labels_errors():
    with pytest.raises(ValueError, match="2 token sequences for 1 label sequences"):
        load_data(X, Y[:1])
    with pytest.raises(ValueError, match="item 1: 1 labels for 2 tokens"):
        load_data(X, [Y[0], ["PRON"]])
    with pytest.raises(AnnotationError):
        load_data(X, Y, label_set=("DET",))
    for data in ("train.csv", Sequence(X), {"tokens": X}):
        with pytest.raises(TypeError, match="y requires"):
            load_data(data, Y)
    for data in ([Sequence([x]) for x in X], ["the dog", "she"], [[{"w": "a"}]] * 2):
        with pytest.raises(TypeError, match="y requires"):
            load_data(data, Y)


def test_crf_weights_are_keyword_only():
    model = LinearChainCRF().fit(X, Y, weights=[1.0, 2.0])
    assert model.predict(X) == Y
    with pytest.raises(TypeError):
        LinearChainCRF().fit(X, Y, [1.0, 2.0])


def test_group_col_in_files_and_records(tmp_path):
    rows = [dict(zip(LONG_TABLE, r)) for r in zip(*LONG_TABLE.values())]
    lines = [",".join(LONG_TABLE)] + [",".join(map(str, r.values())) for r in rows]
    csv_path, tsv_path = tmp_path / "a.csv", tmp_path / "b.tsv"
    json_path, jsonl_path = tmp_path / "c.json", tmp_path / "d.jsonl"
    csv_path.write_text("\n".join(lines), encoding="utf-8")
    tsv_path.write_text("\n".join(lines).replace(",", "\t"), encoding="utf-8")
    json_path.write_text(json.dumps(rows), encoding="utf-8")
    jsonl_path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    for source in (csv_path, tsv_path, json_path, jsonl_path, rows):
        _check(load_data(source, **LONG))
    assert len(load_data(tmp_path, **LONG)) == 8


def test_group_col_fills_blank_groups_and_keeps_tokens(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text(
        "sentence_id,token,label\nA,New York,LOC\n,1::2,NUM\nB,she,\nA,NA,X\n",
        encoding="utf-8",
    )
    seqs = load_data(path, **LONG)
    assert [s.name for s in seqs] == ["A", "B"]
    assert [s.tokens for s in seqs] == [["New York", "1::2", "NA"], ["she"]]
    assert [s.y for s in seqs] == [["LOC", "NUM", "X"], None]
    path.write_text("sentence_id,token,label\n,the,DET\n", encoding="utf-8")
    with pytest.raises(AnnotationError, match="missing value in 'sentence_id'"):
        load_data(path, **LONG)
    with pytest.raises(ValueError, match="column 'text' not found"):
        load_data(path, group_col="sentence_id")
