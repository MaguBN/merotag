"""Tests for invalid input: it must give a clear error instead of a wrong result."""
import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from tn_seq_label import (
    HMM,
    MEMM,
    AnnotationError,
    FeatureConfig,
    LinearChainCRF,
    Sequence,
    as_sequence,
    load_ann_dir,
    load_conll,
    load_csv,
    load_data,
    load_json,
    natural_predictions,
    parse_ann_text,
)

X = [["the", "dog"], ["a", "cat"]]
Y = [["DET", "NOUN"], ["DET", "NOUN"]]


def _write(path, text, encoding="utf-8"):
    path.write_bytes(text.encode(encoding))
    return path


def test_sequence_layout_is_checked():
    with pytest.raises(TypeError, match="list of token lists"):
        Sequence(["the", "dog"])
    with pytest.raises(ValueError, match="same layout"):
        Sequence([["the", "dog"]], [["DET"]])
    with pytest.raises(ValueError, match="same layout"):
        Sequence([["the"], ["dog"]], [["DET", "NOUN"]])


@pytest.mark.parametrize(
    "order", [[(0, 0)], [(0, 0), (0, 0)], [(0, 0), (0, 2)], [(0, 0), (0, -1)]]
)
def test_order_must_have_every_position_once(order):
    with pytest.raises(ValueError, match="order must have every"):
        Sequence([["the", "dog"]], order=order)


def test_order_may_hold_lists():  # as read from a JSON file
    seq = Sequence([["the", "dog"]], [["DET", "NOUN"]], order=[[0, 1], [0, 0]])
    assert seq.order == [(0, 1), (0, 0)] and seq.y == ["NOUN", "DET"]
    assert natural_predictions(seq, seq.y) == ["DET", "NOUN"]


def test_token_before_the_separator_is_required():
    with pytest.raises(AnnotationError, match="missing token before ::"):
        parse_ann_text("::DET dog::NOUN")


def test_csv_text_with_an_unquoted_delimiter(tmp_path):
    path = _write(tmp_path / "a.csv", "id,text,labels\n1,hello, world,A B\n")
    with pytest.raises(ValueError, match="line 2: more cells than columns"):
        load_data(path)
    _write(path, 'text,labels,,\n"hello, world",A B,,\n')  # empty cells are ignored
    assert load_data(path)[0].tokens == ["hello,", "world"]


def test_quotation_mark_tokens_in_tsv(tmp_path):
    header = "sentence\ttoken\tlabel\n"
    options = {"group_col": "sentence", "text_col": "token", "label_col": "label"}
    path = _write(tmp_path / "a.tsv", header + '1\t"\tP\n1\tdog\tN\n1\t"\tP\n')
    with pytest.raises(AnnotationError, match="contains a line break"):
        load_data(path, **options)
    _write(path, header + '1\t""""\tP\n1\tdog\tN\n')
    assert load_data(path, **options)[0].tokens == ['"', "dog"]


def test_reading_a_csv_keeps_the_field_size_limit(tmp_path):
    path = _write(tmp_path / "a.csv", "text\n" + "a " * 100_000 + "\n")
    bad = _write(tmp_path / "b.csv", "text\na,b\n")
    before = csv.field_size_limit()
    assert before < 200_000  # shorter than the text
    with ThreadPoolExecutor(8) as pool:
        assert {len(s[0]) for s in pool.map(load_csv, [path] * 40)} == {100_000}
    with pytest.raises(ValueError, match="more cells"):
        load_csv(bad)
    assert csv.field_size_limit() == before


def test_unknown_labels_in_a_csv_json_list(tmp_path):
    path = _write(tmp_path / "a.csv", 'text,labels\nthe dog,"[""DET"", null]"\n')
    assert load_data(path)[0].y == ["DET", None]


@pytest.mark.parametrize("ext", ["txt", "ann", "csv", "json", "jsonl", "conll", "conllu"])
def test_files_must_be_utf8(tmp_path, ext):
    path = _write(tmp_path / f"a.{ext}", "text\ncafé\n", "latin-1")
    with pytest.raises(ValueError, match=rf"a\.{ext}: the file is not UTF-8"):
        load_data(path)


def test_json_errors_name_the_file_and_line(tmp_path):
    path = _write(tmp_path / "a.jsonl", '{"tokens": ["the"]}\n\n{"tokens": \n')
    with pytest.raises(ValueError, match=r"a\.jsonl:3: invalid JSON"):
        load_data(path)
    with pytest.raises(ValueError, match=r"b\.json: invalid JSON"):
        load_data(_write(tmp_path / "b.json", "[1, 2"))


def test_label_set_may_be_an_iterator_but_not_text(tmp_path):
    files = {
        load_csv: ("a.csv", "text,labels\nthe,DET\ndog,NOUN\n"),
        load_json: ("a.jsonl", '[["the", "DET"]]\n[["dog", "NOUN"]]\n'),
        load_conll: ("a.conll", "the DET\n\ndog NOUN\n"),
    }
    for load, (name, text) in files.items():
        path = _write(tmp_path / name, text)
        assert len(load(path, label_set=iter(["DET", "NOUN"]))) == 2
        with pytest.raises(TypeError, match="label_set"):
            load(path, label_set="DET")
        with pytest.raises(AnnotationError, match="invalid label 'NOUN'"):
            load(path, label_set={"DET"})
    for name in ("a.ann", "b.ann"):
        _write(tmp_path / name, "the::DET dog::NOUN\n")
    assert len(load_ann_dir(tmp_path, label_set=iter(["DET", "NOUN"]))) == 2


@pytest.mark.parametrize(
    "options", [{"window": -1}, {"affixes": (0,)}, {"word_tracking": "("}]
)
def test_invalid_feature_options(options):
    with pytest.raises(ValueError):
        FeatureConfig(**options)


def test_affixes_are_stored_as_a_tuple():
    cfg = FeatureConfig(affixes=[1, 4])
    assert cfg.affixes == (1, 4) and FeatureConfig.from_dict(cfg.to_dict()) == cfg


INVALID = [
    (HMM, "alpha", (0, -1, np.nan, np.inf)),
    (MEMM, "C", (0, -1, np.nan)),
    (MEMM, "max_iter", (0, -1)),
    (MEMM, "class_weight", ("equal",)),
    (MEMM, "prob_floor", (-0.1, 1.5, np.nan)),
    (MEMM, "solver", ("x",)),
    (MEMM, "min_count", (0, -1)),
    (LinearChainCRF, "c2", (-1e-9, np.nan, np.inf)),
    (LinearChainCRF, "max_iter", (0, -1)),
    (LinearChainCRF, "tol", (-1e-9, np.nan)),
    (LinearChainCRF, "min_count", (0, -1)),
]


@pytest.mark.parametrize(
    "model_cls, name, value", [(m, n, v) for m, n, values in INVALID for v in values]
)
def test_invalid_model_options(model_cls, name, value):
    with pytest.raises(ValueError, match=f"^{name} must"):
        model_cls(**{name: value})
    # An attribute that is changed later is checked by the training
    model = model_cls().fit(X, Y)
    valid = getattr(model, name)
    setattr(model, name, value)
    with pytest.raises(ValueError, match=f"^{name} must"):
        model.fit([["x"]], [["OTHER"]])
    setattr(model, name, valid)
    assert model.predict(X) == Y


@pytest.mark.filterwarnings("error")
def test_memm_without_a_probability_floor():
    assert MEMM(prob_floor=0).fit(X, Y).predict(X) == Y


@pytest.mark.parametrize("model_cls", [HMM, MEMM, LinearChainCRF])
def test_training_with_one_label(model_cls):
    model = model_cls().fit([["a", "b"], ["c"]], [["X", "X"], ["X"]])
    assert model.predict([["a", "new"], []]) == [["X", "X"], []]
    model.update(X, Y)
    assert sorted(model.labels) == ["DET", "NOUN", "X"]


@pytest.mark.parametrize("weights", [[1.0, -1.0], [1.0, np.nan], [np.inf, 1.0]])
def test_invalid_crf_weights(weights):
    with pytest.raises(ValueError, match="weights must be finite"):
        LinearChainCRF().fit(X, Y, weights=weights)


def test_crf_min_count_counts_repeated_sequences():
    repeated = [["the", "dog"]] * 3, [["DET", "NOUN"]] * 3
    models = [cls(min_count=3).fit(*repeated) for cls in (MEMM, LinearChainCRF)]
    assert "w=dog" in models[0].index.attr2id
    assert models[0].index.attr2id == models[1].index.attr2id


def test_crf_log_likelihood_limits():
    crf = LinearChainCRF().fit(X, Y)
    assert crf.log_likelihood([]) == 0.0
    assert crf.log_likelihood(["the", "dog"]) == pytest.approx(0.0, abs=1e-12)
    assert crf.log_likelihood([("the", "DET"), ("dog", "VERB")]) == -np.inf
    assert crf.log_likelihood([("the", "DET"), ("dog", None)]) < 0.0


def test_lines_without_tokens():
    seq = Sequence([["the", "dog"], [], ["it"]], [["DET", "NOUN"], [], ["PRON"]])
    for model_cls in (HMM, MEMM, LinearChainCRF):
        assert len(model_cls().fit([seq]).predict([seq])[0]) == 3


@pytest.mark.parametrize(
    "items", [[("the", "DET"), "dog"], [("a", "b", "c")], [(1, "DET")], [["a"], ["b"]], [1, 2]]
)
def test_lists_must_hold_only_tokens_or_only_pairs(items):
    with pytest.raises(AnnotationError, match="only string tokens or only"):
        load_data([items])


def test_pandas_missing_values():
    pd = pytest.importorskip("pandas")
    labels = pd.array(["DET", pd.NA], dtype="string")
    table = pd.DataFrame({"id": [1, 1], "text": ["the", "dog"], "labels": labels})
    assert load_data(table, group_col="id")[0].y == ["DET", None]
    table.loc[1, "text"] = None
    with pytest.raises(AnnotationError, match="missing token"):
        load_data(table, group_col="id")


def test_unsupported_records(tmp_path):
    for record in (5, {"tokens": 5}, {"tokens": ["a", 5]}, {"words": ["a"]}):
        with pytest.raises(ValueError, match="item 0"):
            load_data([record])
    with pytest.raises(ValueError, match="labels must be a list or a string"):
        load_data([{"tokens": ["a"], "labels": 5}])
    with pytest.raises(AnnotationError, match="rows with named columns"):
        load_data(_write(tmp_path / "a.json", "[[1]]"), group_col="id")


def test_label_numbers_must_have_a_name():
    class Names:
        names = ["DET", "NOUN"]

    class Dataset(list):  # the interface of a Hugging Face Dataset
        column_names = ["tokens", "labels"]
        features = {"labels": [Names()]}

    assert load_data(Dataset([{"tokens": ["a", "b"], "labels": [1, -1]}]))[0].y == ["NOUN", None]
    with pytest.raises(AnnotationError, match="label 2 is out of range for 2 names"):
        load_data(Dataset([{"tokens": ["a"], "labels": [2]}]))
    with pytest.raises(AnnotationError, match="label True is not a number or a name"):
        load_data(Dataset([{"tokens": ["a"], "labels": [True]}]))


def test_smallest_and_largest_valid_options():
    assert LinearChainCRF(c2=0, tol=0, max_iter=5).fit(X, Y).predict(X) == Y
    assert MEMM(prob_floor=1).fit(X, Y).predict(X) == [["DET", "DET"]] * 2  # all equal


def test_error_messages_name_the_item(tmp_path):
    with pytest.raises(AnnotationError, match="^item 1: "):
        load_data([["a"], [("a", "b", "c")]])
    with pytest.raises(AnnotationError, match="^<data>: "):
        as_sequence([("a", "b", "c")])
    with pytest.raises(AnnotationError, match="^mine: "):
        as_sequence([("a", "X")], "mine", label_set=["Y"])
    path = _write(tmp_path / "a.csv", "text,labels\na,X\nb,X Y\n")
    with pytest.raises(ValueError, match=r"a\.csv: row 1: 2 labels for 1 tokens"):
        load_data(path)


@pytest.mark.parametrize("model_cls", [HMM, MEMM, LinearChainCRF])
def test_a_model_must_be_fitted_also_for_empty_data(model_cls):
    model = model_cls()
    methods = ["predict", "predict_one"] + ["marginals"] * hasattr(model, "marginals")
    for method in methods:
        with pytest.raises(RuntimeError, match="must be fitted before prediction"):
            getattr(model, method)([])
        assert getattr(model_cls().fit(X, Y), method)([]) == []
    with pytest.raises(RuntimeError, match="must be fitted before prediction"):
        model.predict("missing.csv")  # before the data is read


def test_directories_with_the_name_of_a_file_are_ignored(tmp_path):
    for name in ("old.ann", "backup.csv"):
        (tmp_path / name).mkdir()
    with pytest.raises(ValueError, match="no supported data files"):
        load_data(tmp_path)
    _write(tmp_path / "a.ann", "the::DET")
    _write(tmp_path / "B.ANN", "dog::NOUN")
    for seqs in (load_data(tmp_path), load_ann_dir(tmp_path)):
        assert [s.tokens for s in seqs] == [["dog"], ["the"]]


def test_crf_ignores_sequences_with_a_weight_of_zero():
    noise = [["the", "dog"], ["new", "word"]], [["DET", "OTHER"], ["OTHER", "OTHER"]]
    weights = [1.0, 1.0, 0.0, 0.0]
    for min_count in (1, 2):
        model, alone = LinearChainCRF(min_count=min_count), LinearChainCRF(min_count=min_count)
        model.fit(X + noise[0], Y + noise[1], weights=weights)
        assert model.to_dict() == alone.fit(X, Y).to_dict()
    model.update(X + noise[0], Y + noise[1], weights=weights)
    assert model.labels == ["DET", "NOUN"]
    with pytest.raises(ValueError, match="no labelled tokens"):
        LinearChainCRF().fit(X, Y, weights=[0, 0])


def test_crf_min_count_counts_a_weighted_sequence_once():
    assert len(LinearChainCRF(min_count=2).fit(X[:1], Y[:1], weights=[2]).index) < len(
        LinearChainCRF(min_count=2).fit(X[:1] * 2, Y[:1] * 2).index
    )
