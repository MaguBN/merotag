"""Tests that every way of giving the same data to the models is equivalent."""
import copy
import csv
import itertools
import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from tn_seq_label import (
    HMM,
    MEMM,
    CRFConfig,
    FeatureConfig,
    HMMConfig,
    LinearChainCRF,
    MEMMConfig,
    Sequence,
    load_data,
    natural_predictions,
    parse_ann_text,
)

MODELS = [HMM, MEMM, LinearChainCRF]
X = [["the", "dog", "barks"], ["she", "sees", "a", "cat"], ["it", "sleeps"]]
Y = [["DET", "NOUN", "VERB"], ["PRON", "VERB", "DET", "NOUN"], ["PRON", "VERB"]]
PAIRS = [list(zip(x, y)) for x, y in zip(X, Y)]
ROWS = [
    {"sentence": k, "token": tok, "tag": lab}
    for k, pairs in enumerate(PAIRS)
    for tok, lab in pairs
]
LONG = {"group_col": "sentence", "text_col": "token", "label_col": "tag"}
TOKENS, LABELS = [" ".join(x) for x in X], [" ".join(y) for y in Y]


def _file(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _csv(tmp_path, name, rows, delimiter=","):
    with open(tmp_path / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path / name


def _annotated(sep):
    return ["  ".join(f"{t}{sep}{lab}" for t, lab in p) for p in PAIRS]


def _directory(tmp_path):
    for k, text in enumerate(_annotated("::")):
        _file(tmp_path, f"{k}.ann", text)
    _file(tmp_path, "notes.md", "ignored")
    (tmp_path / "other").mkdir()
    return tmp_path


def _pandas(**columns):
    return pytest.importorskip("pandas").DataFrame(columns)


def _polars(**columns):
    return pytest.importorskip("polars").DataFrame(columns)


def _array(rows):
    out = np.empty(len(rows), dtype=object)
    out[:] = [np.array(r) for r in rows]
    return out


RECORDS = [{"tokens": x, "labels": y} for x, y in zip(X, Y)]
TEXT_RECORDS = [{"text": x, "labels": y} for x, y in zip(TOKENS, LABELS)]
CONLL = "\n\n".join("\n".join(f"{t} _ {lab}" for t, lab in p) for p in PAIRS)
CONLLU = "\n\n".join(
    "\n".join(f"{k}\t{t}\t_\t{lab}\t_\t_\t_\t_\t_\t_" for k, (t, lab) in enumerate(p, 1))
    for p in PAIRS
)

# Every entry returns the arguments of fit: data, y, and options
FORMS = {
    "pairs": lambda d: (PAIRS, None, {}),
    "tuples": lambda d: (tuple(map(tuple, PAIRS)), None, {}),
    "generator": lambda d: ((p for p in PAIRS), None, {}),
    "records": lambda d: (RECORDS, None, {}),
    "text records": lambda d: (TEXT_RECORDS, None, {}),
    "other keys": lambda d: (
        [{"words": x, "tags": y} for x, y in zip(X, Y)],
        None,
        {"text_col": "words", "label_col": "tags"},
    ),
    "sequences": lambda d: ([Sequence([x], [y]) for x, y in zip(X, Y)], None, {}),
    "parsed text": lambda d: ([parse_ann_text(t) for t in _annotated("::")], None, {}),
    "X and y": lambda d: (X, Y, {}),
    "X and y as text": lambda d: (X, LABELS, {}),
    "X and y generators": lambda d: (iter(X), iter(Y), {}),
    "X and y arrays": lambda d: (_array(X), _array(Y), {}),
    "token rows": lambda d: (ROWS, None, LONG),
    "txt per line": lambda d: (
        _file(d, "a.txt", "\n".join(_annotated("/"))), None, {"sep": "/", "per_line": True}
    ),
    "directory": lambda d: (_directory(d), None, {}),
    "text path": lambda d: (str(_directory(d)), None, {}),
    "list of files": lambda d: (sorted(_directory(d).glob("*.ann")), None, {}),
    "csv": lambda d: (_csv(d, "a.csv", TEXT_RECORDS), None, {}),
    "csv with json labels": lambda d: (
        _csv(d, "a.csv", [{"text": t, "labels": json.dumps(y)} for t, y in zip(TOKENS, Y)]),
        None,
        {},
    ),
    "csv with pairs": lambda d: (
        _csv(d, "a.csv", [{"text": t} for t in _annotated("::")]), None, {}
    ),
    "csv token rows": lambda d: (_csv(d, "a.csv", ROWS), None, LONG),
    "tsv": lambda d: (_csv(d, "a.tsv", TEXT_RECORDS, "\t"), None, {}),
    "json": lambda d: (_file(d, "a.json", json.dumps(RECORDS)), None, {}),
    "json pairs": lambda d: (_file(d, "a.json", json.dumps(PAIRS)), None, {}),
    "json token rows": lambda d: (_file(d, "a.json", json.dumps(ROWS)), None, LONG),
    "jsonl": lambda d: (
        _file(d, "a.jsonl", "\n".join(map(json.dumps, TEXT_RECORDS))), None, {}
    ),
    "conll": lambda d: (_file(d, "a.conll", CONLL), None, {}),
    "conllu": lambda d: (_file(d, "a.conllu", CONLLU), None, {}),
    "mixed": lambda d: (
        [PAIRS[0], RECORDS[1], _file(d, "a.txt", _annotated("::")[2])], None, {}
    ),
    "pandas lists": lambda d: (_pandas(tokens=X, labels=Y), None, {}),
    "pandas text": lambda d: (_pandas(text=TOKENS, labels=LABELS), None, {}),
    "pandas token rows": lambda d: (
        _pandas(**{k: [r[k] for r in ROWS] for k in ROWS[0]}), None, LONG
    ),
    "pandas series": lambda d: (
        pytest.importorskip("pandas").Series(X),
        pytest.importorskip("pandas").Series(Y),
        {},
    ),
    "polars lists": lambda d: (_polars(tokens=X, labels=Y), None, {}),
    "polars token rows": lambda d: (
        _polars(**{k: [r[k] for r in ROWS] for k in ROWS[0]}), None, LONG
    ),
}


def _assert_same_model(a, b):
    a, b = a._state(), b._state()
    assert a.keys() == b.keys()
    for key, value in a.items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, b[key]), key
        else:
            assert value == b[key], key


@pytest.fixture(scope="module")
def reference():
    return {cls: cls().fit(X, Y) for cls in MODELS}


@pytest.mark.parametrize("form", FORMS)
def test_every_input_form_loads_the_same_sequences(tmp_path, form):
    data, y, options = FORMS[form](tmp_path)
    seqs = load_data(data, y, **options)
    assert [(s.tokens, s.y) for s in seqs] == list(zip(X, Y))


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("form", FORMS)
def test_every_input_form_trains_the_same_model(tmp_path, reference, form, model_cls):
    data, y, options = FORMS[form](tmp_path)
    _assert_same_model(model_cls().fit(data, y, **options), reference[model_cls])


@pytest.mark.parametrize("form", [f for f in FORMS if not f.startswith("X and y")])
def test_every_input_form_is_accepted_by_predict(tmp_path, reference, form):
    data, _, options = FORMS[form](tmp_path)
    if form == "pandas series":  # a series holds only the tokens
        data = list(data)
    assert reference[LinearChainCRF].predict(data, **options) == Y


@pytest.mark.parametrize("model_cls", MODELS)
def test_every_input_form_is_accepted_by_predict_one(reference, model_cls):
    model, tokens = reference[model_cls], X[1]
    expected = model.predict([tokens])[0]
    forms = [
        tokens, tuple(tokens), np.array(tokens), np.array(tokens, dtype=object),
        PAIRS[1], Sequence([tokens]),
        parse_ann_text(" ".join(tokens)),
    ]
    for form in forms:
        assert model.predict_one(form) == expected


@pytest.mark.parametrize("model_cls", MODELS)
def test_every_input_form_is_accepted_by_update(tmp_path, model_cls):
    new_x, new_y = [["old", "dogs"]], [["ADJ", "NOUN"]]
    text = _file(tmp_path, "a.txt", "old/ADJ dogs/NOUN")
    calls = [
        lambda m: m.update(new_x, new_y),
        lambda m: m.update([list(zip(new_x[0], new_y[0]))]),
        lambda m: m.update(text, sep="/"),
        lambda m: m.update([{"w": "old dogs", "t": new_y[0]}], text_col="w", label_col="t"),
    ]
    models = [call(model_cls().fit(X, Y)) for call in calls]
    for other in models[1:]:
        _assert_same_model(models[0], other)


@pytest.mark.parametrize(
    "model_cls, config, options",
    [
        (HMM, HMMConfig(alpha=0.3), {"alpha": 0.3}),
        (
            MEMM,
            MEMMConfig(0.5, 50, None, "newton-cg", 1e-4, 2, FeatureConfig(window=1)),
            {
                "C": 0.5, "max_iter": 50, "class_weight": None, "solver": "newton-cg",
                "prob_floor": 1e-4, "min_count": 2, "features": FeatureConfig(window=1),
            },
        ),
        (
            LinearChainCRF,
            CRFConfig(0.5, 50, 1e-4, 2, FeatureConfig(affixes=(1,))),
            {
                "c2": 0.5, "max_iter": 50, "tol": 1e-4, "min_count": 2,
                "features": FeatureConfig(affixes=(1,)),
            },
        ),
    ],
)
def test_config_object_is_the_same_as_arguments(model_cls, config, options):
    by_config, by_options = model_cls(config=config), model_cls(**options)
    by_position = model_cls(*options.values())
    assert by_config.config == by_options.config == by_position.config == config
    for name, value in options.items():
        assert getattr(by_config, "cfg" if name == "features" else name) == value
    _assert_same_model(by_config.fit(X, Y), by_options.fit(X, Y))
    assert type(config).from_dict(json.loads(json.dumps(config.to_dict()))) == config
    assert type(config).from_dict({}) == type(config)()


@pytest.mark.parametrize("model_cls", MODELS)
def test_methods_can_be_chained(tmp_path, model_cls):
    model = model_cls()
    assert model.fit(X, Y) is model and model.update(X, Y) is model
    model.save(tmp_path / "m.json")
    assert model_cls.load(tmp_path / "m.json").update(X, Y).predict(X) == Y


@pytest.mark.parametrize("model_cls", MODELS)
def test_fit_again_forgets_the_previous_data(model_cls):
    again = model_cls().fit([["uno", "dos"]], [["A", "B"]]).fit(X, Y)
    _assert_same_model(again, model_cls().fit(X, Y))


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy, "pickle"])
@pytest.mark.parametrize("model_cls", MODELS)
def test_copies_of_a_model_are_independent(model_cls, copier):
    model = model_cls().fit(X, Y)
    if copier == "pickle":
        other = pickle.loads(pickle.dumps(model))
    else:
        other = copier(model)
    _assert_same_model(model, other)
    other.update([["uno"]], [["NUM"]])
    _assert_same_model(model, model_cls().fit(X, Y))
    assert "NUM" in other.labels


@pytest.mark.parametrize("model_cls", MODELS)
def test_one_model_can_predict_in_several_threads(reference, model_cls):
    data = [[a, b, c] for a, b, c in itertools.product("the dog barks new".split(), repeat=3)]
    model = pickle.loads(pickle.dumps(reference[model_cls]))  # without cached scores
    expected = reference[model_cls].predict(data)
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(model.predict_one, data * 5)) == expected * 5


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("ext", ["json", "npz", "safetensors"])
@pytest.mark.parametrize("path_type", [str, Path])
def test_paths_and_extensions(tmp_path, reference, model_cls, ext, path_type):
    if ext == "safetensors":
        pytest.importorskip("safetensors")
    path = path_type(tmp_path / f"modelo ação.v1.{ext.upper()}")
    reference[model_cls].save(path)
    _assert_same_model(model_cls.load(path), reference[model_cls])


@pytest.mark.parametrize("backend", ["auto", "python"])
@pytest.mark.parametrize("model_cls", MODELS)
def test_backend_can_be_changed_at_any_time(reference, model_cls, backend):
    model = pickle.loads(pickle.dumps(reference[model_cls]))
    model.backend = backend
    assert model.predict(X) == reference[model_cls].predict(X)
    if model_cls is LinearChainCRF:
        for a, b in zip(model.marginals(X[1]), reference[model_cls].marginals(X[1])):
            assert a == pytest.approx(b)


@pytest.mark.parametrize(
    "reverse, per_line, group", list(itertools.product([False, True], repeat=3))
)
def test_loading_options_together(reverse, per_line, group):
    if group:
        data, options = ROWS, LONG
    else:
        data, options = [{"tokens": X, "labels": Y}], {}
    seqs = load_data(data, reverse_lines=reverse, per_line=per_line, **options)
    assert len(seqs) == (3 if group or per_line else 1)
    natural = [
        (tok, lab)
        for s in seqs
        for tok, lab in zip(itertools.chain(*s.lines), natural_predictions(s, s.y))
    ]
    assert natural == list(itertools.chain(*PAIRS))
    if reverse:
        assert seqs[0].tokens[:2] == X[0][::-1][:2]


@pytest.mark.parametrize("model_cls", MODELS)
def test_reversed_lines_are_trained_and_restored(model_cls):
    seqs = load_data(PAIRS, reverse_lines=True)
    model = model_cls().fit(PAIRS, reverse_lines=True)
    assert [natural_predictions(s, p) for s, p in zip(seqs, model.predict(seqs))] == Y
    assert model.predict(PAIRS, reverse_lines=True) == [y[::-1] for y in Y]


@pytest.mark.parametrize("model_cls", MODELS)
def test_predictions_are_plain_text(reference, model_cls):
    for labels in reference[model_cls].predict(np.array([["the", "dog"], ["it", "sleeps"]])):
        assert type(labels) is list and all(type(lab) is str for lab in labels)
        assert json.loads(json.dumps(labels)) == labels


@pytest.mark.parametrize("missing", [None, float("nan"), np.nan])
@pytest.mark.parametrize("model_cls", MODELS)
def test_missing_labels_in_every_form(model_cls, missing):
    labels = [["DET", missing, "VERB"], Y[1], Y[2]]
    forms = [
        (X, labels),
        ([list(zip(x, y)) for x, y in zip(X, labels)], None),
        ([{"tokens": x, "labels": y} for x, y in zip(X, labels)], None),
        ([Sequence([x], [[None if v is missing else v for v in y]])
          for x, y in zip(X, labels)], None),
    ]
    models = [model_cls().fit(*form) for form in forms]
    for other in models[1:]:
        _assert_same_model(models[0], other)
    assert models[0].labels == ["DET", "NOUN", "PRON", "VERB"]


def test_weights_in_every_form():
    weights = [2, 0.5, 1]
    models = [
        LinearChainCRF().fit(X, Y, weights=w)
        for w in (weights, tuple(weights), np.array(weights))
    ]
    for other in models[1:]:
        _assert_same_model(models[0], other)
    with pytest.raises(TypeError):
        LinearChainCRF().fit(X, Y, weights)
