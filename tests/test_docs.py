"""Tests that the documentation is complete and that its examples work."""
import dataclasses
import doctest
import importlib
import inspect
import itertools
import re
from pathlib import Path

import pytest

import tn_seq_label
from tn_seq_label import (
    HMM,
    MEMM,
    FeatureConfig,
    LinearChainCRF,
    Sequence,
    load_data,
    sequence_features,
)

ROOT = Path(__file__).parent.parent
PAGES = sorted((ROOT / "docs").glob("*.md"))
TEXT = {path: path.read_text(encoding="utf-8") for path in PAGES}
PUBLIC = {name: getattr(tn_seq_label, name) for name in tn_seq_label.__all__}
MODELS = [HMM, MEMM, LinearChainCRF]


def _section(name):
    """Return the text under the heading of ``name``, with its subheadings."""
    for text in TEXT.values():
        found = re.search(rf"^(#+) `{name}`\n(.*?)(?=^\1 |\Z)", text, re.M | re.S)
        if found:
            return found.group(2)
    return ""


def _run_examples(path):
    """Run the Python examples of a page in order and return their number."""
    blocks = re.findall(r"^```python\n(.*?)^```", path.read_text("utf-8"), re.M | re.S)
    namespace = {}
    for block in blocks:
        exec(compile(block, path.name, "exec"), namespace)
    return len(blocks)


def _parameters(function):
    names = [p.name for p in inspect.signature(function).parameters.values()]
    return [n for n in names if n not in ("self", "args", "kwargs", "load_options")]


def _is_error(value):
    return inspect.isclass(value) and issubclass(value, Exception)


def _methods(cls):
    return {
        name: getattr(cls, name)
        for name in vars(cls)
        if not name.startswith("_") and callable(getattr(cls, name))
    }


def _has_word(word, text):
    return re.search(rf"(?<![\w.]){re.escape(word)}(?!\w)", text) is not None


@pytest.mark.parametrize("path", [ROOT / "README.md", *PAGES], ids=lambda p: p.name)
def test_links_point_to_existing_files_and_headings(path):
    text = path.read_text(encoding="utf-8")
    for target in re.findall(r"\]\((?!https?:)([^)]+)\)", text):
        name, _, anchor = target.partition("#")
        linked = (path.parent / name) if name else path
        assert linked.exists(), target
        if anchor:
            headings = re.findall(r"^#+ (.*)$", linked.read_text(encoding="utf-8"), re.M)
            slugs = {re.sub(r"[^\w\- ]", "", h).lower().replace(" ", "-") for h in headings}
            assert anchor in slugs, target


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_examples_in_the_pages_run(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert _run_examples(path) or path.name == "README.md"


def test_examples_in_the_readme_run(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    monkeypatch.chdir(tmp_path)
    rows = "text,labels\nthe dog barks,DET NOUN VERB\nshe sleeps,PRON VERB\n"
    for name in ("train.csv", "part1.csv", "test.csv", "data/a.csv"):
        Path(name).parent.mkdir(exist_ok=True)
        Path(name).write_text(rows, encoding="utf-8")
    Path("part2.json").write_text('[["the", "DET"], ["cat", "NOUN"]]'.join("[]"))
    Path("part3.conll").write_text("a DET\ndog NOUN\n")
    Path("train.txt").write_text("the/DET dog/NOUN barks/VERB\nit/PRON runs/VERB\n")
    assert _run_examples(ROOT / "README.md") > 5


@pytest.mark.parametrize("module", ["io", "features", "kernels", "hmm", "memm", "crf"])
def test_examples_in_the_docstrings_run(module):
    result = doctest.testmod(importlib.import_module(f"tn_seq_label.{module}"))
    assert result.failed == 0


@pytest.mark.parametrize("name", PUBLIC)
def test_public_names_are_documented(name):
    value, section = PUBLIC[name], _section(name)
    assert section, "no section in docs/"
    doc = inspect.getdoc(value)
    for parameter in [] if _is_error(value) else _parameters(value):
        assert _has_word(parameter, section), f"docs: {parameter}"
        assert _has_word(parameter, doc), f"docstring: {parameter}"
    if inspect.isclass(value):
        for method, function in _methods(value).items():
            assert inspect.getdoc(function), f"docstring: {method}"


@pytest.mark.parametrize("name", [n for n, v in PUBLIC.items() if not _is_error(v)])
def test_signatures_in_the_pages_are_current(name):
    """Every default value in the code is the one that the page shows."""
    shown = re.search(rf"(?<![\w.]){name}\((.*?)\)(?:`|\n```)", _section(name), re.S)
    assert shown, "no signature"
    signature = inspect.signature(PUBLIC[name])
    shown_text = " ".join(shown.group(1).split())
    for parameter in signature.parameters.values():
        assert _has_word(parameter.name, shown_text), parameter.name
        default = parameter.default
        if default is inspect.Parameter.empty or not isinstance(
            default, (str, int, float, bool, tuple, type(None))
        ):
            continue
        expected = f"{parameter.name}={default!r}".replace("'", '"').replace("1e-06", "1e-6")
        assert expected in shown_text


@pytest.mark.parametrize("model_cls", MODELS)
def test_model_attributes_and_methods_are_documented(model_cls):
    section, doc = _section(model_cls.__name__), inspect.getdoc(model_cls)
    attributes = [a for a in vars(model_cls()) if not a.startswith("_")] + ["config"]
    for attribute in attributes:
        assert _has_word(attribute, section), f"docs: {attribute}"
        assert _has_word(attribute, doc), f"docstring: {attribute}"
    for method in _methods(model_cls):
        assert _has_word(method, section), f"docs: {method}"


@pytest.mark.parametrize("cls", [*MODELS, FeatureConfig])
def test_every_hyperparameter_and_method_has_its_own_section(cls):
    section = _section(cls.__name__)
    names = _parameters(cls)
    if cls is not FeatureConfig:
        names += _methods(cls)
    headings = re.findall(r"^###+ (.*)$", section, re.M)
    explained = {name for h in headings for name in re.findall(r"`(\w+)`", h)}
    assert set(names) <= explained, set(names) - explained


def test_examples_of_file_formats_can_be_loaded(tmp_path):
    page = TEXT[ROOT / "docs" / "data.md"]
    page = page[page.index("### File formats") : page.index("### Names and")]
    blocks = re.findall(r"^```text\n(.*?)^```", page, re.M | re.S)
    for block, ext in zip(blocks, ["txt", "csv", "jsonl", "conll"]):
        path = tmp_path / f"a.{ext}"
        path.write_text(block, encoding="utf-8")
        seqs = load_data(path, per_line=ext == "txt")
        assert len(seqs) == (3 if ext == "jsonl" else 2), ext
        assert all(seq.y for seq in seqs), ext
    assert len(blocks) == 4


def test_data_classes_are_documented():
    for name in ("Sequence", "FeatureConfig", "HMMConfig", "MEMMConfig", "CRFConfig"):
        for field in dataclasses.fields(PUBLIC[name]):
            assert _has_word(field.name, _section(name)), f"{name}.{field.name}"
            assert _has_word(field.name, inspect.getdoc(PUBLIC[name])), field.name


def test_every_feature_is_documented():
    """Compare the features of varied sequences with the table in features.md."""
    table = TEXT[ROOT / "docs" / "features.md"].split("## List of features")[1]
    table = table.split("\n## ")[0].replace("\\|", "|")
    known = {n.split("=")[0] for n in re.findall(r"`([^`]+)`", table)}
    seq = Sequence([["var1", "a", "42"], ["var2", "var1"], ["b", "var2", "c"], ["x"]])
    for tracking, flow in itertools.product((False, True, r"var\d+"), (False, True)):
        cfg = FeatureConfig(window=1, affixes=(2,), word_tracking=tracking, line_flow=flow)
        for name in {f.split("=")[0] for pos in sequence_features(seq, cfg) for f in pos}:
            name = re.sub(r"^hist\|\w+$", "hist|HEAD", name)
            assert name in known, name
