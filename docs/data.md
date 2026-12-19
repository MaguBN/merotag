# Data

`fit`, `update`, and `predict` of every model read their data with `load_data` and accept its options. Call it directly to inspect the data first.

## `load_data`

```text
load_data(data, y=None, *, sep="::", text_col="text", label_col="labels",
          reverse_lines=False, per_line=False, label_set=None,
          annotated=None, group_col=None)
```

Returns a list of [`Sequence`](#sequence).

### What `data` can be

`data` is one item or a list of items, and each item can give several sequences. Items of different kinds can be mixed.

| Item | Read as |
| :--- | :--- |
| `str` or `os.PathLike` | Path to a file or directory. Strings are always paths, never text |
| pandas or polars `DataFrame`, Hugging Face `Dataset` | One sequence per row, or one token per row with `group_col` |
| `Sequence` | Itself, unchanged |
| List or array of strings | Tokens |
| List of `(token, label)` pairs | Labelled tokens |
| `dict` | Record with `tokens` or `text`, and optional `labels`. `tokens` can also be a list of lines |

pandas, polars, and Hugging Face `datasets` are optional. Cells may hold text or lists. NumPy arrays and series are read as lists, and numeric ones are not supported.

A single sequence must also be inside a list:

| Call | Read as |
| :--- | :--- |
| `load_data([["the", "dog"]])` | One sequence with two tokens |
| `load_data(["the", "dog"])` | Two paths: raises `FileNotFoundError` |
| `load_data([[("the", "DET"), ("dog", "NOUN")]])` | One labelled sequence |
| `load_data([("the", "DET"), ("dog", "NOUN")])` | **Two sequences without labels**, with the tokens `the DET` and `dog NOUN` |

With `y`, `data` is a list of token lists and `y` a list of label lists. Labels can also be text, such as `"DET NOUN"`.

```python
from tn_seq_label import load_data

tokens = load_data([["the", "dog"], ["it", "barks"]])
pairs = load_data([[("the", "DET"), ("dog", "NOUN")]])
records = load_data([{"id": "s1", "text": "the dog", "labels": ["DET", "NOUN"]}])
separate = load_data([["the", "dog"]], [["DET", "NOUN"]])
assert pairs[0].y == records[0].y == separate[0].y == ["DET", "NOUN"]
assert tokens[0].y is None and records[0].name == "s1"
```

### Options

They are given by name, also in `fit`, `update`, and `predict`: `HMM().fit("train.csv", label_col="tags")`.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `y` | `None` | Labels of each sequence, separate from `data` |
| `sep` | `"::"` | Separator between token and label in text. It must not contain spaces. The last one in each token counts: `std::sort::FUNC` is the token `std::sort` |
| `text_col` | `"text"` | Column or key with the tokens or the text. With the default, `tokens` is used first in tables and JSON |
| `label_col` | `"labels"` | Column or key with the labels. `None` ignores them |
| `group_col` | `None` | Column or key that identifies the sequence when each row holds one token (tables, CSV, TSV, JSON). A blank value continues the previous sequence |
| `per_line` | `False` | One sequence per line of text, instead of one with several lines. Does not apply to `Sequence` objects |
| `reverse_lines` | `False` | Models read the tokens of each line from right to left. Predictions come in that order; see [`natural_predictions`](#natural_predictions) |
| `label_set` | `None` | Allowed labels, such as `{"DET", "NOUN"}`. Another label raises `AnnotationError`, which finds typing errors. Any label is allowed by default |
| `annotated` | `None` | `False` keeps tokens that contain `sep` unchanged. `True` requires a label on every token. By default, text is labelled if any token contains `sep` |

```python
rows = [
    {"sentence": 1, "token": "the", "tag": "DET"},
    {"sentence": 1, "token": "dog", "tag": "NOUN"},
    {"sentence": 2, "token": "it", "tag": "PRON"},
]
seqs = load_data(rows, group_col="sentence", text_col="token", label_col="tag")
assert [s.tokens for s in seqs] == [["the", "dog"], ["it"]]
```

### File formats

Files must be UTF-8. A byte order mark is accepted. The extension sets the format:

| Extension | One sequence is | Function |
| :--- | :--- | :--- |
| `.ann`, `.txt` | The whole file, or one line with `per_line=True` | [`load_ann_file`](#load_ann_file) |
| `.csv`, `.tsv` | One row, or the rows with the same value in `group_col` | [`load_csv`](#load_csv) |
| `.json` | One record of a list, or the only record | [`load_json`](#load_json) |
| `.jsonl` | One line with a record | [`load_json`](#load_json) |
| `.conll`, `.conllu` | The lines up to a blank line | [`load_conll`](#load_conll) |

Directories are read in name order, without subdirectories. Files with other extensions are ignored. Extensions can be in upper or lower case.

**Text** (`.ann`, `.txt`): tokens separated by spaces, each with its label, or without labels.

```text
the::DET dog::NOUN barks::VERB
it::PRON sleeps::VERB
```

**CSV and TSV**: a header, a column with the tokens, and an optional column with the labels. Labels are separated by spaces or written as a JSON list. Without labels in `label_col`, the text can hold `token::LABEL` pairs. Other columns are kept in `meta`.

```text
id,text,labels
s1,the dog barks,DET NOUN VERB
s2,it sleeps,"[""PRON"", null]"
```

Text that contains the column delimiter must be quoted, and a token that is a quotation mark must be written as `""""`. `pandas.DataFrame.to_csv` does both.

**JSON and JSON Lines**: each record is an object with `tokens` or `text` and optional `labels`, a list of tokens, or a list of `[token, label]` pairs. `tokens` can also be a list of lines.

```text
{"id": "s1", "tokens": ["the", "dog"], "labels": ["DET", "NOUN"]}
{"text": "it sleeps", "labels": "PRON VERB"}
[["a", "DET"], ["cat", "NOUN"]]
```

**CoNLL** (`.conll`): one token per line. The first column is the token and the last one the label; other columns are ignored. `.conllu` files use the columns `FORM` and `UPOS`.

```text
the DET
dog NOUN

it PRON
sleeps VERB
```

### Names and other information

| | `name` | `meta` |
| :--- | :--- | :--- |
| Records and table rows | The value of `id`, or the position (the line number in `.jsonl`) | The columns or keys that are not tokens or labels |
| Rows joined by `group_col` | The value of `group_col` | `{group_col: value}` |
| `.ann`, `.txt` | The file name | Empty |
| `.conll`, `.conllu` | The file name and the position | Empty |

Every sequence read from a file also has its path in `meta["source"]`.

### Labels

Labels are stored as text.

- Numbers are converted: `1` and `1.0` become `"1"`.
- In a Hugging Face `Dataset` that declares label names, numbers become these names, and negative numbers are unknown labels.
- `None`, NaN, `null`, and blank cells are unknown labels, stored as `None`. The label `_` is also unknown in `.conllu`.

Each model treats unknown labels in its own way:

| Model | Tokens with an unknown label |
| :--- | :--- |
| `HMM` | Not counted, nor the label pairs next to them |
| `MEMM` | Skipped. The next token is trained without a previous label |
| `LinearChainCRF` | Used. Training sums over all the labels that they could have |

### Errors

| Error | Cause |
| :--- | :--- |
| `FileNotFoundError` | A path does not exist. It also happens if text is given instead of a path |
| `TypeError` | Numeric arrays, `y` together with files or tables, or text in `label_set` |
| `ValueError` | Unsupported extension, invalid content, missing column, or wrong number of labels |
| `AnnotationError` | Missing token, or missing or invalid label. A subclass of `ValueError` |

Messages name the file and the line, row, or record.

## `Sequence`

```text
Sequence(lines, labels=None, order=[], name="", meta={})
```

Sequence of tokens grouped by line.

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `lines` | `list[list[str]]` | Tokens of each line, from left to right |
| `labels` | `list[list[str \| None]]` or `None` | Labels, with the same layout as `lines` |
| `order` | `list[tuple[int, int]]` | Positions `(line, column)` in the order in which models read them. From left to right by default |
| `name` | `str` | Name used in error messages |
| `meta` | `dict` | Other information, such as `source` or extra columns |
| `tokens` | `list[str]` | Tokens in the order of `order`. Read-only |
| `y` | `list[str \| None]` or `None` | Labels in the order of `order`. Read-only |

`len(seq)` is the number of tokens. Raises `TypeError` if `lines` is a flat list of tokens, and `ValueError` if `labels` has another layout or `order` does not have every position once.

Lines matter to the [features](features.md) of `MEMM` and `LinearChainCRF`, which describe the line and the lines next to it. `HMM` reads the tokens one after another.

```python
from tn_seq_label import Sequence

seq = Sequence([["the", "dog"], ["it", "barks"]], [["DET", "NOUN"], ["PRON", None]])
assert seq.tokens == ["the", "dog", "it", "barks"]
assert seq.y == ["DET", "NOUN", "PRON", None] and len(seq) == 4
```

## Other functions

`load_data` calls these functions. Use them to load one kind of data or to set options that `load_data` does not have. Options with the same name have the same meaning as in `load_data`.

### `parse_ann_text`

```text
parse_ann_text(text, name="", reverse_lines=False, label_set=None,
               require_labels=False, sep="::", annotated=None)
```

Reads one `Sequence` from text. `name` is used in error messages. `require_labels=True` raises an error if the text has no labels.

```python
from tn_seq_label import parse_ann_text

assert parse_ann_text("the::DET dog::NOUN").y == ["DET", "NOUN"]
assert parse_ann_text("std::sort", annotated=False).tokens == ["std::sort"]
```

### `as_sequence`

```text
as_sequence(data, name="", reverse_lines=False, label_set=None)
```

Converts one list of tokens or pairs to a `Sequence` with one line. `predict_one` uses it. A `Sequence` is returned unchanged.

A list of lists with two strings each is always read as `(token, label)` pairs. For lines with two tokens, use `Sequence`.

```python
from tn_seq_label import as_sequence

assert as_sequence(["the", "dog"]).tokens == ["the", "dog"]
assert as_sequence([("the", "DET"), ("dog", None)]).y == ["DET", None]
```

### `load_ann_file`

```text
load_ann_file(path, reverse_lines=False, per_line=False, label_set=None,
              sep="::", require_labels=True, annotated=None)
```

Loads one text file with any extension. Unlike `load_data`, it requires labels by default.

### `load_ann_dir`

```text
load_ann_dir(folder, reverse_lines=False, per_line=False, label_set=None,
             meta=None, sep="::")
```

Loads the labelled `.ann` files of `folder`, in name order and without subdirectories. The values of the dict `meta` are added to `meta` of every sequence.

### `load_csv`

```text
load_csv(path, text_col="text", label_col="labels", reverse_lines=False,
         label_set=None, sep="::", delimiter=",", annotated=None, group_col=None)
```

Loads one CSV file in the [format above](#file-formats). `delimiter` is the character between columns, such as `"\t"` or `";"`. `load_data` uses a tab for `.tsv` and a comma for `.csv`.

```python
from pathlib import Path
from tn_seq_label import load_csv

Path("semicolon.csv").write_text("text;labels\nthe dog;DET NOUN\n")
assert load_csv("semicolon.csv", delimiter=";")[0].y == ["DET", "NOUN"]
```

### `load_json`

```text
load_json(path, text_col="text", label_col="labels", reverse_lines=False,
          label_set=None, sep="::", annotated=None, group_col=None)
```

Loads one JSON or JSON Lines file in the [format above](#file-formats). A record can also be text, with or without `token::LABEL` pairs.

### `load_conll`

```text
load_conll(path, reverse_lines=False, label_set=None)
```

Loads one CoNLL or CoNLL-U file. `-DOCSTART-` lines, comments in `.conllu`, multiword ranges, and empty nodes are ignored.

### `natural_predictions`

```text
natural_predictions(seq, pred)
```

Puts the predictions `pred` of `seq` in left-to-right order. Needed only with `reverse_lines=True`.

```python
from tn_seq_label import HMM, natural_predictions

data = [[("the", "DET"), ("dog", "NOUN")]]
seqs = load_data(data, reverse_lines=True)
model = HMM().fit(seqs)
assert model.predict_one(seqs[0]) == ["NOUN", "DET"]
assert natural_predictions(seqs[0], model.predict_one(seqs[0])) == ["DET", "NOUN"]
```

### `check_label`

```text
check_label(lab, label_set, where)
```

Returns the label `lab`, or raises `AnnotationError` if it is empty or not in `label_set`. `where` starts the error message. `label_set=None` allows any label. The loading functions use it for every label.

### `AnnotationError`

Subclass of `ValueError` for missing tokens and for missing or invalid labels.
