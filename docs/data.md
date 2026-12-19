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

`data` is one item or an iterable of items. Items of different kinds can be mixed.

| Item | Read as |
| :--- | :--- |
| `str` or `os.PathLike` | Path to a file or directory. Strings are always paths, never text |
| pandas or polars `DataFrame`, Hugging Face `Dataset` | One sequence per row, or one token per row with `group_col` |
| `Sequence` | Itself, unchanged |
| List or array of strings | Tokens |
| List of `(token, label)` pairs | Labelled tokens |
| `dict` | Record with `tokens` or `text`, and optional `labels` |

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

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `y` | `None` | Labels of each sequence, separate from `data` |
| `sep` | `"::"` | Separator between token and label. The last one in each token counts |
| `text_col` | `"text"` | Column or key with the tokens or the text. With the default, `tokens` is used first in tables and JSON |
| `label_col` | `"labels"` | Column or key with the labels. `None` ignores them |
| `group_col` | `None` | Column or key that identifies the sequence when each row holds one token (tables, CSV, TSV, JSON). A blank value continues the previous sequence |
| `per_line` | `False` | One sequence per line of text. Does not apply to `Sequence` objects |
| `reverse_lines` | `False` | Read the tokens of each line from right to left |
| `label_set` | `None` | Allowed labels. Any label is allowed by default |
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

Files must be UTF-8. A byte order mark is accepted.

| Extension | Content | Function |
| :--- | :--- | :--- |
| `.ann`, `.txt` | `the::DET dog::NOUN`, or plain tokens. One sequence per file, or per line with `per_line=True` | `load_ann_file` |
| `.csv`, `.tsv` | Header with a `text` column and an optional `labels` column | `load_csv` |
| `.json` | One record or a list of records | `load_json` |
| `.jsonl` | One record per line | `load_json` |
| `.conll` | One token per line: first column token, last column label. Blank line between sequences | `load_conll` |
| `.conllu` | CoNLL-U: `FORM` as token and `UPOS` as label | `load_conll` |

Directories are read in name order, without subdirectories. Files with other extensions are ignored.

In CSV and TSV files, text that contains the column delimiter must be quoted, and a quotation mark must be written as `""""`. `pandas.DataFrame.to_csv` does both.

`meta["source"]` of every sequence read from a file holds its path.

### Unknown labels

`None`, NaN, `null`, and blank cells are unknown labels, stored as `None`. [Each model treats them differently](README.md#which-model-to-use).

### Errors

| Error | Cause |
| :--- | :--- |
| `FileNotFoundError` | A path does not exist. It also happens if text is given instead of a path |
| `TypeError` | Numeric arrays, or `y` together with files or tables |
| `ValueError` | Unsupported extension, invalid content, missing column, or wrong number of labels |
| `AnnotationError` | Missing token, or missing or invalid label. A subclass of `ValueError` |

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

`len(seq)` is the number of tokens. Raises `TypeError` if `lines` is a flat list of tokens, and `ValueError` if `labels` has another layout.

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

Converts one list of tokens or pairs to a `Sequence` with one line. `predict_one` uses it. A list of lists with two strings each is always read as `(token, label)` pairs.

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

Loads the labelled `.ann` files of `folder`. The values of the dict `meta` are added to `meta` of every sequence.

### `load_csv`

```text
load_csv(path, text_col="text", label_col="labels", reverse_lines=False,
         label_set=None, sep="::", delimiter=",", annotated=None, group_col=None)
```

Loads one CSV file. `delimiter` is the character between columns. Labels are separated by spaces or written as a JSON list. Other columns are kept in `meta`, and a column `id` gives the name.

### `load_json`

```text
load_json(path, text_col="text", label_col="labels", reverse_lines=False,
          label_set=None, sep="::", annotated=None, group_col=None)
```

Loads one JSON or JSON Lines file. A record is an object with `tokens` (a list, or a list of lines) or `text` and optional `labels`, a list of tokens or `[token, label]` pairs, or text.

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

Returns the label `lab`, or raises `AnnotationError` if it is empty or not in `label_set`. `where` starts the error message. `label_set=None` allows any label.

### `AnnotationError`

Subclass of `ValueError` for missing tokens and for missing or invalid labels.
