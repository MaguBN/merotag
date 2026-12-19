"""Loading and parsing of token sequences from files, tables, and in-memory data."""
from __future__ import annotations

import csv
import itertools
import json
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence as PySequence,
    Tuple,
    Union,
)

PathLike = Union[str, "os.PathLike[str]"]

DEFAULT_SEP = "::"
TEXT_EXTENSIONS = (".ann", ".txt")
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS + (
    ".csv",
    ".tsv",
    ".json",
    ".jsonl",
    ".conll",
    ".conllu",
)

_csv_lock = threading.Lock()


class AnnotationError(ValueError):
    """Data with a missing token, or a missing or invalid label.

    A subclass of ``ValueError``.
    """


@dataclass
class Sequence:
    """A sequence of tokens, grouped by line, with or without labels.

    Parameters
    ----------
    lines : list of list of str
        Tokens of each line, from left to right.
    labels : list of list of (str or None), optional
        Labels, with the same layout as ``lines``. ``None`` in place of a label
        means that it is unknown.
    order : list of (int, int), optional
        Positions ``(line, column)`` in the order in which models read them. Each
        position must occur once. By default, from left to right.
    name : str, default ""
        Name used in error messages.
    meta : dict, optional
        Other information, such as ``"source"`` (the file) or extra columns.

    Attributes
    ----------
    lines, labels, order, name, meta
        As given. ``len(seq)`` is the number of tokens.
    tokens : list of str
        Tokens in traversal order. Read-only.
    y : list of (str or None) or None
        Labels in traversal order, or ``None`` without labels. Read-only.

    Raises
    ------
    TypeError
        If ``lines`` is a flat list of tokens.
    ValueError
        If ``labels`` does not have the layout of ``lines``, or ``order`` does not
        have every position once.

    Examples
    --------
    >>> seq = Sequence([["the", "dog"], ["it", "barks"]])
    >>> seq.tokens
    ['the', 'dog', 'it', 'barks']
    """

    lines: List[List[str]]
    labels: Optional[List[List[Optional[str]]]] = None
    order: List[Tuple[int, int]] = field(default_factory=list)
    name: str = ""
    meta: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if any(isinstance(ln, str) for ln in self.lines):
            raise TypeError(
                "lines must be a list of token lists, such as [['the', 'dog']]; "
                "use as_sequence for a list of tokens"
            )
        if self.labels is not None:
            sizes = [len(ln) for ln in self.lines]
            if [len(row) for row in self.labels] != sizes:
                raise ValueError("labels must have the same layout as lines")
        positions = [(i, j) for i, ln in enumerate(self.lines) for j in range(len(ln))]
        if self.order:
            self.order = [(i, j) for i, j in self.order]
            if self.order != positions and sorted(self.order) != positions:
                raise ValueError("order must have every (line, column) position once")
        else:
            self.order = positions

    @property
    def tokens(self) -> List[str]:
        """Tokens in traversal order."""
        return [self.lines[i][j] for i, j in self.order]

    @property
    def y(self) -> Optional[List[Optional[str]]]:
        """Labels in traversal order, or ``None`` without labels."""
        if self.labels is None:
            return None
        return [self.labels[i][j] for i, j in self.order]

    def __len__(self) -> int:
        return len(self.order)


def _make_order(lines: List[List[str]], reverse_lines: bool) -> List[Tuple[int, int]]:
    order: List[Tuple[int, int]] = []
    for i, ln in enumerate(lines):
        cols = range(len(ln) - 1, -1, -1) if reverse_lines else range(len(ln))
        order.extend((i, j) for j in cols)
    return order


def _label_tuple(label_set: Optional[Iterable[str]]) -> Optional[Tuple[str, ...]]:
    """Return ``label_set`` as a tuple, so that iterators can be used many times."""
    if isinstance(label_set, str):
        raise TypeError(f"label_set must be a collection of labels, got {label_set!r}")
    return None if label_set is None else tuple(label_set)


@contextmanager
def _open_text(path: PathLike, newline: Optional[str] = None) -> Iterator[Any]:
    """Open a UTF-8 file, with or without a byte order mark."""
    try:
        with open(path, encoding="utf-8-sig", newline=newline) as f:
            yield f
    except UnicodeDecodeError as exc:
        raise ValueError(f"{os.fspath(path)}: the file is not UTF-8 ({exc})") from exc


@contextmanager
def _long_csv_fields() -> Iterator[None]:
    """Accept long CSV fields inside the block.

    Python has one limit for the whole process, so only one thread may change it.
    """
    with _csv_lock:
        previous = csv.field_size_limit()
        csv.field_size_limit(max(previous, 1 << 30))
        try:
            yield
        finally:
            csv.field_size_limit(previous)


def check_label(
    lab: Optional[str],
    label_set: Optional[Iterable[str]],
    where: str,
) -> str:
    """Check one label.

    Parameters
    ----------
    lab : str or None
        Label.
    label_set : iterable of str or None
        Allowed labels, or ``None`` for any label that is not empty.
    where : str
        Start of the error message.

    Returns
    -------
    str
        The label.

    Raises
    ------
    AnnotationError
        If the label is empty or not allowed.
    """
    allowed = _label_tuple(label_set)
    if not lab or (allowed is not None and lab not in allowed):
        exp = f"one of {sorted(allowed)}" if allowed is not None else "a non-empty label"
        raise AnnotationError(f"{where}: invalid label {lab!r}; expected {exp}")
    return lab


def _check_sep(sep: str) -> None:
    if not isinstance(sep, str) or not sep or any(c.isspace() for c in sep):
        raise ValueError(f"sep must be a non-empty string without whitespace, got {sep!r}")


def _split_lines(seq: Sequence, reverse_lines: bool) -> List[Sequence]:
    """Split ``seq`` into one sequence per line."""
    return [
        Sequence(
            [ln],
            None if seq.labels is None else [seq.labels[k]],
            _make_order([ln], reverse_lines),
            name=f"{seq.name}:{k}",
            meta=dict(seq.meta),
        )
        for k, ln in enumerate(seq.lines)
    ]


def _plain(x: Any) -> Any:
    """Convert arrays and series (NumPy, pandas, polars) to Python objects."""
    if isinstance(x, (str, list, tuple, dict)):
        return x
    for method in ("tolist", "to_list"):
        convert = getattr(x, method, None)
        if callable(convert):
            return convert()
    return x


def _is_missing(x: Any) -> bool:
    """Return whether ``x`` is ``None``, NaN, or a pandas missing value."""
    if x is None:
        return True
    if hasattr(x, "__len__"):
        return False
    try:
        return bool(x != x)
    except TypeError:  # pandas.NA has no truth value
        return True


def _label_text(x: Any, names: Optional[PySequence[str]] = None) -> Optional[str]:
    """Convert one label to text; missing labels become ``None``.

    ``names`` maps integer labels to names, with negative values as missing.
    """
    x = _plain(x)
    if _is_missing(x):
        return None
    if isinstance(x, float) and x.is_integer():  # integer column with missing values
        x = int(x)
    if names is not None and isinstance(x, int):
        if isinstance(x, bool):
            raise AnnotationError(f"label {x} is not a number or a name")
        if x < 0:
            return None
        if x >= len(names):
            raise AnnotationError(f"label {x} is out of range for {len(names)} names")
        return names[x]
    return str(x)


def _parse_labels(
    raw: Any, names: Optional[PySequence[str]] = None
) -> List[Optional[str]]:
    """Flatten labels given as a list, nested lists, a JSON list, or plain text."""
    if isinstance(raw, str):
        try:
            labs = json.loads(raw)
        except json.JSONDecodeError:
            labs = None
        if not isinstance(labs, list):
            return list(raw.split())
    else:
        labs = _plain(raw)
    if not isinstance(labs, (list, tuple)):
        raise AnnotationError(f"labels must be a list or a string, got {labs!r}")
    flat: List[Optional[str]] = []
    for item in map(_plain, labs):
        group = item if isinstance(item, (list, tuple)) else [item]
        flat.extend(_label_text(lab, names) for lab in group)
    return flat


def _table_kind(data: Any) -> Optional[str]:
    """Recognise a table by its interface, without importing any library."""
    if hasattr(data, "columns") and hasattr(data, "iter_rows"):
        return "polars"
    if hasattr(data, "columns") and hasattr(data, "iloc"):
        return "pandas"
    if hasattr(data, "column_names") and hasattr(data, "features"):
        return "huggingface"
    return None


def _table_rows(
    data: Any, label_col: Optional[str]
) -> Tuple[List[Dict[str, Any]], Optional[List[str]]]:
    """Return the rows of a table and its label names, if it declares them."""
    kind = _table_kind(data)
    if kind == "polars":
        return list(data.iter_rows(named=True)), None
    if kind == "pandas":
        return data.to_dict("records"), None
    feature = (data.features or {}).get(label_col)
    while feature is not None and not hasattr(feature, "names"):
        if isinstance(feature, (list, tuple)):
            feature = feature[0] if feature else None
        else:
            feature = getattr(feature, "feature", None)
    return list(data), None if feature is None else list(feature.names)


def _group_rows(
    rows: Iterable[Any],
    where: str,
    text_col: str,
    label_col: Optional[str],
    group_col: str,
    reverse_lines: bool,
    label_set: Optional[Iterable[str]],
    names: Optional[PySequence[str]] = None,
) -> List[Sequence]:
    """Build sequences from rows with one token each, grouped by ``group_col``.

    Groups keep the order of first appearance. A row without a group value
    belongs to the group of the previous row.
    """
    groups: Dict[str, List[Tuple[str, Optional[str]]]] = {}
    group: Optional[str] = None
    for k, row in enumerate(rows):
        at = f"{where}: row {k}"
        if not isinstance(row, dict):
            raise AnnotationError(f"{at}: group_col requires rows with named columns")
        for col in (group_col, text_col):
            if col not in row:
                raise ValueError(f"{at}: column {col!r} not found in {list(row)}")
        value = row[group_col]
        if not _is_missing(value) and value != "":
            group = _label_text(value)
        if group is None:
            raise AnnotationError(f"{at}: missing value in {group_col!r}")
        token = row[text_col]
        if _is_missing(token) or token == "":
            raise AnnotationError(
                f"{at}: missing token in {text_col!r} (pandas.read_csv reads text "
                "such as 'NA' and 'null' as missing unless keep_default_na=False)"
            )
        if "\n" in str(token):
            raise AnnotationError(
                f"{at}: the token contains a line break (in CSV and TSV files, a "
                'quotation mark must be written as """")'
            )
        label = row.get(label_col) if label_col else None
        groups.setdefault(group, []).append(
            (str(token), None if label == "" else _label_text(label, names))
        )
    out: List[Sequence] = []
    for group, pairs in groups.items():
        labelled = any(lab is not None for _, lab in pairs)
        items: List[Any] = list(pairs) if labelled else [tok for tok, _ in pairs]
        seq = as_sequence(items, group, reverse_lines, label_set)
        seq.meta = {group_col: group}
        out.append(seq)
    return out


def _pair_sequences(
    data: Any,
    y: Any,
    reverse_lines: bool,
    label_set: Optional[Iterable[str]],
) -> List[Sequence]:
    """Combine separate lists of token sequences and label sequences."""
    single = (Sequence, str, os.PathLike, dict)
    for value in (data, y):
        if isinstance(value, single) or _table_kind(value) is not None:
            raise TypeError(
                "y requires data as a list of token lists and y as a list of label "
                "lists; use label_col for tables and files"
            )
    xs, ys = list(_plain(data)), list(_plain(y))
    if len(xs) != len(ys):
        raise ValueError(f"{len(xs)} token sequences for {len(ys)} label sequences")
    out: List[Sequence] = []
    for k, (tokens, labels) in enumerate(zip(xs, ys)):
        tokens = _plain(tokens)
        if not isinstance(tokens, (list, tuple)) or not all(
            isinstance(t, str) for t in tokens
        ):
            raise TypeError(f"item {k}: y requires data as lists of string tokens")
        seq = as_sequence(tokens, str(k), reverse_lines, label_set)
        if not _is_missing(labels):
            seq.labels = _align_labels(
                seq.lines,
                _parse_labels(labels),
                f"item {k}",
                label_set,
            )
        out.append(seq)
    return out


def _align_labels(
    lines: List[List[str]],
    flat: List[Optional[str]],
    where: str,
    label_set: Optional[Iterable[str]],
) -> List[List[Optional[str]]]:
    """Arrange flat labels in the layout of ``lines`` and validate them.

    ``None`` is an unknown label and is always allowed.
    """
    n = sum(len(ln) for ln in lines)
    if len(flat) != n:
        raise ValueError(f"{where}: {len(flat)} labels for {n} tokens")
    allowed = _label_tuple(label_set)
    it = iter(flat)
    return [
        [
            None if lab is None else check_label(lab, allowed, where)
            for lab in itertools.islice(it, len(ln))
        ]
        for ln in lines
    ]


def parse_ann_text(
    text: str,
    name: str = "",
    reverse_lines: bool = False,
    label_set: Optional[Iterable[str]] = None,
    require_labels: bool = False,
    sep: str = DEFAULT_SEP,
    annotated: Optional[bool] = None,
) -> Sequence:
    """Read a sequence from text with ``token<sep>LABEL`` pairs or plain tokens.

    Tokens are separated by whitespace. Blank lines are ignored.

    Parameters
    ----------
    text : str
        Text of the sequence, with one or more lines.
    name : str, default ""
        Name of the sequence, used in error messages.
    reverse_lines : bool, default False
        Read the tokens of each line from right to left. ``lines`` keeps the
        original order and ``order`` is reversed.
    label_set : iterable of str, optional
        Allowed labels. By default any label is allowed.
    require_labels : bool, default False
        Raise an error if the text has no labels.
    sep : str, default "::"
        Separator between token and label. The last one in each token counts.
    annotated : bool, optional
        Whether tokens hold labels. ``False`` keeps tokens that contain ``sep``
        unchanged and ``True`` requires a label on every token. By default, text
        is labelled if any token contains ``sep``.

    Returns
    -------
    Sequence

    Raises
    ------
    AnnotationError
        If a token or a label is missing, or a label is not allowed.

    Examples
    --------
    >>> seq = parse_ann_text("the/DET dog/NOUN", sep="/")
    >>> seq.tokens, seq.y
    (['the', 'dog'], ['DET', 'NOUN'])
    """
    _check_sep(sep)
    allowed = _label_tuple(label_set)
    split = [raw.split() for raw in text.splitlines()]
    rows = [(n, r) for n, r in enumerate(split, 1) if r]
    if annotated is None:
        annotated = any(sep in t for _, r in rows for t in r)
    if not annotated and require_labels:
        raise AnnotationError(
            f"{name or '<text>'}: no annotated tokens (expected token{sep}LABEL)"
        )
    lines: List[List[str]] = []
    labels: List[List[Optional[str]]] = []
    for n, toks in rows:
        lt: List[str] = []
        ll: List[Optional[str]] = []
        for t in toks:
            where = f"{name or '<text>'}:{n}: token {t!r}"
            if annotated:
                if sep not in t:
                    raise AnnotationError(f"{where}: missing {sep}LABEL")
                obs, lab = t.rsplit(sep, 1)
                if not obs:
                    raise AnnotationError(f"{where}: missing token before {sep}")
                ll.append(check_label(lab, allowed, where))
            else:
                obs = t
            lt.append(obs)
        lines.append(lt)
        labels.append(ll)
    return Sequence(
        lines,
        labels if annotated else None,
        _make_order(lines, reverse_lines),
        name=name,
    )


def load_ann_file(
    path: PathLike,
    reverse_lines: bool = False,
    per_line: bool = False,
    label_set: Optional[Iterable[str]] = None,
    sep: str = DEFAULT_SEP,
    require_labels: bool = True,
    annotated: Optional[bool] = None,
) -> List[Sequence]:
    """Load a text file.

    Parameters
    ----------
    path : str or os.PathLike
        UTF-8 file with the text that ``parse_ann_text`` reads.
    reverse_lines : bool, default False
        Read the tokens of each line from right to left. ``lines`` keeps the
        original order and ``order`` is reversed.
    per_line : bool, default False
        Return one sequence per line instead of one for the whole file.
    label_set : iterable of str, optional
        Allowed labels. By default any label is allowed.
    sep : str, default "::"
        Separator between token and label. The last one in each token counts.
    require_labels : bool, default True
        Raise an error if the file has no labels.
    annotated : bool, optional
        Whether tokens hold labels. ``False`` keeps tokens that contain ``sep``
        unchanged and ``True`` requires a label on every token. By default, text
        is labelled if any token contains ``sep``.

    Returns
    -------
    list of Sequence
    """
    with _open_text(path) as f:
        seq = parse_ann_text(
            f.read(),
            name=os.path.basename(path),
            reverse_lines=reverse_lines,
            label_set=label_set,
            require_labels=require_labels,
            sep=sep,
            annotated=annotated,
        )
    return _split_lines(seq, reverse_lines) if per_line else [seq]


def load_ann_dir(
    folder: PathLike,
    reverse_lines: bool = False,
    per_line: bool = False,
    label_set: Optional[Iterable[str]] = None,
    meta: Optional[Dict[str, str]] = None,
    sep: str = DEFAULT_SEP,
) -> List[Sequence]:
    """Load all the labelled ``.ann`` files of a directory.

    ``load_data`` also reads directories, with all the supported file types.

    Parameters
    ----------
    folder : str or os.PathLike
        Directory. Files are read in name order, without subdirectories.
    reverse_lines : bool, default False
        Read the tokens of each line from right to left. ``lines`` keeps the
        original order and ``order`` is reversed.
    per_line : bool, default False
        Return one sequence per line instead of one per file.
    label_set : iterable of str, optional
        Allowed labels. By default any label is allowed.
    meta : dict, optional
        Values added to ``meta`` of every sequence.
    sep : str, default "::"
        Separator between token and label. The last one in each token counts.

    Returns
    -------
    list of Sequence
    """
    out: List[Sequence] = []
    label_set = _label_tuple(label_set)
    for fn in sorted(os.listdir(folder)):
        path = os.path.join(folder, fn)
        if fn.lower().endswith(".ann") and not os.path.isdir(path):
            for seq in load_ann_file(path, reverse_lines, per_line, label_set, sep):
                seq.meta.update(meta or {})
                out.append(seq)
    return out


def _csv_rows(reader: "csv.DictReader[str]", path: PathLike) -> Iterator[Dict[str, str]]:
    """Return the rows, after checking that none has more cells than the header."""
    for row in reader:
        extra = row.pop(None, None)  # type: ignore[call-overload]
        if any(extra or ()):
            raise ValueError(
                f"{path}: line {reader.line_num}: more cells than columns; "
                "text that contains the delimiter must be quoted"
            )
        yield row


def load_csv(
    path: PathLike,
    text_col: str = "text",
    label_col: Optional[str] = "labels",
    reverse_lines: bool = False,
    label_set: Optional[Iterable[str]] = None,
    sep: str = DEFAULT_SEP,
    delimiter: str = ",",
    annotated: Optional[bool] = None,
    group_col: Optional[str] = None,
) -> List[Sequence]:
    """Load a CSV file with a header.

    Labels are separated by spaces or written as a JSON list, where ``null`` is an
    unknown label. Rows without a value in ``label_col`` may hold
    ``token<sep>LABEL`` pairs. Other columns are kept in ``meta``, and a column
    ``id`` gives the name.

    Parameters
    ----------
    path : str or os.PathLike
        UTF-8 file.
    text_col : str, default "text"
        Column with the tokens, separated by spaces.
    label_col : str or None, default "labels"
        Column with the labels. It may be absent.
    reverse_lines : bool, default False
        Read the tokens of each line from right to left. ``lines`` keeps the
        original order and ``order`` is reversed.
    label_set : iterable of str, optional
        Allowed labels. By default any label is allowed.
    sep : str, default "::"
        Separator between token and label. The last one in each token counts.
    delimiter : str, default ","
        Character between columns. Text that contains it must be quoted.
    annotated : bool, optional
        Whether tokens hold labels. ``False`` keeps tokens that contain ``sep``
        unchanged and ``True`` requires a label on every token. By default, text
        is labelled if any token contains ``sep``.
    group_col : str, optional
        Column that identifies the sequence when each row holds one token. A blank
        value continues the previous sequence.

    Returns
    -------
    list of Sequence

    Raises
    ------
    ValueError
        If a column is missing, a row has more cells than the header, or the
        number of labels is wrong.
    """
    label_set = _label_tuple(label_set)
    out: List[Sequence] = []
    with _long_csv_fields(), _open_text(path, newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if reader.fieldnames is not None and text_col not in reader.fieldnames:
            raise ValueError(
                f"{path}: column {text_col!r} not found in {list(reader.fieldnames)}"
            )
        rows = _csv_rows(reader, path)
        if group_col is not None:
            return _group_rows(
                rows,
                os.fspath(path),
                text_col,
                label_col,
                group_col,
                reverse_lines,
                label_set,
            )
        for k, row in enumerate(rows):
            raw = (row.get(label_col) or "").strip() if label_col else ""
            seq = parse_ann_text(
                row.get(text_col) or "",
                name=str(row.get("id", k)),
                reverse_lines=reverse_lines,
                label_set=label_set,
                sep=sep,
                annotated=False if raw else annotated,
            )
            if raw:
                seq.labels = _align_labels(
                    seq.lines,
                    _parse_labels(raw),
                    f"{path}: row {k}",
                    label_set,
                )
            seq.meta = {
                key: val
                for key, val in row.items()
                if key not in (text_col, label_col)
            }
            out.append(seq)
    return out


def as_sequence(
    data: Any,
    name: str = "",
    reverse_lines: bool = False,
    label_set: Optional[Iterable[str]] = None,
) -> Sequence:
    """Convert one list or array to a ``Sequence`` with one line.

    Parameters
    ----------
    data : Sequence, list, tuple, ndarray or series
        Tokens, or ``(token, label)`` pairs. A missing label (``None``, NaN) is
        unknown. A ``Sequence`` is returned unchanged.
    name : str, default ""
        Name of the sequence, used in error messages.
    reverse_lines : bool, default False
        Read the tokens of each line from right to left. ``lines`` keeps the
        original order and ``order`` is reversed.
    label_set : iterable of str, optional
        Allowed labels. By default any label is allowed.

    Returns
    -------
    Sequence

    Raises
    ------
    TypeError
        If ``data`` is text or a dict.
    AnnotationError
        If the items are not all tokens or all pairs, or a label is not allowed.

    Notes
    -----
    A list of lists with two strings each is always read as pairs. Use
    ``Sequence`` for two-token lines.
    """
    if isinstance(data, Sequence):
        return data
    where = name or "<data>"
    if isinstance(data, (str, bytes, dict)):
        raise TypeError(
            f"{where}: expected a Sequence, a list of tokens, or a list of "
            f"(token, label) pairs, got {type(data).__name__}; "
            "use parse_ann_text for text"
        )
    items = [_plain(x) for x in _plain(data)]
    labels: Optional[List[List[Optional[str]]]] = None
    if all(isinstance(x, str) for x in items):
        lines = [items] if items else []
    elif all(
        isinstance(x, (list, tuple)) and len(x) == 2 and isinstance(x[0], str)
        for x in items
    ):
        lines = [[x[0] for x in items]]
        flat = [_label_text(x[1]) for x in items]
        labels = _align_labels(lines, flat, where, label_set)
    else:
        raise AnnotationError(
            f"{where}: expected only string tokens or only (token, label) pairs"
        )
    return Sequence(lines, labels, _make_order(lines, reverse_lines), name=name)


def _record_to_sequence(
    rec: Any,
    name: str,
    where: str,
    text_col: str,
    label_col: Optional[str],
    reverse_lines: bool,
    label_set: Optional[Iterable[str]],
    sep: str,
    annotated: Optional[bool],
    names: Optional[PySequence[str]] = None,
) -> Sequence:
    """Convert one record (dict, list, array, or text) to a ``Sequence``."""
    rec = _plain(rec)
    if isinstance(rec, str):
        return parse_ann_text(
            rec, name, reverse_lines, label_set, sep=sep, annotated=annotated
        )
    if not isinstance(rec, dict):
        if not isinstance(rec, (list, tuple)):
            raise AnnotationError(f"{where}: unsupported record {rec!r}")
        seq = as_sequence(rec, where, reverse_lines, label_set)
        seq.name = name
        return seq

    key = "tokens" if text_col == "text" and "tokens" in rec else text_col
    if key not in rec:
        raise ValueError(f"{where}: key {text_col!r} not found in {list(rec)}")
    value = _plain(rec[key])
    raw = _plain(rec.get(label_col)) if label_col else None
    has_labels = not _is_missing(raw) and raw != "" and raw != []
    name = str(rec.get("id", name))
    if isinstance(value, str):
        seq = parse_ann_text(
            value,
            name,
            reverse_lines,
            label_set,
            sep=sep,
            annotated=False if has_labels else annotated,
        )
    elif isinstance(value, (list, tuple)):
        value = [_plain(x) for x in value]
        nested = bool(value) and all(isinstance(x, (list, tuple)) for x in value)
        lines = [list(ln) for ln in (value if nested else [value]) if ln]
        if not all(isinstance(t, str) for ln in lines for t in ln):
            raise AnnotationError(f"{where}: {key!r} must contain only strings")
        seq = Sequence(lines, None, _make_order(lines, reverse_lines), name=name)
    else:
        raise AnnotationError(f"{where}: {key!r} must be a string or a list")
    if has_labels:
        seq.labels = _align_labels(
            seq.lines, _parse_labels(raw, names), where, label_set
        )
    seq.meta = {k: v for k, v in rec.items() if k not in (key, label_col)}
    return seq


def _parse_json(text: str, where: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{where}: invalid JSON ({exc})") from exc


def load_json(
    path: PathLike,
    text_col: str = "text",
    label_col: Optional[str] = "labels",
    reverse_lines: bool = False,
    label_set: Optional[Iterable[str]] = None,
    sep: str = DEFAULT_SEP,
    annotated: Optional[bool] = None,
    group_col: Optional[str] = None,
) -> List[Sequence]:
    """Load a JSON file (one record or a list of records) or a JSON Lines file.

    A record is one of:

    - an object with ``tokens`` (a list, or a list of lines) or ``text``, and
      optional ``labels``;
    - a list of tokens or of ``[token, label]`` pairs;
    - text, with or without ``token<sep>LABEL`` pairs.

    Other keys of an object are kept in ``meta``, and ``id`` gives the name.

    Parameters
    ----------
    path : str or os.PathLike
        UTF-8 file. ``.jsonl`` files hold one record per line.
    text_col : str, default "text"
        Key with the tokens or the text. With the default, ``tokens`` is used
        first.
    label_col : str or None, default "labels"
        Key with the labels. ``null`` in the list is an unknown label.
    reverse_lines : bool, default False
        Read the tokens of each line from right to left. ``lines`` keeps the
        original order and ``order`` is reversed.
    label_set : iterable of str, optional
        Allowed labels. By default any label is allowed.
    sep : str, default "::"
        Separator between token and label. The last one in each token counts.
    annotated : bool, optional
        Whether tokens hold labels. ``False`` keeps tokens that contain ``sep``
        unchanged and ``True`` requires a label on every token. By default, text
        is labelled if any token contains ``sep``.
    group_col : str, optional
        Key that identifies the sequence when each record holds one token.

    Returns
    -------
    list of Sequence
    """
    label_set = _label_tuple(label_set)
    with _open_text(path) as f:
        if os.fspath(path).lower().endswith(".jsonl"):
            records = [
                (n, _parse_json(ln, f"{path}:{n}")) for n, ln in enumerate(f, 1) if ln.strip()
            ]
        else:
            data = _parse_json(f.read(), os.fspath(path))
            records = list(enumerate(data if isinstance(data, list) else [data]))
    if group_col is not None:
        return _group_rows(
            [rec for _, rec in records],
            os.fspath(path),
            text_col,
            label_col,
            group_col,
            reverse_lines,
            label_set,
        )
    return [
        _record_to_sequence(
            rec,
            str(k),
            f"{path}: record {k}",
            text_col,
            label_col,
            reverse_lines,
            label_set,
            sep,
            annotated,
        )
        for k, rec in records
    ]


def load_conll(
    path: PathLike,
    reverse_lines: bool = False,
    label_set: Optional[Iterable[str]] = None,
) -> List[Sequence]:
    """Load CoNLL data: one token per line, with blank lines between sequences.

    ``.conllu`` files use the FORM and UPOS columns, where ``_`` is an unknown
    label. Other files use the first column as the token and the last as the label;
    one column means unlabelled, and ``-DOCSTART-`` lines are ignored.

    Parameters
    ----------
    path : str or os.PathLike
        UTF-8 file. Its extension sets the format.
    reverse_lines : bool, default False
        Read the tokens of each line from right to left. ``lines`` keeps the
        original order and ``order`` is reversed.
    label_set : iterable of str, optional
        Allowed labels. By default any label is allowed.

    Returns
    -------
    list of Sequence
    """
    conllu = os.fspath(path).lower().endswith(".conllu")
    label_set = _label_tuple(label_set)
    out: List[Sequence] = []
    rows: List[Tuple[str, Optional[str]]] = []

    def flush() -> None:
        if not rows:
            return
        name = f"{os.path.basename(path)}:{len(out)}"
        has_labels = any(lab is not None for _, lab in rows)
        if has_labels and not conllu and any(lab is None for _, lab in rows):
            raise AnnotationError(f"{path}: sequence {len(out)}: missing label column")
        items = list(rows) if has_labels else [tok for tok, _ in rows]
        out.append(as_sequence(items, name, reverse_lines, label_set))
        rows.clear()

    with _open_text(path) as f:
        for n, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                flush()
            elif conllu:
                if line.startswith("#"):
                    continue
                cols = line.split("\t")
                if len(cols) < 4:
                    raise AnnotationError(f"{path}:{n}: expected CoNLL-U columns")
                if cols[0].isdigit():  # skip multiword ranges and empty nodes
                    rows.append((cols[1], None if cols[3] == "_" else cols[3]))
            else:
                cols = line.split()
                if cols[0] != "-DOCSTART-":
                    rows.append((cols[0], cols[-1] if len(cols) > 1 else None))
    flush()
    return out


def load_data(
    data: Any,
    y: Any = None,
    *,
    sep: str = DEFAULT_SEP,
    text_col: str = "text",
    label_col: Optional[str] = "labels",
    reverse_lines: bool = False,
    per_line: bool = False,
    label_set: Optional[Iterable[str]] = None,
    annotated: Optional[bool] = None,
    group_col: Optional[str] = None,
) -> List[Sequence]:
    """Load sequences from files, directories, tables, or in-memory data.

    ``fit``, ``update``, and ``predict`` of every model call this function, with
    the same options.

    Parameters
    ----------
    data : path, table, Sequence, dict, or iterable of these or of lists
        One item or several. Each item is:

        - a path to a file (``.ann``, ``.txt``, ``.csv``, ``.tsv``, ``.json``,
          ``.jsonl``, ``.conll``, ``.conllu``) or directory. Strings are always
          paths. Directories are read in name order, without subdirectories, and
          files with other extensions are ignored;
        - a table: pandas or polars ``DataFrame``, or Hugging Face ``Dataset``;
        - a ``Sequence``, returned unchanged;
        - a list or array of tokens or of ``(token, label)`` pairs;
        - a dict with ``tokens`` or ``text``, and optional ``labels``.
    y : iterable of lists, optional
        Labels of each sequence. ``data`` is then a list of token lists.
    sep : str, default "::"
        Separator between token and label. The last one in each token counts.
    text_col : str, default "text"
        Column or key with the tokens or the text. With the default, ``tokens`` is
        used first in tables and JSON.
    label_col : str or None, default "labels"
        Column or key with the labels. Missing labels are unknown. ``None``
        ignores the labels of tables, CSV, TSV, and JSON.
    reverse_lines : bool, default False
        Read the tokens of each line from right to left. ``lines`` keeps the
        original order and ``order`` is reversed.
    per_line : bool, default False
        Return one sequence per line of text. Does not apply to ``Sequence``
        objects.
    label_set : iterable of str, optional
        Allowed labels. By default any label is allowed.
    annotated : bool, optional
        Whether tokens hold labels. ``False`` keeps tokens that contain ``sep``
        unchanged and ``True`` requires a label on every token. By default, text
        is labelled if any token contains ``sep``.
    group_col : str, optional
        Column or key that identifies the sequence when each row holds one token
        (tables, CSV, TSV, JSON). A blank value continues the previous sequence.

    Returns
    -------
    list of Sequence
        For files, ``meta["source"]`` is the path.

    Raises
    ------
    FileNotFoundError
        If a path does not exist.
    TypeError
        If ``data`` is numeric, or ``y`` is given with files or tables.
    ValueError
        If a file type is not supported or its content is not valid. The message
        names the file and the line, row, or record.
    AnnotationError
        If a token or a label is missing, or a label is not allowed. It is a
        subclass of ``ValueError``.

    Examples
    --------
    >>> load_data([[("the", "DET"), ("dog", "NOUN")]])[0].y
    ['DET', 'NOUN']
    >>> load_data([["the", "dog"]], [["DET", "NOUN"]])[0].tokens
    ['the', 'dog']
    """
    _check_sep(sep)
    allowed = _label_tuple(label_set)

    def load_file(path: str) -> List[Sequence]:
        ext = os.path.splitext(path)[1].lower()
        if ext in TEXT_EXTENSIONS:
            return load_ann_file(
                path,
                reverse_lines,
                label_set=allowed,
                sep=sep,
                require_labels=False,
                annotated=annotated,
            )
        if ext in (".csv", ".tsv"):
            return load_csv(
                path,
                text_col,
                label_col,
                reverse_lines,
                allowed,
                sep,
                delimiter="\t" if ext == ".tsv" else ",",
                annotated=annotated,
                group_col=group_col,
            )
        if ext in (".json", ".jsonl"):
            return load_json(
                path,
                text_col,
                label_col,
                reverse_lines,
                allowed,
                sep,
                annotated,
                group_col,
            )
        if ext in (".conll", ".conllu"):
            return load_conll(path, reverse_lines, allowed)
        raise ValueError(
            f"{path}: unsupported file extension {ext!r}; "
            f"expected one of {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    def load_path(path: str) -> List[Sequence]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path!r} does not exist (strings are read as paths; "
                "use parse_ann_text for text)"
            )
        files = [path]
        if os.path.isdir(path):
            files = [
                file
                for file in (os.path.join(path, fn) for fn in sorted(os.listdir(path)))
                if file.lower().endswith(SUPPORTED_EXTENSIONS) and not os.path.isdir(file)
            ]
            if not files:
                raise ValueError(f"{path}: no supported data files found")
        found: List[Sequence] = []
        for file in files:
            for seq in load_file(file):
                seq.meta.setdefault("source", file)
                found.append(seq)
        return found

    def load_rows(
        rows: List[Any], where: str, names: Optional[List[str]] = None, first: int = 0
    ) -> List[Sequence]:
        if group_col is not None:
            return _group_rows(
                rows,
                where,
                text_col,
                label_col,
                group_col,
                reverse_lines,
                allowed,
                names,
            )
        return [
            _record_to_sequence(
                row,
                str(k),
                f"{where} {k}",
                text_col,
                label_col,
                reverse_lines,
                allowed,
                sep,
                annotated,
                names,
            )
            for k, row in enumerate(rows, first)
        ]

    if hasattr(data, "toarray") or getattr(
        getattr(data, "dtype", None), "kind", None
    ) in ("b", "i", "u", "f", "c"):
        raise TypeError("numeric matrices are not supported; tokens must be strings")
    if y is not None:
        return _pair_sequences(data, y, reverse_lines, allowed)

    single = isinstance(data, (Sequence, str, os.PathLike, dict))
    if single or _table_kind(data) is not None:
        items = [data]
    else:
        items = list(_plain(data))
    if group_col is not None and items and all(isinstance(x, dict) for x in items):
        return load_rows(items, "data")

    out: List[Sequence] = []
    for k, item in enumerate(items):
        if isinstance(item, Sequence):
            out.append(item)
            continue
        if isinstance(item, (str, os.PathLike)):
            seqs = load_path(os.fspath(item))
        elif _table_kind(item) is not None:
            rows, names = _table_rows(item, label_col)
            seqs = load_rows(rows, "row", names)
        else:
            seqs = load_rows([item], "item", first=k)
        for seq in seqs:
            out.extend(_split_lines(seq, reverse_lines) if per_line else [seq])
    return out


def natural_predictions(seq: Sequence, pred: PySequence[str]) -> List[str]:
    """Put predictions in left-to-right order, line by line.

    Needed only for sequences loaded with ``reverse_lines=True``.

    Parameters
    ----------
    seq : Sequence
        Sequence given to the model.
    pred : sequence of str
        Labels returned by ``predict_one``, or one item of ``predict``.

    Returns
    -------
    list of str
        Labels in the order of the tokens in ``seq.lines``.

    Raises
    ------
    ValueError
        If the number of labels is not the number of tokens.
    """
    if len(pred) != len(seq):
        raise ValueError(
            f"prediction length ({len(pred)}) does not match sequence length ({len(seq)})"
        )
    values = dict(zip(seq.order, pred))
    return [
        values[(i, j)]
        for i, line in enumerate(seq.lines)
        for j in range(len(line))
    ]
