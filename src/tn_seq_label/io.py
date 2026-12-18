"""Loading and parsing of token sequences from text, CSV/TSV, JSON, and CoNLL data."""
from __future__ import annotations

import csv
import json
import os
import warnings
from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    Iterable,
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


class AnnotationError(ValueError):
    """Raised when an annotated token is malformed or has an invalid label."""


@dataclass
class Sequence:
    """One labelled or unlabelled sequence of tokens grouped by line.

    ``lines`` preserves the original left-to-right line layout.
    ``order`` lists ``(line_idx, col_idx)`` positions in traversal order so
    models that reverse tokens per line still share the same line structure.
    """

    lines: List[List[str]]
    labels: Optional[List[List[Optional[str]]]] = None
    order: List[Tuple[int, int]] = field(default_factory=list)
    name: str = ""
    meta: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.order:
            self.order = [
                (i, j) for i, ln in enumerate(self.lines) for j in range(len(ln))
            ]

    @property
    def tokens(self) -> List[str]:
        return [self.lines[i][j] for i, j in self.order]

    @property
    def y(self) -> Optional[List[Optional[str]]]:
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


def check_label(
    lab: Optional[str],
    label_set: Optional[Iterable[str]],
    where: str,
) -> str:
    """Validate one label (strips legacy trailing '?' with a warning)."""
    if lab is not None and len(lab) > 1 and lab.endswith("?"):
        warnings.warn(
            f"{where}: legacy trailing '?' in label {lab!r} stripped",
            stacklevel=3,
        )
        lab = lab[:-1]
    allowed = None if label_set is None else set(label_set)
    if not lab or "?" in lab or (allowed is not None and lab not in allowed):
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


def _parse_labels(raw: Any) -> List[Optional[str]]:
    """Flatten labels given as a list, nested lists, a JSON list, or plain text."""
    if isinstance(raw, str):
        try:
            labs = json.loads(raw)
        except json.JSONDecodeError:
            labs = None
        if not isinstance(labs, list):
            return list(raw.split())
    else:
        labs = raw
    if not isinstance(labs, (list, tuple)):
        raise AnnotationError(f"labels must be a list or a string, got {labs!r}")
    flat = [
        lab for ln in labs for lab in (ln if isinstance(ln, (list, tuple)) else [ln])
    ]
    return [None if lab is None else str(lab) for lab in flat]


def _align_labels(
    lines: List[List[str]],
    flat: List[Optional[str]],
    where: str,
    label_set: Optional[Iterable[str]],
    allow_unknown: bool = False,
) -> List[List[Optional[str]]]:
    """Arrange flat labels in the layout of ``lines`` and validate them."""
    n = sum(len(ln) for ln in lines)
    if len(flat) != n:
        raise ValueError(f"{where}: {len(flat)} labels for {n} tokens")
    allowed = None if label_set is None else tuple(label_set)
    it = iter(flat)
    out: List[List[Optional[str]]] = []
    for ln in lines:
        row: List[Optional[str]] = []
        for _ in ln:
            lab = next(it)
            if lab is None and allow_unknown:
                row.append(None)
            else:
                row.append(check_label(lab, allowed, where))
        out.append(row)
    return out


def parse_ann_text(
    text: str,
    name: str = "",
    reverse_lines: bool = False,
    label_set: Optional[Iterable[str]] = None,
    require_labels: bool = False,
    sep: str = DEFAULT_SEP,
    annotated: Optional[bool] = None,
) -> Sequence:
    """Parse lines of ``token<sep>LABEL`` pairs (or plain unlabelled tokens).

    The label follows the last ``sep`` in each token. ``annotated=None`` treats
    the text as labelled if any token contains ``sep``; ``False`` keeps every
    token unchanged and ``True`` requires a label on every token.
    """
    _check_sep(sep)
    allowed = None if label_set is None else tuple(label_set)
    rows = [raw.strip().split() for raw in text.splitlines()]
    rows = [(n, r) for n, r in enumerate(rows, 1) if r]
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
    """Load one text file as a single sequence or one sequence per line."""
    with open(path, encoding="utf-8-sig", errors="replace") as f:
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
    """Load all ``*.ann`` files in ``folder`` in sorted filename order."""
    out: List[Sequence] = []
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(".ann"):
            for seq in load_ann_file(
                os.path.join(folder, fn), reverse_lines, per_line, label_set, sep
            ):
                seq.meta.update(meta or {})
                out.append(seq)
    return out


def load_csv(
    path: PathLike,
    code_col: str = "text",
    label_col: Optional[str] = "labels",
    reverse_lines: bool = False,
    label_set: Optional[Iterable[str]] = None,
    sep: str = DEFAULT_SEP,
    delimiter: str = ",",
    annotated: Optional[bool] = None,
) -> List[Sequence]:
    """Load a CSV with a token sequence column and an optional labels column.

    Rows with a value in ``label_col`` keep their tokens unchanged; other rows
    may hold ``token<sep>LABEL`` pairs.
    """
    csv.field_size_limit(1 << 30)
    out: List[Sequence] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if reader.fieldnames is not None and code_col not in reader.fieldnames:
            raise ValueError(
                f"{path}: column {code_col!r} not found in {list(reader.fieldnames)}"
            )
        for k, row in enumerate(reader):
            raw = (row.get(label_col) or "").strip() if label_col else ""
            seq = parse_ann_text(
                row.get(code_col) or "",
                name=str(row.get("id", k)),
                reverse_lines=reverse_lines,
                label_set=label_set,
                sep=sep,
                annotated=False if raw else annotated,
            )
            if raw:
                seq.labels = _align_labels(
                    seq.lines, _parse_labels(raw), f"{path}: row {k}", label_set
                )
            seq.meta = {
                key: val
                for key, val in row.items()
                if key not in (code_col, label_col)
            }
            out.append(seq)
    return out


def as_sequence(
    data: Any,
    name: str = "",
    reverse_lines: bool = False,
    label_set: Optional[Iterable[str]] = None,
) -> Sequence:
    """Convert a list of tokens or ``(token, label)`` pairs to a ``Sequence``.

    ``Sequence`` objects are returned unchanged. A ``None`` label is unknown.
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
    items = list(data)
    labels: Optional[List[List[Optional[str]]]] = None
    if all(isinstance(x, str) for x in items):
        lines = [items] if items else []
    elif all(
        isinstance(x, (list, tuple)) and len(x) == 2 and isinstance(x[0], str)
        for x in items
    ):
        lines = [[x[0] for x in items]]
        flat = [None if x[1] is None else str(x[1]) for x in items]
        labels = _align_labels(lines, flat, where, label_set, allow_unknown=True)
    else:
        raise AnnotationError(
            f"{where}: expected only tokens or only (token, label) pairs"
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
) -> Sequence:
    """Convert one JSON-style record (object, list, or text) to a ``Sequence``."""
    if isinstance(rec, str):
        return parse_ann_text(
            rec, name, reverse_lines, label_set, sep=sep, annotated=annotated
        )
    if not isinstance(rec, dict):
        if not isinstance(rec, (list, tuple)):
            raise AnnotationError(f"{where}: unsupported record {rec!r}")
        return as_sequence(rec, name or where, reverse_lines, label_set)

    key = "tokens" if text_col == "text" and "tokens" in rec else text_col
    if key not in rec:
        raise ValueError(f"{where}: key {text_col!r} not found in {list(rec)}")
    value = rec[key]
    raw = rec.get(label_col) if label_col else None
    has_labels = raw is not None and raw != "" and raw != []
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
        nested = bool(value) and all(isinstance(x, (list, tuple)) for x in value)
        lines = [list(ln) for ln in (value if nested else [value]) if ln]
        if not all(isinstance(t, str) for ln in lines for t in ln):
            raise AnnotationError(f"{where}: {key!r} must contain only strings")
        seq = Sequence(lines, None, _make_order(lines, reverse_lines), name=name)
    else:
        raise AnnotationError(f"{where}: {key!r} must be a string or a list")
    if has_labels:
        seq.labels = _align_labels(
            seq.lines, _parse_labels(raw), where, label_set, allow_unknown=True
        )
    seq.meta = {k: v for k, v in rec.items() if k not in (key, label_col)}
    return seq


def load_json(
    path: PathLike,
    text_col: str = "text",
    label_col: Optional[str] = "labels",
    reverse_lines: bool = False,
    label_set: Optional[Iterable[str]] = None,
    sep: str = DEFAULT_SEP,
    annotated: Optional[bool] = None,
) -> List[Sequence]:
    """Load a JSON file (one record or a list of records) or a JSON Lines file.

    A record is an object with ``tokens`` or ``text`` and optional ``labels``, a
    list of tokens or ``[token, label]`` pairs, or ``token<sep>LABEL`` text.
    """
    with open(path, encoding="utf-8-sig") as f:
        if os.fspath(path).lower().endswith(".jsonl"):
            records = [(n, json.loads(ln)) for n, ln in enumerate(f, 1) if ln.strip()]
        else:
            data = json.load(f)
            records = list(enumerate(data if isinstance(data, list) else [data]))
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

    ``.conllu`` files use the FORM and UPOS columns. Other files use the first
    column as the token and the last as the label; one column means unlabelled.
    """
    conllu = os.fspath(path).lower().endswith(".conllu")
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

    with open(path, encoding="utf-8-sig") as f:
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
    sep: str = DEFAULT_SEP,
    text_col: str = "text",
    label_col: Optional[str] = "labels",
    reverse_lines: bool = False,
    per_line: bool = False,
    label_set: Optional[Iterable[str]] = None,
    annotated: Optional[bool] = None,
) -> List[Sequence]:
    """Load sequences from files, directories, or in-memory data.

    ``data`` is one item or an iterable of items. Each item is a path to a file
    or directory, a ``Sequence``, a list of tokens, a list of ``(token, label)``
    pairs, or a dict with ``tokens`` or ``text`` and optional ``labels``.
    Strings are always paths. Directories are read in sorted filename order,
    without subdirectories, and files with other extensions are ignored.

    ``text_col`` and ``label_col`` name the CSV/TSV columns and JSON keys.
    ``per_line`` returns one sequence per line of text. ``Sequence`` objects are
    returned unchanged.
    """
    _check_sep(sep)
    allowed = None if label_set is None else tuple(label_set)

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
            )
        if ext in (".json", ".jsonl"):
            return load_json(
                path, text_col, label_col, reverse_lines, allowed, sep, annotated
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
                os.path.join(path, fn)
                for fn in sorted(os.listdir(path))
                if fn.lower().endswith(SUPPORTED_EXTENSIONS)
            ]
            if not files:
                raise ValueError(f"{path}: no supported data files found")
        found: List[Sequence] = []
        for file in files:
            for seq in load_file(file):
                seq.meta.setdefault("source", file)
                found.append(seq)
        return found

    items = [data] if isinstance(data, (Sequence, str, os.PathLike, dict)) else data
    out: List[Sequence] = []
    for k, item in enumerate(items):
        if isinstance(item, Sequence):
            out.append(item)
            continue
        if isinstance(item, (str, os.PathLike)):
            seqs = load_path(os.fspath(item))
        else:
            seqs = [
                _record_to_sequence(
                    item,
                    str(k),
                    f"item {k}",
                    text_col,
                    label_col,
                    reverse_lines,
                    allowed,
                    sep,
                    annotated,
                )
            ]
        for seq in seqs:
            out.extend(_split_lines(seq, reverse_lines) if per_line else [seq])
    return out


def natural_predictions(seq: Sequence, pred: PySequence[str]) -> List[str]:
    """Map predictions aligned with ``seq.order`` back to left-to-right line order."""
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
