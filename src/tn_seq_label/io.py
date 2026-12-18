"""I/O and parsing helpers for annotated token sequences (`.ann` and CSV)."""
from __future__ import annotations

import csv
import json
import os
import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence as PySequence, Tuple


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


def parse_ann_text(
    text: str,
    name: str = "",
    reverse_lines: bool = False,
    label_set: Optional[Iterable[str]] = None,
    require_labels: bool = False,
) -> Sequence:
    """Parse lines of ``token::LABEL`` pairs (or plain unlabelled tokens)."""
    allowed = None if label_set is None else tuple(label_set)
    rows = [raw.strip().split() for raw in text.splitlines()]
    rows = [(n, r) for n, r in enumerate(rows, 1) if r]
    annotated = any("::" in t for _, r in rows for t in r)
    if not annotated and require_labels:
        raise AnnotationError(
            f"{name or '<text>'}: no annotated tokens (expected token::LABEL)"
        )
    lines: List[List[str]] = []
    labels: List[List[Optional[str]]] = []
    for n, toks in rows:
        lt: List[str] = []
        ll: List[Optional[str]] = []
        for t in toks:
            where = f"{name or '<text>'}:{n}: token {t!r}"
            if annotated:
                if "::" not in t:
                    raise AnnotationError(f"{where}: missing ::LABEL")
                obs, lab = t.rsplit("::", 1)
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
    path: str,
    reverse_lines: bool = False,
    per_line: bool = False,
    label_set: Optional[Iterable[str]] = None,
) -> List[Sequence]:
    """Load one ``.ann`` file as a single sequence or one sequence per line."""
    with open(path, encoding="utf-8", errors="replace") as f:
        seq = parse_ann_text(
            f.read(),
            name=os.path.basename(path),
            reverse_lines=reverse_lines,
            label_set=label_set,
            require_labels=True,
        )
    if not per_line:
        return [seq]
    assert seq.labels is not None
    return [
        Sequence(
            [ln],
            [lb],
            _make_order([ln], reverse_lines),
            name=f"{seq.name}:{k}",
        )
        for k, (ln, lb) in enumerate(zip(seq.lines, seq.labels))
    ]


def load_ann_dir(
    folder: str,
    reverse_lines: bool = False,
    per_line: bool = False,
    label_set: Optional[Iterable[str]] = None,
    meta: Optional[Dict[str, str]] = None,
) -> List[Sequence]:
    """Load all ``*.ann`` files in ``folder`` in sorted filename order."""
    out: List[Sequence] = []
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(".ann"):
            for seq in load_ann_file(
                os.path.join(folder, fn), reverse_lines, per_line, label_set
            ):
                seq.meta.update(meta or {})
                out.append(seq)
    return out


def load_csv(
    path: str,
    code_col: str = "text",
    label_col: Optional[str] = "labels",
    reverse_lines: bool = False,
    label_set: Optional[Iterable[str]] = None,
) -> List[Sequence]:
    """Load a CSV containing a token sequence column and optional labels column."""
    csv.field_size_limit(1 << 30)
    out: List[Sequence] = []
    with open(path, newline="", encoding="utf-8") as f:
        for k, row in enumerate(csv.DictReader(f)):
            code = row.get(code_col) or ""
            seq = parse_ann_text(
                code,
                name=str(row.get("id", k)),
                reverse_lines=reverse_lines,
                label_set=label_set,
            )
            raw = (row.get(label_col) or "").strip() if label_col else ""
            if raw:
                try:
                    labs = json.loads(raw)
                    flat = [
                        lab
                        for ln in labs
                        for lab in (ln if isinstance(ln, list) else [ln])
                    ]
                except (json.JSONDecodeError, TypeError):
                    flat = raw.split()
                n = sum(len(ln) for ln in seq.lines)
                if len(flat) != n:
                    raise ValueError(f"row {k}: {len(flat)} labels for {n} tokens")
                it = iter(flat)
                where = f"{path}: row {k}"
                seq.labels = [
                    [check_label(next(it), label_set, where) for _ in ln]
                    for ln in seq.lines
                ]
            seq.meta = {
                key: val
                for key, val in row.items()
                if key not in (code_col, label_col)
            }
            out.append(seq)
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
