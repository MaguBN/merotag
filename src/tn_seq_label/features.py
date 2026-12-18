"""Feature extraction and sparse feature indexing for sequence labelling."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy import sparse

from .io import Sequence

_RE_VAR_IDX = re.compile(r"^var\d+_\w+$")
_RE_VAR = re.compile(r"^var\d*$")
_RE_FUNC = re.compile(r"^function_name\d+$")
_RE_CLASS = re.compile(r"^class_name\d+$")
_RE_NUM = re.compile(r"^-?\d+(\.\d+)?$")


def token_class(tok: str) -> str:
    """Return a normalised token shape/class label."""
    if _RE_VAR_IDX.match(tok):
        return "VAR_IDX"
    if _RE_VAR.match(tok):
        return "VAR"
    if _RE_FUNC.match(tok):
        return "FUNC"
    if _RE_CLASS.match(tok):
        return "CLASS"
    if _RE_NUM.match(tok):
        return "NUM"
    if tok.isupper():
        return "UPPER"
    if tok.startswith("spec_"):
        return "SPEC"
    return "WORD"


def _var_id(tok: str) -> Optional[str]:
    """Extract base variable identifier (e.g. ``var3_1`` -> ``var3``), or ``None``."""
    m = re.match(r"^(var\d+)", tok)
    return m.group(1) if m else None


@dataclass
class FeatureConfig:
    """Configurable feature groups for ``sequence_features``.

    ``var_tracking`` and ``dataflow`` describe source code whose variables are
    named ``var``, ``var1``, ``var2``, and so on. They are off by default.
    """

    window: int = 2
    affixes: Tuple[int, ...] = (2, 3)
    line_bag: bool = True
    cross_line: bool = True
    var_tracking: bool = False
    dataflow: bool = False
    identity_only: bool = False

    def to_dict(self) -> Dict:
        d = dict(self.__dict__)
        d["affixes"] = list(self.affixes)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "FeatureConfig":
        d = dict(d)
        d["affixes"] = tuple(d.get("affixes", (2, 3)))
        return cls(**d)


def _compute_var_tracking(
    lines: List[List[str]],
) -> Dict[Tuple[int, int], Tuple[bool, str, frozenset]]:
    """Input-only reaching-definitions summary per ``(line, col)`` for variables."""
    seen_info: Dict[Tuple[int, int], Tuple[bool, str, frozenset]] = {}
    last_rhs: Dict[str, str] = {}
    closure: Dict[str, frozenset] = {}
    seen = set()
    for i, ln in enumerate(lines):
        for j, tok in enumerate(ln):
            vid = _var_id(tok)
            if vid is not None:
                seen_info[(i, j)] = (
                    vid in seen,
                    last_rhs.get(vid, "NONE"),
                    closure.get(vid, frozenset()),
                )
        for tok in ln:
            vid = _var_id(tok)
            if vid is not None:
                seen.add(vid)
        if len(ln) > 1:
            lhs = _var_id(ln[0])
            if lhs is not None:
                rhs = [t for t in ln[1:] if token_class(t) not in ("VAR", "VAR_IDX")]
                last_rhs[lhs] = rhs[0] if rhs else "VARONLY"
                cl = set(rhs)
                for t in ln[1:]:
                    v = _var_id(t)
                    if v is not None:
                        cl |= closure.get(v, frozenset())
                closure[lhs] = frozenset(cl)
    return seen_info


def _compute_history(lines: List[List[str]]) -> List[frozenset]:
    """Non-variable tokens observed on earlier lines."""
    history: List[frozenset] = []
    acc: set = set()
    for ln in lines:
        history.append(frozenset(acc))
        acc |= {t for t in ln if token_class(t) not in ("VAR", "VAR_IDX")}
    return history


def sequence_features(
    seq: Sequence,
    cfg: FeatureConfig = FeatureConfig(),
) -> List[List[str]]:
    """Return binary attribute names for every position of ``seq``."""
    lines = seq.lines
    n_lines = len(lines)
    seen_info = (
        _compute_var_tracking(lines)
        if (cfg.var_tracking and not cfg.identity_only)
        else {}
    )
    history = (
        _compute_history(lines)
        if (cfg.dataflow and not cfg.identity_only)
        else []
    )

    feats: List[List[str]] = []
    for i, j in seq.order:
        ln = lines[i]
        tok = ln[j]
        cls = token_class(tok)
        f = ["bias", "w=" + tok]
        if cfg.identity_only:
            feats.append(f)
            continue

        # 1. Token shape and within-line position
        f.append("cls=" + cls)
        for k in cfg.affixes:
            if len(tok) > k:
                f.append(f"pre{k}=" + tok[:k])
                f.append(f"suf{k}=" + tok[-k:])
        if any(c.isdigit() for c in tok):
            f.append("has_digit")
        line_len = len(ln)
        f.extend([
            f"pos={min(j, 4)}",
            f"rpos={min(line_len - 1 - j, 4)}",
            f"llen={min(line_len, 6)}",
            f"pos={min(j, 4)}|cls={cls}",
        ])
        if j == 0:
            f.append("BOL")
        if j == line_len - 1:
            f.append("EOL")

        # 2. Local context window and bigrams
        for d in range(1, cfg.window + 1):
            for sgn, name in ((-1, "-"), (1, "+")):
                jj = j + sgn * d
                if 0 <= jj < line_len:
                    f.append(f"w{name}{d}=" + ln[jj])
                    f.append(f"c{name}{d}=" + token_class(ln[jj]))
                else:
                    f.append(f"w{name}{d}=" + ("<BOL>" if sgn < 0 else "<EOL>"))
        f.append("w-1|w=" + (ln[j - 1] if j > 0 else "<BOL>") + "|" + tok)
        f.append("w|w+1=" + tok + "|" + (ln[j + 1] if j + 1 < line_len else "<EOL>"))

        # 3. Line bag
        if cfg.line_bag:
            f.append("line0=" + ln[0])
            f.extend("inline=" + t for t in sorted(set(ln)))
            f.append("line0|w=" + ln[0] + "|" + tok)

        # 4. Cross-line context
        if cfg.cross_line:
            if i == 0:
                f.append("first_line")
            if i == n_lines - 1:
                f.append("last_line")
            f.append("prevline0=" + (lines[i - 1][0] if i > 0 else "<BOS>"))
            f.append("nextline0=" + (lines[i + 1][0] if i + 1 < n_lines else "<EOS>"))
            f.append(f"lineidx={min(i, 8)}")
            f.append(f"rlineidx={min(n_lines - 1 - i, 8)}")

        # 5. Variable tracking (reaching definitions)
        if cfg.var_tracking:
            if (i, j) in seen_info:
                seen_flag, rhs, cl = seen_info[(i, j)]
                f.append("var_seen=" + str(seen_flag))
                f.append("var_rhs=" + rhs)
                f.extend("var_def=" + t for t in sorted(cl))
            elif cls == "VAR":
                f.append("var_noid")

        # 6. Dataflow role and prior-line history
        if cfg.dataflow:
            is_assign = line_len > 1 and token_class(ln[0]) in ("VAR", "VAR_IDX")
            role = ("LHS" if j == 0 else "RHS") if is_assign else "STMT"
            f.append("role=" + role)
            f.append("role|w=" + role + "|" + tok)
            if role == "LHS":
                f.extend("lhs_from=" + t for t in sorted(set(ln[1:])))
                f.append(f"lhs_nrhs={min(line_len - 1, 4)}")
            elif role == "RHS":
                gov = [
                    t for t in ln[1:j] if token_class(t) not in ("VAR", "VAR_IDX")
                ]
                f.append("rhs_gov=" + (gov[-1] if gov else "<NONE>"))
            f.extend("hist=" + t for t in sorted(history[i]))
            f.extend(f"hist|{role}=" + t for t in sorted(history[i]))

        feats.append(f)
    return feats


class FeatureIndex:
    """Maps attribute strings to sparse matrix column indices (frozen after ``fit``)."""

    def __init__(self, min_count: int = 1):
        self.min_count = min_count
        self.attr2id: Dict[str, int] = {}

    def fit(self, feat_lists: Iterable[List[List[str]]]) -> "FeatureIndex":
        counts: Dict[str, int] = {}
        for fl in feat_lists:
            for pos in fl:
                for a in pos:
                    counts[a] = counts.get(a, 0) + 1
        attrs = sorted(a for a, c in counts.items() if c >= self.min_count)
        self.attr2id = {a: k for k, a in enumerate(attrs)}
        return self

    def __len__(self) -> int:
        return len(self.attr2id)

    def transform(self, feats: List[List[str]]) -> sparse.csr_matrix:
        rows: List[int] = []
        cols: List[int] = []
        for t, pos in enumerate(feats):
            for a in set(pos):
                k = self.attr2id.get(a)
                if k is not None:
                    rows.append(t)
                    cols.append(k)
        data = np.ones(len(rows), dtype=np.float64)
        return sparse.csr_matrix(
            (data, (rows, cols)),
            shape=(len(feats), len(self.attr2id)),
        )
