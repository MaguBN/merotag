"""Feature extraction and sparse feature indexing for sequence labelling."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
from scipy import sparse

from .io import Sequence

_RE_NUM = re.compile(r"[-+]?\d+([.,]\d+)*")


def token_class(tok: str) -> str:
    """Return the general shape of a token.

    ``NUM`` (``42``, ``1,000.5``), ``PUNCT`` (no letters or digits), ``UPPER``
    (``NATO``), ``TITLE`` (``Lisbon``, ``I``), ``MIXED`` (``iPhone``), or ``WORD``.
    """
    if _RE_NUM.fullmatch(tok):
        return "NUM"
    if not any(c.isalnum() for c in tok):
        return "PUNCT"
    if len(tok) > 1 and tok.isupper():
        return "UPPER"
    if tok[0].isupper():
        return "TITLE"
    if any(c.isupper() for c in tok):
        return "MIXED"
    return "WORD"


def _tracked_id(tok: str, pattern: Optional[str]) -> Optional[str]:
    """Return the part of ``tok`` matched by ``pattern`` at its start, or ``None``.

    With the pattern ``var\\d+``, ``var3_1`` gives ``var3``.
    """
    m = re.match(pattern, tok) if pattern is not None else None
    return (m.group(0) or None) if m else None


@dataclass
class FeatureConfig:
    """Configurable feature groups for ``sequence_features``.

    ``word_tracking`` marks words that occur earlier in the sequence, and
    ``line_flow`` adds the words of earlier lines. Both are off by default.

    ``word_tracking`` is ``True`` for all words, or a regular expression matched
    at the start of each token. Use an expression for words that name something
    defined in the sequence, such as variables in source code (``var\\d+``). Only
    these words are then tracked, with the words they were defined from, and
    ``line_flow`` adds the role of each token in lines that start with one.
    """

    window: int = 2
    affixes: Tuple[int, ...] = (2, 3)
    line_bag: bool = True
    cross_line: bool = True
    word_tracking: Union[bool, str] = False
    line_flow: bool = False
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


def _compute_seen(lines: List[List[str]], pattern: Optional[str]) -> Dict:
    """Whether the word at each ``(line, col)`` occurs earlier in the sequence.

    With a pattern, only tracked words are included.
    """
    out: Dict[Tuple[int, int], bool] = {}
    seen = set()
    for i, ln in enumerate(lines):
        for j, tok in enumerate(ln):
            word = tok if pattern is None else _tracked_id(tok, pattern)
            if word is not None:
                out[(i, j)] = word in seen
                seen.add(word)
    return out


def _compute_sources(
    lines: List[List[str]], pattern: Optional[str]
) -> Dict[Tuple[int, int], Tuple[str, frozenset]]:
    """Sources of each tracked word, taken from earlier lines that start with it.

    The value is the first untracked word of the last such line, and all
    untracked words that reach it directly or through other tracked words.
    """
    out: Dict[Tuple[int, int], Tuple[str, frozenset]] = {}
    source: Dict[str, str] = {}
    closure: Dict[str, frozenset] = {}
    for i, ln in enumerate(lines):
        ids = [_tracked_id(tok, pattern) for tok in ln]
        for j, word in enumerate(ids):
            if word is not None:
                out[(i, j)] = (
                    source.get(word, "<NONE>"),
                    closure.get(word, frozenset()),
                )
        if len(ln) > 1 and ids[0] is not None:
            words = [t for t, w in zip(ln[1:], ids[1:]) if w is None]
            reached = set(words)
            for w in ids[1:]:
                if w is not None:
                    reached |= closure.get(w, frozenset())
            source[ids[0]] = words[0] if words else "<TRACKED>"
            closure[ids[0]] = frozenset(reached)
    return out


def _compute_history(
    lines: List[List[str]], pattern: Optional[str]
) -> List[frozenset]:
    """Untracked words observed on earlier lines."""
    history: List[frozenset] = []
    acc: set = set()
    for ln in lines:
        history.append(frozenset(acc))
        acc |= {t for t in ln if _tracked_id(t, pattern) is None}
    return history


def sequence_features(
    seq: Sequence,
    cfg: FeatureConfig = FeatureConfig(),
) -> List[List[str]]:
    """Return binary attribute names for every position of ``seq``."""
    lines = seq.lines
    n_lines = len(lines)
    pattern = (cfg.word_tracking or None) if isinstance(cfg.word_tracking, str) else None
    tracking = cfg.word_tracking and not cfg.identity_only
    seen = _compute_seen(lines, pattern) if tracking else {}
    sources = _compute_sources(lines, pattern) if tracking else {}
    history = (
        _compute_history(lines, pattern)
        if cfg.line_flow and not cfg.identity_only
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

        # 4. Cross-line context (constant in single-line sequences)
        if cfg.cross_line and n_lines > 1:
            if i == 0:
                f.append("first_line")
            if i == n_lines - 1:
                f.append("last_line")
            f.append("prevline0=" + (lines[i - 1][0] if i > 0 else "<BOS>"))
            f.append("nextline0=" + (lines[i + 1][0] if i + 1 < n_lines else "<EOS>"))
            f.append(f"lineidx={min(i, 8)}")
            f.append(f"rlineidx={min(n_lines - 1 - i, 8)}")

        # 5. Repeated words and sources of tracked words
        if (i, j) in seen:
            f.append("word_seen=" + str(seen[(i, j)]))
        if (i, j) in sources:
            src, reached = sources[(i, j)]
            f.append("word_src=" + src)
            f.extend("word_from=" + t for t in sorted(reached))

        # 6. Words from earlier lines and role within the line
        if cfg.line_flow:
            f.extend("hist=" + t for t in sorted(history[i]))
            if pattern is not None:
                has_head = line_len > 1 and _tracked_id(ln[0], pattern) is not None
                role = ("HEAD" if j == 0 else "BODY") if has_head else "OTHER"
                f.append("role=" + role)
                f.append("role|w=" + role + "|" + tok)
                if role == "HEAD":
                    f.extend("head_from=" + t for t in sorted(set(ln[1:])))
                    f.append(f"head_nbody={min(line_len - 1, 4)}")
                elif role == "BODY":
                    gov = [t for t in ln[1:j] if _tracked_id(t, pattern) is None]
                    f.append("body_gov=" + (gov[-1] if gov else "<NONE>"))
                f.extend(f"hist|{role}=" + t for t in sorted(history[i]))

        feats.append(f)
    return feats


def resize(array: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Copy ``array`` into a larger array filled with zeros."""
    out = np.zeros(shape)
    out[tuple(slice(n) for n in array.shape)] = array
    return out


class FeatureIndex:
    """Maps attribute strings to sparse matrix column indices (frozen for prediction)."""

    def __init__(self, min_count: int = 1):
        self.min_count = min_count
        self.attr2id: Dict[str, int] = {}

    def fit(self, feat_lists: Iterable[List[List[str]]]) -> "FeatureIndex":
        self.attr2id = {}
        return self.extend(feat_lists)

    def extend(self, feat_lists: Iterable[List[List[str]]]) -> "FeatureIndex":
        """Add new attributes after the existing ones, which keep their indices.

        ``min_count`` applies to the counts in ``feat_lists`` only.
        """
        counts: Dict[str, int] = {}
        for fl in feat_lists:
            for pos in fl:
                for a in pos:
                    counts[a] = counts.get(a, 0) + 1
        new = sorted(
            a for a, c in counts.items() if c >= self.min_count and a not in self.attr2id
        )
        for a in new:
            self.attr2id[a] = len(self.attr2id)
        return self

    def copy(self) -> "FeatureIndex":
        """Return an independent copy."""
        index = FeatureIndex(self.min_count)
        index.attr2id = dict(self.attr2id)
        return index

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
