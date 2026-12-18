"""Feature extraction and sparse feature indexing for sequence labelling."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain, repeat
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
from scipy import sparse

from .io import Sequence

_RE_NUM = re.compile(r"[-+]?\d+([.,]\d+)*")


@lru_cache(maxsize=1 << 16)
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

    def __post_init__(self) -> None:
        self.affixes = tuple(self.affixes)
        if self.window < 0 or any(k < 1 for k in self.affixes):
            raise ValueError("window must be at least 0 and affixes at least 1")
        if isinstance(self.word_tracking, str):
            try:
                re.compile(self.word_tracking)
            except re.error as exc:
                raise ValueError(
                    f"word_tracking is not a valid regular expression: {exc}"
                ) from exc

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


def _token_attributes(tok: str, affixes: Tuple[int, ...]) -> List[str]:
    """Attributes that depend only on the token."""
    f = ["bias", "w=" + tok, "cls=" + token_class(tok)]
    for k in affixes:
        if len(tok) > k:
            f.append(f"pre{k}={tok[:k]}")
            f.append(f"suf{k}={tok[-k:]}")
    if any(c.isdigit() for c in tok):
        f.append("has_digit")
    return f


def _line_attributes(
    lines: List[List[str]], i: int, cfg: FeatureConfig
) -> Tuple[List[str], List[str]]:
    """Attributes shared by all tokens of line ``i``: line bag and cross-line."""
    n_lines = len(lines)
    bag: List[str] = []
    if cfg.line_bag:
        bag = ["line0=" + lines[i][0]]
        bag.extend("inline=" + t for t in sorted(set(lines[i])))
    cross: List[str] = []
    if cfg.cross_line and n_lines > 1:  # constant in single-line sequences
        if i == 0:
            cross.append("first_line")
        if i == n_lines - 1:
            cross.append("last_line")
        before = lines[i - 1] if i > 0 else ["<BOS>"]
        after = lines[i + 1] if i + 1 < n_lines else ["<EOS>"]
        cross.append("prevline0=" + (before[0] if before else "<EMPTY>"))
        cross.append("nextline0=" + (after[0] if after else "<EMPTY>"))
        cross.append(f"lineidx={min(i, 8)}")
        cross.append(f"rlineidx={min(n_lines - 1 - i, 8)}")
    return bag, cross


def sequence_features(
    seq: Sequence,
    cfg: FeatureConfig = FeatureConfig(),
) -> List[List[str]]:
    """Return binary attribute names for every position of ``seq``."""
    lines = seq.lines
    pattern = (cfg.word_tracking or None) if isinstance(cfg.word_tracking, str) else None
    if cfg.identity_only:
        return [["bias", "w=" + tok] for tok in seq.tokens]

    seen = _compute_seen(lines, pattern) if cfg.word_tracking else {}
    sources = _compute_sources(lines, pattern) if cfg.word_tracking else {}
    history = _compute_history(lines, pattern) if cfg.line_flow else []
    line_attrs = [
        _line_attributes(lines, i, cfg) if ln else ([], [])
        for i, ln in enumerate(lines)
    ]
    feats: List[List[str]] = []
    for i, j in seq.order:
        ln = lines[i]
        tok = ln[j]
        line_len = len(ln)
        bag, cross = line_attrs[i]
        f = _token_attributes(tok, cfg.affixes)

        # 1. Position in the line
        pos = f"pos={min(j, 4)}"
        f.extend((
            pos,
            f"rpos={min(line_len - 1 - j, 4)}",
            f"llen={min(line_len, 6)}",
            f"{pos}|cls={token_class(tok)}",
        ))
        if j == 0:
            f.append("BOL")
        if j == line_len - 1:
            f.append("EOL")

        # 2. Local context window and bigrams
        for d in range(1, cfg.window + 1):
            if j >= d:
                near = ln[j - d]
                f.append(f"w-{d}={near}")
                f.append(f"c-{d}={token_class(near)}")
            else:
                f.append(f"w-{d}=<BOL>")
            if j + d < line_len:
                near = ln[j + d]
                f.append(f"w+{d}={near}")
                f.append(f"c+{d}={token_class(near)}")
            else:
                f.append(f"w+{d}=<EOL>")
        f.append("w-1|w=" + (ln[j - 1] if j > 0 else "<BOL>") + "|" + tok)
        f.append("w|w+1=" + tok + "|" + (ln[j + 1] if j + 1 < line_len else "<EOL>"))

        # 3. Line bag and 4. Cross-line context
        if cfg.line_bag:
            f.extend(bag)
            f.append("line0|w=" + ln[0] + "|" + tok)
        f.extend(cross)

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

    def fit(
        self,
        feat_lists: Iterable[List[List[str]]],
        repeats: Optional[Iterable[int]] = None,
    ) -> "FeatureIndex":
        """Replace the index with the attributes of ``feat_lists``."""
        self.attr2id = {}
        return self.extend(feat_lists, repeats)

    def extend(
        self,
        feat_lists: Iterable[List[List[str]]],
        repeats: Optional[Iterable[int]] = None,
    ) -> "FeatureIndex":
        """Add new attributes after the existing ones, which keep their indices.

        ``min_count`` applies to the counts in ``feat_lists`` only. ``repeats``
        gives the number of times that each item of ``feat_lists`` occurs.
        """
        counts: Counter = Counter()
        for fl, n in zip(feat_lists, repeat(1) if repeats is None else repeats):
            if n == 1:
                counts.update(chain.from_iterable(fl))
                continue
            for a, c in Counter(chain.from_iterable(fl)).items():
                counts[a] += n * c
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
        """Return a binary matrix with one row per position; new attributes are ignored."""
        get = self.attr2id.get
        columns: List[int] = []
        ends = [0]
        for pos in feats:
            row = set(map(get, pos))
            row.discard(None)
            columns.extend(sorted(row))
            ends.append(len(columns))
        return sparse.csr_matrix(
            (np.ones(len(columns)), columns, ends),
            shape=(len(feats), len(self.attr2id)),
        )
