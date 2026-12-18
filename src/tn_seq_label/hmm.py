"""Supervised first-order Hidden Markov Model (HMM) with add-alpha smoothing."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from .io import DEFAULT_SEP, Sequence, as_sequence, load_data


@dataclass
class HMMConfig:
    """Hyperparameters for supervised HMM."""

    alpha: float = 1.0

    def to_dict(self) -> Dict:
        return {"alpha": self.alpha}

    @classmethod
    def from_dict(cls, d: Dict) -> "HMMConfig":
        return cls(alpha=float(d.get("alpha", 1.0)))


class HMM:
    """Supervised 1st-order HMM with add-alpha smoothing and Viterbi decoding."""

    def __init__(self, alpha: float = 1.0, config: Optional[HMMConfig] = None):
        if config is not None:
            alpha = config.alpha
        self.alpha = float(alpha)
        self.labels: List[str] = []
        self.start: Optional[np.ndarray] = None
        self.trans: Optional[np.ndarray] = None
        self.emit: Optional[Dict[str, Counter]] = None
        self.den: Optional[List[float]] = None
        self.unk: Optional[List[float]] = None
        self._emissions: Dict[str, np.ndarray] = {}

    @property
    def config(self) -> HMMConfig:
        return HMMConfig(alpha=self.alpha)

    def fit(
        self,
        data: Any,
        y: Any = None,
        *,
        sep: str = DEFAULT_SEP,
        **load_options: Any,
    ) -> "HMM":
        """Estimate log start, transition, and emission parameters from sequences.

        Tokens with an unknown label, and the transitions next to them, are not
        counted.

        ``data``, ``y``, and ``load_options`` are passed to ``load_data``.
        """
        seqs = load_data(data, y, sep=sep, **load_options)
        a_smooth = self.alpha
        start: Counter = Counter()
        trans: Dict[str, Counter] = defaultdict(Counter)
        emit: Dict[str, Counter] = defaultdict(Counter)
        cnt: Counter = Counter()
        vocab = set()

        for s in seqs:
            if len(s) == 0 or s.y is None:
                continue
            ys = s.y
            if ys[0] is not None:
                start[ys[0]] += 1
            prev = None
            for obs, st in zip(s.tokens, ys):
                if st is not None:
                    cnt[st] += 1
                    emit[st][obs] += 1
                    vocab.add(obs)
                    if prev is not None:
                        trans[prev][st] += 1
                prev = st

        if not cnt:
            raise ValueError("no labelled tokens in training data")

        self.labels = sorted(cnt)
        labels = self.labels
        vocab_size = len(vocab) + 1  # +1 slot reserved for unseen (OOV) tokens
        total_start = sum(start.values())

        self.start = np.log([
            (start[a] + a_smooth) / (total_start + a_smooth * len(labels))
            for a in labels
        ])
        self.trans = np.log([
            [
                (trans[a][b] + a_smooth) / (sum(trans[a].values()) + a_smooth * len(labels))
                for b in labels
            ]
            for a in labels
        ])
        self.emit = emit
        self.den = [cnt[a] + a_smooth * vocab_size for a in labels]
        self.unk = [math.log(a_smooth / self.den[k]) for k in range(len(labels))]
        self._emissions = {}
        return self

    def _emission(self, obs: str) -> np.ndarray:
        """Return the log emission score of ``obs`` per label, cached for known tokens."""
        row = self._emissions.get(obs)
        if row is None:
            counts = [self.emit[a].get(obs, 0) for a in self.labels]
            if not any(counts):
                return np.array(self.unk)
            row = np.array([
                math.log((c + self.alpha) / den) for c, den in zip(counts, self.den)
            ])
            self._emissions[obs] = row
        return row

    def predict_one(self, seq: Union[Sequence, List[Any]]) -> List[str]:
        """Decode the best labels for a ``Sequence`` or list of tokens (Viterbi)."""
        seq = as_sequence(seq)
        if len(seq) == 0:
            return []
        if self.start is None or self.trans is None or self.emit is None or self.den is None:
            raise RuntimeError("model must be fitted before prediction")

        labels = self.labels
        em = np.array([self._emission(obs) for obs in seq.tokens])
        delta = self.start + em[0]
        back = []
        for t in range(1, len(em)):
            cand = delta[:, None] + self.trans
            b = cand.argmax(axis=0)
            back.append(b)
            delta = cand[b, np.arange(len(labels))] + em[t]

        k = int(np.argmax(delta))
        path = [k]
        for b in reversed(back):
            k = int(b[k])
            path.append(k)
        return [labels[idx] for idx in path[::-1]]

    def predict(
        self, data: Any, *, sep: str = DEFAULT_SEP, **load_options: Any
    ) -> List[List[str]]:
        """Decode label sequences for any input accepted by ``load_data``."""
        seqs = load_data(data, sep=sep, **load_options)
        return [self.predict_one(s) for s in seqs]

    def to_dict(self) -> Dict:
        """Serialise model parameters and hyperparameters to a JSON-safe dict."""
        if self.start is None or self.trans is None or self.emit is None or self.den is None or self.unk is None:
            raise RuntimeError("model must be fitted before serialisation")
        return {
            "schema": "supervised_hmm_counts_v1",
            "labels": self.labels,
            "alpha": self.alpha,
            "start_log": self.start.tolist(),
            "trans_log": self.trans.tolist(),
            "emit_counts": {k: dict(v) for k, v in self.emit.items()},
            "den": list(self.den),
            "unk_log": list(self.unk),
        }

    def save(self, path: Union[str, Path]) -> None:
        """Save model to a JSON file."""
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "HMM":
        """Load a saved HMM JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(alpha=float(data.get("alpha", 1.0)))
        model.labels = list(data["labels"])
        model.start = np.array(data["start_log"], dtype=float)
        model.trans = np.array(data["trans_log"], dtype=float)
        model.emit = defaultdict(
            Counter,
            {k: Counter(v) for k, v in data["emit_counts"].items()},
        )
        model.den = list(data["den"])
        model.unk = list(data["unk_log"])
        return model
