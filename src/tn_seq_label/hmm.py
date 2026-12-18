"""Supervised first-order Hidden Markov Model (HMM) with add-alpha smoothing."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from .io import DEFAULT_SEP, Sequence, as_sequence, load_data
from .kernels import resolve_backend, viterbi
from .persistence import load_state, save_state, state_to_json

_FORMAT = "tn-seq-label-hmm/1"


def _copy_counts(counts: Dict[str, Counter]) -> Dict[str, Counter]:
    return defaultdict(Counter, {k: Counter(c) for k, c in counts.items()})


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
    """Supervised 1st-order HMM with add-alpha smoothing and Viterbi decoding.

    ``backend`` is ``"auto"`` (C if compiled), ``"c"`` or ``"python"``. The
    attribute ``backend`` holds the one in use. It is not saved with the model.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        config: Optional[HMMConfig] = None,
        backend: str = "auto",
    ):
        if config is not None:
            alpha = config.alpha
        self.alpha = float(alpha)
        self.backend = resolve_backend(backend)
        self.labels: List[str] = []
        self.start_counts: Optional[Counter] = None
        self.trans_counts: Optional[Dict[str, Counter]] = None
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

        ``data``, ``y``, and ``load_options`` are passed to ``load_data``. If
        training fails, the model is unchanged.
        """
        seqs = load_data(data, y, sep=sep, **load_options)
        return self._count(seqs, Counter(), defaultdict(Counter), defaultdict(Counter))

    def update(
        self,
        data: Any,
        y: Any = None,
        *,
        sep: str = DEFAULT_SEP,
        **load_options: Any,
    ) -> "HMM":
        """Continue training: add the counts of new data to the fitted model.

        The result is the same as fitting on the old and new data together. If
        training fails, the model is unchanged.
        """
        if self.start_counts is None or self.trans_counts is None or self.emit is None:
            raise RuntimeError("model must be fitted before it is updated")
        seqs = load_data(data, y, sep=sep, **load_options)
        return self._count(
            seqs,
            Counter(self.start_counts),
            _copy_counts(self.trans_counts),
            _copy_counts(self.emit),
        )

    def _count(
        self,
        seqs: List[Sequence],
        start: Counter,
        trans: Dict[str, Counter],
        emit: Dict[str, Counter],
    ) -> "HMM":
        """Add the counts of ``seqs`` and estimate the parameters."""
        labelled = False
        for s in seqs:
            if len(s) == 0 or s.y is None:
                continue
            ys = s.y
            if ys[0] is not None:
                start[ys[0]] += 1
            prev = None
            for obs, st in zip(s.tokens, ys):
                if st is not None:
                    labelled = True
                    emit[st][obs] += 1
                    if prev is not None:
                        trans[prev][st] += 1
                prev = st
        if not labelled:
            raise ValueError("no labelled tokens in training data")
        self._estimate(start, trans, emit)
        return self

    def _estimate(
        self, start: Counter, trans: Dict[str, Counter], emit: Dict[str, Counter]
    ) -> None:
        """Compute smoothed log-probabilities and store them with the counts."""
        a_smooth = self.alpha
        if not a_smooth > 0:
            raise ValueError(f"alpha must be positive, got {a_smooth}")
        cnt = {a: sum(c.values()) for a, c in emit.items() if c}
        labels = sorted(cnt)
        vocab_size = len(set().union(*emit.values())) + 1  # +1 for unseen tokens
        total_start = sum(start.values())

        log_start = np.log([
            (start[a] + a_smooth) / (total_start + a_smooth * len(labels))
            for a in labels
        ])
        log_trans = np.log([
            [
                (trans[a][b] + a_smooth) / (sum(trans[a].values()) + a_smooth * len(labels))
                for b in labels
            ]
            for a in labels
        ])
        den = [cnt[a] + a_smooth * vocab_size for a in labels]
        unk = [math.log(a_smooth / d) for d in den]

        self.start_counts, self.trans_counts, self.emit = start, trans, emit
        self.labels = labels
        self.start, self.trans = log_start, log_trans
        self.den, self.unk = den, unk
        self._emissions = {}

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
        end = np.zeros(len(labels))
        path, _ = viterbi(em, self.trans, self.start, end, backend=self.backend)
        return [labels[k] for k in path]

    def predict(
        self, data: Any, *, sep: str = DEFAULT_SEP, **load_options: Any
    ) -> List[List[str]]:
        """Decode label sequences for any input accepted by ``load_data``."""
        seqs = load_data(data, sep=sep, **load_options)
        return [self.predict_one(s) for s in seqs]

    def _state(self) -> Dict[str, Any]:
        """Return the counts that define the model; emissions are sparse."""
        if self.start_counts is None or self.trans_counts is None or self.emit is None:
            raise RuntimeError("model must be fitted before serialisation")
        labels = self.labels
        vocabulary = sorted(set().union(*self.emit.values()))
        token_id = {tok: k for k, tok in enumerate(vocabulary)}
        emissions = np.array(
            [
                (token_id[tok], k, c)
                for k, a in enumerate(labels)
                for tok, c in sorted(self.emit[a].items())
            ],
            dtype=np.int64,
        )
        return {
            "format": _FORMAT,
            "labels": labels,
            "config": self.config.to_dict(),
            "vocabulary": vocabulary,
            "start_counts": np.array(
                [self.start_counts[a] for a in labels], dtype=np.int64
            ),
            "transition_counts": np.array(
                [[self.trans_counts[a][b] for b in labels] for a in labels],
                dtype=np.int64,
            ),
            "emission_tokens": emissions[:, 0],
            "emission_labels": emissions[:, 1],
            "emission_counts": emissions[:, 2],
        }

    def to_dict(self) -> Dict:
        """Serialise model parameters and hyperparameters to a JSON-safe dict."""
        return state_to_json(self._state())

    def save(self, path: Union[str, Path]) -> None:
        """Save to ``.json``, ``.npz``, or ``.safetensors``, chosen by extension."""
        save_state(path, self._state())

    @classmethod
    def load(cls, path: Union[str, Path], *, backend: str = "auto") -> "HMM":
        """Load a model written by ``save``."""
        d = load_state(path, _FORMAT)
        model = cls(config=HMMConfig.from_dict(d["config"]), backend=backend)
        labels, vocabulary = d["labels"], d["vocabulary"]
        start = np.asarray(d["start_counts"]).tolist()
        trans = np.asarray(d["transition_counts"]).tolist()
        columns = ("emission_tokens", "emission_labels", "emission_counts")
        trans_counts = defaultdict(
            Counter, {a: Counter(dict(zip(labels, row))) for a, row in zip(labels, trans)}
        )
        emit: Dict[str, Counter] = defaultdict(Counter)
        for tok, lab, count in zip(*(np.asarray(d[c]).tolist() for c in columns)):
            emit[labels[lab]][vocabulary[tok]] = count
        model._estimate(Counter(dict(zip(labels, start))), trans_counts, emit)
        return model
