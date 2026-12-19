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
from .persistence import open_state, save_state, state_to_json

_FORMAT = "tn-seq-label-hmm/1"


def _copy_counts(counts: Dict[str, Counter]) -> Dict[str, Counter]:
    return defaultdict(Counter, {k: Counter(c) for k, c in counts.items()})


def _check_alpha(alpha: float) -> None:
    if not 0 < alpha < math.inf:
        raise ValueError(f"alpha must be positive, got {alpha}")


@dataclass
class HMMConfig:
    """Hyperparameters of ``HMM``.

    Attributes
    ----------
    alpha : float, default 1.0
        Value added to every count (add-alpha smoothing). Must be positive.
    """

    alpha: float = 1.0

    def to_dict(self) -> Dict:
        """Return the values as a JSON-safe dict."""
        return {"alpha": self.alpha}

    @classmethod
    def from_dict(cls, d: Dict) -> "HMMConfig":
        """Create the object from ``to_dict``; missing keys take the defaults."""
        return cls(alpha=float(d.get("alpha", 1.0)))


class HMM:
    """Supervised 1st-order HMM with add-alpha smoothing and Viterbi decoding.

    Parameters
    ----------
    alpha : float, default 1.0
        Value added to every count, so that nothing has a probability of zero.
        Must be positive. Smaller values stay closer to the training counts, and
        larger ones make all probabilities more alike. With many rare tokens, as in
        natural language, values such as 0.1 are often better than the default.
    config : HMMConfig, optional
        Hyperparameters in one object. It replaces the arguments above.
    backend : {"auto", "c", "python"}, default "auto"
        Code for prediction. ``"auto"`` uses C if it is compiled.
        It is not saved with the model.

    Attributes
    ----------
    labels : list of str
        Labels in sorted order. It is the order of the rows and columns below.
    start_counts : Counter or None
        Number of sequences that start with each label.
    trans_counts : dict of str to Counter or None
        ``trans_counts[a][b]`` is the number of times that label ``b`` follows ``a``.
    emit : dict of str to Counter or None
        ``emit[a][token]`` is the number of times that ``token`` has label ``a``.
    start : ndarray of shape (n_labels,) or None
        Smoothed log-probability of each first label.
    trans : ndarray of shape (n_labels, n_labels) or None
        Smoothed log-probability of each label (column) after another (row).
    den : list of float or None
        Smoothed number of tokens of each label, the divisor of its emissions.
    unk : list of float or None
        Log-probability of a token that is not in the training data, per label.
    alpha : float
        As given.
    backend : str
        Backend in use, ``"c"`` or ``"python"``.
    config : HMMConfig
        Hyperparameters, without ``backend``. Read-only.

    Counts and arrays are ``None`` until the model is fitted.

    Raises
    ------
    ValueError
        If ``alpha`` is not positive.

    Examples
    --------
    >>> model = HMM().fit([[("the", "DET"), ("dog", "NOUN")]])
    >>> model.predict_one(["the", "dog"])
    ['DET', 'NOUN']
    """

    def __init__(
        self,
        alpha: float = 1.0,
        config: Optional[HMMConfig] = None,
        backend: str = "auto",
    ):
        if config is not None:
            alpha = config.alpha
        _check_alpha(alpha)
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
        """Train on labelled sequences. Replaces any previous training.

        Tokens with an unknown label, and the transitions next to them, are not
        counted. If training fails, the model is unchanged.

        Parameters
        ----------
        data, y, sep, **load_options
            Training data and how to read it, as in ``load_data``.

        Returns
        -------
        HMM
            The same object.

        Raises
        ------
        ValueError
            If no token has a label.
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

        Takes the same parameters as ``fit``. Raises ``RuntimeError`` if the model
        is not fitted.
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
        _check_alpha(a_smooth)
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
            assert self.emit is not None and self.den is not None
            counts = [self.emit[a].get(obs, 0) for a in self.labels]
            if not any(counts):
                return np.array(self.unk)
            row = np.array([
                math.log((c + self.alpha) / den) for c, den in zip(counts, self.den)
            ])
            self._emissions[obs] = row
        return row

    def predict_one(self, seq: Union[Sequence, List[Any]]) -> List[str]:
        """Return the best labels of one sequence (Viterbi).

        Parameters
        ----------
        seq : Sequence or list
            A ``Sequence``, a list of tokens, or a list of ``(token, label)`` pairs.

        Returns
        -------
        list of str
            One label per token, or an empty list for an empty sequence.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        seq = as_sequence(seq)
        if self.start is None or self.trans is None or self.emit is None or self.den is None:
            raise RuntimeError("model must be fitted before prediction")
        if len(seq) == 0:
            return []

        labels = self.labels
        em = np.array([self._emission(obs) for obs in seq.tokens])
        end = np.zeros(len(labels))
        path, _ = viterbi(em, self.trans, self.start, end, backend=self.backend)
        return [labels[k] for k in path]

    def predict(
        self, data: Any, *, sep: str = DEFAULT_SEP, **load_options: Any
    ) -> List[List[str]]:
        """Return the best labels of every sequence.

        Parameters
        ----------
        data, sep, **load_options
            Any input accepted by ``load_data``. Labels in ``data`` are ignored.

        Returns
        -------
        list of list of str
            One list per sequence, in traversal order (``Sequence.order``). Use
            ``natural_predictions`` if the data was loaded with ``reverse_lines``.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        if self.start is None:
            raise RuntimeError("model must be fitted before prediction")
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
        """Return the content of the ``.json`` model file as a dict."""
        return state_to_json(self._state())

    def save(self, path: Union[str, Path]) -> None:
        """Save the model.

        Parameters
        ----------
        path : str or os.PathLike
            Output file. The extension sets the format: ``.json``, ``.npz``, or
            ``.safetensors``.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If the extension is not supported.
        """
        save_state(path, self._state())

    @classmethod
    def load(cls, path: Union[str, Path], *, backend: str = "auto") -> "HMM":
        """Load a model written by ``save``.

        Parameters
        ----------
        path : str or os.PathLike
            File written by ``save``. Its extension sets the format.
        backend : {"auto", "c", "python"}, default "auto"
            As in the constructor.

        Raises
        ------
        ValueError
            If the file does not hold a valid model of this class.
        """
        backend = resolve_backend(backend)
        with open_state(path, _FORMAT) as file:
            model = cls(config=HMMConfig.from_dict(file.options("config")), backend=backend)
            labels, vocabulary = file.labels(), file.names("vocabulary")
            n, size = len(labels), len(labels) * len(vocabulary)
            start = file.integers("start_counts", (n,)).tolist()
            trans = file.integers("transition_counts", (n, n)).tolist()
            tokens = file.integers("emission_tokens", (size,), len(vocabulary)).tolist()
            ids = file.integers("emission_labels", (size,), n).tolist()
            counts = file.integers("emission_counts", (size,)).tolist()
            emit: Dict[str, Counter] = defaultdict(Counter)
            for tok, lab, count in zip(tokens, ids, counts):
                emit[labels[lab]][vocabulary[tok]] = count
            if len(start) != n or not (
                len(tokens) == len(ids) == len(counts) == sum(map(len, emit.values()))
            ):
                raise ValueError("the counts have different sizes or repeated values")
            if sorted(emit) != labels:
                raise ValueError("labels must be sorted and have at least one token")
            trans_counts = defaultdict(
                Counter,
                {a: Counter(dict(zip(labels, row))) for a, row in zip(labels, trans)},
            )
            model._estimate(Counter(dict(zip(labels, start))), trans_counts, emit)
        return model
