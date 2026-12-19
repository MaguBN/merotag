"""Supervised Maximum Entropy Markov Model (MEMM) with LogisticRegression + Viterbi."""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from .features import FeatureConfig, FeatureIndex, resize, sequence_features
from .io import DEFAULT_SEP, Sequence, as_sequence, load_data
from .kernels import resolve_backend, viterbi
from .persistence import open_state, save_state, state_to_json

_FORMAT = "tn-seq-label-memm/1"

# Solvers that train one multinomial model for all labels
_SOLVERS = ("lbfgs", "newton-cg", "sag", "saga")


def _regularisation(C: float) -> Dict[str, float]:
    """Return the ``LogisticRegression`` argument equivalent to ``C``.

    scikit-learn 1.10 replaced ``C`` with ``alpha = 1 / C``.
    """
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return {"alpha": 1.0 / C}
    return {"C": C}


@dataclass
class MEMMConfig:
    """Hyperparameters of ``MEMM``, described there.

    Attributes
    ----------
    C : float, default 1.0
    max_iter : int, default 300
    class_weight : {"balanced", None}, default "balanced"
    solver : str, default "lbfgs"
    prob_floor : float, default 1e-6
    min_count : int, default 1
    features : FeatureConfig
    """

    C: float = 1.0
    max_iter: int = 300
    class_weight: Optional[str] = "balanced"
    solver: str = "lbfgs"
    prob_floor: float = 1e-6
    min_count: int = 1
    features: FeatureConfig = field(default_factory=FeatureConfig)

    def to_dict(self) -> Dict:
        """Return the values as a JSON-safe dict."""
        return {
            "C": self.C,
            "max_iter": self.max_iter,
            "class_weight": self.class_weight,
            "solver": self.solver,
            "prob_floor": self.prob_floor,
            "min_count": self.min_count,
            "features": self.features.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "MEMMConfig":
        """Create the object from ``to_dict``; missing keys take the defaults."""
        return cls(
            C=float(d.get("C", 1.0)),
            max_iter=int(d.get("max_iter", 300)),
            class_weight=d.get("class_weight", "balanced"),
            solver=str(d.get("solver", "lbfgs")),
            prob_floor=float(d.get("prob_floor", 1e-6)),
            min_count=int(d.get("min_count", 1)),
            features=FeatureConfig.from_dict(d.get("features", {})),
        )


class MEMM:
    """Supervised 1st-order MEMM (token features + previous label, Viterbi decoding).

    Parameters
    ----------
    C : float, default 1.0
        Inverse of the L2 penalty. Must be positive. Smaller values give smaller
        weights and a simpler model, and keep ``update`` closer to the previous
        one. Larger values follow the training data more closely.
    max_iter : int, default 300
        Maximum number of training iterations, at least 1. ``fit`` gives a
        ``ConvergenceWarning`` if it is reached.
    class_weight : {"balanced", None}, default "balanced"
        ``"balanced"`` gives rare labels more weight, so that each label has the
        same total weight. ``None`` gives every token the same weight.
    solver : {"lbfgs", "newton-cg", "sag", "saga"}, default "lbfgs"
        Solver of ``sklearn.linear_model.LogisticRegression`` used by ``fit``. All
        look for the same weights, in different times.
    prob_floor : float, default 1e-6
        Lowest probability of a label in prediction, from 0 to 1. It keeps one
        unlikely step from ruling out a whole sequence. It is not used in training.
    min_count : int, default 1
        Features that occur fewer times in the training data are ignored. Larger
        values give a smaller and faster model that knows fewer rare words.
    features : FeatureConfig, optional
        Token features. Default ``FeatureConfig()``.
    config : MEMMConfig, optional
        Hyperparameters in one object. It replaces the arguments above.
    backend : {"auto", "c", "python"}, default "auto"
        Code for prediction. ``"auto"`` uses C if it is compiled.
        It is not saved with the model.

    Attributes
    ----------
    labels : list of str
        Labels, in the order of the columns of ``W``, ``P``, and ``b``. ``fit``
        sorts them and ``update`` adds new ones at the end.
    index : FeatureIndex
        Features, in the order of the rows of ``W``.
    W : ndarray of shape (n_features, n_labels) or None
        Weight of each token feature for each label.
    P : ndarray of shape (n_labels + 1, n_labels) or None
        Weight of each previous label (row) for each label (column). The last row
        is the start of the sequence.
    b : ndarray of shape (n_labels,) or None
        Constant term of each label.
    cfg : FeatureConfig
        Token features in use.
    C, max_iter, class_weight, solver, prob_floor, min_count
        As given.
    backend : str
        Backend in use, ``"c"`` or ``"python"``.
    config : MEMMConfig
        Hyperparameters, without ``backend``. Read-only.

    Arrays are ``None`` until the model is fitted.

    Raises
    ------
    ValueError
        If an option is not valid.

    Examples
    --------
    >>> model = MEMM().fit([[("the", "DET"), ("dog", "NOUN")]])
    >>> model.predict_one(["the", "dog"])
    ['DET', 'NOUN']
    """

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 300,
        class_weight: Optional[str] = "balanced",
        solver: str = "lbfgs",
        prob_floor: float = 1e-6,
        min_count: int = 1,
        features: Optional[FeatureConfig] = None,
        config: Optional[MEMMConfig] = None,
        backend: str = "auto",
    ):
        if config is not None:
            C = config.C
            max_iter = config.max_iter
            class_weight = config.class_weight
            solver = config.solver
            prob_floor = config.prob_floor
            min_count = config.min_count
            features = config.features
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.class_weight = class_weight
        self.solver = solver
        self.prob_floor = float(prob_floor)
        self.min_count = int(min_count)
        self.cfg = features or FeatureConfig()
        self.backend = resolve_backend(backend)
        self.labels: List[str] = []
        self.index = FeatureIndex(self.min_count)
        self.W: Optional[np.ndarray] = None  # (attributes, labels)
        self.P: Optional[np.ndarray] = None  # (previous labels + start, labels)
        self.b: Optional[np.ndarray] = None  # (labels,)
        self._check_options()

    def _check_options(self) -> None:
        """Check the values that can be changed between calls."""
        if not self.C > 0:
            raise ValueError(f"C must be positive, got {self.C}")
        if not self.max_iter >= 1:
            raise ValueError(f"max_iter must be at least 1, got {self.max_iter}")
        if self.solver not in _SOLVERS:
            raise ValueError(f"solver must be one of {_SOLVERS}, got {self.solver!r}")
        if self.class_weight not in (None, "balanced"):
            raise ValueError(
                f"class_weight must be 'balanced' or None, got {self.class_weight!r}"
            )
        if not 0 <= self.prob_floor <= 1:
            raise ValueError(
                f"prob_floor must be between 0 and 1, got {self.prob_floor}"
            )

    @property
    def config(self) -> MEMMConfig:
        return MEMMConfig(
            C=self.C,
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            solver=self.solver,
            prob_floor=self.prob_floor,
            min_count=self.min_count,
            features=self.cfg,
        )

    def fit(
        self,
        data: Any,
        y: Any = None,
        *,
        sep: str = DEFAULT_SEP,
        **load_options: Any,
    ) -> "MEMM":
        """Train on labelled sequences. Replaces any previous training.

        Tokens with an unknown label are skipped. A token that follows one is
        trained without a previous label. If training fails, the model is
        unchanged.

        Parameters
        ----------
        data, y, sep, **load_options
            Training data and how to read it, as in ``load_data``.

        Returns
        -------
        MEMM
            The same object.

        Raises
        ------
        ValueError
            If no token has a label.
        """
        self._check_options()
        seqs = self._labelled(load_data(data, y, sep=sep, **load_options))
        labels = sorted({lab for s in seqs for lab in s.y or [] if lab is not None})
        feats, previous, targets = self._examples(seqs, labels)
        index = FeatureIndex(self.min_count).fit([feats])
        X = sparse.hstack([index.transform(feats), previous]).tocsr()
        classifier = LogisticRegression(
            **_regularisation(self.C),
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            solver=self.solver,
            random_state=0,  # sag and saga read the examples in random order
        )
        if len(labels) == 1:  # nothing to learn, and scikit-learn needs two labels
            coef, intercept = np.zeros((1, X.shape[1])), np.zeros(1)
        else:
            classifier.fit(X, targets)
            coef, intercept = classifier.coef_, classifier.intercept_
        if len(labels) == 2:  # scikit-learn stores only the second label
            coef = np.vstack([np.zeros_like(coef), coef])
            intercept = np.array([0.0, intercept[0]])

        self.labels = labels
        self.index = index
        self.W = coef[:, : len(index)].T.copy()
        self.P = coef[:, len(index) :].T.copy()
        self.b = np.array(intercept, dtype=float)
        return self

    def update(
        self,
        data: Any,
        y: Any = None,
        *,
        sep: str = DEFAULT_SEP,
        **load_options: Any,
    ) -> "MEMM":
        """Continue training the fitted model on new data, with L-BFGS-B.

        The L2 penalty applies to the change from the current parameters, so a
        smaller ``C`` keeps the model closer to them. New labels and attributes
        are added. If training fails, the model is unchanged.

        ``min_count`` applies to the new data only, and ``solver`` is not used.
        Takes the same parameters as ``fit``. Raises ``RuntimeError`` if the model
        is not fitted.
        """
        if self.W is None or self.P is None or self.b is None:
            raise RuntimeError("model must be fitted before it is updated")
        self._check_options()
        seqs = self._labelled(load_data(data, y, sep=sep, **load_options))
        n_old = len(self.labels)
        found = sorted({lab for s in seqs for lab in s.y or [] if lab is not None})
        labels = self.labels + [lab for lab in found if lab not in self.labels]
        feats, previous, targets = self._examples(seqs, labels)
        index = self.index.copy().extend([feats])
        X = sparse.hstack([index.transform(feats), previous]).tocsr()

        n_attrs, n_labels = len(index), len(labels)
        P = resize(self.P[:n_old], (n_labels + 1, n_labels))
        P[n_labels, :n_old] = self.P[n_old]  # the start of sequence stays last
        center = np.vstack([resize(self.W, (n_attrs, n_labels)), P])
        center = np.vstack([center, resize(self.b, (n_labels,))]).ravel()
        result = minimize(
            self._objective,
            center,
            args=(X, np.array(targets), center, n_labels),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        coef = result.x.reshape(-1, n_labels)
        self.labels = labels
        self.index = index
        self.W = coef[:n_attrs].copy()
        self.P = coef[n_attrs:-1].copy()
        self.b = coef[-1].copy()
        return self

    @staticmethod
    def _labelled(seqs: List[Sequence]) -> List[Sequence]:
        seqs = [s for s in seqs if any(lab is not None for lab in s.y or [])]
        if not seqs:
            raise ValueError("no labelled tokens in training data")
        return seqs

    def _examples(
        self, seqs: List[Sequence], labels: List[str]
    ) -> Tuple[List[List[str]], sparse.csr_matrix, List[int]]:
        """Return token features, one-hot previous labels, and target labels."""
        lab2id = {lab: k for k, lab in enumerate(labels)}
        start = len(labels)
        feats: List[List[str]] = []
        targets: List[int] = []
        prev_rows: List[int] = []
        prev_cols: List[int] = []
        for s in seqs:
            prev: Optional[int] = start
            for attrs, lab in zip(sequence_features(s, self.cfg), s.y or []):
                if lab is None:
                    prev = None
                    continue
                if prev is not None:
                    prev_rows.append(len(targets))
                    prev_cols.append(prev)
                feats.append(attrs)
                prev = lab2id[lab]
                targets.append(prev)
        previous = sparse.csr_matrix(
            (np.ones(len(prev_rows)), (prev_rows, prev_cols)),
            shape=(len(targets), start + 1),
        )
        return feats, previous, targets

    def _objective(self, theta, X, targets, center, n_labels):
        """Weighted NLL + L2 penalty on the distance from ``center``, and gradient."""
        coef = theta.reshape(-1, n_labels)
        scores = np.asarray(X @ coef[:-1]) + coef[-1]
        scores -= scores.max(axis=1, keepdims=True)
        scores -= np.log(np.exp(scores).sum(axis=1, keepdims=True))
        rows = np.arange(len(targets))
        weights = np.ones(len(targets))
        if self.class_weight == "balanced":
            counts = np.bincount(targets, minlength=n_labels)
            weights = len(targets) / (np.count_nonzero(counts) * counts[targets])
        error = np.exp(scores)
        error[rows, targets] -= 1.0
        error *= weights[:, None]
        shift = theta - center
        value = -float(weights @ scores[rows, targets])
        value += 0.5 / self.C * float(shift @ shift)
        grad = np.vstack([np.asarray(X.T @ error), error.sum(axis=0)]).ravel()
        return value, grad + shift / self.C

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
        if self.W is None or self.P is None or self.b is None:
            raise RuntimeError("model must be fitted before prediction")
        if len(seq) == 0:
            return []

        n_labels = len(self.labels)
        X = self.index.transform(sequence_features(seq, self.cfg))
        base = np.asarray(X @ self.W) + self.b
        path, _ = viterbi(
            base,
            self.P[:n_labels],
            self.P[n_labels],
            np.zeros(n_labels),
            math.log(self.prob_floor) if self.prob_floor > 0 else -math.inf,
            self.backend,
        )
        return [self.labels[k] for k in path]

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
        if self.W is None:
            raise RuntimeError("model must be fitted before prediction")
        seqs = load_data(data, sep=sep, **load_options)
        return [self.predict_one(s) for s in seqs]

    def _state(self) -> Dict[str, Any]:
        """Return the parameters: attributes W, previous labels P, and intercept b."""
        if self.W is None or self.P is None or self.b is None:
            raise RuntimeError("model must be fitted before serialisation")
        return {
            "format": _FORMAT,
            "labels": self.labels,
            "attributes": sorted(self.index.attr2id, key=self.index.attr2id.__getitem__),
            "W": self.W,
            "P": self.P,
            "b": self.b,
            "config": self.config.to_dict(),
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
    def load(cls, path: Union[str, Path], *, backend: str = "auto") -> "MEMM":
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
            model = cls(config=MEMMConfig.from_dict(file.options("config")), backend=backend)
            model.labels = file.labels()
            model.index.attr2id = {a: k for k, a in enumerate(file.names("attributes"))}
            n_labels = len(model.labels)
            model.W = file.weights("W", (len(model.index), n_labels))
            model.P = file.weights("P", (n_labels + 1, n_labels))
            model.b = file.weights("b", (n_labels,))
        return model
