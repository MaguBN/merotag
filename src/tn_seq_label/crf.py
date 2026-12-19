"""First-order linear-chain Conditional Random Field (CRF)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence as PySequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize

from .features import FeatureConfig, FeatureIndex, resize, sequence_features
from .io import DEFAULT_SEP, Sequence, as_sequence, load_data
from .kernels import (
    forward_backward,
    forward_backward_batch,
    resolve_backend,
    viterbi,
)
from .persistence import open_state, save_state, state_to_json

_FORMAT = "tn-seq-label-crf/1"


@dataclass
class CRFConfig:
    """Hyperparameters of ``LinearChainCRF``, described there.

    Attributes
    ----------
    c2 : float, default 1.0
    max_iter : int, default 300
    tol : float, default 1e-6
    min_count : int, default 1
    features : FeatureConfig
    """

    c2: float = 1.0
    max_iter: int = 300
    tol: float = 1e-6
    min_count: int = 1
    features: FeatureConfig = field(default_factory=FeatureConfig)

    def to_dict(self) -> Dict:
        """Return the values as a JSON-safe dict."""
        return {
            "c2": self.c2,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "min_count": self.min_count,
            "features": self.features.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "CRFConfig":
        """Create the object from ``to_dict``; missing keys take the defaults."""
        return cls(
            c2=float(d.get("c2", 1.0)),
            max_iter=int(d.get("max_iter", 300)),
            tol=float(d.get("tol", 1e-6)),
            min_count=int(d.get("min_count", 1)),
            features=FeatureConfig.from_dict(d.get("features", {})),
        )


def sequence_score(
    emis: np.ndarray,
    trans: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    y: PySequence[int],
) -> float:
    """Return the score of one label sequence, before normalisation.

    Parameters
    ----------
    emis, trans, start, end
        Scores, as in ``viterbi``.
    y : sequence of int
        One label index per step. It must not be empty.

    Returns
    -------
    float
        Its probability is ``exp(score - log_z)``, with ``log_z`` from
        ``forward_backward``.
    """
    s = start[y[0]] + end[y[-1]] + sum(emis[t, y[t]] for t in range(len(y)))
    return float(s + sum(trans[y[t - 1], y[t]] for t in range(1, len(y))))


class LinearChainCRF:
    """First-order linear-chain CRF trained by L-BFGS-B with L2 regularisation.

    Parameters
    ----------
    c2 : float, default 1.0
        L2 penalty. Must not be negative. Larger values give smaller weights and a
        simpler model, and keep ``update`` closer to the previous one. Smaller
        values follow the training data more closely.
    max_iter : int, default 300
        Maximum number of training iterations, at least 1. There is no warning if
        it is reached; ``opt_result.success`` is then false.
    tol : float, default 1e-6
        Training stops when the largest gradient component is not above this value.
        It also stops when the objective almost stops changing. Must not be
        negative.
    min_count : int, default 1
        Features that occur fewer times in the training data are ignored. Larger
        values give a smaller and faster model that knows fewer rare words.
    features : FeatureConfig, optional
        Token features. Default ``FeatureConfig()``.
    verbose : bool, default False
        Print a summary after training.
    config : CRFConfig, optional
        Hyperparameters in one object. It replaces the arguments above.
    backend : {"auto", "c", "python"}, default "auto"
        Code for training and prediction. ``"auto"`` uses C if it is compiled.
        It is not saved with the model.

    Attributes
    ----------
    labels : list of str
        Labels, in the order of the columns of ``W``. ``fit`` sorts them and
        ``update`` adds new ones at the end.
    index : FeatureIndex
        Features, in the order of the rows of ``W``.
    W : ndarray of shape (n_features, n_labels) or None
        Weight of each token feature for each label.
    U : ndarray of shape (n_labels, n_labels) or None
        Score of each label (column) after another (row).
    s, e : ndarray of shape (n_labels,) or None
        Scores of the first and the last label.
    opt_result : scipy.optimize.OptimizeResult or None
        Result of the last training: ``success``, ``message``, ``nit``
        (iterations), and ``fun`` (final value). ``None`` for a loaded model.
    cfg : FeatureConfig
        Token features in use.
    c2, max_iter, tol, min_count, verbose
        As given.
    backend : str
        Backend in use, ``"c"`` or ``"python"``.
    config : CRFConfig
        Hyperparameters, without ``backend`` and ``verbose``. Read-only.

    Arrays are ``None`` until the model is fitted.

    Raises
    ------
    ValueError
        If an option is not valid.

    Examples
    --------
    >>> model = LinearChainCRF().fit([[("the", "DET"), ("dog", "NOUN")]])
    >>> model.predict_one(["the", "dog"])
    ['DET', 'NOUN']
    """

    def __init__(
        self,
        c2: float = 1.0,
        max_iter: int = 300,
        tol: float = 1e-6,
        min_count: int = 1,
        features: Optional[FeatureConfig] = None,
        verbose: bool = False,
        config: Optional[CRFConfig] = None,
        backend: str = "auto",
    ):
        if config is not None:
            c2 = config.c2
            max_iter = config.max_iter
            tol = config.tol
            min_count = config.min_count
            features = config.features
        self.c2 = c2
        self.max_iter = max_iter
        self.tol = tol
        self.min_count = min_count
        self.cfg = features or FeatureConfig()
        self.verbose = verbose
        self.backend = resolve_backend(backend)
        self.labels: List[str] = []
        self.index = FeatureIndex(min_count)
        self.W: Optional[np.ndarray] = None
        self.U: Optional[np.ndarray] = None
        self.s: Optional[np.ndarray] = None
        self.e: Optional[np.ndarray] = None
        self.opt_result: Any = None
        self._check_options()

    def _check_options(self) -> None:
        """Check the values that can be changed between calls."""
        if not 0 <= self.c2 < np.inf:
            raise ValueError(f"c2 must not be negative, got {self.c2}")
        if not self.max_iter >= 1:
            raise ValueError(f"max_iter must be at least 1, got {self.max_iter}")
        if not self.tol >= 0:
            raise ValueError(f"tol must not be negative, got {self.tol}")

    @property
    def config(self) -> CRFConfig:
        return CRFConfig(
            c2=self.c2,
            max_iter=self.max_iter,
            tol=self.tol,
            min_count=self.min_count,
            features=self.cfg,
        )

    @staticmethod
    def _shapes(n_attrs: int, n_labels: int) -> List[Tuple[int, ...]]:
        """Return the shapes of W, U, s, and e."""
        return [(n_attrs, n_labels), (n_labels, n_labels), (n_labels,), (n_labels,)]

    def _unpack(
        self, theta: np.ndarray, n_attrs: int, n_labels: int
    ) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        k = 0
        for sh in self._shapes(n_attrs, n_labels):
            n = int(np.prod(sh))
            out.append(theta[k : k + n].reshape(sh))
            k += n
        return out

    def _pack(self, *arrs: np.ndarray) -> np.ndarray:
        return np.concatenate([a.ravel() for a in arrs])

    def _featurise(self, seqs: List[Sequence]) -> List[List[List[str]]]:
        return [sequence_features(s, self.cfg) for s in seqs]

    @staticmethod
    def _masks(seqs: List[Sequence], labels: List[str]) -> List[np.ndarray]:
        lab2id = {lab: k for k, lab in enumerate(labels)}
        masks: List[np.ndarray] = []
        for s in seqs:
            ys = s.y or [None] * len(s)
            m = np.ones((len(ys), len(labels)), dtype=bool)
            for t, y in enumerate(ys):
                if y is not None and y in lab2id:
                    m[t] = False
                    m[t, lab2id[y]] = True
            masks.append(m)
        return masks

    def _objective(self, theta, X, offsets, masks, weights=None, center=None):
        """Weighted NLL + L2 penalty and exact gradient (expected - empirical).

        The penalty applies to the distance from ``center`` (zero by default).
        """
        W, U, s, e = self._unpack(theta, X.shape[1], masks[0].shape[1])
        E = np.asarray(X @ W)
        gE, gU = np.zeros_like(E), np.zeros_like(U)
        gs, ge = np.zeros_like(s), np.zeros_like(e)
        w_all = (
            np.ones(len(masks))
            if weights is None
            else np.asarray(weights, dtype=float)
        )
        nll = 0.0
        groups: Dict[Tuple[int, bool], List[int]] = {}
        for n, m in enumerate(masks):
            # Every row allows at least one label, so this means exactly one
            fully_labelled = np.count_nonzero(m) == len(m)
            groups.setdefault((len(m), fully_labelled), []).append(n)
        for (n_steps, fully_labelled), ids in groups.items():
            rows = np.concatenate(
                [np.arange(offsets[n], offsets[n] + n_steps) for n in ids]
            )
            em = E[rows].reshape(len(ids), n_steps, -1)
            mk = np.stack([masks[n] for n in ids])
            w = w_all[ids]
            log_z, node, edge = forward_backward_batch(
                em, U, s, e, backend=self.backend
            )
            gU += np.tensordot(w, edge, axes=1)
            if fully_labelled:
                # A single path is allowed: use its score and counts directly
                y = mk.argmax(axis=2)
                cnode = mk
                log_zc = s[y[:, 0]] + e[y[:, -1]]
                log_zc += np.take_along_axis(em, y[:, :, None], axis=2).sum(axis=(1, 2))
                log_zc += U[y[:, :-1], y[:, 1:]].sum(axis=1)
                np.subtract.at(gU, (y[:, :-1], y[:, 1:]), w[:, None])
            else:
                log_zc, cnode, cedge = forward_backward_batch(
                    em, U, s, e, mk, backend=self.backend
                )
                gU -= np.tensordot(w, cedge, axes=1)
            nll += float(w @ (log_z - log_zc))
            dn = (node - cnode) * w[:, None, None]
            gE[rows] += dn.reshape(len(rows), -1)
            gs += dn[:, 0].sum(axis=0)
            ge += dn[:, -1].sum(axis=0)
        gW = np.asarray(X.T @ gE)
        shift = theta if center is None else theta - center
        obj = nll + 0.5 * self.c2 * float(shift @ shift)
        grad = self._pack(gW, gU, gs, ge) + self.c2 * shift
        return obj, grad

    def fit(
        self,
        data: Any,
        y: Any = None,
        *,
        weights: Optional[PySequence[float]] = None,
        sep: str = DEFAULT_SEP,
        **load_options: Any,
    ) -> "LinearChainCRF":
        """Train on labelled sequences. Replaces any previous training.

        Training sums over all labels for tokens with an unknown label. Identical
        sequences are computed only once. If training fails, the model is
        unchanged.

        Parameters
        ----------
        data, y, sep, **load_options
            Training data and how to read it, as in ``load_data``.
        weights : sequence of float, optional
            Weight of each loaded sequence, not negative. Default 1. A weight of 2
            is the same as giving the sequence twice, except that ``min_count``
            counts it once. Sequences with a weight of 0 are ignored.

        Returns
        -------
        LinearChainCRF
            The same object.

        Raises
        ------
        ValueError
            If no token has a label in the sequences with a weight above 0, or
            ``weights`` is not valid.
        """
        seqs = load_data(data, y, sep=sep, **load_options)
        return self._train(seqs, weights, update=False)

    def update(
        self,
        data: Any,
        y: Any = None,
        *,
        weights: Optional[PySequence[float]] = None,
        sep: str = DEFAULT_SEP,
        **load_options: Any,
    ) -> "LinearChainCRF":
        """Continue training the fitted model on new data.

        The L2 penalty applies to the change from the current parameters, so a
        larger ``c2`` keeps the model closer to them. New labels and attributes
        are added. If training fails, the model is unchanged.

        ``min_count`` applies to the new data only. Takes the same parameters as
        ``fit``. Raises ``RuntimeError`` if the model is not fitted.
        """
        if self.W is None:
            raise RuntimeError("model must be fitted before it is updated")
        seqs = load_data(data, y, sep=sep, **load_options)
        return self._train(seqs, weights, update=True)

    def _train(
        self,
        seq_list: List[Sequence],
        weights: Optional[PySequence[float]],
        update: bool,
    ) -> "LinearChainCRF":
        self._check_options()
        if weights is None:
            weights = [1.0] * len(seq_list)
        elif len(weights) != len(seq_list):
            raise ValueError(f"{len(weights)} weights for {len(seq_list)} sequences")
        elif not all(0 <= w < np.inf for w in weights):
            raise ValueError("weights must be finite and not negative")
        merged: Dict[tuple, int] = {}
        uniq: List[Sequence] = []
        wts: List[float] = []
        repeats: List[int] = []  # min_count counts every occurrence
        for s, w in zip(seq_list, weights):
            if len(s) == 0 or w == 0:
                continue
            key = (tuple(map(tuple, s.lines)), tuple(s.y or ()), tuple(s.order))
            if key in merged:
                wts[merged[key]] += w
                repeats[merged[key]] += 1
            else:
                merged[key] = len(uniq)
                uniq.append(s)
                wts.append(float(w))
                repeats.append(1)
        seq_list, weight_arr = uniq, np.array(wts)
        labs = sorted({y for s in seq_list for y in (s.y or []) if y is not None})
        if not labs:
            raise ValueError("no labelled tokens in training data")
        feats = [sequence_features(s, self.cfg) for s in seq_list]
        if update:
            labels = self.labels + [lab for lab in labs if lab not in self.labels]
            index = self.index.copy().extend(feats, repeats)
        else:
            labels = labs
            index = FeatureIndex(self.min_count).fit(feats, repeats)
        sizes = (len(index), len(labels))
        shapes = self._shapes(*sizes)
        if update:
            previous: Any = (self.W, self.U, self.s, self.e)
            center = self._pack(*(resize(a, sh) for a, sh in zip(previous, shapes)))
            theta0 = center
        else:
            center = None
            theta0 = np.zeros(sum(int(np.prod(sh)) for sh in shapes))
        X = index.transform([pos for f in feats for pos in f])
        offsets = np.cumsum([0] + [len(s) for s in seq_list])
        masks = self._masks(seq_list, labels)
        res = minimize(
            self._objective,
            theta0,
            args=(X, offsets, masks, weight_arr, center),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "gtol": self.tol, "ftol": 1e-10},
        )
        self.opt_result = res
        if self.verbose:
            print(f"L-BFGS: {res.nit} it, obj={res.fun:.4f}, {res.message}")
        arrays = [np.array(a) for a in self._unpack(res.x, *sizes)]
        self.labels, self.index = labels, index
        self.W, self.U, self.s, self.e = arrays
        return self

    def _emissions(self, seq: Sequence) -> np.ndarray:
        if self.W is None:
            raise RuntimeError("model must be fitted before prediction")
        return np.asarray(
            self.index.transform(sequence_features(seq, self.cfg)) @ self.W
        )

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
        if self.U is None or self.s is None or self.e is None:
            raise RuntimeError("model must be fitted before prediction")
        if len(seq) == 0:
            return []
        path, _ = viterbi(
            self._emissions(seq), self.U, self.s, self.e, backend=self.backend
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

    def marginals(self, seq: Union[Sequence, List[Any]]) -> List[Dict[str, float]]:
        """Return the probability of each label at each position.

        Parameters
        ----------
        seq : Sequence or list
            As in ``predict_one``. Labels are ignored.

        Returns
        -------
        list of dict of str to float
            One dict per token, with probabilities that sum to 1. The most likely
            label of each token may differ from ``predict_one``, which returns the
            most likely sequence.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        seq = as_sequence(seq)
        if self.U is None or self.s is None or self.e is None:
            raise RuntimeError("model must be fitted before prediction")
        if len(seq) == 0:
            return []
        _, node, _ = forward_backward(
            self._emissions(seq), self.U, self.s, self.e, backend=self.backend
        )
        return [dict(zip(self.labels, row.tolist())) for row in node]

    def log_likelihood(self, seq: Union[Sequence, List[Any]]) -> float:
        """Return the log-probability of the labels of ``seq`` given its tokens.

        Parameters
        ----------
        seq : Sequence or list of (token, label) pairs
            Tokens with an unknown label accept any label.

        Returns
        -------
        float
            At most 0. It is 0 for an empty or unlabelled sequence, and ``-inf``
            if a label is not in ``labels``.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        seq = as_sequence(seq)
        if self.U is None or self.s is None or self.e is None:
            raise RuntimeError("model must be fitted before scoring")
        if len(seq) == 0:
            return 0.0
        if not set(seq.y or ()) <= {None, *self.labels}:
            return -np.inf  # a label that the model cannot produce
        em = self._emissions(seq)
        log_z, _, _ = forward_backward(
            em, self.U, self.s, self.e, backend=self.backend
        )
        log_zc, _, _ = forward_backward(
            em,
            self.U,
            self.s,
            self.e,
            self._masks([seq], self.labels)[0],
            self.backend,
        )
        return float(log_zc - log_z)

    def _state(self) -> Dict[str, Any]:
        """Return the parameters: emissions W, transitions U, start s, and end e."""
        if self.W is None or self.U is None or self.s is None or self.e is None:
            raise RuntimeError("model must be fitted before serialisation")
        return {
            "format": _FORMAT,
            "labels": self.labels,
            "attributes": sorted(self.index.attr2id, key=self.index.attr2id.__getitem__),
            "W": self.W,
            "U": self.U,
            "s": self.s,
            "e": self.e,
            "hyper": {
                "c2": self.c2,
                "max_iter": self.max_iter,
                "tol": self.tol,
                "min_count": self.min_count,
            },
            "features": self.cfg.to_dict(),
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
    def load(
        cls, path: Union[str, Path], *, backend: str = "auto"
    ) -> "LinearChainCRF":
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
            options = {**file.options("hyper"), "features": file.options("features")}
            m = cls(config=CRFConfig.from_dict(options), backend=backend)
            m.labels = file.labels()
            m.index.attr2id = {a: k for k, a in enumerate(file.names("attributes"))}
            shapes = m._shapes(len(m.index), len(m.labels))
            m.W, m.U, m.s, m.e = (
                file.weights(key, shape) for key, shape in zip(("W", "U", "s", "e"), shapes)
            )
        return m
