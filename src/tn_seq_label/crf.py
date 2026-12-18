"""First-order linear-chain Conditional Random Field (CRF)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence as PySequence, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

from .features import FeatureConfig, FeatureIndex, resize, sequence_features
from .io import DEFAULT_SEP, Sequence, as_sequence, load_data
from .persistence import load_state, save_state, state_to_json

_FORMAT = "tn-seq-label-crf/1"


@dataclass
class CRFConfig:
    """Hyperparameters for ``LinearChainCRF``."""

    c2: float = 1.0
    max_iter: int = 300
    tol: float = 1e-6
    min_count: int = 1
    features: FeatureConfig = field(default_factory=FeatureConfig)

    def to_dict(self) -> Dict:
        return {
            "c2": self.c2,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "min_count": self.min_count,
            "features": self.features.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "CRFConfig":
        return cls(
            c2=float(d.get("c2", 1.0)),
            max_iter=int(d.get("max_iter", 300)),
            tol=float(d.get("tol", 1e-6)),
            min_count=int(d.get("min_count", 1)),
            features=FeatureConfig.from_dict(d.get("features", {})),
        )


def _lse(x: np.ndarray, axis: int) -> np.ndarray:
    """Numerically stable log-sum-exp that tolerates all -inf slices."""
    m = np.max(x, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(x - m_safe), axis=axis, keepdims=True)) + m_safe
    return np.squeeze(out, axis=axis)


def forward_backward_batch(
    emis: np.ndarray,
    trans: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-space forward-backward for a batch of equal-length sequences.

    emis: (N, T, L), trans: (L, L), start/end: (L,), optional mask: (N, T, L) bool.
    Returns ``(logZ (N,), node marginals (N, T, L), summed edge marginals (N, L, L))``.
    """
    n_batch, n_steps, n_labels = emis.shape
    e = emis if mask is None else np.where(mask, emis, -np.inf)
    alpha = np.empty((n_batch, n_steps, n_labels))
    beta = np.empty((n_batch, n_steps, n_labels))
    alpha[:, 0] = start + e[:, 0]
    for t in range(1, n_steps):
        alpha[:, t] = _lse(alpha[:, t - 1, :, None] + trans, axis=1) + e[:, t]
    beta[:, n_steps - 1] = end
    for t in range(n_steps - 2, -1, -1):
        beta[:, t] = _lse(
            trans + (e[:, t + 1] + beta[:, t + 1])[:, None, :],
            axis=2,
        )
    log_z = _lse(alpha[:, n_steps - 1] + end, axis=1)
    node = np.exp(alpha + beta - log_z[:, None, None])
    edge = np.zeros((n_batch, n_labels, n_labels))
    if n_steps > 1:
        x = (
            alpha[:, :-1, :, None]
            + trans
            + (e[:, 1:] + beta[:, 1:])[:, :, None, :]
            - log_z[:, None, None, None]
        )
        edge = np.exp(x).sum(axis=1)
    return log_z, node, edge


def forward_backward(
    emis: np.ndarray,
    trans: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Single-sequence wrapper around ``forward_backward_batch``."""
    log_z, node, edge = forward_backward_batch(
        emis[None],
        trans,
        start,
        end,
        None if mask is None else mask[None],
    )
    return float(log_z[0]), node[0], edge[0]


def viterbi(
    emis: np.ndarray,
    trans: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> Tuple[List[int], float]:
    """Return the highest-scoring label index sequence and its score."""
    n_steps, n_labels = emis.shape
    delta = start + emis[0]
    back = np.zeros((n_steps, n_labels), dtype=np.int64)
    for t in range(1, n_steps):
        cand = delta[:, None] + trans
        back[t] = np.argmax(cand, axis=0)
        delta = cand[back[t], np.arange(n_labels)] + emis[t]
    delta = delta + end
    best = int(np.argmax(delta))
    path = [best]
    for t in range(n_steps - 1, 0, -1):
        best = int(back[t, best])
        path.append(best)
    return path[::-1], float(np.max(delta))


def sequence_score(
    emis: np.ndarray,
    trans: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    y: PySequence[int],
) -> float:
    """Compute unnormalised score of label index sequence ``y``."""
    s = start[y[0]] + end[y[-1]] + sum(emis[t, y[t]] for t in range(len(y)))
    return float(s + sum(trans[y[t - 1], y[t]] for t in range(1, len(y))))


class LinearChainCRF:
    """First-order linear-chain CRF trained by L-BFGS-B with L2 regularisation."""

    def __init__(
        self,
        c2: float = 1.0,
        max_iter: int = 300,
        tol: float = 1e-6,
        min_count: int = 1,
        features: Optional[FeatureConfig] = None,
        verbose: bool = False,
        config: Optional[CRFConfig] = None,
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
        self.labels: List[str] = []
        self.index = FeatureIndex(min_count)
        self.W: Optional[np.ndarray] = None
        self.U: Optional[np.ndarray] = None
        self.s: Optional[np.ndarray] = None
        self.e: Optional[np.ndarray] = None
        self.opt_result = None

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
            log_z, node, edge = forward_backward_batch(em, U, s, e)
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
                log_zc, cnode, cedge = forward_backward_batch(em, U, s, e, mk)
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
        """Train with L-BFGS-B (merges identical sequences into weighted entries).

        ``data``, ``y``, and ``load_options`` are passed to ``load_data``.
        ``weights`` has one value per loaded sequence. If training fails, the
        model is unchanged.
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
        are added. Parameters are the same as for ``fit``. If training fails, the
        model is unchanged.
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
        if not self.c2 >= 0:
            raise ValueError(f"c2 must not be negative, got {self.c2}")
        if weights is None:
            weights = [1.0] * len(seq_list)
        elif len(weights) != len(seq_list):
            raise ValueError(f"{len(weights)} weights for {len(seq_list)} sequences")
        merged: Dict[tuple, int] = {}
        uniq: List[Sequence] = []
        wts: List[float] = []
        for s, w in zip(seq_list, weights):
            if len(s) == 0:
                continue
            key = (tuple(map(tuple, s.lines)), tuple(s.y or ()), tuple(s.order))
            if key in merged:
                wts[merged[key]] += w
            else:
                merged[key] = len(uniq)
                uniq.append(s)
                wts.append(float(w))
        seq_list, weight_arr = uniq, np.array(wts)
        labs = sorted({y for s in seq_list for y in (s.y or []) if y is not None})
        if not labs:
            raise ValueError("no labelled tokens in training data")
        feats = [sequence_features(s, self.cfg) for s in seq_list]
        if update:
            labels = self.labels + [lab for lab in labs if lab not in self.labels]
            index = self.index.copy().extend(feats)
        else:
            labels = labs
            index = FeatureIndex(self.min_count).fit(feats)
        sizes = (len(index), len(labels))
        shapes = self._shapes(*sizes)
        if update:
            previous = (self.W, self.U, self.s, self.e)
            center = self._pack(*(resize(a, sh) for a, sh in zip(previous, shapes)))
            theta0 = center
        else:
            center = None
            theta0 = np.zeros(sum(int(np.prod(sh)) for sh in shapes))
        X = sparse.vstack([index.transform(f) for f in feats]).tocsr()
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
        """Decode the best labels for a ``Sequence`` or list of tokens (Viterbi)."""
        seq = as_sequence(seq)
        if len(seq) == 0:
            return []
        if self.U is None or self.s is None or self.e is None:
            raise RuntimeError("model must be fitted before prediction")
        path, _ = viterbi(self._emissions(seq), self.U, self.s, self.e)
        return [self.labels[k] for k in path]

    def predict(
        self, data: Any, *, sep: str = DEFAULT_SEP, **load_options: Any
    ) -> List[List[str]]:
        """Decode label sequences for any input accepted by ``load_data``."""
        seqs = load_data(data, sep=sep, **load_options)
        return [self.predict_one(s) for s in seqs]

    def marginals(self, seq: Union[Sequence, List[Any]]) -> List[Dict[str, float]]:
        """Return per-position marginal label probabilities from forward-backward."""
        seq = as_sequence(seq)
        if len(seq) == 0:
            return []
        if self.U is None or self.s is None or self.e is None:
            raise RuntimeError("model must be fitted before prediction")
        _, node, _ = forward_backward(self._emissions(seq), self.U, self.s, self.e)
        return [dict(zip(self.labels, row.tolist())) for row in node]

    def log_likelihood(self, seq: Union[Sequence, List[Any]]) -> float:
        """Compute conditional log-likelihood of ``seq`` under the fitted model."""
        seq = as_sequence(seq)
        if self.U is None or self.s is None or self.e is None:
            raise RuntimeError("model must be fitted before scoring")
        em = self._emissions(seq)
        log_z, _, _ = forward_backward(em, self.U, self.s, self.e)
        log_zc, _, _ = forward_backward(
            em,
            self.U,
            self.s,
            self.e,
            self._masks([seq], self.labels)[0],
        )
        return float(log_zc - log_z)

    def _state(self) -> Dict[str, Any]:
        """Return the parameters: emissions W, transitions U, start s, and end e."""
        if self.W is None or self.U is None or self.s is None or self.e is None:
            raise RuntimeError("model must be fitted before serialisation")
        return {
            "format": _FORMAT,
            "labels": self.labels,
            "attributes": sorted(self.index.attr2id, key=self.index.attr2id.get),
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
        """Serialise model parameters and hyperparameters to a JSON-safe dict."""
        return state_to_json(self._state())

    def save(self, path: Union[str, Path]) -> None:
        """Save to ``.json``, ``.npz``, or ``.safetensors``, chosen by extension."""
        save_state(path, self._state())

    @classmethod
    def load(cls, path: Union[str, Path]) -> "LinearChainCRF":
        """Load a model written by ``save``."""
        d = load_state(path, _FORMAT)
        m = cls(features=FeatureConfig.from_dict(d["features"]), **d["hyper"])
        m.labels = list(d["labels"])
        m.index.attr2id = {a: k for k, a in enumerate(d["attributes"])}
        shapes = m._shapes(len(m.index), len(m.labels))
        m.W, m.U, m.s, m.e = (
            np.asarray(d[k], dtype=float).reshape(shape)
            for k, shape in zip(("W", "U", "s", "e"), shapes)
        )
        return m
