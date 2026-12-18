"""Forward-backward and Viterbi, in C when compiled and in Python otherwise."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

try:
    from . import _ckernels
except ImportError:  # installed without a C compiler
    _ckernels = None


def resolve_backend(backend: str = "auto") -> str:
    """Return the backend to use, ``"c"`` or ``"python"``.

    ``"auto"`` is ``"c"`` if the C kernels are compiled.
    """
    if backend not in ("auto", "c", "python"):
        raise ValueError(f"backend must be 'auto', 'c' or 'python', got {backend!r}")
    if backend == "auto":
        return "python" if _ckernels is None else "c"
    if backend == "c" and _ckernels is None:
        raise RuntimeError(
            "the C kernels are not compiled; reinstall tn-seq-label with a C "
            "compiler or use backend='python'"
        )
    return backend


def _double(x: np.ndarray) -> np.ndarray:
    """Return ``x`` as the contiguous and aligned float64 array that C needs."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    return x if x.flags.aligned else x.copy()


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
    backend: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward-backward for a batch of equal-length sequences.

    emis: (N, T, L), trans: (L, L), start/end: (L,), optional mask: (N, T, L) bool.
    Returns ``(logZ (N,), node marginals (N, T, L), summed edge marginals (N, L, L))``.
    If no label sequence is possible, logZ is ``-inf`` and the marginals are NaN.
    Arrays must not be changed by other threads during the call.
    """
    if resolve_backend(backend) == "python":
        return _forward_backward_python(emis, trans, start, end, mask)
    emis = _double(emis)
    n_batch, _, n_labels = emis.shape
    log_z = np.empty(n_batch)
    node = np.empty(emis.shape)
    edge = np.empty((n_batch, n_labels, n_labels))
    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=bool)
    _ckernels.forward_backward(
        emis, _double(trans), _double(start), _double(end), log_z, node, edge, mask
    )
    return log_z, node, edge


def _forward_backward_python(emis, trans, start, end, mask):
    """Log-space forward-backward."""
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
    backend: str = "auto",
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Single-sequence wrapper around ``forward_backward_batch``."""
    log_z, node, edge = forward_backward_batch(
        emis[None],
        trans,
        start,
        end,
        None if mask is None else mask[None],
        backend,
    )
    return float(log_z[0]), node[0], edge[0]


def _normalise(scores: np.ndarray, log_floor: float) -> np.ndarray:
    """Turn scores into log-probabilities over the last axis, with a lower limit.

    Scores that are all ``-inf`` become ``log_floor``.
    """
    top = scores.max(axis=-1, keepdims=True)
    possible = top > -np.inf
    scores = scores - np.where(possible, top, 0.0)
    total = np.exp(scores).sum(axis=-1, keepdims=True)
    return np.maximum(scores - np.log(np.where(possible, total, 1.0)), log_floor)


def viterbi(
    emis: np.ndarray,
    trans: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    log_floor: Optional[float] = None,
    backend: str = "auto",
) -> Tuple[List[int], float]:
    """Return the highest-scoring label index sequence and its score.

    With ``log_floor``, the scores of each step are normalised over the next
    label and then limited to at least ``log_floor`` (at most 0), as in a MEMM.
    Scores may be ``-inf`` but not NaN or ``inf``. Each step takes the lowest
    label index in a tie. If no label sequence is possible, the score is ``-inf``
    and the sequence has no meaning.
    """
    if resolve_backend(backend) == "python":
        return _viterbi_python(emis, trans, start, end, log_floor)
    return _ckernels.viterbi(
        _double(emis), _double(trans), _double(start), _double(end), log_floor
    )


def _viterbi_python(emis, trans, start, end, log_floor):
    if log_floor is not None and not log_floor <= 0:
        raise ValueError("log_floor must be at most 0")
    if not all((np.asarray(x) < np.inf).all() for x in (emis, trans, start, end)):
        raise ValueError("scores must not be NaN or +inf")
    n_steps, n_labels = emis.shape
    delta = start + emis[0]
    if log_floor is not None:
        delta = _normalise(delta, log_floor)
    back = np.zeros((n_steps, n_labels), dtype=np.int64)
    for t in range(1, n_steps):
        if log_floor is None:
            cand = delta[:, None] + trans
        else:
            cand = delta[:, None] + _normalise(emis[t] + trans, log_floor)
        back[t] = np.argmax(cand, axis=0)
        delta = cand[back[t], np.arange(n_labels)]
        if log_floor is None:
            delta = delta + emis[t]
    delta = delta + end
    best = int(np.argmax(delta))
    path = [best]
    for t in range(n_steps - 1, 0, -1):
        best = int(back[t, best])
        path.append(best)
    return path[::-1], float(np.max(delta))
