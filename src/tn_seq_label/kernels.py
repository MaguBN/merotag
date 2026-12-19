"""Forward-backward and Viterbi, in C when compiled and in Python otherwise."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

try:
    from . import _ckernels  # type: ignore[attr-defined]
except ImportError:  # installed without a C compiler
    _ckernels = None


def resolve_backend(backend: str = "auto") -> str:
    """Return the backend that a model would use.

    Parameters
    ----------
    backend : {"auto", "c", "python"}, default "auto"
        ``"auto"`` is ``"c"`` if the C code is compiled.

    Returns
    -------
    str
        ``"c"`` or ``"python"``.

    Raises
    ------
    RuntimeError
        If ``backend`` is ``"c"`` and the C code is not compiled.
    ValueError
        If ``backend`` is not one of the three values.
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
    """Forward-backward for N sequences with T tokens each and L labels.

    The score of a label sequence is the sum of its start, emission, transition,
    and end scores. Probabilities are ``exp(score)`` divided by their sum.

    Parameters
    ----------
    emis : ndarray of shape (N, T, L)
        Score of each label at each token.
    trans : ndarray of shape (L, L)
        Score of each label (column) after another (row).
    start, end : ndarray of shape (L,)
        Scores of the first and the last label.
    mask : ndarray of bool of shape (N, T, L), optional
        Allowed labels. By default all are allowed.
    backend : {"auto", "c", "python"}, default "auto"
        As in ``resolve_backend``.

    Returns
    -------
    log_z : ndarray of shape (N,)
        Logarithm of the sum of ``exp(score)`` over the allowed label sequences.
    node : ndarray of shape (N, T, L)
        Probability of each label at each token.
    edge : ndarray of shape (N, L, L)
        Expected number of times that each label (column) follows another (row).

    Raises
    ------
    ValueError
        If there are no tokens or no labels, or the shapes do not fit.

    Notes
    -----
    If no label sequence is possible, ``log_z`` is ``-inf`` and the other results
    are NaN. Arrays must not be changed by other threads during the call.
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


def _check_shapes(emis, trans, start, end, mask=None) -> None:
    """Raise the same errors as the C code, where NumPy would broadcast."""
    n_steps, n_labels = emis.shape[-2:]
    if n_steps == 0 or n_labels == 0:
        raise ValueError("emis needs at least one step and one label")
    expected = {
        "trans": (trans, (n_labels, n_labels)),
        "start": (start, (n_labels,)),
        "end": (end, (n_labels,)),
        "mask": (mask, emis.shape),
    }
    for name, (array, shape) in expected.items():
        if array is not None and np.shape(array) != shape:
            raise ValueError(f"{name} has a wrong shape, type or alignment")


def _forward_backward_python(emis, trans, start, end, mask):
    """Log-space forward-backward."""
    _check_shapes(emis, trans, start, end, mask)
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
    """Forward-backward for one sequence.

    Parameters
    ----------
    emis : ndarray of shape (T, L)
        Score of each label at each token.
    trans, start, end, backend
        As in ``forward_backward_batch``.
    mask : ndarray of bool of shape (T, L), optional
        Allowed labels.

    Returns
    -------
    log_z : float
    node : ndarray of shape (T, L)
    edge : ndarray of shape (L, L)
        As in ``forward_backward_batch``.
    """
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
    """Return the label sequence with the highest score.

    Parameters
    ----------
    emis : ndarray of shape (T, L)
        Score of each label at each token.
    trans : ndarray of shape (L, L)
        Score of each label (column) after another (row).
    start, end : ndarray of shape (L,)
        Scores of the first and the last label.
    log_floor : float, optional
        Normalise the scores of each step over the next label, as in a MEMM, and
        then raise those below this value to it. At most 0; ``-inf`` is no limit.
    backend : {"auto", "c", "python"}, default "auto"
        As in ``resolve_backend``.

    Returns
    -------
    path : list of int
        Label index of each token. Each step takes the lowest index in a tie.
    score : float
        Score of the path. If it is ``-inf``, no label sequence is possible and
        the path has no meaning.

    Raises
    ------
    ValueError
        If a score is NaN or ``inf`` (``-inf`` is allowed), ``log_floor`` is not
        valid, there are no tokens or no labels, or the shapes do not fit.
    """
    if resolve_backend(backend) == "python":
        return _viterbi_python(emis, trans, start, end, log_floor)
    return _ckernels.viterbi(
        _double(emis), _double(trans), _double(start), _double(end), log_floor
    )


def _viterbi_python(emis, trans, start, end, log_floor):
    _check_shapes(emis, trans, start, end)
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
