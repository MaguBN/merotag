"""Tests that the C and Python kernels agree, and speed tests for C."""
import itertools
import time

import numpy as np
import pytest

from tn_seq_label import HMM, MEMM, FeatureConfig, LinearChainCRF, kernels
from tn_seq_label import forward_backward_batch, resolve_backend, viterbi

needs_c = pytest.mark.skipif(kernels._ckernels is None, reason="C kernels not compiled")
MODELS = [HMM, MEMM, LinearChainCRF]
SHAPES = [(1, 1, 1), (3, 1, 4), (2, 5, 1), (4, 7, 3), (2, 60, 12)]
X = [["the", "dog", "barks"], ["she", "sees", "a", "cat"], ["it", "sleeps"]]
Y = [["DET", "NOUN", "VERB"], ["PRON", "VERB", "DET", "NOUN"], ["PRON", "VERB"]]


def _potentials(n_batch, n_steps, n_labels, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return (
        rng.normal(scale=scale, size=(n_batch, n_steps, n_labels)),
        rng.normal(scale=scale, size=(n_labels, n_labels)),
        rng.normal(scale=scale, size=n_labels),
        rng.normal(scale=scale, size=n_labels),
    )


def _mask(shape, seed=0):
    rng = np.random.default_rng(seed)
    mask = rng.random(shape) < 0.4
    np.put_along_axis(mask, rng.integers(shape[2], size=shape[:2] + (1,)), True, axis=2)
    return mask


def _assert_same_forward_backward(args, mask=None):
    expected = forward_backward_batch(*args, mask, backend="python")
    for a, b in zip(forward_backward_batch(*args, mask, backend="c"), expected):
        assert a.shape == b.shape
        assert np.allclose(a, b, rtol=1e-10, atol=1e-10, equal_nan=True)


@needs_c
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("scale", [0.1, 5.0, 60.0, 1000.0, 1e5])
@pytest.mark.parametrize("shape", SHAPES)
def test_forward_backward_backends_agree(shape, scale, masked):
    args = _potentials(*shape, scale)
    _assert_same_forward_backward(args, _mask(shape) if masked else None)


@needs_c
def test_forward_backward_when_the_only_path_is_very_unlikely():
    emis, trans, start, end = _potentials(1, 4, 3)
    trans[0, 1] = -2000.0
    mask = np.zeros(emis.shape, dtype=bool)
    mask[0, range(4), [0, 1, 0, 1]] = True
    _assert_same_forward_backward((emis, trans, start, end), mask)
    log_z, node, _ = forward_backward_batch(emis, trans, start, end, mask, backend="c")
    assert log_z[0] < -3000 and np.array_equal(node, mask)


@needs_c
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_forward_backward_with_infinite_and_missing_scores():
    for value in (-np.inf, np.nan):
        emis, trans, start, end = _potentials(2, 4, 3)
        emis[0, 1, 2] = value
        _assert_same_forward_backward((emis, trans, start, end))
        emis, trans, start, end = _potentials(2, 4, 3)
        trans[1, 2] = value
        _assert_same_forward_backward((emis, trans, start, end))
    impossible = np.ones((2, 4, 3), dtype=bool)
    impossible[0, 2] = False
    args = _potentials(2, 4, 3)
    assert forward_backward_batch(*args, impossible, backend="c")[0][0] == -np.inf


@needs_c
@pytest.mark.parametrize("log_floor", [None, np.log(1e-6), -np.inf])
@pytest.mark.parametrize("scale", [0.1, 5.0, 1000.0])
@pytest.mark.parametrize("shape", SHAPES)
def test_viterbi_backends_agree(shape, scale, log_floor):
    emis, trans, start, end = _potentials(*shape, scale)
    for e in emis:
        path, score = viterbi(e, trans, start, end, log_floor, backend="c")
        expected, expected_score = viterbi(e, trans, start, end, log_floor, "python")
        assert np.isclose(score, expected_score, rtol=1e-12)
        if log_floor is None:
            assert path == expected


@pytest.mark.parametrize("backend", ["python", pytest.param("c", marks=needs_c)])
def test_viterbi_prefers_the_first_label_in_a_tie(backend):
    zeros = np.zeros((4, 3))
    path, score = viterbi(zeros, zeros[:3, :3], zeros[0], zeros[0], backend=backend)
    assert path == [0, 0, 0, 0] and score == 0.0


@pytest.mark.parametrize("backend", ["python", pytest.param("c", marks=needs_c)])
def test_normalised_viterbi_vs_brute_force(backend):
    floor = np.log(0.05)
    emis, trans, start, end = (a[0] if a.ndim == 3 else a for a in _potentials(1, 4, 3, 2.0))

    def log_probs(scores):
        return np.maximum(scores - np.log(np.exp(scores).sum()), floor)

    scores = [
        log_probs(start + emis[0])[y[0]]
        + sum(log_probs(trans[a] + emis[t])[b] for t, (a, b) in enumerate(zip(y, y[1:]), 1))
        + end[y[-1]]
        for y in itertools.product(range(3), repeat=4)
    ]
    assert np.isclose(viterbi(emis, trans, start, end, floor, backend)[1], max(scores))


@needs_c
def test_c_accepts_other_memory_layouts_and_types():
    emis, trans, start, end = _potentials(4, 7, 3)
    expected = forward_backward_batch(emis, trans, start, end, backend="c")
    args = (np.asfortranarray(emis), np.asfortranarray(trans), start[::-1][::-1], end)
    for a, b in zip(forward_backward_batch(*args, backend="c"), expected):
        assert np.array_equal(a, b)
    whole = np.ones((3, 3), dtype=int)
    assert viterbi(whole, whole, whole[0], whole[0], backend="c") == ([0, 0, 0], 7.0)


@needs_c
def test_c_rejects_wrong_shapes():
    emis, trans, start, end = _potentials(2, 4, 3)
    with pytest.raises(ValueError, match="trans has a wrong shape"):
        forward_backward_batch(emis, trans[:2], start, end, backend="c")
    with pytest.raises(ValueError, match="mask has a wrong shape"):
        mask = np.ones((2, 3, 3), dtype=bool)
        forward_backward_batch(emis, trans, start, end, mask, backend="c")
    with pytest.raises(ValueError, match="end has a wrong shape"):
        viterbi(emis[0], trans, start, end[:2], backend="c")
    with pytest.raises(ValueError, match="at least one step"):
        viterbi(emis[0, :0], trans, start, end, backend="c")


def test_auto_uses_c_when_compiled(monkeypatch):
    monkeypatch.setattr(kernels, "_ckernels", object())
    assert resolve_backend() == "c"
    assert all(model().backend == "c" for model in MODELS)
    monkeypatch.setattr(kernels, "_ckernels", None)
    assert resolve_backend() == "python"
    assert all(model().backend == "python" for model in MODELS)
    with pytest.raises(RuntimeError, match="not compiled"):
        LinearChainCRF(backend="c")
    with pytest.raises(ValueError, match="backend must be"):
        HMM(backend="cython")


@needs_c
@pytest.mark.parametrize("model_cls", MODELS)
def test_models_run_the_chosen_backend(monkeypatch, tmp_path, model_cls):
    calls = []

    class Spy:
        def __getattr__(self, name):
            calls.append(name)
            return getattr(compiled, name)

    compiled = kernels._ckernels
    monkeypatch.setattr(kernels, "_ckernels", Spy())
    path = tmp_path / "model.npz"
    model = model_cls(backend="python").fit(X, Y)
    model.save(path)
    expected = model.predict(X)
    assert calls == []

    loaded = model_cls.load(path)
    assert loaded.backend == "c" and loaded.predict(X) == expected
    assert set(calls) == {"viterbi"}
    if model_cls is LinearChainCRF:
        loaded.update(X, Y)
        assert set(calls) == {"viterbi", "forward_backward"}
    assert model_cls.load(path, backend="python").backend == "python"


@needs_c
def test_crf_training_gives_the_same_model():
    labels = [["DET", None, "VERB"], Y[1], Y[2]]  # with an unknown label
    features = FeatureConfig(identity_only=True)
    a, b = (
        LinearChainCRF(features=features, tol=1e-9, backend=k).fit(X, labels)
        for k in ("c", "python")
    )
    assert np.isclose(a.opt_result.fun, b.opt_result.fun, rtol=1e-9)
    assert np.allclose(a.W, b.W, atol=1e-4) and np.allclose(a.U, b.U, atol=1e-4)


def _best_time(function, repeat=5):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


@needs_c
@pytest.mark.parametrize("name", ["forward_backward", "viterbi"])
def test_c_is_at_least_five_times_faster(name):
    emis, trans, start, end = _potentials(20, 30, 10)

    def run(backend):
        if name == "forward_backward":
            forward_backward_batch(emis, trans, start, end, backend=backend)
        else:
            for e in emis:
                viterbi(e, trans, start, end, backend=backend)

    assert _best_time(lambda: run("python")) > 5 * _best_time(lambda: run("c"))
