"""Tests that the C and Python kernels agree, and speed tests for C."""
import itertools
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.special import logsumexp

from tn_seq_label import HMM, MEMM, FeatureConfig, LinearChainCRF, kernels
from tn_seq_label import forward_backward_batch, resolve_backend, sequence_score, viterbi

needs_c = pytest.mark.skipif(kernels._ckernels is None, reason="C kernels not compiled")
BACKENDS = pytest.mark.parametrize(
    "backend", ["python", pytest.param("c", marks=needs_c)]
)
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
@pytest.mark.parametrize("masked", [False, True])
def test_scaled_results_keep_very_small_probabilities(masked):
    """The scores reach the limit of 600 for the scaled method."""
    emis, trans, start, end = _potentials(1, 6, 4)
    spreads = [(trans, 80.0), (start, 60.0), (end, 60.0)] + [(e, 119.0) for e in emis[0]]
    for x, spread in spreads:
        x -= x.min()
        x *= spread / x.max()
    mask = _mask(emis.shape) if masked else None
    expected = forward_backward_batch(emis, trans, start, end, mask, backend="python")
    result = forward_backward_batch(emis, trans, start, end, mask, backend="c")
    assert expected[1][expected[1] > 0].min() < 1e-50
    for a, b in zip(result, expected):
        assert np.allclose(a, b, rtol=1e-9, atol=0)


@BACKENDS
def test_best_sequence_is_not_lost_to_underflow(backend):
    """With scaling only, label 1 would be lost at the first step: exp(-800) is 0.

    The result would be finite but wrong: -1400, from a sequence of label 2.
    """
    start, end = np.array([0.0, -800.0, -700.0]), np.array([0.0, 0.0, -700.0])
    trans = np.full((3, 3), -2000.0)
    trans[1, 1] = trans[2, 2] = 0.0
    mask = np.ones((1, 3, 3), dtype=bool)
    mask[0, 1:, 0] = False
    emis = np.zeros(mask.shape)
    log_z, node, _ = forward_backward_batch(emis, trans, start, end, mask, backend)
    assert np.isclose(log_z[0], -800.0) and np.allclose(node[0], [[0, 1, 0]] * 3)


@needs_c
@pytest.mark.parametrize("scale", [0.1, 1.0, 10.0])
def test_scaled_and_logarithmic_methods_agree(scale):
    emis, trans, start, end = _potentials(3, 8, 4, scale)
    log_z, node, edge = forward_backward_batch(emis, trans, start, end, backend="c")
    # A forbidden extra label does not change the result but needs logarithms
    grow = [(0, 0), (0, 0), (0, 1)]
    mask = np.pad(np.ones(emis.shape, dtype=bool), grow)
    wide_trans = np.pad(trans, (0, 1), constant_values=-1e4)
    args = np.pad(emis, grow), wide_trans, np.pad(start, (0, 1)), np.pad(end, (0, 1))
    wide = forward_backward_batch(*args, mask, backend="c")
    assert np.allclose(wide[0], log_z, rtol=1e-12)
    assert np.allclose(wide[1][:, :, :4], node, atol=1e-11)
    assert np.allclose(wide[2][:, :4, :4], edge, atol=1e-11)
    assert not wide[1][:, :, 4].any() and not wide[2][:, 4].any()


@BACKENDS
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("scale", [1.0, 1000.0])
@pytest.mark.parametrize("n_steps, n_labels", [(1, 1), (1, 3), (4, 1), (5, 3)])
def test_kernels_vs_enumeration(n_steps, n_labels, scale, masked, backend):
    emis, trans, start, end = _potentials(1, n_steps, n_labels, scale)
    mask = _mask(emis.shape) if masked else np.ones(emis.shape, dtype=bool)
    paths = [
        y
        for y in itertools.product(range(n_labels), repeat=n_steps)
        if mask[0, range(n_steps), y].all()
    ]
    scores = np.array([sequence_score(emis[0], trans, start, end, y) for y in paths])
    probs = np.exp(scores - logsumexp(scores))
    node, edge = np.zeros((n_steps, n_labels)), np.zeros((n_labels, n_labels))
    for y, p in zip(paths, probs):
        node[range(n_steps), y] += p
        np.add.at(edge, (y[:-1], y[1:]), p)

    result = forward_backward_batch(emis, trans, start, end, mask, backend=backend)
    assert np.isclose(result[0][0], logsumexp(scores))
    assert np.allclose(result[1][0], node) and np.allclose(result[2][0], edge)
    allowed = np.where(mask[0], emis[0], -np.inf)
    path, score = viterbi(allowed, trans, start, end, backend=backend)
    assert tuple(path) == paths[scores.argmax()] and np.isclose(score, scores.max())


@BACKENDS
@pytest.mark.parametrize("scale", [1.0, 50.0, 1000.0])
def test_marginals_sum_to_one_per_step(scale, backend):
    args = _potentials(3, 40, 6, scale)
    _, node, edge = forward_backward_batch(*args, _mask((3, 40, 6)), backend=backend)
    assert np.allclose(node.sum(axis=2), 1.0)
    assert np.allclose(edge.sum(axis=(1, 2)), 39.0)


@BACKENDS
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_no_possible_sequence(backend):
    emis, trans, start, end = _potentials(2, 4, 3)
    mask = np.ones(emis.shape, dtype=bool)
    mask[0, 2] = False
    log_z, node, edge = forward_backward_batch(emis, trans, start, end, mask, backend)
    assert log_z[0] == -np.inf and np.isnan(node[0]).all() and np.isnan(edge[0]).all()
    assert np.isfinite(log_z[1]) and np.allclose(node[1].sum(axis=1), 1.0)
    path, score = viterbi(np.where(mask, emis, -np.inf)[0], trans, start, end, None, backend)
    assert score == -np.inf and len(path) == 4 and set(path) <= {0, 1, 2}


@BACKENDS
def test_empty_batch(backend):
    emis, trans, start, end = _potentials(2, 4, 3)
    result = forward_backward_batch(emis[:0], trans, start, end, backend=backend)
    assert [x.shape for x in result] == [(0,), (0, 4, 3), (0, 3, 3)]


@needs_c
def test_scores_of_forbidden_labels_are_not_read():
    emis, trans, start, end = _potentials(2, 5, 3)
    mask = _mask(emis.shape)
    expected = forward_backward_batch(emis, trans, start, end, mask, backend="c")
    emis[~mask] = np.nan
    result = forward_backward_batch(emis, trans, start, end, mask, backend="c")
    assert all(np.array_equal(a, b) for a, b in zip(result, expected))


@needs_c
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_forward_backward_with_infinite_and_missing_scores():
    huge = np.full((1, 3, 3), 1e308)  # the sum of the scores is infinite
    _assert_same_forward_backward((huge,) + _potentials(1, 3, 3)[1:])
    for value in (-np.inf, np.inf, np.nan):
        emis, trans, start, end = _potentials(2, 4, 3)
        emis[0, 1, 2] = value
        _assert_same_forward_backward((emis, trans, start, end))
        emis, trans, start, end = _potentials(2, 4, 3)
        trans[1, 2] = value
        _assert_same_forward_backward((emis, trans, start, end))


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


@BACKENDS
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("position", range(4))
def test_viterbi_rejects_nan_and_inf(position, value, backend):
    emis, trans, start, end = _potentials(1, 4, 3)
    args = [emis[0], trans, start, end]
    args[position].flat[-1] = value
    with pytest.raises(ValueError, match=r"must not be NaN or \+inf"):
        viterbi(*args, backend=backend)


@BACKENDS
@pytest.mark.parametrize("log_floor", [np.nan, np.inf, 0.5])
def test_viterbi_rejects_invalid_floors(log_floor, backend):
    emis, trans, start, end = _potentials(1, 4, 3)
    with pytest.raises(ValueError, match="log_floor must be at most 0"):
        viterbi(emis[0], trans, start, end, log_floor, backend)


@BACKENDS
def test_normalised_viterbi_gives_the_floor_to_impossible_steps(backend):
    emis, trans, start, end = np.zeros((3, 2)), np.zeros((2, 2)), np.zeros(2), np.zeros(2)
    emis[1] = -np.inf
    path, score = viterbi(emis, trans, start, end, -5.0, backend)
    assert path == [0, 0, 0] and np.isclose(score, -5.0 + 2 * np.log(0.5))
    assert viterbi(emis, trans, start, end, -np.inf, backend)[1] == -np.inf


@BACKENDS
def test_viterbi_ties_are_decided_from_the_last_label(backend):
    # (0, 1) and (1, 0) have the same score; the last label decides first
    trans = np.array([[-1.0, 0.0], [0.0, -1.0]])
    zeros = np.zeros((2, 2))
    assert viterbi(zeros, trans, zeros[0], zeros[0], backend=backend) == ([1, 0], 0.0)


@BACKENDS
def test_viterbi_prefers_the_first_label_in_a_tie(backend):
    zeros = np.zeros((4, 3))
    path, score = viterbi(zeros, zeros[:3, :3], zeros[0], zeros[0], backend=backend)
    assert path == [0, 0, 0, 0] and score == 0.0


@BACKENDS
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


@pytest.mark.parametrize("backend", [pytest.param("c", marks=needs_c), "python"])
def test_wrong_shapes_are_rejected(backend):
    emis, trans, start, end = _potentials(2, 4, 3)
    with pytest.raises(ValueError, match="trans has a wrong shape"):
        forward_backward_batch(emis, trans[:2], start, end, backend=backend)
    with pytest.raises(ValueError, match="mask has a wrong shape"):
        mask = np.ones((2, 3, 3), dtype=bool)
        forward_backward_batch(emis, trans, start, end, mask, backend=backend)
    with pytest.raises(ValueError, match="end has a wrong shape"):
        viterbi(emis[0], trans, start, end[:2], backend=backend)
    with pytest.raises(ValueError, match="start has a wrong shape"):
        viterbi(emis[0], trans, start[:1], end, backend=backend)  # NumPy would repeat it
    with pytest.raises(ValueError, match="at least one step"):
        forward_backward_batch(emis[:, :0], trans, start, end, backend=backend)
    with pytest.raises(ValueError, match="at least one step"):
        viterbi(emis[0, :0], trans, start, end, backend=backend)


def _misaligned(x):
    """Return a copy of x that starts one byte after an aligned address."""
    raw = np.empty(x.nbytes + 1, dtype=np.uint8)
    copy = raw[1:].view(x.dtype).reshape(x.shape)
    copy[...] = x
    assert not copy.flags.aligned
    return copy


@needs_c
def test_c_accepts_misaligned_and_non_contiguous_arrays():
    args = _potentials(2, 4, 3)
    expected = forward_backward_batch(*args, backend="c")
    spaced = [np.repeat(x, 2, axis=-1)[..., ::2] for x in args]
    for other in ([_misaligned(x) for x in args], spaced):
        result = forward_backward_batch(*other, backend="c")
        assert all(np.array_equal(a, b) for a, b in zip(result, expected))


@needs_c
def test_c_interface_checks_the_arrays():
    """The module is called directly, without the conversions of kernels.py."""

    def arrays():
        return [
            np.zeros((2, 4, 3)), np.zeros((3, 3)), np.zeros(3), np.zeros(3),
            np.empty(2), np.empty((2, 4, 3)), np.empty((2, 3, 3)),
            np.ones((2, 4, 3), dtype=bool),
        ]

    run = kernels._ckernels.forward_backward
    run(*arrays())
    bad = {
        0: [np.zeros((2, 4, 3), np.float32), np.zeros((4, 3)), _misaligned(arrays()[0])],
        1: [np.zeros((3, 3), np.int64), np.zeros((3, 3), ">f8")],
        4: [np.empty(3)],
        7: [np.ones((2, 4, 3), np.uint8)],
    }
    for position, values in bad.items():
        for value in values:
            args = arrays()
            args[position] = value
            with pytest.raises(ValueError, match="wrong shape, type or alignment"):
                run(*args)
    # Misaligned, but with the type "d" (NumPy would export it as "=d")
    raw = np.zeros(32, dtype=np.uint8)
    offset = (1 - raw.ctypes.data) % 8
    args = arrays()
    args[2] = memoryview(raw[offset : offset + 24]).cast("d")
    assert args[2].format == "d" and args[2].shape == (3,)
    with pytest.raises(ValueError, match="start has a wrong"):
        run(*args)
    for position, value in [(0, np.asfortranarray(np.zeros((2, 4, 3)))), (0, [1.0])]:
        args = arrays()
        args[position] = value
        with pytest.raises((ValueError, BufferError, TypeError)):
            run(*args)
    args = arrays()
    args[5].flags.writeable = False
    with pytest.raises((ValueError, BufferError)):
        run(*args)


@needs_c
def test_c_interface_rejects_overlapping_outputs():
    emis, trans, start, end = _potentials(2, 4, 3)
    log_z, node, edge = np.empty(2), np.empty(emis.shape), np.empty((2, 3, 3))
    run = kernels._ckernels.forward_backward
    with pytest.raises(ValueError, match="node overlaps emis"):
        run(emis, trans, start, end, log_z, emis, edge, None)
    memory = np.empty(40)
    partial = memory[:24].reshape(emis.shape), memory[20:38].reshape(edge.shape)
    with pytest.raises(ValueError, match="node overlaps edge"):
        run(emis, trans, start, end, log_z, *partial, None)
    run(emis, trans, start, start, log_z, node, edge, None)  # inputs may be shared


@needs_c
def test_c_runs_in_several_threads():
    problems = [_potentials(3, 30, 8, scale, seed) for seed in range(20) for scale in (1, 1e3)]

    def solve(args):
        emis, *rest = args
        return forward_backward_batch(*args, backend="c"), viterbi(emis[0], *rest, backend="c")

    expected = [solve(args) for args in problems]
    with ThreadPoolExecutor(8) as pool:
        for (a, b), (c, d) in zip(pool.map(solve, problems * 5), expected * 5):
            assert all(np.array_equal(x, y) for x, y in zip(a, c)) and b == d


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
@pytest.mark.speed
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
