"""Correctness tests for LinearChainCRF and sparse feature extraction."""
import itertools

import numpy as np
import pytest
from scipy import sparse
from scipy.special import logsumexp

from tn_seq_label import (
    CRFConfig,
    FeatureConfig,
    LinearChainCRF,
    Sequence,
    forward_backward,
    parse_ann_text,
    sequence_features,
    sequence_score,
    token_class,
    viterbi,
)
from tn_seq_label import crf as crf_module

RNG = np.random.default_rng(0)


def random_potentials(n_steps, n_labels, rng=RNG):
    return (
        rng.normal(size=(n_steps, n_labels)),
        rng.normal(size=(n_labels, n_labels)),
        rng.normal(size=n_labels),
        rng.normal(size=n_labels),
    )


def brute_force(emis, trans, start, end, mask=None):
    n_steps, n_labels = emis.shape
    paths, scores = [], []
    for y in itertools.product(range(n_labels), repeat=n_steps):
        if mask is not None and not all(mask[t, y[t]] for t in range(n_steps)):
            continue
        paths.append(y)
        scores.append(sequence_score(emis, trans, start, end, y))
    return paths, np.array(scores)


@pytest.mark.parametrize("n_steps,n_labels", [(1, 3), (2, 2), (4, 3), (5, 2)])
def test_partition_function_and_marginals_vs_brute_force(n_steps, n_labels):
    emis, trans, start, end = random_potentials(n_steps, n_labels)
    log_z, node, edge = forward_backward(emis, trans, start, end)
    paths, scores = brute_force(emis, trans, start, end)
    assert np.isclose(log_z, logsumexp(scores))
    p = np.exp(scores - logsumexp(scores))
    bf_node = np.zeros((n_steps, n_labels))
    bf_edge = np.zeros((n_labels, n_labels))
    for y, py in zip(paths, p):
        for t in range(n_steps):
            bf_node[t, y[t]] += py
        for t in range(1, n_steps):
            bf_edge[y[t - 1], y[t]] += py
    assert np.allclose(node, bf_node)
    assert np.allclose(edge, bf_edge)
    assert np.allclose(node.sum(axis=1), 1.0)


def test_masked_partition_function():
    n_steps, n_labels = 4, 3
    emis, trans, start, end = random_potentials(n_steps, n_labels)
    mask = np.ones((n_steps, n_labels), dtype=bool)
    mask[1] = [False, True, False]
    mask[3] = [True, False, True]
    log_zc, node, _ = forward_backward(emis, trans, start, end, mask)
    _, scores = brute_force(emis, trans, start, end, mask)
    assert np.isclose(log_zc, logsumexp(scores))
    assert np.allclose(node.sum(axis=1), 1.0)
    assert np.all(node[~mask] == 0)


@pytest.mark.parametrize("n_steps,n_labels", [(1, 4), (3, 3), (6, 2)])
def test_viterbi_vs_brute_force(n_steps, n_labels):
    for _ in range(5):
        emis, trans, start, end = random_potentials(n_steps, n_labels)
        path, score = viterbi(emis, trans, start, end)
        paths, scores = brute_force(emis, trans, start, end)
        assert tuple(path) == paths[int(np.argmax(scores))]
        assert np.isclose(score, scores.max())


def _toy_sequences():
    data = [
        "the::DET dog::NOUN barks::VERB\nit::PRON runs::VERB",
        "a::DET cat::NOUN\nshe::PRON sleeps::VERB",
        "the::DET cat::NOUN sees::VERB\na::DET dog::NOUN",
        "she::PRON sees::VERB the::DET dog::NOUN\nit::PRON barks::VERB",
    ]
    return [parse_ann_text(d, name=str(k)) for k, d in enumerate(data)]


def _prepared(model, seqs):
    model.labels = sorted({y for s in seqs for y in s.y if y is not None})
    feats = model._featurise(seqs)
    model.index = model.index.__class__(1).fit(feats)
    X = sparse.vstack([model.index.transform(f) for f in feats]).tocsr()
    offsets = np.cumsum([0] + [len(s) for s in seqs])
    masks = model._masks(seqs, model.labels)
    return X, offsets, masks


@pytest.mark.parametrize("with_unknown", [False, True])
def test_gradient_vs_finite_differences(with_unknown):
    seqs = _toy_sequences()[:3]
    if with_unknown:
        seqs[0].labels[1][0] = None
        seqs[2].labels[0][1] = None
    model = LinearChainCRF(c2=0.3, features=FeatureConfig(window=1, affixes=(2,)))
    X, offsets, masks = _prepared(model, seqs)
    assert with_unknown == any((m.sum(axis=1) > 1).any() for m in masks)
    n = (
        len(model.index) * len(model.labels)
        + len(model.labels) ** 2
        + 2 * len(model.labels)
    )
    theta = np.random.default_rng(1).normal(scale=0.5, size=n)
    _, grad = model._objective(theta, X, offsets, masks)
    eps = 1e-6
    num = np.zeros(n)
    for k in range(n):
        d = np.zeros(n)
        d[k] = eps
        num[k] = (
            model._objective(theta + d, X, offsets, masks)[0]
            - model._objective(theta - d, X, offsets, masks)[0]
        ) / (2 * eps)
    assert np.allclose(grad, num, rtol=1e-5, atol=1e-6), np.abs(grad - num).max()


def test_fully_labelled_objective_matches_constrained_forward_backward(monkeypatch):
    seqs = _toy_sequences() + [parse_ann_text("it::PRON"), parse_ann_text("a::DET")]
    model = LinearChainCRF(c2=0.0, features=FeatureConfig(identity_only=True))
    X, offsets, masks = _prepared(model, seqs)
    weights = np.arange(1.0, len(seqs) + 1)
    sizes = (len(model.index), len(model.labels))
    n = sum(int(np.prod(shape)) for shape in model._shapes(*sizes))
    theta = np.random.default_rng(2).normal(size=n)

    W, U, s, e = model._unpack(theta, *sizes)
    E = X @ W
    expected, gE, gU = 0.0, np.zeros_like(E), np.zeros_like(U)
    for k, (mask, w) in enumerate(zip(masks, weights)):
        rows = slice(offsets[k], offsets[k + 1])
        log_z, node, edge = forward_backward(E[rows], U, s, e)
        log_zc, cnode, cedge = forward_backward(E[rows], U, s, e, mask)
        expected += w * (log_z - log_zc)
        gE[rows] = w * (node - cnode)
        gU += w * (edge - cedge)
    gs, ge = gE[offsets[:-1]].sum(axis=0), gE[offsets[1:] - 1].sum(axis=0)
    expected_grad = model._pack(X.T @ gE, gU, gs, ge)

    calls = []
    original = crf_module.forward_backward_batch

    def counted(emis, trans, start, end, mask=None, backend="auto"):
        calls.append(mask)
        return original(emis, trans, start, end, mask, backend)

    monkeypatch.setattr(crf_module, "forward_backward_batch", counted)
    value, grad = model._objective(theta, X, offsets, masks, weights)
    assert np.isclose(value, expected, rtol=1e-12)
    assert np.allclose(grad, expected_grad, rtol=0, atol=1e-10)
    assert calls and all(mask is None for mask in calls)


def test_none_labels_marginalised_in_training():
    seqs = _toy_sequences()
    seqs[1].labels[1][1] = None
    m = LinearChainCRF(c2=0.1).fit(seqs)
    assert None not in m.labels
    ll = m.log_likelihood(seqs[1])
    assert ll <= 0.0
    full = parse_ann_text("a::DET cat::NOUN\nshe::PRON sleeps::VERB")
    assert ll >= m.log_likelihood(full) - 1e-9


def test_overfits_toy_dataset_and_marginals_sum_to_one():
    seqs = _toy_sequences()
    m = LinearChainCRF(c2=1e-3, max_iter=500).fit(seqs)
    for s in seqs:
        assert m.predict_one(s) == s.y
        for row in m.marginals(s):
            assert np.isclose(sum(row.values()), 1.0)
    assert m.predict_one(Sequence([])) == []
    assert m.marginals(Sequence([])) == []


def test_identity_only_overfits_toy():
    seqs = _toy_sequences()
    m = LinearChainCRF(c2=1e-3, features=FeatureConfig(identity_only=True)).fit(seqs)
    acc = np.mean([p == g for s in seqs for p, g in zip(m.predict_one(s), s.y)])
    assert acc > 0.8


def test_save_load_round_trip(tmp_path):
    seqs = _toy_sequences()
    cfg = CRFConfig(c2=0.5, features=FeatureConfig(window=1))
    m = LinearChainCRF(config=cfg).fit(seqs)
    p = tmp_path / "crf.json"
    m.save(p)
    m2 = LinearChainCRF.load(p)
    assert m2.labels == m.labels and m2.config == m.config
    for s in seqs:
        assert m2.predict_one(s) == m.predict_one(s)
        a, b = m.marginals(s), m2.marginals(s)
        assert all(np.isclose(x[k], y[k]) for x, y in zip(a, b) for k in x)


@pytest.mark.parametrize(
    "expected,tokens",
    [
        ("NUM", ["4096", "-3.5", "1,000.5"]),
        ("PUNCT", [".", "...", "(", "€"]),
        ("UPPER", ["NATO", "U.S.", "COVID-19"]),
        ("TITLE", ["Lisbon", "I", "Évora", "McDonald"]),
        ("MIXED", ["iPhone", "eBay"]),
        ("WORD", ["dog", "var1", "spec_x", "3rd", "água"]),
    ],
)
def test_token_class(expected, tokens):
    assert [token_class(t) for t in tokens] == [expected] * len(tokens)


def test_word_tracking_and_line_flow_on_text():
    s = Sequence([["the", "dog", "sees", "the", "cat"], ["the", "cat", "runs"]])
    f = sequence_features(s, FeatureConfig(word_tracking=True, line_flow=True))
    seen = ["word_seen=True" in pos for pos in f]
    assert seen == [False, False, False, True, False, True, True, False]
    assert not any(x.startswith("hist") for pos in f[:5] for x in pos)
    assert {"hist=the", "hist=dog", "hist=sees", "hist=cat"} <= set(f[5])
    prefixes = ("word_src", "word_from", "role", "head_", "body_")
    assert not any(x.startswith(prefixes) for pos in f for x in pos)


def test_word_tracking_and_line_flow_with_pattern():
    s = Sequence([["var1", "read"], ["var2", "round", "var1_0"], ["print", "var2"]])
    f = sequence_features(s, FeatureConfig(word_tracking=r"var\d+", line_flow=True))
    assert "BOL" in f[2] and "EOL" in f[4] and "first_line" in f[0]
    assert "word_seen=False" in f[0] and "word_src=<NONE>" in f[0]
    assert "word_seen=True" in f[4] and "word_src=read" in f[4]
    assert "word_from=round" in f[6] and "word_from=read" in f[6]
    assert not any(x.startswith("word_") for x in f[1])
    assert "role=HEAD" in f[2] and "head_from=round" in f[2]
    assert "role=BODY" in f[4] and "body_gov=round" in f[4]
    assert "role=OTHER" in f[5] and "hist=read" in f[5] and "hist=round" in f[5]
    assert "hist=var1" not in f[5]


def test_weights_must_match_number_of_sequences():
    seqs = _toy_sequences()
    with pytest.raises(ValueError, match="2 weights for 4 sequences"):
        LinearChainCRF().fit(seqs, weights=[1.0, 2.0])


def test_cross_line_features_need_several_lines():
    names = ("first_line", "last_line", "prevline0", "nextline0", "lineidx", "rlineidx")
    single = sequence_features(Sequence([["the", "dog"]]))
    assert not any(f.startswith(names) for pos in single for f in pos)
    several = sequence_features(Sequence([["the", "dog"], ["it", "runs"]]))
    assert all(sum(f.startswith(names) for f in pos) >= 4 for pos in several)


def test_optional_features_are_off_by_default():
    s = Sequence([["the", "dog"], ["the", "cat"]])
    optional = ("word_", "role", "body_", "head_", "hist")
    assert not any(f.startswith(optional) for pos in sequence_features(s) for f in pos)


@pytest.mark.parametrize("word_tracking", [False, True, "it|she"])
def test_optional_features_are_saved(tmp_path, word_tracking):
    cfg = FeatureConfig(word_tracking=word_tracking, line_flow=True)
    path = tmp_path / "crf.json"
    seqs = _toy_sequences()
    model = LinearChainCRF(features=cfg).fit(seqs)
    model.save(path)
    loaded = LinearChainCRF.load(path)
    assert loaded.cfg == cfg
    assert loaded.predict(seqs) == model.predict(seqs)
