"""Tests with random data, against independent calculations and known properties."""
import csv
import itertools
import json
import math
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from tn_seq_label import (
    HMM,
    MEMM,
    FeatureConfig,
    FeatureIndex,
    LinearChainCRF,
    Sequence,
    load_data,
    natural_predictions,
    sequence_features,
    token_class,
)

SEEDS = range(5)
MODELS = [HMM, MEMM, LinearChainCRF]
IDENTITY = FeatureConfig(identity_only=True)
# Tokens that are difficult for at least one file format or Python function
HARD = [
    '"', "'", ",", ";", '""', "a,b", "#", "-", "_", "{}", "[1]", "null", "NaN", "None", "1",
    "0.5", "\\n", "\\", "%s", "é", "ß", "İ", "日本語", "🙂", "a\u0301", "::", "a::b", "<BOL>",
    "=", "|", "w=x", "-DOCSTART", "true", "/", "var1", "\u200b", "١٢",
]


def _corpus(seed, size=12, vocabulary="abcdefg", labels="XYZ", unknown=0.0, longest=5):
    rng = random.Random(seed)
    tokens, gold = [], []
    for _ in range(size):
        n = rng.randint(1, longest)
        tokens.append([rng.choice(vocabulary) for _ in range(n)])
        gold.append([None if rng.random() < unknown else rng.choice(labels) for _ in range(n)])
    gold[0] = [labels[k % len(labels)] for k in range(len(gold[0]))]
    return tokens, gold


# ---------------------------------------------------------------- HMM


@pytest.mark.parametrize("unknown", [0.0, 0.3])
@pytest.mark.parametrize("seed", SEEDS)
def test_hmm_probabilities_follow_the_definition(seed, unknown):
    X, Y = _corpus(seed, unknown=unknown)
    alpha = 0.5
    model = HMM(alpha).fit(X, Y)
    labels = sorted({lab for y in Y for lab in y if lab})
    words = {w for x, y in zip(X, Y) for w, lab in zip(x, y) if lab}
    first = Counter(y[0] for y in Y if y[0])
    pairs = Counter(p for y in Y for p in zip(y, y[1:]) if None not in p)
    emitted = Counter((lab, w) for x, y in zip(X, Y) for w, lab in zip(x, y) if lab)
    L = len(labels)
    assert model.labels == labels
    for i, a in enumerate(labels):
        p = (first[a] + alpha) / (sum(first.values()) + alpha * L)
        assert model.start[i] == pytest.approx(math.log(p))
        after = sum(pairs[a, b] for b in labels)
        total = sum(emitted[a, w] for w in words)
        assert model.unk[i] == pytest.approx(
            math.log(alpha / (total + alpha * (len(words) + 1)))
        )
        for j, b in enumerate(labels):
            p = (pairs[a, b] + alpha) / (after + alpha * L)
            assert model.trans[i, j] == pytest.approx(math.log(p))
    assert np.allclose(np.exp(model.trans).sum(axis=1), 1.0)
    assert np.exp(model.start).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_hmm_predicts_the_most_likely_sequence(seed):
    X, Y = _corpus(seed)
    model = HMM(0.1).fit(X, Y)

    def log_prob(tokens, path):
        total = model.start[path[0]] + sum(model.trans[a, b] for a, b in zip(path, path[1:]))
        for tok, k in zip(tokens, path):
            count = model.emit[model.labels[k]].get(tok, 0)
            total += math.log((count + model.alpha) / model.den[k])
        return total

    for tokens in [*X, ["unseen", "a"]]:
        best = max(itertools.product(range(3), repeat=len(tokens)), key=lambda p: log_prob(tokens, p))
        predicted = [model.labels.index(lab) for lab in model.predict_one(tokens)]
        assert log_prob(tokens, predicted) == pytest.approx(log_prob(tokens, best))


@pytest.mark.parametrize("seed", SEEDS)
def test_hmm_update_in_any_number_of_parts(seed):
    X, Y = _corpus(seed, size=20, unknown=0.1)
    whole = HMM().fit(X, Y)
    cuts = [0, *sorted(random.Random(seed).sample(range(1, 20), 3)), 20]
    parts = HMM().fit(X[: cuts[1]], Y[: cuts[1]])
    for a, b in zip(cuts[1:], cuts[2:]):
        parts.update(X[a:b], Y[a:b])
    assert np.array_equal(parts.trans, whole.trans) and parts.den == whole.den
    assert parts.emit == whole.emit and parts.labels == whole.labels


# ---------------------------------------------------------------- MEMM


@pytest.mark.parametrize("C", [0.2, 5.0])
@pytest.mark.parametrize("class_weight", [None, "balanced"])
@pytest.mark.parametrize("seed", SEEDS)
def test_memm_update_reaches_the_minimum(seed, class_weight, C):
    """The result is compared with a direct solution by another method."""
    X, Y = _corpus(seed, size=8, vocabulary="ab", longest=3)
    new_x, new_y = _corpus(seed + 50, size=6, vocabulary="ab", longest=3)
    model = MEMM(C, 2000, class_weight, features=IDENTITY).fit(X, Y)
    before = np.vstack([model.W, model.P, model.b])
    model.update(new_x, new_y)
    after = np.vstack([model.W, model.P, model.b])

    feats, previous, targets = model._examples(
        model._labelled(load_data(new_x, new_y)), model.labels
    )
    rows = np.hstack(
        [model.index.transform(feats).toarray(), previous.toarray(), np.ones((len(feats), 1))]
    )
    weights = np.ones(len(targets))
    if class_weight:
        counts = Counter(targets)
        weights = np.array([len(targets) / (len(counts) * counts[t]) for t in targets])

    def loss(theta):
        theta = theta.reshape(before.shape)
        scores = rows @ theta
        nll = logsumexp(scores, axis=1) - scores[range(len(targets)), targets]
        return weights @ nll + 0.5 / model.C * ((theta - before) ** 2).sum()

    best = minimize(loss, before.ravel(), method="BFGS", options={"gtol": 1e-6})
    assert loss(after.ravel()) == pytest.approx(best.fun, rel=1e-5)
    assert loss(after.ravel()) < loss(before.ravel())


@pytest.mark.parametrize("seed", SEEDS)
def test_memm_predicts_the_most_likely_sequence(seed):
    X, Y = _corpus(seed)
    model = MEMM(prob_floor=1e-3).fit(X, Y)

    def log_prob(tokens, path):
        rows = model.index.transform(sequence_features(Sequence([tokens]), model.cfg)) @ model.W
        total = 0.0
        for row, before, k in zip(rows, (3, *path), path):
            total += math.log(max(softmax(row + model.b + model.P[before])[k], 1e-3))
        return total

    for tokens in X[:6]:
        paths = itertools.product(range(3), repeat=len(tokens))
        best = max(log_prob(tokens, p) for p in paths)
        predicted = [model.labels.index(lab) for lab in model.predict_one(tokens)]
        assert log_prob(tokens, predicted) == pytest.approx(best)


# ---------------------------------------------------------------- CRF


@pytest.mark.parametrize("unknown", [0.0, 0.3])
@pytest.mark.parametrize("seed", SEEDS)
def test_crf_objective_is_the_sum_of_log_likelihoods(seed, unknown):
    X, Y = _corpus(seed, unknown=unknown)
    weights = np.random.default_rng(seed).uniform(0.5, 2, len(X))
    model = LinearChainCRF(c2=0.7).fit(X, Y, weights=weights)
    total = -sum(
        w * model.log_likelihood(list(zip(x, y))) for x, y, w in zip(X, Y, weights)
    )
    squares = sum((a**2).sum() for a in (model.W, model.U, model.s, model.e))
    assert model.opt_result.fun == pytest.approx(total + 0.35 * squares, rel=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_crf_training_reaches_a_minimum(seed):
    X, Y = _corpus(seed)
    model = LinearChainCRF(c2=0.5, tol=1e-9, max_iter=2000).fit(X, Y)
    arrays = (model.W, model.U, model.s, model.e)

    def objective():
        nll = -sum(model.log_likelihood(list(zip(x, y))) for x, y in zip(X, Y))
        return nll + 0.25 * sum((a**2).sum() for a in arrays)

    best = objective()
    rng = np.random.default_rng(seed)
    for array, size in itertools.product(arrays, (1e-2, 1.0)):
        change = rng.normal(scale=size, size=array.shape)
        array += change
        assert objective() > best
        array -= change


@pytest.mark.parametrize("seed", SEEDS)
def test_crf_probabilities_of_all_sequences_sum_to_one(seed):
    X, Y = _corpus(seed)
    model = LinearChainCRF(c2=0.1).fit(X, Y)
    tokens = X[1][:4]
    log_probs = {
        path: model.log_likelihood(list(zip(tokens, path)))
        for path in itertools.product(model.labels, repeat=len(tokens))
    }
    assert logsumexp(list(log_probs.values())) == pytest.approx(0.0, abs=1e-10)
    best = max(log_probs.values())
    assert log_probs[tuple(model.predict_one(tokens))] == pytest.approx(best)

    # Marginals are the total probability of the sequences with that label
    for t, row in enumerate(model.marginals(tokens)):
        for lab, p in row.items():
            same = [v for path, v in log_probs.items() if path[t] == lab]
            assert p == pytest.approx(math.exp(logsumexp(same)))
            partial = [(tok, lab if k == t else None) for k, tok in enumerate(tokens)]
            assert model.log_likelihood(partial) == pytest.approx(math.log(p))


@pytest.mark.parametrize("seed", SEEDS)
def test_crf_weights_are_repetitions(seed):
    X, Y = _corpus(seed)
    counts = [random.Random(seed).randint(1, 3) for _ in X]
    weighted = LinearChainCRF(tol=1e-9).fit(X, Y, weights=counts)
    repeated = LinearChainCRF(tol=1e-9).fit(
        [x for x, n in zip(X, counts) for _ in range(n)],
        [y for y, n in zip(Y, counts) for _ in range(n)],
    )
    assert weighted.opt_result.fun == pytest.approx(repeated.opt_result.fun, rel=1e-9)
    assert np.allclose(weighted.W, repeated.W, atol=1e-3)


def test_crf_weight_zero_has_no_effect_on_predictions():
    X, Y = _corpus(0)
    noise = [["Z"] * len(x) for x in X]
    model = LinearChainCRF(tol=1e-8).fit(X * 2, Y + noise, weights=[1.0] * 12 + [0.0] * 12)
    alone = LinearChainCRF(tol=1e-8).fit(X, Y)
    assert model.opt_result.fun == pytest.approx(alone.opt_result.fun, rel=1e-6)
    assert model.predict(X) == alone.predict(X)


# ---------------------------------------------------------------- All models


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("seed", SEEDS)
def test_order_of_the_sequences_does_not_matter(seed, model_cls):
    X, Y = _corpus(seed)
    order = random.Random(seed).sample(range(len(X)), len(X))
    a = model_cls().fit(X, Y)
    b = model_cls().fit([X[k] for k in order], [Y[k] for k in order])
    assert a.labels == b.labels and a.predict(X) == b.predict(X)


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("seed", SEEDS)
def test_names_of_the_labels_do_not_matter(seed, model_cls):
    X, Y = _corpus(seed)
    names = {"X": "B-日本", "Y": "I 2", "Z": "\u00c9"}  # the same sorted order
    other = model_cls().fit([list(zip(x, [names[v] for v in y])) for x, y in zip(X, Y)])
    expected = [[names[v] for v in y] for y in model_cls().fit(X, Y).predict(X)]
    assert other.predict(X) == expected


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("ext", ["json", "npz", "safetensors"])
def test_difficult_text_survives_a_model_file(tmp_path, model_cls, ext):
    if ext == "safetensors":
        pytest.importorskip("safetensors")
    labels = [HARD[k::3] for k in range(3)]
    model = model_cls().fit([HARD[: len(y)] for y in labels], [[f"{v} " for v in y] for y in labels])
    model.save(tmp_path / f"m.{ext}")
    loaded = model_cls.load(tmp_path / f"m.{ext}")
    assert loaded.labels == model.labels
    assert loaded.predict([HARD]) == model.predict([HARD])


def test_training_is_the_same_in_every_process():
    """Python orders sets of strings differently in each process."""
    code = (
        "import json, random; from tn_seq_label import *\n"
        "r = random.Random(1); X = [r.choices('abcdefgh', k=6) for _ in range(20)]\n"
        "Y = [r.choices('XYZ', k=6) for _ in range(20)]\n"
        "for m in (HMM, MEMM, LinearChainCRF): print(json.dumps(m().fit(X, Y).to_dict()))"
    )
    source = str(Path(sys.modules["tn_seq_label"].__file__).parent.parent)
    results = [
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": source, "PYTHONHASHSEED": seed},
            capture_output=True, text=True, check=True,
        ).stdout
        for seed in ("0", "1")
    ]
    assert results[0].count("\n") == 3 and results[0] == results[1]


# ---------------------------------------------------------------- Data and features


def _random_sequences(seed):
    rng = random.Random(seed)
    out = []
    for _ in range(15):
        tokens = [rng.choice(HARD) for _ in range(rng.randint(1, 8))]
        out.append((tokens, [rng.choice(["A", "B-x", "é", "1"]) for _ in tokens]))
    return out


@pytest.mark.parametrize("ext", ["json", "jsonl", "csv", "tsv", "conll", "conllu"])
@pytest.mark.parametrize("seed", SEEDS)
def test_difficult_tokens_survive_every_file_format(tmp_path, seed, ext):
    expected = _random_sequences(seed)
    path, options = tmp_path / f"a.{ext}", {}
    if ext in ("json", "jsonl"):
        records = [{"tokens": x, "labels": y} for x, y in expected]
        lines = [json.dumps(r, ensure_ascii=bool(seed % 2)) for r in records]
        text = "\n".join(lines) if ext == "jsonl" else "[" + ",".join(lines) + "]"
        path.write_text(text, encoding="utf-8")
    elif ext in ("csv", "tsv"):
        options = {"group_col": "id"}
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t" if ext == "tsv" else ",")
            writer.writerow(["id", "text", "labels"])
            for k, (x, y) in enumerate(expected):
                writer.writerows([k, tok, lab] for tok, lab in zip(x, y))
    else:
        row = "{1} {2}" if ext == "conll" else "{0}\t{1}\t_\t{2}\t_\t_\t_\t_\t_\t_"
        blocks = [
            "\n".join(row.format(k, tok, lab) for k, (tok, lab) in enumerate(zip(x, y), 1))
            for x, y in expected
        ]
        path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    assert [(s.tokens, s.y) for s in load_data(path, **options)] == expected


@pytest.mark.parametrize("sep", ["::", "/", "_", "|", "->", "é"])
def test_difficult_tokens_survive_annotated_text(tmp_path, sep):
    pairs = [(tok, "LAB") for tok in HARD]
    path = tmp_path / "a.txt"
    path.write_text(" ".join(f"{t}{sep}{lab}" for t, lab in pairs), encoding="utf-8")
    seq = load_data(path, sep=sep)[0]
    assert list(zip(seq.tokens, seq.y)) == pairs


@pytest.mark.parametrize("seed", SEEDS)
def test_natural_predictions_undo_any_order(seed):
    rng = random.Random(seed)
    lines = [[f"{i}-{j}" for j in range(rng.randint(0, 4))] for i in range(5)]
    order = [(i, j) for i, ln in enumerate(lines) for j in range(len(ln))]
    rng.shuffle(order)
    seq = Sequence(lines, order=order)
    assert natural_predictions(seq, seq.tokens) == list(itertools.chain(*lines))


@pytest.mark.parametrize("seed", SEEDS)
def test_feature_index_matches_a_direct_calculation(seed):
    rng = random.Random(seed)
    lists = [[rng.choices("abcdefgh", k=4) for _ in range(5)] for _ in range(6)]
    repeats = [rng.randint(1, 3) for _ in lists]
    counts = Counter()
    for feats, n in zip(lists, repeats):
        counts.update({a: n * c for a, c in Counter(itertools.chain(*feats)).items()})
    index = FeatureIndex(min_count=30).fit(lists, repeats)
    assert list(index.attr2id) == sorted(a for a, c in counts.items() if c >= 30)
    new = [["a", "a", "zzz", "h"], []]
    dense = [[float(a in row) for a in index.attr2id] for row in new]
    matrix = index.transform(new)
    assert matrix.has_sorted_indices and np.array_equal(matrix.toarray(), dense)


def test_features_do_not_depend_on_other_sequences():
    seqs = [Sequence([x]) for x, _ in _random_sequences(0)]
    cfg = FeatureConfig(word_tracking=True, line_flow=True)
    together = [sequence_features(s, cfg) for s in seqs]
    assert together == [sequence_features(s, cfg) for s in reversed(seqs)][::-1]


@pytest.mark.parametrize("token", [*HARD, ""])
def test_every_token_has_a_class(token):
    assert token_class(token) in {"NUM", "PUNCT", "UPPER", "TITLE", "MIXED", "WORD"}
