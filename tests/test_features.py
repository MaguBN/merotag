"""Tests of the exact features, written by hand from docs/features.md."""
import pytest

from tn_seq_label import FeatureConfig, Sequence, sequence_features

TWO_LINES = Sequence([["The", "old", "dog"], ["it", "barks"]])
TOKEN = {
    "old": {"bias", "w=old", "cls=WORD", "pre2=ol", "suf2=ld"},
    "barks": {"bias", "w=barks", "cls=WORD", "pre2=ba", "suf2=ks", "pre3=bar", "suf3=rks"},
}
POSITION = {
    "old": {"pos=1", "rpos=1", "llen=3", "pos=1|cls=WORD"},
    "barks": {"pos=1", "rpos=0", "llen=2", "pos=1|cls=WORD", "EOL"},
}
NEXT = {
    "old": {"w-1=The", "c-1=TITLE", "w+1=dog", "c+1=WORD"},
    "barks": {"w-1=it", "c-1=WORD", "w+1=<EOL>"},
}
FURTHER = {"old": {"w-2=<BOL>", "w+2=<EOL>"}, "barks": {"w-2=<BOL>", "w+2=<EOL>"}}
PAIRS = {
    "old": {"w-1|w=The|old", "w|w+1=old|dog"},
    "barks": {"w-1|w=it|barks", "w|w+1=barks|<EOL>"},
}
BAG = {
    "old": {"line0=The", "inline=The", "inline=old", "inline=dog", "line0|w=The|old"},
    "barks": {"line0=it", "inline=it", "inline=barks", "line0|w=it|barks"},
}
CROSS = {
    "old": {"first_line", "prevline0=<BOS>", "nextline0=it", "lineidx=0", "rlineidx=1"},
    "barks": {"last_line", "prevline0=The", "nextline0=<EOS>", "lineidx=1", "rlineidx=0"},
}


def _features(seq, token, **options):
    """Return the features of ``token``, which must not be repeated."""
    features = sequence_features(seq, FeatureConfig(**options))[seq.tokens.index(token)]
    assert len(features) == len(set(features))
    return set(features)


@pytest.mark.parametrize("token", ["old", "barks"])
@pytest.mark.parametrize(
    "options, groups",
    [
        ({}, [TOKEN, POSITION, NEXT, FURTHER, PAIRS, BAG, CROSS]),
        ({"window": 1}, [TOKEN, POSITION, NEXT, PAIRS, BAG, CROSS]),
        ({"window": 0}, [TOKEN, POSITION, PAIRS, BAG, CROSS]),
        ({"line_bag": False}, [TOKEN, POSITION, NEXT, FURTHER, PAIRS, CROSS]),
        ({"cross_line": False}, [TOKEN, POSITION, NEXT, FURTHER, PAIRS, BAG]),
    ],
)
def test_groups_of_features(token, options, groups):
    assert _features(TWO_LINES, token, **options) == set().union(*(g[token] for g in groups))


def test_identity_only_ignores_the_other_options():
    cfg = FeatureConfig(identity_only=True, word_tracking=True, line_flow=True)
    assert sequence_features(TWO_LINES, cfg)[1] == ["bias", "w=old"]


@pytest.mark.parametrize("n", range(1, 9))
def test_limits_of_positions(n):
    words = [f"t{k}" for k in range(n)]
    for k, features in enumerate(sequence_features(Sequence([words]))):
        near = min(k, 4), min(n - 1 - k, 4)
        assert {f"pos={near[0]}", f"rpos={near[1]}", f"llen={min(n, 6)}"} <= set(features)
        assert ("BOL" in features, "EOL" in features) == (k == 0, k == n - 1)
        assert "has_digit" in features
        assert not {"first_line", "last_line"} & set(features)


def test_limits_of_line_numbers():
    seq = Sequence([[f"t{k}"] for k in range(12)])
    for k, features in enumerate(sequence_features(seq)):
        assert f"lineidx={min(k, 8)}" in features
        assert f"rlineidx={min(11 - k, 8)}" in features
        assert ("first_line" in features, "last_line" in features) == (k == 0, k == 11)
        assert ("prevline0=" + (f"t{k - 1}" if k else "<BOS>")) in features
        assert ("nextline0=" + (f"t{k + 1}" if k < 11 else "<EOS>")) in features


def test_affix_lengths():
    features = _features(Sequence([["abcd"]]), "abcd", affixes=(1, 3, 4))
    affixes = {f for f in features if f.startswith(("pre", "suf"))}
    assert affixes == {"pre1=a", "suf1=d", "pre3=abc", "suf3=bcd"}


def test_neighbours_of_lines_without_tokens():
    features = _features(Sequence([["a"], [], ["b"]]), "b")
    assert {"prevline0=<EMPTY>", "nextline0=<EOS>", "lineidx=2"} <= features


TRACKED = Sequence([["var1", "a", "b"], ["var2", "c", "var1_9"], ["x", "var2"], ["var1"]])
# Each entry has the features added by word_tracking and by line_flow
TRACKED_FEATURES = [
    (
        "word_seen=False word_src=<NONE>",
        "role=HEAD role|w=HEAD|var1 head_from=a head_from=b head_nbody=2",
    ),
    ("", "role=BODY role|w=BODY|a body_gov=<NONE>"),
    ("", "role=BODY role|w=BODY|b body_gov=a"),
    (
        "word_seen=False word_src=<NONE>",
        "role=HEAD role|w=HEAD|var2 head_from=c head_from=var1_9 head_nbody=2 "
        "hist=a hist=b hist|HEAD=a hist|HEAD=b",
    ),
    ("", "role=BODY role|w=BODY|c body_gov=<NONE> hist=a hist=b hist|BODY=a hist|BODY=b"),
    (
        "word_seen=True word_src=a word_from=a word_from=b",
        "role=BODY role|w=BODY|var1_9 body_gov=c hist=a hist=b hist|BODY=a hist|BODY=b",
    ),
    (
        "",
        "role=OTHER role|w=OTHER|x hist=a hist=b hist=c "
        "hist|OTHER=a hist|OTHER=b hist|OTHER=c",
    ),
    (
        "word_seen=True word_src=c word_from=a word_from=b word_from=c",
        "role=OTHER role|w=OTHER|var2 hist=a hist=b hist=c "
        "hist|OTHER=a hist|OTHER=b hist|OTHER=c",
    ),
    (
        "word_seen=True word_src=a word_from=a word_from=b",
        "role=OTHER role|w=OTHER|var1 hist=a hist=b hist=c hist=x "
        "hist|OTHER=a hist|OTHER=b hist|OTHER=c hist|OTHER=x",
    ),
]


@pytest.mark.parametrize("flow", [False, True])
@pytest.mark.parametrize("tracking", [False, r"var\d+"])
def test_tracked_words_and_line_flow(tracking, flow):
    base = sequence_features(TRACKED)
    cfg = FeatureConfig(word_tracking=tracking, line_flow=flow)
    for before, after, (words, lines) in zip(
        base, sequence_features(TRACKED, cfg), TRACKED_FEATURES
    ):
        expected = set(words.split() if tracking else [])
        if flow and tracking:
            expected |= set(lines.split())
        added = set(after) - set(before)
        if flow and not tracking:  # words of earlier lines, without roles
            assert all(f.startswith("hist=") for f in added)
        else:
            assert added == expected
        assert set(before) <= set(after)


def test_line_flow_without_tracked_words():
    features = sequence_features(TRACKED, FeatureConfig(line_flow=True))
    history = [{f[5:] for f in pos if f.startswith("hist=")} for pos in features]
    first, second = {"var1", "a", "b"}, {"var1", "a", "b", "var2", "c", "var1_9"}
    assert history == [set()] * 3 + [first] * 3 + [second] * 2 + [second | {"x"}]
    assert not any(f.startswith(("role", "hist|")) for pos in features for f in pos)


def test_tracked_word_with_only_tracked_sources():
    seq = Sequence([["v1", "v2"], ["v1"]])
    features = sequence_features(seq, FeatureConfig(word_tracking=r"v\d"))[2]
    assert "word_src=<TRACKED>" in features
    assert not any(f.startswith("word_from") for f in features)


def test_all_words_are_tracked():
    seq = Sequence([["a", "b", "a"], ["b", "c"]])
    features = sequence_features(seq, FeatureConfig(word_tracking=True))
    seen = [f for pos in features for f in pos if f.startswith("word_")]
    assert seen == [f"word_seen={v}" for v in (False, False, True, True, False)]


def test_features_follow_the_order_of_the_sequence():
    reverse = Sequence(TWO_LINES.lines, order=TWO_LINES.order[::-1])
    assert sequence_features(reverse) == sequence_features(TWO_LINES)[::-1]
