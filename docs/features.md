# Features

`MEMM` and `LinearChainCRF` describe each token with a list of features, such as `w=dog` or `suf2=og`. A feature is present or absent. `HMM` uses only the token.

## `FeatureConfig`

```text
FeatureConfig(window=2, affixes=(2, 3), line_bag=True, cross_line=True,
              word_tracking=False, line_flow=False, identity_only=False)
```

| Option | Type | Default | Uses |
| :--- | :--- | :--- | :--- |
| [`window`](#window) | `int` | `2` | Tokens before and after |
| [`affixes`](#affixes) | `tuple[int, ...]` | `(2, 3)` | First and last characters |
| [`line_bag`](#line_bag) | `bool` | `True` | All the tokens of the line |
| [`cross_line`](#cross_line) | `bool` | `True` | Position of the line and the lines next to it |
| [`word_tracking`](#word_tracking) | `bool` or `str` | `False` | Earlier occurrences of the word |
| [`line_flow`](#line_flow) | `bool` | `False` | Words of all earlier lines |
| [`identity_only`](#identity_only) | `bool` | `False` | Only the token. The options above are ignored |

Raises `TypeError` if a value has another type, and `ValueError` if `window` is negative, a length in `affixes` is below 1, or `word_tracking` is not a valid expression. The options are also attributes of the object, with `affixes` as a tuple.

| Method | Description |
| :--- | :--- |
| `to_dict()` | Returns the values as a `dict` that can be written as JSON |
| `from_dict(d)` | Class method. Creates the object from that `dict`. Missing keys take the defaults, and unknown keys raise `ValueError` |

```python
from tn_seq_label import FeatureConfig, LinearChainCRF, MEMM

memm = MEMM(features=FeatureConfig(identity_only=True))
crf = LinearChainCRF(features=FeatureConfig(window=1, affixes=(1, 2, 3)))
```

A *line* is one of the lists in [`Sequence.lines`](data.md#sequence). A list of tokens is a sequence with one line. Text with several lines is one sequence with several lines, unless `per_line=True` is used.

More features give the model more information, but make it larger and slower, and can make it learn accidents of a small training set.

Accuracy on English parts of speech, with 1,000 training sentences of one line each, and one option changed at a time ([about these numbers](README.md#about-the-measurements)):

| Options | `MEMM` | `LinearChainCRF` | Features |
| :--- | :--- | :--- | :--- |
| Default | 84.9% | 85.2% | 76,781 |
| `window=0` | 83.6% | 85.1% | 58,692 |
| `window=1` | 84.9% | 85.5% | 67,909 |
| `window=3` | 84.5% | 85.0% | 85,415 |
| `affixes=()` | 79.0% | 79.4% | 73,315 |
| `affixes=(1, 2, 3)` | 84.9% | 85.7% | 76,918 |
| `affixes=(1, 2, 3, 4)` | 85.4% | 86.1% | 80,831 |
| `line_bag=False` | **85.9%** | **86.5%** | 57,405 |
| `word_tracking=True` | 84.9% | 85.2% | 76,783 |
| `identity_only=True` | 75.7% | 78.3% | 4,737 |

Affixes matter most in this test, and `line_bag` does more harm than good: for ordinary sentences, start with `line_bag=False`. The sentences have one line, so `cross_line` and `line_flow` have no effect on them.

Options can be combined with the other hyperparameters. `line_bag=False` with `C=10` gave 86.8% (`MEMM`), and with `c2=0.1` gave 87.4% (`LinearChainCRF`), the best result of all the tests.

### `window`

Number of tokens before and after the current one that the model sees, in the same line. For each of them it sees the token and its [class](#token_class).

With `window=1`, the token `dog` in `the dog barks` has the features `w-1=the` and `w+1=barks`. With `window=2` it also has `w-2=<BOL>` and `w+2=<EOL>`, because the line ends there.

- `0`: only the pairs with the previous and the next token (`w-1|w` and `w|w+1`), which are always present.
- `1` or `2`: enough for most data.
- `3` or more: for labels that depend on distant tokens. Every step adds up to four features to each token.

### `affixes`

Lengths of the prefixes and suffixes. With `(2, 3)`, the token `walking` has `pre2=wa`, `suf2=ng`, `pre3=wal`, and `suf3=ing`. A token that is not longer than a length does not get that prefix and suffix.

They help with words that are not in the training data, because endings often tell the kind of word. Without them, the accuracy on these words fell from 69% to 59% (`LinearChainCRF`). Use `()` for no affixes, for example if the tokens are codes or symbols. Add `1` or `4` for languages with rich endings.

### `line_bag`

`True` gives every token the whole set of tokens in its line (`inline=...`) and the first token of the line (`line0=...`), without their position.

It can help if the kind of line decides the labels, as in log lines or commands. In ordinary sentences it gives every token many features that say little about it: with `False`, the models above were better and trained in about two thirds of the time.

### `cross_line`

`True` adds the number of the line, counted from the start and from the end, and the first token of the previous and the next line.

It helps with documents that have a structure, such as a header, a body, and a signature. It has no effect on sequences with one line.

### `word_tracking`

Follows words through the sequence.

- `False`: off.
- `True`: every token gets `word_seen=True` if the same word occurs earlier in the sequence, and `word_seen=False` if it does not.
- A regular expression: only the words that match it at the start of the token are followed. For each of them, the model also sees the words that it was defined from. A line defines the tracked word that it starts with.

Use an expression for names that are defined in the sequence, such as variables in source code:

```python
from tn_seq_label import Sequence, sequence_features

seq = Sequence([["var1", "=", "input"], ["var2", "=", "var1"], ["print", "var2"]])
cfg = FeatureConfig(word_tracking=r"var\d+")
last = sequence_features(seq, cfg)[-1]  # var2 in the last line
assert "word_seen=True" in last
assert "word_from=input" in last  # var2 comes from var1, which comes from input
```

With `var\d+`, the token `var3_1` counts as the word `var3`, the part that matches.

### `line_flow`

`True` gives every token the set of words that occur in earlier lines (`hist=...`). With an expression in `word_tracking`, tracked words are left out of this set, and each token also gets its role in the line: the tracked word that the line starts with (`HEAD`), the rest of that line (`BODY`), or `OTHER`.

Without an expression, it has no effect on the first line or on sequences with one line. In sequences with many lines it creates many features, and training is much slower.

```python
cfg = FeatureConfig(word_tracking=r"var\d+", line_flow=True)
first, *_, last = sequence_features(seq, cfg)
assert "role=HEAD" in first and "role=OTHER" in last
assert "hist=input" in last
```

### `identity_only`

`True` uses only the token itself, and the options above have no effect. The model still uses the previous label (`MEMM`) or the pairs of labels (`LinearChainCRF`).

Training is about ten times faster. Use it for a first experiment, for a comparison with `HMM`, or if the tokens are symbols from a small fixed list.

## List of features

`t` is the token, and `_` in a name stands for a value.

| Feature | Present when | Option |
| :--- | :--- | :--- |
| `bias` | Always | |
| `w=_` | The token is `_` | |
| `cls=_` | [`token_class`](#token_class) of the token is `_` | Not with `identity_only`, like all those below |
| `pre2=_`, `suf2=_` | First or last 2 characters. Only if the token is longer than 2. The same for the other lengths | `affixes` |
| `has_digit` | The token contains a digit | |
| `pos=_`, `rpos=_` | Position from the start or the end of the line, from 0 to 4 (4 is 4 or more) | |
| `llen=_` | Number of tokens in the line, up to 6 (6 is 6 or more) | |
| `pos=_\|cls=_` | Both together | |
| `BOL`, `EOL` | First or last token of the line | |
| `w-1=_`, `w+1=_` | Token 1 position before or after, or `<BOL>` and `<EOL>` outside the line. The same for the other distances | `window` |
| `c-1=_`, `c+1=_` | Class of that token | `window` |
| `w-1\|w=_\|t`, `w\|w+1=t\|_` | The token together with the previous or the next one | |
| `line0=_`, `line0\|w=_\|t` | First token of the line, alone and with the token | `line_bag` |
| `inline=_` | The line contains `_`. One for each different token | `line_bag` |
| `first_line`, `last_line` | The token is in the first or last line | `cross_line` |
| `prevline0=_`, `nextline0=_` | First token of the previous or next line, or `<BOS>` and `<EOS>` outside the sequence, or `<EMPTY>` | `cross_line` |
| `lineidx=_`, `rlineidx=_` | Number of the line from the start or the end, from 0 to 8 | `cross_line` |
| `word_seen=_` | `True` if the word occurs earlier in the sequence, otherwise `False` | `word_tracking` |
| `word_src=_` | First word of the last earlier line that starts with this tracked word. `<NONE>` without such a line, `<TRACKED>` if it has only tracked words | `word_tracking` expression |
| `word_from=_` | Words that reach this tracked word, directly or through other tracked words. One for each | `word_tracking` expression |
| `hist=_` | Word of an earlier line. One for each different word | `line_flow` |
| `role=_`, `role\|w=_\|t` | `HEAD` (tracked word that starts a line), `BODY` (other tokens of that line), or `OTHER` | `line_flow` and expression |
| `head_from=_`, `head_nbody=_` | For `HEAD`: each other token of the line, and their number, up to 4 | `line_flow` and expression |
| `body_gov=_` | For `BODY`: the closest earlier word of the line that is not tracked, or `<NONE>` | `line_flow` and expression |
| `hist\|HEAD=_` | `hist` together with the role. The same for the other roles | `line_flow` and expression |

Lines are those of `Sequence.lines`. Positions always count from left to right, also with `reverse_lines`. With an expression, the tracked word is the part of the token that matches: for `var\d+`, the token `var3_1` is the word `var3`.

## Functions

### `sequence_features`

```text
sequence_features(seq, cfg=FeatureConfig())
```

Returns the features of every token of the `Sequence` `seq`: a list of lists of strings, in the order of `seq.order`.

```python
from tn_seq_label import as_sequence, sequence_features

features = sequence_features(as_sequence(["the", "dogs"]))
assert "suf2=gs" in features[1] and "w-1=the" in features[1]
```

### `token_class`

```text
token_class(tok)
```

Returns the general shape of the token `tok`. The first that applies is used:

| Class | Tokens | Examples |
| :--- | :--- | :--- |
| `NUM` | Numbers | `42`, `-3.5`, `1,000.5` |
| `PUNCT` | No letters or digits | `...`, `€` |
| `UPPER` | More than one character, with all letters in upper case | `NATO`, `COVID-19` |
| `TITLE` | Starts with an upper case letter | `Lisbon`, `I` |
| `MIXED` | Upper case in another position | `iPhone` |
| `WORD` | All others | `dog`, `3rd` |

## `FeatureIndex`

```text
FeatureIndex(min_count=1)
```

Gives a column number to each feature. Models create one in `index`.

| Attribute | Description |
| :--- | :--- |
| `min_count` | Features that occur fewer times are left out |
| `attr2id` | `dict` from feature to column. `len(index)` is the number of columns |

| Method | Returns | Description |
| :--- | :--- | :--- |
| `fit(feat_lists, repeats=None)` | The index | Replaces the content with the features of `feat_lists`, the results of `sequence_features` for several sequences. `repeats` gives the number of times that each sequence occurs, for `min_count` |
| `extend(feat_lists, repeats=None)` | The index | Adds new features after the existing ones. `min_count` applies to `feat_lists` only |
| `transform(feats)` | `csr_matrix` | One row per token and one column per feature, with 1 where the token has the feature. `feats` is the result of `sequence_features`. Features that are not in the index are ignored |
| `copy()` | A new index | Independent copy |

```python
from tn_seq_label import FeatureIndex

index = FeatureIndex().fit([features])
assert index.transform(features).shape == (2, len(index))
```

### Looking at the weights

```python
import numpy as np

crf = LinearChainCRF().fit([["the", "dog"], ["a", "cat"]], [["DET", "NOUN"]] * 2)
names = list(crf.index.attr2id)
column = crf.labels.index("NOUN")
top = [names[k] for k in np.argsort(-crf.W[:, column])[:5]]
assert "EOL" in top
```
