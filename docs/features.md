# Features

`MEMM` and `LinearChainCRF` describe each token with a list of features, such as `w=dog` or `suf2=og`. A feature is present or absent. `HMM` uses only the token.

## `FeatureConfig`

```text
FeatureConfig(window=2, affixes=(2, 3), line_bag=True, cross_line=True,
              word_tracking=False, line_flow=False, identity_only=False)
```

| Attribute | Default | Description |
| :--- | :--- | :--- |
| `window` | `2` | Number of tokens before and after that are used, in the same line |
| `affixes` | `(2, 3)` | Lengths of the prefixes and suffixes |
| `line_bag` | `True` | Use the first token and all the tokens of the line |
| `cross_line` | `True` | Use the position of the line and the lines next to it. Has no effect on sequences with one line |
| `word_tracking` | `False` | `True` marks words that occur earlier in the sequence. A regular expression tracks only the words that match it, with the words they were defined from |
| `line_flow` | `False` | Use the words of earlier lines |
| `identity_only` | `False` | Use only the token itself, and ignore all the options above. Trains faster |

Raises `ValueError` if `window` is negative, a length in `affixes` is below 1, or `word_tracking` is not a valid expression. Methods: `to_dict()` and the class method `from_dict(d)`.

```python
from tn_seq_label import FeatureConfig, LinearChainCRF, MEMM

memm = MEMM(features=FeatureConfig(identity_only=True))
crf = LinearChainCRF(features=FeatureConfig(window=1, affixes=(1, 2, 3)))
code = LinearChainCRF(features=FeatureConfig(word_tracking=r"var\d+", line_flow=True))
```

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
