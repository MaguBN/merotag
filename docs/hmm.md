# `HMM`

```text
HMM(alpha=1.0, config=None, backend="auto")
```

First-order hidden Markov model. It learns by counting, so training is one pass over the data. It uses only the token itself: prefixes, capital letters, and neighbouring tokens are not seen.

```python
from tn_seq_label import HMM

X = [["the", "dog", "barks"], ["she", "sees", "a", "cat"], ["it", "sleeps"]]
y = [["DET", "NOUN", "VERB"], ["PRON", "VERB", "DET", "NOUN"], ["PRON", "VERB"]]

model = HMM(alpha=0.1).fit(X, y)
assert model.predict([["the", "cat", "barks"]]) == [["DET", "NOUN", "VERB"]]
```

**On this page:** [how it works](#how-it-works), [hyperparameters](#hyperparameters), [methods](#methods), [attributes](#attributes), [`HMMConfig`](#hmmconfig).

## How it works

Training counts three things:

- which label starts each sequence;
- which label follows each label;
- which tokens each label has.

The counts become probabilities with add-alpha smoothing. With `L` labels and `V` different tokens in the training data:

| Probability | Formula |
| :--- | :--- |
| First label is `a` | `(starts with a + alpha) / (sequences + alpha * L)` |
| Label `b` after label `a` | `(a followed by b + alpha) / (a followed by any label + alpha * L)` |
| Token `w` with label `a` | `(w with label a + alpha) / (tokens with label a + alpha * (V + 1))` |

The `+ 1` is for tokens that are not in the training data. They all get the same probability, `alpha / (tokens with label a + alpha * (V + 1))`, so their label depends mostly on the labels next to them.

`predict` finds the label sequence with the highest probability (Viterbi).

Tokens are compared exactly: `The` and `the` are different tokens. Change the text to lower case first if the difference does not matter.

## Hyperparameters

| Parameter | Type | Default | Valid values |
| :--- | :--- | :--- | :--- |
| [`alpha`](#alpha) | `float` | `1.0` | Above 0 |
| [`config`](#config) | `HMMConfig` or `None` | `None` | |
| [`backend`](#backend) | `str` | `"auto"` | `"auto"`, `"c"`, `"python"` |

An invalid value raises `ValueError` when the model is created.

### `alpha`

Value added to every count. Without it, one token or label pair that does not occur in the training data would give the whole sequence a probability of zero.

- **Smaller** (`0.01`): probabilities stay close to the training counts. A known token is held strongly to the labels that it had in training, and pairs of labels that were not seen are very unlikely.
- **Larger** (`5`): all probabilities become more alike. The counts matter less, and frequent labels are chosen more often.

It is the only value to tune, and the default is often too large for natural language, where most tokens are rare. Try `0.01`, `0.1`, and `1` on data that was not used for training.

Accuracy on English parts of speech, with 1,000 training sentences ([about these numbers](README.md#about-the-measurements)):

| `alpha` | All tokens | Tokens not in the training data |
| :--- | :--- | :--- |
| `0.001` | 74.3% | 18.1% |
| `0.01` | 75.6% | 22.3% |
| `0.1` | **77.3%** | 30.8% |
| `0.5` | 74.0% | **31.8%** |
| `1` (default) | 71.4% | 31.5% |
| `5` | 62.5% | 31.1% |

Changing the attribute `alpha` of a fitted model has an effect only after the next `fit` or `update`.

### `config`

An [`HMMConfig`](#hmmconfig) with the value of `alpha`. If it is given, the argument `alpha` is ignored. Use it to keep the settings of an experiment in one object.

### `backend`

Code that runs the prediction: `"c"`, `"python"`, or `"auto"`, which is C if it is compiled. The labels are the same with both. Training is only counting and does not depend on it. It is not saved with the model. See [Kernels](kernels.md#backends).

## Methods

| Method | Returns | Use |
| :--- | :--- | :--- |
| [`fit`](#fit) | The model | Train from the start |
| [`update`](#update) | The model | Add new training data |
| [`predict`](#predict) | `list[list[str]]` | Label many sequences |
| [`predict_one`](#predict_one) | `list[str]` | Label one sequence |
| [`save`](#save-and-load) | `None` | Write the model to a file |
| [`load`](#save-and-load) | A model | Read a model from a file |
| [`to_dict`](#to_dict) | `dict` | Content of the `.json` file |

### `fit`

```text
fit(data, y=None, *, sep="::", **load_options)
```

Trains on labelled sequences and replaces any previous training. Returns the model, so `HMM().fit(...)` can be assigned.

| Parameter | Description |
| :--- | :--- |
| `data` | Training data: files, tables, or lists. See [What `data` can be](data.md#what-data-can-be) |
| `y` | Labels, if `data` holds only tokens |
| `sep` | Separator between token and label in text |
| `**load_options` | The other [options of `load_data`](data.md#options), such as `per_line` or `text_col` |

- Tokens with an unknown label are not counted, nor are the label pairs that they are part of.
- Raises `ValueError` if no token has a label.
- If it fails, the model stays as it was.

```python
model = HMM().fit(X, y)
model = HMM().fit([[("the", "DET"), ("dog", "NOUN")], [("it", "PRON"), ("barks", None)]])
```

### `update`

```text
update(data, y=None, *, sep="::", **load_options)
```

Adds the counts of new data to a fitted or loaded model. Takes the same parameters as `fit`.

The result is **exactly the same** as `fit` on the old and the new data together, in any order. New tokens and labels are added, and the probabilities are computed again.

Raises `RuntimeError` if the model is not fitted. If it fails, the model stays as it was.

```python
model = HMM().fit(X, y)
model.update([["old", "dog"]], [["ADJ", "NOUN"]])
together = HMM().fit(X + [["old", "dog"]], y + [["ADJ", "NOUN"]])
assert model.labels == ["ADJ", "DET", "NOUN", "PRON", "VERB"]
assert model.to_dict() == together.to_dict()
```

### `predict`

```text
predict(data, *, sep="::", **load_options)
```

Returns one list of labels for each sequence. `data` and the options are those of `fit`; labels in `data` are ignored.

Text must be split into tokens first. `predict("the cat barks")` reads the text as a file path:

```python
text = "the cat barks"
assert model.predict([text.split()]) == [["DET", "NOUN", "VERB"]]
```

Raises `RuntimeError` if the model is not fitted.

### `predict_one`

```text
predict_one(seq)
```

Returns the labels of one sequence. `seq` is a list of tokens, a [`Sequence`](data.md#sequence), or a list of `(token, label)` pairs, whose labels are ignored. An empty sequence gives an empty list. Raises `RuntimeError` if the model is not fitted.

```python
assert model.predict_one(["the", "cat"]) == ["DET", "NOUN"]
assert model.predict_one([]) == []
```

### `save` and `load`

```text
save(path)
HMM.load(path, *, backend="auto")
```

The extension of `path` sets the format: `.json`, `.npz`, or `.safetensors`. `load` is called on the class and returns a new model. See [Model files](model-files.md).

The file holds the counts and `alpha`, so a loaded model can be used with `update`.

- `save` raises `RuntimeError` if the model is not fitted.
- Both raise `ValueError` if the extension is not supported, and `load` if the file holds another kind of model.

```python
model.save("hmm.json")
loaded = HMM.load("hmm.json")
assert loaded.predict_one(["the", "cat"]) == ["DET", "NOUN"]
```

### `to_dict`

Returns the content of the `.json` file as a `dict`, described in [Model files](model-files.md#hmm-format-tn-seq-label-hmm1). Raises `RuntimeError` if the model is not fitted.

## Attributes

They can be read to understand what the model learned. Counts and arrays are `None` before `fit`.

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `labels` | `list[str]` | Sorted labels. Position `k` is row or column `k` of the values below |
| `start_counts` | `Counter` | Number of sequences that start with each label |
| `trans_counts` | `dict[str, Counter]` | `trans_counts[a][b]`: times that label `b` follows label `a` |
| `emit` | `dict[str, Counter]` | `emit[a][token]`: times that `token` has label `a` |
| `start` | array `(n_labels,)` | Log-probability of each first label |
| `trans` | array `(n_labels, n_labels)` | Log-probability of each label (column) after another (row) |
| `den` | `list[float]` | Divisor of the token probabilities of each label: `tokens with the label + alpha * (V + 1)` |
| `unk` | `list[float]` | Log-probability of a token that is not in the training data, for each label |
| `alpha` | `float` | Value in use |
| `backend` | `str` | Code in use: `"c"` or `"python"` |
| `config` | `HMMConfig` | Current value of `alpha` in one object. Read-only |

```python
import math

model = HMM(alpha=0.1).fit(X, y)
noun = model.labels.index("NOUN")
det = model.labels.index("DET")
assert model.emit["NOUN"] == {"dog": 1, "cat": 1}
assert model.trans_counts["DET"]["NOUN"] == 2
assert model.trans[det].argmax() == noun  # the most likely label after DET

# Log-probability of the token "dog" with the label NOUN
log_p = math.log((model.emit["NOUN"]["dog"] + model.alpha) / model.den[noun])
assert log_p > model.unk[noun]
```

## `HMMConfig`

```text
HMMConfig(alpha=1.0)
```

Holds the hyperparameters of an `HMM`. The values are checked when the model is created.

| Method | Description |
| :--- | :--- |
| `to_dict()` | Returns the values as a `dict` that can be written as JSON |
| `from_dict(d)` | Class method. Creates the object from that `dict`. Missing keys take the defaults |

```python
from tn_seq_label import HMMConfig

config = HMMConfig(alpha=0.1)
assert HMM(config=config).config == config
assert HMMConfig.from_dict({"alpha": 0.1}) == config
```
