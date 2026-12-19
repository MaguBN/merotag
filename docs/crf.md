# `LinearChainCRF`

```text
LinearChainCRF(c2=1.0, max_iter=300, tol=1e-6, min_count=1, features=None,
               verbose=False, config=None, backend="auto")
```

First-order linear-chain conditional random field. It gives a probability to the whole label sequence, from the [features of the tokens](features.md) and the pairs of labels that are next to each other.

```python
from tn_seq_label import FeatureConfig, LinearChainCRF

X = [["the", "dog", "barks"], ["she", "sees", "a", "cat"], ["it", "sleeps"]]
y = [["DET", "NOUN", "VERB"], ["PRON", "VERB", "DET", "NOUN"], ["PRON", "VERB"]]

model = LinearChainCRF().fit(X, y)
assert model.predict([["the", "cat", "barks"]]) == [["DET", "NOUN", "VERB"]]
```

**On this page:** [how it works](#how-it-works), [hyperparameters](#hyperparameters), [methods](#methods), [attributes](#attributes), [`CRFConfig`](#crfconfig).

## How it works

The score of a label sequence is the sum of

- `s[first label]` and `e[last label]`;
- `W[feature, label]` for every feature of every token;
- `U[label, next label]` for every pair of labels.

Its probability is `exp(score)` divided by the sum of `exp(score)` over all possible label sequences (forward-backward). Training finds the parameters that minimise

```text
sum of (weight of the sequence * -log(probability of its labels)) + c2 * sum of squared parameters / 2
```

with L-BFGS-B. `predict` finds the sequence with the highest score (Viterbi).

Each iteration goes through all the training data. Its time grows with the number of tokens and, for long lists of labels, with the square of the number of labels.

## Hyperparameters

| Parameter | Type | Default | Valid values | Used by |
| :--- | :--- | :--- | :--- | :--- |
| [`c2`](#c2) | `float` | `1.0` | 0 or above | Training |
| [`max_iter`](#max_iter) | `int` | `300` | At least 1 | Training |
| [`tol`](#tol) | `float` | `1e-6` | 0 or above | Training |
| [`min_count`](#min_count) | `int` | `1` | At least 1 | Training |
| [`features`](#features) | `FeatureConfig` or `None` | `None` | | Both |
| [`verbose`](#verbose) | `bool` | `False` | | Training |
| [`config`](#config) | `CRFConfig` or `None` | `None` | | |
| [`backend`](#backend) | `str` | `"auto"` | `"auto"`, `"c"`, `"python"` | Both |

An invalid value raises `ValueError` when the model is created. `fit` and `update` also accept [`weights`](#weights).

The first values to tune are `c2` and `features`. The tables below show the accuracy on English parts of speech, with 1,000 training sentences and one parameter changed at a time ([about these numbers](README.md#about-the-measurements)).

### `c2`

L2 penalty. It keeps the parameters small, so that the model does not rely on features that were seen only a few times.

- **Larger** (`10`): smaller parameters and a simpler model, with probabilities closer to each other. Too large, and it does not learn enough.
- **Smaller** (`0.1`): the model follows the training data more closely and is more certain of its answers. Too small, and it also learns the accidents of the data. Training may also need more iterations.
- `0`: no penalty. Parameters can grow without limit, so training ends at `max_iter` or when the objective almost stops changing.

Change it in factors of 10. More training data usually allows a smaller value.

| `c2` | All tokens | Tokens not in the training data |
| :--- | :--- | :--- |
| `100` | 71.5% | 61.0% |
| `10` | 82.0% | 66.8% |
| `1` (default) | 85.2% | 68.8% |
| `0.1` | 85.9% | 68.8% |
| `0.01` | 86.3% | 69.2% |
| `0.001` | **86.4%** | **69.3%** |
| `0` | 85.2% | 67.8% |

In `update`, the penalty applies to the change from the current parameters, so a larger `c2` keeps the model closer to the previous one. In `MEMM` the same setting is called `C` and works the other way: `C = 1 / c2`.

### `max_iter`

Maximum number of training iterations. Training often stops at this limit before it has fully finished, with little effect on the accuracy. There is no warning: `opt_result` tells how it ended.

```python
result = model.opt_result
if not result.success:
    print(result.nit, result.message)  # max_iter was reached
```

A small value is useful for quick experiments.

| `max_iter` | All tokens | Training time |
| :--- | :--- | :--- |
| `20` | 73.6% | 6 s |
| `50` | 84.0% | 14 s |
| `100` | 85.2% | 26 s |
| `300` (default) | 85.2% | 80 s |

### `tol`

Training stops when no component of the gradient is larger than `tol`. The gradient says how much the objective still changes with each parameter, and it grows with the amount of data.

Training also stops when an iteration almost does not change the objective (less than 1 part in 10<sup>10</sup>). `tol=0` leaves only this rule and `max_iter`.

The default is strict. A larger value saves time with almost the same model:

| `tol` | All tokens | Iterations | Training time |
| :--- | :--- | :--- | :--- |
| `1` | 85.2% | 138 | 37 s |
| `0.1` | 85.2% | 207 | 55 s |
| `1e-6` (default) | 85.2% | 300 (the limit) | 80 s |

### `min_count`

Features that occur fewer times than this in the training data are ignored. With `1`, all are kept.

A larger value gives a smaller model that trains and loads faster, but knows fewer rare words. Values of `2` or `3` often lose little, or even help.

| `min_count` | All tokens | Features | Training time |
| :--- | :--- | :--- | :--- |
| `1` (default) | 85.2% | 76,781 | 80 s |
| `2` | **85.5%** | 24,874 | 35 s |
| `3` | 85.3% | 15,620 | 28 s |
| `5` | 85.0% | 10,587 | 25 s |

Repeated sequences are counted every time. `weights` does not change the counts, apart from sequences with a weight of `0`, which are ignored. In `update`, only the occurrences in the new data are counted, so with a value above 1 a small update can leave out new words.

### `features`

A [`FeatureConfig`](features.md#featureconfig) that chooses what the model sees of each token: neighbours, prefixes and suffixes, the rest of the line, and so on. `None` uses the default values. Every option is explained in [Features](features.md), with its effect on the accuracy.

```python
model = LinearChainCRF(features=FeatureConfig(window=1, affixes=(1, 2, 3)))
```

### `verbose`

`True` prints one line after training, with the number of iterations, the final value of the objective, and the reason for stopping. The same values are in `opt_result`. It is not part of `CRFConfig` and is not saved with the model.

### `config`

A [`CRFConfig`](#crfconfig) with `c2`, `max_iter`, `tol`, `min_count`, and `features`. If it is given, these arguments are ignored; `verbose` and `backend` still apply. Use it to keep the settings of an experiment in one object.

### `backend`

Code that runs training and prediction: `"c"`, `"python"`, or `"auto"`, which is C if it is compiled. Training with C takes about half the time. The results are the same, apart from rounding. It is not saved with the model. See [Kernels](kernels.md#backends).

## Methods

| Method | Returns | Use |
| :--- | :--- | :--- |
| [`fit`](#fit) | The model | Train from the start |
| [`update`](#update) | The model | Continue training on new data |
| [`predict`](#predict) | `list[list[str]]` | Label many sequences |
| [`predict_one`](#predict_one) | `list[str]` | Label one sequence |
| [`marginals`](#marginals) | `list[dict[str, float]]` | Probability of each label at each token |
| [`log_likelihood`](#log_likelihood) | `float` | Probability of given labels |
| [`save`](#save-and-load) | `None` | Write the model to a file |
| [`load`](#save-and-load) | A model | Read a model from a file |
| [`to_dict`](#to_dict) | `dict` | Content of the `.json` file |

### `fit`

```text
fit(data, y=None, *, weights=None, sep="::", **load_options)
```

Trains on labelled sequences and replaces any previous training. Returns the model, so `LinearChainCRF().fit(...)` can be assigned.

| Parameter | Description |
| :--- | :--- |
| `data` | Training data: files, tables, or lists. See [What `data` can be](data.md#what-data-can-be) |
| `y` | Labels, if `data` holds only tokens |
| `weights` | Importance of each sequence. See [below](#weights) |
| `sep` | Separator between token and label in text |
| `**load_options` | The other [options of `load_data`](data.md#options), such as `per_line` or `text_col` |

- Tokens with an unknown label are used: training sums over all the labels that they could have.
- Identical sequences are computed only once.
- Raises `ValueError` if no token has a label, if all the labelled sequences have a weight of `0`, or if `weights` is not valid.
- If it fails or is interrupted, the model stays as it was.

```python
model = LinearChainCRF().fit(X, y)
model = LinearChainCRF().fit([[("the", "DET"), ("dog", "NOUN")], [("it", "PRON"), ("barks", None)]])
```

#### `weights`

One number for each loaded sequence, in the same order. They must be finite and not negative.

A weight of `2` is the same as giving the sequence twice, except that [`min_count`](#min_count) counts it once. Sequences with a weight of `0` are ignored, with their labels and features. Use them to trust some data less, such as labels made by a program. By default, every weight is `1`.

```python
model = LinearChainCRF().fit(X, y, weights=[2.0, 1.0, 0.5])
```

Multiplying all weights by the same number has the same effect as dividing `c2` by it.

### `update`

```text
update(data, y=None, *, weights=None, sep="::", **load_options)
```

Continues training a fitted or loaded model on new data. Takes the same parameters as `fit`.

It starts from the current parameters and penalises changes to them. Most of the previous knowledge is kept, but the result is **not** the same as `fit` on the old and the new data together. If the old data is available and the time is acceptable, `fit` on everything is better.

- `c2` sets how far the parameters can move: larger keeps them closer.
- New labels go after the existing ones, and new features after the existing features.
- `min_count` looks at the new data only.
- Raises `RuntimeError` if the model is not fitted. If it fails or is interrupted, the model stays as it was.

```python
model = LinearChainCRF().fit(X, y)
model.update([["old", "dog"]], [["ADJ", "NOUN"]])
assert model.labels == ["DET", "NOUN", "PRON", "VERB", "ADJ"]
```

### `predict`

```text
predict(data, *, sep="::", **load_options)
```

Returns one list of labels for each sequence. `data` and the options are those of `fit`, without `weights`; labels in `data` are ignored.

Text must be split into tokens first. `predict("the cat barks")` reads the text as a file path:

```python
text = "the cat barks"
assert model.predict([text.split()]) == [["DET", "NOUN", "VERB"]]
```

Features that are not in the training data are ignored. Raises `RuntimeError` if the model is not fitted.

### `predict_one`

```text
predict_one(seq)
```

Returns the labels of one sequence. `seq` is a list of tokens, a [`Sequence`](data.md#sequence), or a list of `(token, label)` pairs, whose labels are ignored. An empty sequence gives an empty list. Raises `RuntimeError` if the model is not fitted.

```python
assert model.predict_one(["the", "cat", "barks"]) == ["DET", "NOUN", "VERB"]
assert model.predict_one([]) == []
```

### `marginals`

```text
marginals(seq)
```

Returns one `dict` for each token of `seq`, with the probability of every label. Use it to find the tokens where the model is not sure. `seq` is as in `predict_one`. Raises `RuntimeError` if the model is not fitted.

The probabilities of each token sum to 1. The most likely label of each token can differ from `predict_one`, which returns the most likely whole sequence.

```python
model = LinearChainCRF().fit(X, y)
probabilities = model.marginals(["the", "cat"])
assert abs(sum(probabilities[0].values()) - 1) < 1e-9
assert max(probabilities[0], key=probabilities[0].get) == "DET"
confidence = [max(p.values()) for p in probabilities]
```

### `log_likelihood`

```text
log_likelihood(seq)
```

Returns the logarithm of the probability of the labels of `seq` given its tokens. `seq` is a list of `(token, label)` pairs or a labelled `Sequence`. Use it to compare possible labels, or to find training sequences that the model finds strange.

| Case | Result |
| :--- | :--- |
| All labels known | At most 0; closer to 0 is more likely |
| Some labels `None` | These tokens accept any label |
| No labels, or no tokens | `0.0` |
| A label that the model does not have | `-inf` |

Raises `RuntimeError` if the model is not fitted.

```python
right = model.log_likelihood([("the", "DET"), ("cat", "NOUN")])
wrong = model.log_likelihood([("the", "VERB"), ("cat", "NOUN")])
assert wrong < right < 0
```

### `save` and `load`

```text
save(path)
LinearChainCRF.load(path, *, backend="auto")
```

The extension of `path` sets the format: `.json`, `.npz`, or `.safetensors`. `load` is called on the class and returns a new model. See [Model files](model-files.md).

The file holds the parameters and all the hyperparameters except `verbose` and `backend`, so a loaded model can be used with `update`. `opt_result` is not saved.

- `save` raises `RuntimeError` if the model is not fitted.
- Both raise `ValueError` if the extension is not supported, and `load` if the file holds another kind of model.

```python
model.save("crf.npz")
loaded = LinearChainCRF.load("crf.npz")
assert loaded.predict_one(["the", "cat", "barks"]) == ["DET", "NOUN", "VERB"]
assert loaded.config == model.config
```

### `to_dict`

Returns the content of the `.json` file as a `dict`, described in [Model files](model-files.md#linearchaincrf-format-tn-seq-label-crf1). Raises `RuntimeError` if the model is not fitted.

## Attributes

The arrays are `None` before `fit`.

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `labels` | `list[str]` | Labels. Position `k` is column `k` of the arrays. `fit` sorts them, and `update` adds new ones at the end |
| `index` | [`FeatureIndex`](features.md#featureindex) | Features. `index.attr2id[name]` is the row of a feature in `W` |
| `W` | array `(n_features, n_labels)` | Weight of each feature for each label |
| `U` | array `(n_labels, n_labels)` | Score of each label (column) after another (row) |
| `s`, `e` | arrays `(n_labels,)` | Scores of the first and of the last label |
| `opt_result` | `scipy.optimize.OptimizeResult` or `None` | How the last training ended: `success`, `message`, `nit` (iterations), and `fun` (final objective). `None` before training and in a loaded model |
| `cfg` | `FeatureConfig` | Features in use |
| `c2`, `max_iter`, `tol`, `min_count`, `verbose` | | Values in use |
| `backend` | `str` | Code in use: `"c"` or `"python"` |
| `config` | `CRFConfig` | Current hyperparameters in one object. Read-only |

A positive value makes the label more likely, and a negative one less likely:

```python
det, noun = model.labels.index("DET"), model.labels.index("NOUN")
assert model.W[model.index.attr2id["w=the"], det] > 0
assert model.U[det].argmax() == noun  # the best label after DET
```

## `CRFConfig`

```text
CRFConfig(c2=1.0, max_iter=300, tol=1e-6, min_count=1, features=FeatureConfig())
```

Holds the hyperparameters of a `LinearChainCRF`. The values are checked when the model is created.

| Method | Description |
| :--- | :--- |
| `to_dict()` | Returns the values as a `dict` that can be written as JSON |
| `from_dict(d)` | Class method. Creates the object from that `dict`. Missing keys take the defaults |

```python
from tn_seq_label import CRFConfig

config = CRFConfig(c2=0.1, features=FeatureConfig(window=1))
assert LinearChainCRF(config=config).config == config
assert CRFConfig.from_dict(config.to_dict()) == config
```
