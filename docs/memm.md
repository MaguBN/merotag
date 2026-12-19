# `MEMM`

```text
MEMM(C=1.0, max_iter=300, class_weight="balanced", solver="lbfgs",
     prob_floor=1e-6, min_count=1, features=None, config=None, backend="auto")
```

First-order maximum entropy Markov model. A logistic regression gives the probability of each label from the [features of the token](features.md) and the previous label. Viterbi then finds the best sequence.

```python
from tn_seq_label import MEMM, FeatureConfig

X = [["the", "dog", "barks"], ["she", "sees", "a", "cat"], ["it", "sleeps"]]
y = [["DET", "NOUN", "VERB"], ["PRON", "VERB", "DET", "NOUN"], ["PRON", "VERB"]]

model = MEMM().fit(X, y)
assert model.predict([["the", "cat", "barks"]]) == [["DET", "NOUN", "VERB"]]
```

**On this page:** [how it works](#how-it-works), [hyperparameters](#hyperparameters), [methods](#methods), [attributes](#attributes), [`MEMMConfig`](#memmconfig).

## How it works

Every labelled token is one training example for a logistic regression (scikit-learn). Its inputs are the features of the token and the label of the previous token, or a mark for the start of the sequence. The score of each label is

```text
score = sum of W[feature] for the features of the token + P[previous label] + b
```

and the probabilities are the softmax of the scores. Training finds the weights that minimise

```text
C * sum of (weight of the token * -log(probability of its label)) + sum of squares of W and P / 2
```

`predict` finds the label sequence with the highest product of probabilities (Viterbi).

The probabilities are normalised at each token. For this reason, a later token has less influence on earlier labels than in [`LinearChainCRF`](crf.md), which normalises over the whole sequence.

## Hyperparameters

| Parameter | Type | Default | Valid values | Used by |
| :--- | :--- | :--- | :--- | :--- |
| [`C`](#c) | `float` | `1.0` | Above 0 | Training |
| [`max_iter`](#max_iter) | `int` | `300` | At least 1 | Training |
| [`class_weight`](#class_weight) | `str` or `None` | `"balanced"` | `"balanced"`, `None` | Training |
| [`solver`](#solver) | `str` | `"lbfgs"` | `"lbfgs"`, `"newton-cg"`, `"sag"`, `"saga"` | `fit` |
| [`prob_floor`](#prob_floor) | `float` | `1e-6` | 0 to 1 | Prediction |
| [`min_count`](#min_count) | `int` | `1` | At least 1 | Training |
| [`features`](#features) | `FeatureConfig` or `None` | `None` | | Both |
| [`config`](#config) | `MEMMConfig` or `None` | `None` | | |
| [`backend`](#backend) | `str` | `"auto"` | `"auto"`, `"c"`, `"python"` | Prediction |

An invalid value raises `ValueError` when the model is created.

The first values to tune are `C` and `features`. The tables below show the accuracy on English parts of speech, with 1,000 training sentences and one parameter changed at a time ([about these numbers](README.md#about-the-measurements)).

### `C`

Inverse of the L2 penalty, as in scikit-learn. The penalty keeps the weights small, so that the model does not rely on features that were seen only a few times.

- **Smaller** (`0.1`): stronger penalty and smaller weights. The model is simpler. Too small, and it does not learn enough.
- **Larger** (`10`): weaker penalty. The model follows the training data more closely. Too large, and it also learns its accidents.

Change it in factors of 10. More training data usually allows a larger value.

| `C` | All tokens | Tokens not in the training data |
| :--- | :--- | :--- |
| `0.01` | 70.7% | 55.4% |
| `0.1` | 81.3% | 63.9% |
| `1` (default) | 84.9% | 67.5% |
| `10` | **85.6%** | **68.0%** |
| `100` | 83.4% | 67.8% |

In `update`, the penalty applies to the change from the current weights, so a smaller `C` keeps the model closer to the previous one. In `LinearChainCRF` the same setting is called `c2` and works the other way: `c2 = 1 / C`.

### `max_iter`

Maximum number of training iterations. Training stops earlier if the weights almost stop changing, so a large value does no harm other than time.

If the limit is reached, scikit-learn gives a `ConvergenceWarning` in `fit`. The model can still be used, but more iterations may improve it. `update` gives no warning.

| `max_iter` | All tokens | Training time |
| :--- | :--- | :--- |
| `20` | 76.5% | 5 s |
| `50` | 83.8% | 12 s |
| `100` | 84.7% | 24 s |
| `300` (default) | 84.9% | 29 s |

### `class_weight`

How much each training token counts.

- `"balanced"`: tokens of rare labels count more, so that every label has the same total weight. With `n` tokens and `L` labels, a token whose label occurs `k` times has the weight `n / (L * k)`.
- `None`: every token counts the same. Frequent labels are chosen more often.

Use `"balanced"` if rare labels matter as much as frequent ones, as in named entities where most tokens are `O`. Use `None` if the number of correct tokens is what matters.

| `class_weight` | All tokens | Mean F1 of the labels |
| :--- | :--- | :--- |
| `"balanced"` (default) | 84.9% | **73.5%** |
| `None` | **85.1%** | 71.6% |

`update` computes the weights from the new data only.

### `solver`

Algorithm of `sklearn.linear_model.LogisticRegression` that `fit` uses. All of them look for the same weights; the difference is the time.

| `solver` | Training time | Notes |
| :--- | :--- | :--- |
| `"lbfgs"` (default) | 29 s | Works well with most data |
| `"newton-cg"` | 16 s | Uses more work per iteration, and fewer iterations |
| `"sag"` | 17 s | Reads the examples in random order, which is the same in every run |
| `"saga"` | 32 s | As `"sag"` |

All four gave the same accuracy in this test, 84.8% to 84.9%.

Keep `"lbfgs"`, or try `"newton-cg"` if training takes too long. `update` always uses L-BFGS-B, whatever the value.

### `prob_floor`

Lowest probability that a label can have at each token **in prediction**. Probabilities below it are raised to it.

It is a safety net. Without it, one token where the right label has a probability near zero can rule out a whole sequence that is otherwise good. `0` means no limit, and `1` makes all labels equal, so it is never useful.

It does not change the training, so it can be changed in a fitted model: `model.prob_floor = 1e-3`. In our measurements, values from `0` to `0.01` gave the same accuracy.

### `min_count`

Features that occur fewer times than this in the training data are ignored. With `1`, all are kept.

A larger value gives a smaller model that trains and loads faster, but knows fewer rare words. Values of `2` or `3` often lose little.

| `min_count` | All tokens | Features | Training time |
| :--- | :--- | :--- | :--- |
| `1` (default) | 84.9% | 76,781 | 29 s |
| `2` | 84.8% | 24,874 | 11 s |
| `3` | 84.6% | 15,620 | 8 s |
| `5` | 84.1% | 10,587 | 7 s |

In `update`, only the occurrences in the new data are counted, so with a value above 1 a small update can leave out new words.

### `features`

A [`FeatureConfig`](features.md#featureconfig) that chooses what the model sees of each token: neighbours, prefixes and suffixes, the rest of the line, and so on. `None` uses the default values. Every option is explained in [Features](features.md), with its effect on the accuracy.

```python
model = MEMM(features=FeatureConfig(window=1, affixes=(1, 2, 3)))
```

### `config`

An [`MEMMConfig`](#memmconfig) with all the values above. If it is given, the other arguments are ignored, except `backend`. Use it to keep the settings of an experiment in one object.

### `backend`

Code that runs the prediction: `"c"`, `"python"`, or `"auto"`, which is C if it is compiled. The labels are the same with both. Training runs in scikit-learn and SciPy and does not depend on it. It is not saved with the model. See [Kernels](kernels.md#backends).

## Methods

| Method | Returns | Use |
| :--- | :--- | :--- |
| [`fit`](#fit) | The model | Train from the start |
| [`update`](#update) | The model | Continue training on new data |
| [`predict`](#predict) | `list[list[str]]` | Label many sequences |
| [`predict_one`](#predict_one) | `list[str]` | Label one sequence |
| [`save`](#save-and-load) | `None` | Write the model to a file |
| [`load`](#save-and-load) | A model | Read a model from a file |
| [`to_dict`](#to_dict) | `dict` | Content of the `.json` file |

### `fit`

```text
fit(data, y=None, *, sep="::", **load_options)
```

Trains on labelled sequences and replaces any previous training. Returns the model, so `MEMM().fit(...)` can be assigned.

| Parameter | Description |
| :--- | :--- |
| `data` | Training data: files, tables, or lists. See [What `data` can be](data.md#what-data-can-be) |
| `y` | Labels, if `data` holds only tokens |
| `sep` | Separator between token and label in text |
| `**load_options` | The other [options of `load_data`](data.md#options), such as `per_line` or `text_col` |

- Tokens with an unknown label are skipped. The token after one is trained without a previous label.
- Raises `ValueError` if no token has a label.
- If it fails or is interrupted, the model stays as it was.

```python
model = MEMM().fit(X, y)
model = MEMM().fit([[("the", "DET"), ("dog", "NOUN")], [("it", "PRON"), ("barks", None)]])
```

### `update`

```text
update(data, y=None, *, sep="::", **load_options)
```

Continues training a fitted or loaded model on new data. Takes the same parameters as `fit`.

It starts from the current weights and penalises changes to them. Most of the previous knowledge is kept, but the result is **not** the same as `fit` on the old and the new data together. If the old data is available and the time is acceptable, `fit` on everything is better.

- `C` sets how far the weights can move: smaller keeps them closer. The penalty also covers the constant term `b`.
- New labels go after the existing ones, and new features after the existing features.
- `min_count` and `class_weight` look at the new data only, and `solver` is not used.
- Raises `RuntimeError` if the model is not fitted. If it fails or is interrupted, the model stays as it was.

```python
model = MEMM().fit(X, y)
model.update([["old", "dog"]], [["ADJ", "NOUN"]])
assert model.labels == ["DET", "NOUN", "PRON", "VERB", "ADJ"]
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

### `save` and `load`

```text
save(path)
MEMM.load(path, *, backend="auto")
```

The extension of `path` sets the format: `.json`, `.npz`, or `.safetensors`. `load` is called on the class and returns a new model. See [Model files](model-files.md).

The file holds the weights and all the hyperparameters except `backend`, so a loaded model can be used with `update`.

- `save` raises `RuntimeError` if the model is not fitted.
- Both raise `ValueError` if the extension is not supported, and `load` if the file holds another kind of model.

```python
model.save("memm.npz")
loaded = MEMM.load("memm.npz")
assert loaded.predict_one(["the", "cat", "barks"]) == ["DET", "NOUN", "VERB"]
assert loaded.config == model.config
```

### `to_dict`

Returns the content of the `.json` file as a `dict`, described in [Model files](model-files.md#memm-format-tn-seq-label-memm1). Raises `RuntimeError` if the model is not fitted.

## Attributes

The arrays are `None` before `fit`.

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `labels` | `list[str]` | Labels. Position `k` is column `k` of the arrays. `fit` sorts them, and `update` adds new ones at the end |
| `index` | [`FeatureIndex`](features.md#featureindex) | Features. `index.attr2id[name]` is the row of a feature in `W` |
| `W` | array `(n_features, n_labels)` | Weight of each feature for each label |
| `P` | array `(n_labels + 1, n_labels)` | Weight of each previous label (row) for each label (column). The last row is the start of the sequence |
| `b` | array `(n_labels,)` | Constant term of each label |
| `cfg` | `FeatureConfig` | Features in use |
| `C`, `max_iter`, `class_weight`, `solver`, `prob_floor`, `min_count` | | Values in use |
| `backend` | `str` | Code in use: `"c"` or `"python"` |
| `config` | `MEMMConfig` | Current hyperparameters in one object. Read-only |

A positive weight makes the label more likely, and a negative one less likely:

```python
model = MEMM().fit(X, y)
det = model.labels.index("DET")
assert model.W[model.index.attr2id["w=the"], det] > 0
start = len(model.labels)  # the last row of P
assert model.P.shape == (start + 1, start)
```

## `MEMMConfig`

```text
MEMMConfig(C=1.0, max_iter=300, class_weight="balanced", solver="lbfgs",
           prob_floor=1e-6, min_count=1, features=FeatureConfig())
```

Holds the hyperparameters of a `MEMM`. The values are checked when the model is created.

| Method | Description |
| :--- | :--- |
| `to_dict()` | Returns the values as a `dict` that can be written as JSON |
| `from_dict(d)` | Class method. Creates the object from that `dict`. Missing keys take the defaults |

```python
from tn_seq_label import MEMMConfig

config = MEMMConfig(C=10, features=FeatureConfig(window=1))
assert MEMM(config=config).config == config
assert MEMMConfig.from_dict(config.to_dict()) == config
```
