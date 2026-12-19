# Models

`HMM`, `MEMM`, and `LinearChainCRF` have the same methods. The examples on this page use this data:

```python
from tn_seq_label import HMM, MEMM, LinearChainCRF, FeatureConfig

X = [["the", "dog", "barks"], ["she", "sees", "a", "cat"], ["it", "sleeps"]]
y = [["DET", "NOUN", "VERB"], ["PRON", "VERB", "DET", "NOUN"], ["PRON", "VERB"]]
```

## Common methods

| Method | Returns | Description |
| :--- | :--- | :--- |
| `fit(data, y=None, *, sep="::", **load_options)` | The model | Trains. Replaces any previous training |
| `update(data, y=None, *, sep="::", **load_options)` | The model | Continues training on new data |
| `predict(data, *, sep="::", **load_options)` | List of label lists | Best labels of every sequence |
| `predict_one(seq)` | List of labels | Best labels of one sequence |
| `save(path)` | `None` | Saves to `.json`, `.npz`, or `.safetensors` |
| `load(path, *, backend="auto")` | A model | Class method. Loads a saved model |
| `to_dict()` | `dict` | Content of the `.json` file |

`LinearChainCRF` also has `marginals` and `log_likelihood`, and its `fit` and `update` accept `weights`.

### `fit`

- `data` and `y`: any input of [`load_data`](data.md#load_data). `load_options` are its other options, such as `per_line`, `text_col`, or `label_set`.
- Raises `ValueError` if no token has a label or a hyperparameter is not valid.
- If it fails or is interrupted, the model is unchanged.

```python
crf = LinearChainCRF().fit(X, y)
crf = LinearChainCRF().fit([[("the", "DET"), ("dog", "NOUN")]])
```

### `update`

Takes the same arguments as `fit`. New labels, words, and features are added. `MEMM` and `LinearChainCRF` put new labels after the existing ones; `HMM` keeps them sorted.

- `HMM`: adds the new counts. The result is the same as `fit` on all the data.
- `MEMM` and `LinearChainCRF`: start from the current parameters, and the L2 penalty applies to the change. A smaller `C` or a larger `c2` keeps the model closer to the previous one. `min_count` applies to the new data only.

Raises `RuntimeError` if the model is not fitted. If it fails or is interrupted, the model is unchanged.

```python
crf = LinearChainCRF().fit(X, y)
crf.update([["old", "dog"]], [["ADJ", "NOUN"]])
assert crf.labels == ["DET", "NOUN", "PRON", "VERB", "ADJ"]
```

### `predict` and `predict_one`

- `predict` accepts any input of `load_data` and ignores its labels.
- `predict_one` accepts a `Sequence`, a list of tokens, or a list of `(token, label)` pairs.
- Labels are in the order in which the model reads the tokens. With `reverse_lines=True`, use [`natural_predictions`](data.md#natural_predictions).
- An empty sequence gives an empty list.
- Both raise `RuntimeError` if the model is not fitted.

```python
model = HMM().fit(X, y)
assert model.predict([["the", "cat", "barks"]]) == [["DET", "NOUN", "VERB"]]
assert model.predict_one(["the", "cat", "barks"]) == ["DET", "NOUN", "VERB"]
```

Text must be split into tokens first. `predict("the cat barks")` reads the text as a file path. Use `predict([text.split()])` or `predict([parse_ann_text(text)])`.

### `save`, `load`, and `to_dict`

See [Model files](model-files.md). `save` raises `RuntimeError` if the model is not fitted, and `load` raises `ValueError` if the file holds another kind of model.

### `backend`

Every constructor and every `load` takes `backend`: `"auto"` (C if it is compiled), `"c"`, or `"python"`. The attribute `backend` holds the one in use, `"c"` or `"python"`. Both give the same results. See [Kernels](kernels.md#backends).

### Configuration objects

The hyperparameters can also be given in one object, with `config=`. It replaces the other arguments, except `backend` and `verbose`. Every model has a read-only property `config` that returns its current values.

```python
from tn_seq_label import CRFConfig

config = CRFConfig(c2=0.5, features=FeatureConfig(window=1))
crf = LinearChainCRF(config=config)
assert crf.config == config
assert CRFConfig.from_dict(config.to_dict()) == config
```

## `HMM`

```text
HMM(alpha=1.0, config=None, backend="auto")
```

First-order hidden Markov model. Counts labels, label pairs, and the tokens of each label.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `alpha` | `1.0` | Value added to every count (add-alpha smoothing). Must be positive. Small values trust the training counts more |
| `config` | `None` | `HMMConfig` that replaces `alpha` |
| `backend` | `"auto"` | Code for prediction |

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `labels` | `list[str]` | Sorted labels. Order of the arrays below |
| `start_counts` | `Counter` | Number of sequences that start with each label |
| `trans_counts` | `dict[str, Counter]` | `trans_counts[a][b]`: times that label `b` follows `a` |
| `emit` | `dict[str, Counter]` | `emit[a][token]`: times that `token` has label `a` |
| `start` | array `(n_labels,)` | Smoothed log-probability of the first label |
| `trans` | array `(n_labels, n_labels)` | Smoothed log-probability of each label (column) after another (row) |
| `den` | `list[float]` | Smoothed number of tokens of each label: count + `alpha` × (distinct tokens + 1) |
| `unk` | `list[float]` | Log-probability of a token that is not in the training data, per label |
| `alpha`, `backend`, `config` | | Values in use |

Counts and arrays are `None` before `fit`. The log-probability of a known token is `log((emit[a][token] + alpha) / den[k])`, where `k` is the position of label `a`.

```python
model = HMM(alpha=0.1).fit(X, y)
assert model.emit["DET"]["the"] == 1
assert model.trans_counts["DET"]["NOUN"] == 2
assert model.start.shape == (4,)
```

### `HMMConfig`

`HMMConfig(alpha=1.0)`. Methods: `to_dict()` and the class method `from_dict(d)`.

## `MEMM`

```text
MEMM(C=1.0, max_iter=300, class_weight="balanced", solver="lbfgs",
     prob_floor=1e-6, min_count=1, features=None, config=None, backend="auto")
```

First-order maximum entropy Markov model. A logistic regression gives the probability of each label from the token features and the previous label. Viterbi finds the best sequence.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `C` | `1.0` | Inverse of the L2 penalty. Must be positive. Smaller values give smaller weights |
| `max_iter` | `300` | Maximum number of training iterations |
| `class_weight` | `"balanced"` | `"balanced"` gives every label the same total weight, which favours rare labels. `None` gives every token the same weight |
| `solver` | `"lbfgs"` | scikit-learn solver used by `fit`: `"lbfgs"`, `"newton-cg"`, `"sag"`, or `"saga"`. `update` always uses L-BFGS |
| `prob_floor` | `1e-6` | Lowest probability of a label in prediction, from 0 to 1 |
| `min_count` | `1` | Features that occur fewer times in the training data are ignored |
| `features` | `FeatureConfig()` | [Token features](features.md) |
| `config` | `None` | `MEMMConfig` that replaces the arguments above |
| `backend` | `"auto"` | Code for prediction |

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `labels` | `list[str]` | Labels. Order of the columns of the arrays |
| `index` | `FeatureIndex` | Features. Order of the rows of `W` |
| `W` | array `(n_features, n_labels)` | Weight of each feature for each label |
| `P` | array `(n_labels + 1, n_labels)` | Weight of each previous label (row). The last row is the start of the sequence |
| `b` | array `(n_labels,)` | Constant term of each label |
| `cfg` | `FeatureConfig` | Token features in use |
| `C`, `max_iter`, `class_weight`, `solver`, `prob_floor`, `min_count`, `backend`, `config` | | Values in use |

Arrays are `None` before `fit`.

scikit-learn warns with `ConvergenceWarning` if `max_iter` is reached. The model can still be used; a larger `max_iter` may improve it.

```python
model = MEMM(features=FeatureConfig(window=1)).fit(X, y)
column = model.labels.index("DET")
row = model.index.attr2id["w=the"]
assert model.W[row, column] > 0
```

### `MEMMConfig`

`MEMMConfig(C=1.0, max_iter=300, class_weight="balanced", solver="lbfgs", prob_floor=1e-6, min_count=1, features=FeatureConfig())`. Methods: `to_dict()` and the class method `from_dict(d)`.

## `LinearChainCRF`

```text
LinearChainCRF(c2=1.0, max_iter=300, tol=1e-6, min_count=1, features=None,
               verbose=False, config=None, backend="auto")
```

First-order linear-chain conditional random field. Gives a probability to the whole label sequence. Trained with L-BFGS and an L2 penalty.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `c2` | `1.0` | L2 penalty. Must not be negative. Larger values give smaller weights |
| `max_iter` | `300` | Maximum number of training iterations |
| `tol` | `1e-6` | Training stops when the largest gradient component is below this value, or when the objective almost stops changing |
| `min_count` | `1` | Features that occur fewer times in the training data are ignored |
| `features` | `FeatureConfig()` | [Token features](features.md) |
| `verbose` | `False` | Print a summary after training |
| `config` | `None` | `CRFConfig` that replaces the arguments above, except `verbose` |
| `backend` | `"auto"` | Code for training and prediction |

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `labels` | `list[str]` | Labels. Order of the columns of `W` |
| `index` | `FeatureIndex` | Features. Order of the rows of `W` |
| `W` | array `(n_features, n_labels)` | Weight of each feature for each label |
| `U` | array `(n_labels, n_labels)` | Score of each label (column) after another (row) |
| `s`, `e` | arrays `(n_labels,)` | Scores of the first and the last label |
| `opt_result` | `OptimizeResult` | Result of the last training: `success`, `message`, `nit` (iterations), `fun` (final objective). `None` for a loaded model |
| `cfg` | `FeatureConfig` | Token features in use |
| `c2`, `max_iter`, `tol`, `min_count`, `verbose`, `backend`, `config` | | Values in use |

Arrays are `None` before `fit`.

### `weights`

`fit` and `update` accept `weights`, with one number per loaded sequence, not negative. A weight of 2 is the same as giving the sequence twice.

```python
crf = LinearChainCRF().fit(X, y, weights=[2.0, 1.0, 0.5])
if not crf.opt_result.success:
    print(crf.opt_result.message)  # for example, max_iter was reached
```

### `marginals`

`marginals(seq)` returns one dict per token, with the probability of each label. The probabilities of each token sum to 1. The most likely label of each token may differ from `predict_one`, which returns the most likely sequence.

```python
probabilities = crf.marginals(["the", "cat"])
assert abs(sum(probabilities[0].values()) - 1) < 1e-9
assert max(probabilities[0], key=probabilities[0].get) == "DET"
```

### `log_likelihood`

`log_likelihood(seq)` returns the log-probability of the labels of `seq` given its tokens, at most 0.

- Tokens with the label `None` accept any label.
- It is 0 for an empty or unlabelled sequence, and `-inf` if the model does not have one of the labels.

```python
right = crf.log_likelihood([("the", "DET"), ("cat", "NOUN")])
wrong = crf.log_likelihood([("the", "VERB"), ("cat", "NOUN")])
assert wrong < right < 0
```

### `CRFConfig`

`CRFConfig(c2=1.0, max_iter=300, tol=1e-6, min_count=1, features=FeatureConfig())`. Methods: `to_dict()` and the class method `from_dict(d)`.

## Measuring accuracy

```python
from tn_seq_label import load_data

test = load_data([["the", "dog", "sleeps"]], [["DET", "NOUN", "VERB"]])
pairs = [
    (predicted, expected)
    for labels, seq in zip(crf.predict(test), test)
    for predicted, expected in zip(labels, seq.y)
    if expected is not None
]
accuracy = sum(p == e for p, e in pairs) / len(pairs)
assert accuracy == 1.0
```
