# tn-seq-label documentation

`tn-seq-label` trains models that give a label to each token of a sequence, such as the part of speech of each word in a sentence. It has three models with the same methods.

| Page | Content |
| :--- | :--- |
| [`HMM`](hmm.md) | Hidden Markov model: how it works, hyperparameters, methods, and attributes |
| [`MEMM`](memm.md) | Maximum entropy Markov model: the same topics |
| [`LinearChainCRF`](crf.md) | Conditional random field: the same topics |
| [Features](features.md) | What `MEMM` and `LinearChainCRF` see of each token, and how to change it |
| [Data](data.md) | Input formats, options, and loading functions |
| [Model files](model-files.md) | File formats and what each model saves |
| [Kernels](kernels.md) | The algorithms as functions, and the C backend |

The same information is in the docstrings: `help(LinearChainCRF)`, `help(load_data)`. All names are imported from `tn_seq_label`. Names that start with `_` are internal and may change.

## First steps

**1. Train.** Data can be in lists, as here, or in [files and tables](data.md):

```python
from tn_seq_label import LinearChainCRF

X = [["the", "dog", "barks"], ["she", "sees", "a", "cat"], ["it", "sleeps"]]
y = [["DET", "NOUN", "VERB"], ["PRON", "VERB", "DET", "NOUN"], ["PRON", "VERB"]]

model = LinearChainCRF().fit(X, y)
```

**2. Predict.** Text must be split into tokens in the same way as the training data:

```python
assert model.predict([["the", "cat", "barks"]]) == [["DET", "NOUN", "VERB"]]
```

**3. Measure** on data that was not used for training. A package such as `seqeval` or the metrics of scikit-learn can also be used with these lists:

```python
from tn_seq_label import load_data

test = load_data([["the", "dog", "sleeps"], ["she", "barks"]], [["DET", "NOUN", "VERB"], ["PRON", "VERB"]])
pairs = [
    (predicted, expected)
    for labels, seq in zip(model.predict(test), test)
    for predicted, expected in zip(labels, seq.y)
    if expected is not None  # unknown label
]
accuracy = sum(predicted == expected for predicted, expected in pairs) / len(pairs)
assert accuracy == 1.0
```

**4. Save** and load later:

```python
model.save("model.npz")
model = LinearChainCRF.load("model.npz")
```

## Which model to use

| | [`HMM`](hmm.md) | [`MEMM`](memm.md) | [`LinearChainCRF`](crf.md) |
| :--- | :--- | :--- | :--- |
| Sees | The token | Features of the token and of those near it | The same as `MEMM` |
| Learns | Counts | Each label from the previous one | The whole label sequence at once |
| Training time, in the test below | Less than 0.1 s | 29 s | 80 s |
| Accuracy, in the same test | 71.4% | 84.9% | 85.2% |
| Accuracy with the best value tested of `alpha`, `C`, or `c2` | 77.3% | 85.6% | 86.4% |
| Best accuracy, with other [features](features.md) | | 86.8% | 87.4% |
| `update` on new data | Same result as training on everything | Approximation | Approximation |
| Tokens with an unknown label in training | Not counted | Skipped | Used |
| Probabilities of the labels | No | No | [`marginals`](crf.md#marginals), [`log_likelihood`](crf.md#log_likelihood) |
| Main hyperparameter | [`alpha`](hmm.md#alpha) | [`C`](memm.md#c) | [`c2`](crf.md#c2) |

- Start with `HMM`: it takes no time and shows whether the data is read correctly.
- Use `LinearChainCRF` for the best results, or if you need probabilities.
- Use `MEMM` if training the CRF takes too long.

## Choosing hyperparameters

1. Keep some labelled data apart, different from the training data and from the final test data.
2. Train with a few values of the main hyperparameter, and keep the one with the best result on that data.
3. Do the same with the [features](features.md). For ordinary sentences, start with `FeatureConfig(line_bag=False)`.

```python
from tn_seq_label import HMM

def accuracy_of(model):
    predictions = [label for labels in model.predict(test) for label in labels]
    expected = [label for seq in test for label in seq.y]
    return sum(p == e for p, e in zip(predictions, expected)) / len(expected)

best = max((0.01, 0.1, 1.0), key=lambda alpha: accuracy_of(HMM(alpha=alpha).fit(X, y)))
```

## About the measurements

The tables in these pages come from one experiment: parts of speech (17 labels) in the English Web Treebank of Universal Dependencies. The models were trained on the first 1,000 sentences (21,857 tokens) and tested on the 2,001 sentences of the development part (25,148 tokens, of which 5,959 are not in the training data).

One parameter was changed at a time, with the others at their default values. Mean F1 is the F1 of each label, averaged with the same weight for all labels. Times are from a desktop computer with other programs running, and only show which option is faster.

They show the direction of each effect. The best values were chosen on the same sentences where they were measured, so on new text the accuracy would be slightly lower. With other data, the best values are different.
