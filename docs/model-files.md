# Model files

`save` and `load` choose the format from the extension:

| Extension | Content | Use |
| :--- | :--- | :--- |
| `.json` | Text, with arrays as nested lists | To read or to use in other languages. The largest files |
| `.npz` | Compressed NumPy arrays | Smallest files |
| `.safetensors` | Arrays without compression | Fastest. Requires `pip install "tn-seq-label[safetensors]"` |

All formats hold the same values with full precision. Other extensions raise `ValueError`.

```python
from tn_seq_label import LinearChainCRF

crf = LinearChainCRF().fit([["the", "dog"]], [["DET", "NOUN"]])
crf.save("crf.npz")
loaded = LinearChainCRF.load("crf.npz")
assert loaded.predict_one(["the", "dog"]) == ["DET", "NOUN"]
loaded.update([["a", "cat"]], [["DET", "NOUN"]])  # continue training
```

`load` must be called on the class that saved the file: `HMM.load`, `MEMM.load`, or `LinearChainCRF.load`. Another class raises `ValueError`. The file does not hold `backend`, `verbose`, or `opt_result`.

## Files from other people

`load` never executes code from a file, and it checks the content: names, sizes, types, and values. A file that is damaged, or that was changed in a way that makes it invalid, raises `ValueError` with the path.

This does not make every file safe to use. The creator of a model chooses its labels and weights, so a valid file can still give wrong labels on purpose. It also chooses options that set how long a prediction takes:

- `word_tracking` can be a regular expression, which is run on every token. Some expressions take an extremely long time with certain tokens (ReDoS).
- `line_flow=True` gives each token the words of all earlier lines, so the time and memory can grow with the square of the length of a text with many lines.
- A very large `window` makes every token slow.

Look at the options before you predict with a model that you do not trust, and limit the size of the texts and the time of the process:

```python
options = loaded.cfg
assert options.word_tracking is False and not options.line_flow and options.window <= 5
```

## Content

Every file has `format` (the kind of file and its version), `labels`, and the hyperparameters.

### `HMM`: format `tn-seq-label-hmm/1`

| Name | Shape | Description |
| :--- | :--- | :--- |
| `vocabulary` | list | Different tokens |
| `start_counts` | `(n_labels,)` | Sequences that start with each label |
| `transition_counts` | `(n_labels, n_labels)` | Times that each label (column) follows another (row) |
| `emission_tokens`, `emission_labels`, `emission_counts` | `(n,)` each | Position `k` says that the token `vocabulary[emission_tokens[k]]` has the label `labels[emission_labels[k]]` `emission_counts[k]` times |
| `config` | dict | `HMMConfig` values |

The probabilities are computed from the counts when the file is loaded.

### `MEMM`: format `tn-seq-label-memm/1`

| Name | Shape | Description |
| :--- | :--- | :--- |
| `attributes` | list | Features, in the order of the rows of `W` |
| `W` | `(n_features, n_labels)` | Feature weights |
| `P` | `(n_labels + 1, n_labels)` | Previous label weights. The last row is the start of the sequence |
| `b` | `(n_labels,)` | Constant terms |
| `config` | dict | `MEMMConfig` values |

### `LinearChainCRF`: format `tn-seq-label-crf/1`

| Name | Shape | Description |
| :--- | :--- | :--- |
| `attributes` | list | Features, in the order of the rows of `W` |
| `W` | `(n_features, n_labels)` | Feature weights |
| `U` | `(n_labels, n_labels)` | Transition scores |
| `s`, `e` | `(n_labels,)` | Scores of the first and the last label |
| `features`, `hyper` | dict | `FeatureConfig` values, and `c2`, `max_iter`, `tol`, `min_count` |

## Reading the arrays without this package

In `.npz` and `.safetensors` files, the arrays have the names above. The other values are in `__meta__`, which is JSON text stored as bytes:

```python
import json
import numpy as np

with np.load("crf.npz") as data:
    W = data["W"]
    meta = json.loads(data["__meta__"].tobytes())
assert W.shape == (len(meta["attributes"]), len(meta["labels"]))
assert meta["format"] == "tn-seq-label-crf/1"
```

`to_dict()` returns the content of the `.json` file as a dict:

```python
content = crf.to_dict()
assert content["labels"] == ["DET", "NOUN"] and isinstance(content["W"], list)
```
