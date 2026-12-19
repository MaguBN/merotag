# Kernels

The algorithms behind the models can be called directly with NumPy arrays, for example to decode the scores of another model. Training and prediction do not need this page. N is the number of sequences, T the number of tokens, and L the number of labels.

The score of a label sequence is the sum of:

- `start[y[0]]` and `end[y[T-1]]`;
- `emis[t, y[t]]` for every token;
- `trans[y[t-1], y[t]]` for every pair of labels.

```python
import numpy as np
from tn_seq_label import forward_backward, sequence_score, viterbi

emis = np.array([[2.0, 0.0], [0.0, 1.0], [0.5, 0.0]])
trans = np.array([[0.0, 1.0], [0.5, 0.0]])
start, end = np.zeros(2), np.zeros(2)

path, score = viterbi(emis, trans, start, end)
log_z, node, edge = forward_backward(emis, trans, start, end)
assert path == [0, 1, 0]
assert np.isclose(score, sequence_score(emis, trans, start, end, path))
probability = np.exp(score - log_z)
assert 0 < probability < 1
```

## Functions

### `viterbi`

```text
viterbi(emis, trans, start, end, log_floor=None, backend="auto")
```

Returns `(path, score)`: the label indices with the highest score, and that score.

| Parameter | Shape | Description |
| :--- | :--- | :--- |
| `emis` | `(T, L)` | Score of each label at each token |
| `trans` | `(L, L)` | Score of each label (column) after another (row) |
| `start`, `end` | `(L,)` | Scores of the first and the last label |
| `log_floor` | | Normalise the scores of each step over the next label, as in a MEMM, and then raise those below this value to it. At most 0; `-inf` is no limit |
| `backend` | | `"auto"`, `"c"`, or `"python"` |

- Each step takes the lowest label index in a tie.
- Scores may be `-inf`, for a label or pair that is not allowed.
- NaN, `inf`, no tokens, no labels, and arrays of the wrong shape raise `ValueError`.
- If no label sequence is possible, the score is `-inf` and the path has no meaning.

### `forward_backward_batch`

```text
forward_backward_batch(emis, trans, start, end, mask=None, backend="auto")
```

Returns `(log_z, node, edge)` for N sequences with the same number of tokens.

| Parameter | Shape | Description |
| :--- | :--- | :--- |
| `emis` | `(N, T, L)` | Score of each label at each token |
| `trans`, `start`, `end` | | As in `viterbi` |
| `mask` | `(N, T, L)` of `bool` | Allowed labels. All by default |
| `backend` | | `"auto"`, `"c"`, or `"python"` |

| Result | Shape | Description |
| :--- | :--- | :--- |
| `log_z` | `(N,)` | Logarithm of the sum of `exp(score)` over the allowed label sequences |
| `node` | `(N, T, L)` | Probability of each label at each token |
| `edge` | `(N, L, L)` | Expected number of times that each label (column) follows another (row) |

If no label sequence is possible, `log_z` is `-inf` and the other results are NaN. No tokens, no labels, and arrays of the wrong shape raise `ValueError`. Other threads must not change the arrays during the call.

### `forward_backward`

```text
forward_backward(emis, trans, start, end, mask=None, backend="auto")
```

The same for one sequence: `emis`, `mask`, and `node` have shape `(T, L)`, `edge` has shape `(L, L)`, and `log_z` is a number.

### `sequence_score`

```text
sequence_score(emis, trans, start, end, y)
```

Returns the score of the label indices `y`, one for each token, which must not be empty. Its probability is `exp(score - log_z)`.

### `resolve_backend`

```text
resolve_backend(backend="auto")
```

Returns the backend that a model would use, `"c"` or `"python"`. Raises `RuntimeError` for `"c"` if it is not compiled, and `ValueError` for other values.

## Backends

| Value | Meaning |
| :--- | :--- |
| `"auto"` | C if it is compiled, otherwise Python |
| `"c"` | C. Raises `RuntimeError` if it is not compiled |
| `"python"` | NumPy |

Both give the same results, apart from rounding. C runs without the Python global interpreter lock, so several threads can call the kernels at the same time.

C is compiled when the package is installed. Without a C compiler, the package is installed with Python only. To check which one is in use:

```python
from tn_seq_label import resolve_backend

print(resolve_backend())
```

| Task | Uses the kernels for |
| :--- | :--- |
| `LinearChainCRF` training, `marginals`, `log_likelihood` | Forward-backward |
| Prediction in all models | Viterbi |
| `HMM` and `MEMM` training | Nothing: the backend makes no difference |

`python benchmarks/backends.py` compares the speed of both on your computer.

The C code is in `src/tn_seq_label/_c/`. `kernels.h` describes its functions and conditions.
