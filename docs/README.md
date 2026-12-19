# tn-seq-label documentation

| Page | Content |
| :--- | :--- |
| [Models](models.md) | `HMM`, `MEMM`, `LinearChainCRF`, and their configuration objects |
| [Data](data.md) | `load_data`, file formats, `Sequence`, and the other loading functions |
| [Features](features.md) | `FeatureConfig`, the list of features, and `FeatureIndex` |
| [Model files](model-files.md) | File formats and the arrays that each model saves |
| [Kernels](kernels.md) | Forward-backward and Viterbi functions, and the C backend |

The same information is in the docstrings: `help(LinearChainCRF)`, `help(load_data)`.

All names are imported from `tn_seq_label`. Names that start with `_` are internal and may change.

## Which model to use

| | `HMM` | `MEMM` | `LinearChainCRF` |
| :--- | :--- | :--- | :--- |
| Uses | The token | Token features and the previous label | Token features and the whole sequence |
| Training time | Shortest: counts only | Long | Long; C makes it shorter |
| Unknown labels in training | Not counted | Skipped | Summed over all labels |
| Probabilities | No | No | `marginals`, `log_likelihood` |
| `update` on new data | Same result as training on everything | Approximation | Approximation |
