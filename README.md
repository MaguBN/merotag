# merotag

Traditional NLP models for sequence labelling (**HMM**, **MEMM**, and **Linear-Chain CRF**), providing a unified Python interface to train, save, load, and run inference on token sequences.

## Models

| Model | Class | Training & Decoding | Saved parameters |
| :--- | :--- | :--- | :--- |
| Hidden Markov Model | `HMM` | Supervised 1st-order counts with add-alpha smoothing; log-space Viterbi | Start, transition, and emission counts |
| Maximum Entropy Markov Model | `MEMM` | Token features and previous label with `LogisticRegression` (`scikit-learn`); Viterbi over log-probabilities | Attribute weights `W`, previous-label weights `P`, intercept `b` |
| Conditional Random Field | `LinearChainCRF` | 1st-order linear-chain CRF; Forward-Backward, L-BFGS-B with L2, Viterbi, marginals | Attribute weights `W`, transitions `U`, start `s`, end `e` |

## Documentation

The [documentation](https://github.com/MaguBN/merotag/blob/main/docs/README.md) describes every class, function, parameter, and attribute. Each model has a page that explains its hyperparameters, with their effect on real data:

- [HMM](https://github.com/MaguBN/merotag/blob/main/docs/hmm.md)
- [MEMM](https://github.com/MaguBN/merotag/blob/main/docs/memm.md)
- [Linear-Chain CRF](https://github.com/MaguBN/merotag/blob/main/docs/crf.md)
- [Data](https://github.com/MaguBN/merotag/blob/main/docs/data.md)
- [Features](https://github.com/MaguBN/merotag/blob/main/docs/features.md)
- [Model files](https://github.com/MaguBN/merotag/blob/main/docs/model-files.md)
- [Kernels](https://github.com/MaguBN/merotag/blob/main/docs/kernels.md)

## Structure

```text
src/merotag/
├── __init__.py   # Public package exports
├── io.py         # Sequence dataclass, data loading (files, tables, in-memory), label validation
├── features.py   # Sparse feature extraction (FeatureConfig, FeatureIndex) for MEMM and CRF
├── persistence.py # Model files (JSON, NumPy, safetensors)
├── kernels.py    # Forward-Backward and Viterbi in Python, and choice of backend
├── _c/           # Forward-Backward and Viterbi in C
├── hmm.py        # HMM and HMMConfig
├── memm.py       # MEMM and MEMMConfig
└── crf.py        # LinearChainCRF and CRFConfig
tests/
├── test_io.py    # Parsing, validation, and order restoration tests
├── test_load_data.py # Input format, separator, and data source tests
├── test_tables.py # DataFrame, array, separate label, and one-token-per-row tests
├── test_persistence.py # Model file and continued training tests
├── test_model_files.py # Damaged and malicious model file tests
├── test_kernels.py # C and Python comparison and C speed tests
├── test_validation.py # Invalid input tests
├── test_usage.py # Equivalence of every way of giving data to the models
├── test_properties.py # Random data, independent calculations, and mathematical properties
├── test_features.py # Exact feature tests
├── test_docs.py  # Documentation completeness and example tests
├── test_hmm.py   # HMM training, OOV smoothing, and round-trip tests
├── test_memm.py  # MEMM training, features, brute-force Viterbi, and round-trip tests
└── test_crf.py   # Brute-force FB/Viterbi checks, finite-difference gradients, and round-trip tests
docs/             # Documentation, with one page for each model
benchmarks/
└── backends.py   # C and Python timings
setup.py          # Compiles the C code
```

## Installation

```bash
pip install merotag
```

Python 3.11 or later is required. An installation from source compiles the C code. Without a C compiler, the package is installed with Python only.

To develop the package, run this in a copy of the repository, and again after changing a file in `_c/`:

```bash
pip install -e ".[dev]"
```

## Usage (Train, Save, Execute)

```python
from merotag import HMM, MEMM, LinearChainCRF, parse_ann_text

train = [
    parse_ann_text("the::DET dog::NOUN barks::VERB"),
    parse_ann_text("a::DET cat::NOUN sleeps::VERB"),
    parse_ann_text("she::PRON sees::VERB the::DET cat::NOUN"),
]
sample = ["the", "cat", "barks"]

# HMM
hmm = HMM(alpha=1.0).fit(train)
hmm.save("hmm.json")
hmm_preds = HMM.load("hmm.json").predict_one(sample)

# MEMM
memm = MEMM(C=1.0).fit(train)
memm.save("memm.json")
memm_preds = MEMM.load("memm.json").predict_one(sample)

# Linear-Chain CRF
crf = LinearChainCRF(c2=1.0).fit(train)
crf.save("crf.json")
crf_loaded = LinearChainCRF.load("crf.json")
crf_preds = crf_loaded.predict_one(sample)
crf_marginals = crf_loaded.marginals(sample)
```

### Model files

`save` and `load` choose the format from the file extension:

| Extension | Use |
| :--- | :--- |
| `.json` | Readable text; the largest files |
| `.npz` | Compressed NumPy arrays |
| `.safetensors` | Fastest to save and load; requires `pip install "merotag[safetensors]"` |

All formats hold the same parameters. `load` does not execute code from the file and checks its content; see [files from other people](https://github.com/MaguBN/merotag/blob/main/docs/model-files.md#files-from-other-people).

### Continue training

`update` trains a fitted or loaded model on new data:

```python
crf = LinearChainCRF.load("crf.json")
crf.update([[("old", "ADJ"), ("dog", "NOUN")]])
crf.save("crf.npz")
```

- `HMM` adds the new counts. The result is the same as training on all the data together.
- `MEMM` and `LinearChainCRF` start from the current parameters and penalise changes to them. Most of the previous knowledge is kept, but the result differs from training on all the data together. A smaller `C` (`MEMM`) or a larger `c2` (`LinearChainCRF`) keeps the model closer to the previous one.

New labels and words are added in all models. With `min_count` above 1, `MEMM` and `LinearChainCRF` count features in the new data only, so a small update can leave out new words.

If `fit` or `update` fails or is interrupted, the model is unchanged.

### C and Python backends

Forward-Backward (CRF training and marginals) and Viterbi (prediction in all models) are written in C and in Python. The `backend` option of each model and of `load` chooses one:

- `"auto"` (default): C if it is compiled, otherwise Python.
- `"c"`: C, or an error if it is not compiled.
- `"python"`: Python.

```python
crf = LinearChainCRF(backend="python")
crf = LinearChainCRF.load("crf.json", backend="auto")
print(crf.backend)  # the backend in use: "c" or "python"
```

Model files do not depend on the backend. `python benchmarks/backends.py` compares the speed of both.

### MEMM and CRF features

`MEMM` and `LinearChainCRF` use the same token features, set with `FeatureConfig`. `FeatureConfig(identity_only=True)` uses only the token itself, which trains faster. Two feature groups are off by default:

- `word_tracking`: marks words that occur earlier in the sequence.
- `line_flow`: adds the words of earlier lines.

```python
from merotag import FeatureConfig

features = FeatureConfig(word_tracking=True, line_flow=True)
memm = MEMM(features=features)
crf = LinearChainCRF(features=features)
```

`word_tracking` also accepts a regular expression for words that name something defined in the sequence, such as variables in source code. Only these words are then tracked, with the words they were defined from, and `line_flow` adds the role of each token in lines that start with one of them:

```python
features = FeatureConfig(word_tracking=r"var\d+", line_flow=True)
crf = LinearChainCRF(features=features)
```

## Input Data

`fit`, `update`, and `predict` of every model accept a file, a directory, a list of files, a table, or in-memory data:

```python
model = HMM().fit("train.csv")
model = HMM().fit(["part1.csv", "part2.json", "part3.conll"])
model = HMM().fit("data/")
model = HMM().fit([[("the", "DET"), ("dog", "NOUN")]])
model = HMM().fit([{"tokens": ["the", "dog"], "labels": ["DET", "NOUN"]}])
preds = model.predict("test.csv")

# Separate tokens and labels
X = [["the", "dog", "barks"], ["she", "sleeps"]]
y = [["DET", "NOUN", "VERB"], ["PRON", "VERB"]]
model = LinearChainCRF().fit(X, y)
preds = model.predict(X)
```

| Extension | Content |
| :--- | :--- |
| `.ann`, `.txt` | `the::DET dog::NOUN`; one sequence per file, or per line with `per_line=True` |
| `.csv`, `.tsv` | `text` column and optional `labels` column, or `token::LABEL` pairs in `text` |
| `.json`, `.jsonl` | Records with `tokens` or `text` and optional `labels`, or lists of `[token, label]` pairs |
| `.conll` | One token per line (first column token, last column label); blank line between sequences |
| `.conllu` | CoNLL-U; `FORM` as token and `UPOS` as label |

Files must be UTF-8. Strings are read as paths. Use `parse_ann_text` for text. Directories are read without subdirectories.

### Tables and arrays

pandas and polars `DataFrame` and Hugging Face `Dataset` objects are read directly. These libraries are optional.

```python
import pandas as pd

# One sequence per row
df = pd.DataFrame({"text": ["the dog barks"], "labels": ["DET NOUN VERB"]})
model = HMM().fit(df)

# One token per row
df = pd.DataFrame({
    "sentence_id": [1, 1, 2, 2],
    "token": ["the", "dog", "she", "sleeps"],
    "label": ["DET", "NOUN", "PRON", "VERB"],
})
model = HMM().fit(df, group_col="sentence_id", text_col="token", label_col="label")
```

- Cells may hold text or lists. A `tokens` column is used before `text`.
- Missing labels are read as unknown (see below).
- Integer labels in a `Dataset` are converted to the names it declares. Elsewhere they are converted to text.
- NumPy arrays and series of strings are read as lists. Numeric matrices and tensors are not supported.

### Unknown labels

Training data may contain tokens with an unknown label (`None` or a missing value):

- `HMM` does not count these tokens or the transitions next to them.
- `MEMM` skips these tokens and trains the token after them without a previous label.
- `LinearChainCRF` sums over all possible labels for these tokens.

### Options

Options for `fit`, `update`, `predict`, and `load_data`:

- `sep`: separator between token and label. Default `"::"`.
- `text_col`, `label_col`: CSV/TSV column or JSON key names. Defaults `"text"` and `"labels"`.
- `group_col`: column that identifies the sequence when each row holds one token (tables, CSV/TSV, JSON). A blank value continues the previous sequence.
- `per_line`: one sequence per line of text. Default `False`.
- `label_set`: allowed labels. Any label is allowed by default.
- `annotated`: `False` keeps tokens that contain `sep` unchanged. Detected by default.
- `reverse_lines`: reverse the token order within each line. Default `False`.

```python
from merotag import load_data

# train.txt: the/DET dog/NOUN barks/VERB
model = HMM().fit("train.txt", sep="/", per_line=True)

# Inspect the loaded sequences
seqs = load_data("train.txt", sep="/", per_line=True)
print(seqs[0].tokens, seqs[0].y)
```

## Testing

```bash
pytest -v
```

GitHub Actions runs the tests on Linux, Windows, and macOS with Python 3.11 to 3.15 (`.github/workflows/ci.yml`). It also tests the minimum dependency versions, Python without the GIL, an installation without a C compiler, the source package, and the C code with memory checks, and runs `ruff check .` and `mypy`. Tests with the mark `speed` compare running times and are not run there.

## Releases

The version is in `pyproject.toml`. When a pull request that changes it is merged into `main`, GitHub Actions builds and tests the packages for Linux, Windows, and macOS and publishes them (`.github/workflows/release.yml`):

- Every version goes to TestPyPI.
- Final versions, such as `0.1.0`, then go to PyPI after an approval on GitHub. Release candidates, such as `0.2.0rc1`, do not.

A version can be published only once.

## License

Apache License 2.0. See [LICENSE](https://github.com/MaguBN/merotag/blob/main/LICENSE).
