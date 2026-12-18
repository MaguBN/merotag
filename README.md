# tn-seq-label

Traditional NLP models for sequence labelling (**HMM**, **MEMM**, and **Linear-Chain CRF**), providing a unified Python interface to train, save, load, and run inference on token sequences.

## Models

| Model | Class | Training & Decoding | Persistence |
| :--- | :--- | :--- | :--- |
| Hidden Markov Model | `HMM` | Supervised 1st-order counts with add-alpha smoothing; log-space Viterbi | JSON (`save` / `load`) |
| Maximum Entropy Markov Model | `MEMM` | `DictVectorizer` + `LogisticRegression` (`scikit-learn`); Viterbi over log-probabilities | `joblib` (`save` / `load`) |
| Conditional Random Field | `LinearChainCRF` | 1st-order linear-chain CRF in NumPy/SciPy; log-space Forward-Backward, L-BFGS-B with L2, Viterbi, marginals | JSON (`save` / `load`) |

## Structure

```text
src/tn_seq_label/
├── __init__.py   # Public package exports
├── io.py         # Sequence dataclass, data loading (text, CSV/TSV, JSON, CoNLL), label validation
├── features.py   # Sparse feature extraction (FeatureConfig, FeatureIndex) for CRF
├── hmm.py        # HMM and HMMConfig
├── memm.py       # MEMM and MEMMConfig
└── crf.py        # LinearChainCRF, CRFConfig, Forward-Backward, and Viterbi
tests/
├── test_io.py    # Parsing, validation, and order restoration tests
├── test_load_data.py # Input format, separator, and data source tests
├── test_hmm.py   # HMM training, OOV smoothing, and JSON round-trip tests
├── test_memm.py  # MEMM training, sparse mode, and joblib round-trip tests
└── test_crf.py   # Brute-force FB/Viterbi checks, finite-difference gradients, and JSON round-trip tests
```

## Installation

```bash
pip install -e ".[dev]"
```

## Usage (Train, Save, Execute)

```python
from tn_seq_label import HMM, MEMM, LinearChainCRF, parse_ann_text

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
memm.save("memm.joblib")
memm_preds = MEMM.load("memm.joblib").predict_one(sample)

# Linear-Chain CRF
crf = LinearChainCRF(c2=1.0).fit(train)
crf.save("crf.json")
crf_loaded = LinearChainCRF.load("crf.json")
crf_preds = crf_loaded.predict_one(sample)
crf_marginals = crf_loaded.marginals(sample)
```

Only load `joblib` files from trusted sources: loading one can execute code.

## Input Data

`fit` and `predict` of every model accept a file, a directory, a list of files, or in-memory data:

```python
model = HMM().fit("train.csv")
model = HMM().fit(["part1.csv", "part2.json", "part3.conll"])
model = HMM().fit("data/")
model = HMM().fit([[("the", "DET"), ("dog", "NOUN")]])
model = HMM().fit([{"tokens": ["the", "dog"], "labels": ["DET", "NOUN"]}])
preds = model.predict("test.csv")
```

| Extension | Content |
| :--- | :--- |
| `.ann`, `.txt` | `the::DET dog::NOUN`; one sequence per file, or per line with `per_line=True` |
| `.csv`, `.tsv` | `text` column and optional `labels` column, or `token::LABEL` pairs in `text` |
| `.json`, `.jsonl` | Records with `tokens` or `text` and optional `labels`, or lists of `[token, label]` pairs |
| `.conll` | One token per line (first column token, last column label); blank line between sequences |
| `.conllu` | CoNLL-U; `FORM` as token and `UPOS` as label |

Strings are read as paths. Use `parse_ann_text` for text. Directories are read without subdirectories.

Options for `fit`, `predict`, and `load_data`:

- `sep`: separator between token and label. Default `"::"`.
- `text_col`, `label_col`: CSV/TSV column or JSON key names. Defaults `"text"` and `"labels"`.
- `per_line`: one sequence per line of text. Default `False`.
- `label_set`: allowed labels. Any label is allowed by default.
- `annotated`: `False` keeps tokens that contain `sep` unchanged. Detected by default.
- `reverse_lines`: reverse the token order within each line. Default `False`.

```python
from tn_seq_label import load_data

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

## License

Apache License 2.0. See [LICENSE](LICENSE).
