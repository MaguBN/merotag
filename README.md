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
├── io.py         # Sequence dataclass, .ann / CSV parsers, label validation, order alignment
├── features.py   # Sparse feature extraction (FeatureConfig, FeatureIndex) for CRF
├── hmm.py        # HMM and HMMConfig
├── memm.py       # MEMM and MEMMConfig
└── crf.py        # LinearChainCRF, CRFConfig, Forward-Backward, and Viterbi
tests/
├── test_io.py    # Parsing, validation, and order restoration tests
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
    parse_ann_text("var::taint GET::taint\necho::und var::taint"),
    parse_ann_text("var::ntaint const::ntaint\nprint::und var::ntaint"),
]
sample = parse_ann_text("var GET\necho var")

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

## Testing

```bash
pytest -v
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
