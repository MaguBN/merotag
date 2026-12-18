"""Supervised Maximum Entropy Markov Model (MEMM) with LogisticRegression + Viterbi."""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .io import DEFAULT_SEP, Sequence, as_sequence, load_data

# Limits the size of the dense matrix built for one prediction batch
_MAX_BATCH_CELLS = 2**22


def _regularisation(C: float) -> Dict[str, float]:
    """Return the ``LogisticRegression`` argument equivalent to ``C``.

    scikit-learn 1.10 replaced ``C`` with ``alpha = 1 / C``.
    """
    if not C > 0:
        raise ValueError(f"C must be positive, got {C}")
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return {"alpha": 1.0 / C}
    return {"C": C}


@dataclass
class MEMMConfig:
    """Hyperparameters for supervised MEMM."""

    C: float = 1.0
    max_iter: int = 300
    class_weight: Optional[str] = "balanced"
    solver: str = "lbfgs"
    prob_floor: float = 1e-6
    sparse: bool = False

    def to_dict(self) -> Dict:
        return {
            "C": self.C,
            "max_iter": self.max_iter,
            "class_weight": self.class_weight,
            "solver": self.solver,
            "prob_floor": self.prob_floor,
            "sparse": self.sparse,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "MEMMConfig":
        return cls(
            C=float(d.get("C", 1.0)),
            max_iter=int(d.get("max_iter", 300)),
            class_weight=d.get("class_weight", "balanced"),
            solver=str(d.get("solver", "lbfgs")),
            prob_floor=float(d.get("prob_floor", 1e-6)),
            sparse=bool(d.get("sparse", False)),
        )


class MEMM:
    """Supervised 1st-order MEMM (current token + previous label, Viterbi decoding)."""

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 300,
        class_weight: Optional[str] = "balanced",
        solver: str = "lbfgs",
        prob_floor: float = 1e-6,
        sparse: bool = False,
        config: Optional[MEMMConfig] = None,
    ):
        if config is not None:
            C = config.C
            max_iter = config.max_iter
            class_weight = config.class_weight
            solver = config.solver
            prob_floor = config.prob_floor
            sparse = config.sparse
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.class_weight = class_weight
        self.solver = solver
        self.prob_floor = float(prob_floor)
        self.sparse = bool(sparse)
        self.model: Optional[Pipeline] = None
        self.labels: List[str] = []
        self._cache: Dict[Tuple[str, str], np.ndarray] = {}

    @property
    def config(self) -> MEMMConfig:
        return MEMMConfig(
            C=self.C,
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            solver=self.solver,
            prob_floor=self.prob_floor,
            sparse=self.sparse,
        )

    def fit(
        self,
        data: Any,
        y: Any = None,
        *,
        sep: str = DEFAULT_SEP,
        **load_options: Any,
    ) -> "MEMM":
        """Train the local maximum-entropy classifier over token/previous-label pairs.

        ``data``, ``y``, and ``load_options`` are passed to ``load_data``.
        """
        seqs = load_data(data, y, sep=sep, **load_options)
        X: List[Dict[str, str]] = []
        targets: List[str] = []
        for s in seqs:
            if len(s) == 0 or s.y is None:
                continue
            prev = "START"
            for obs, st in zip(s.tokens, s.y):
                if st is None:
                    prev = "START"
                    continue
                X.append({"obs": obs, "prev_label": prev})
                targets.append(st)
                prev = st

        if not targets:
            raise ValueError("no labelled tokens in training data")

        self.model = Pipeline([
            ("vectorizer", DictVectorizer(sparse=self.sparse)),
            (
                "classifier",
                LogisticRegression(
                    **_regularisation(self.C),
                    max_iter=self.max_iter,
                    class_weight=self.class_weight,
                    solver=self.solver,
                ),
            ),
        ])
        self.model.fit(X, targets)
        self.labels = sorted(set(targets))
        self._cache = {}
        return self

    def _cache_logp(self, seqs: Iterable[Sequence]) -> None:
        """Compute the missing token/previous-label log-probabilities in batches."""
        if self.model is None:
            raise RuntimeError("model must be fitted before prediction")
        first, rest = set(), set()
        for s in seqs:
            tokens = s.tokens
            first.update(tokens[:1])
            rest.update(tokens[1:])
        pairs = [(obs, "START") for obs in first]
        pairs += [(obs, lab) for obs in rest for lab in self.labels]
        pairs = [key for key in pairs if key not in self._cache]

        classes = list(self.model.classes_)
        n_features = len(self.model.named_steps["vectorizer"].vocabulary_)
        size = min(4096, max(1, _MAX_BATCH_CELLS // n_features))
        for k in range(0, len(pairs), size):
            batch = pairs[k : k + size]
            probs = self.model.predict_proba(
                [{"obs": obs, "prev_label": prev} for obs, prev in batch]
            )
            logp = np.full((len(batch), len(self.labels)), self.prob_floor)
            for j, lab in enumerate(self.labels):
                if lab in classes:
                    logp[:, j] = probs[:, classes.index(lab)]
            logp = np.log(np.maximum(logp, self.prob_floor))
            self._cache.update(zip(batch, logp))

    def predict_one(self, seq: Union[Sequence, List[Any]]) -> List[str]:
        """Decode the best labels for a ``Sequence`` or list of tokens (Viterbi)."""
        seq = as_sequence(seq)
        if len(seq) == 0:
            return []
        self._cache_logp([seq])

        obs = seq.tokens
        n_labels = len(self.labels)
        dp = self._cache[(obs[0], "START")]
        back = []
        for t in range(1, len(obs)):
            cand = np.stack([
                dp[i] + self._cache[(obs[t], self.labels[i])]
                for i in range(n_labels)
            ])
            b = cand.argmax(axis=0)
            back.append(b)
            dp = cand[b, np.arange(n_labels)]

        k = int(np.argmax(dp))
        path = [k]
        for b in reversed(back):
            k = int(b[k])
            path.append(k)
        return [self.labels[idx] for idx in path[::-1]]

    def predict(
        self, data: Any, *, sep: str = DEFAULT_SEP, **load_options: Any
    ) -> List[List[str]]:
        """Decode label sequences for any input accepted by ``load_data``."""
        seqs = load_data(data, sep=sep, **load_options)
        if any(len(s) for s in seqs):
            self._cache_logp(seqs)
        return [self.predict_one(s) for s in seqs]

    def save(self, path: Union[str, Path]) -> None:
        """Save trained pipeline, labels, and configuration with ``joblib``."""
        if self.model is None:
            raise RuntimeError("model must be fitted before serialisation")
        joblib.dump(
            {
                "schema": "supervised_memm_joblib_v1",
                "pipeline": self.model,
                "labels": self.labels,
                "config": self.config.to_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "MEMM":
        """Load a saved MEMM ``joblib`` artifact."""
        data = joblib.load(path)
        cfg = (
            MEMMConfig.from_dict(data["config"])
            if "config" in data
            else MEMMConfig()
        )
        model = cls(config=cfg)
        model.model = data["pipeline"]
        model.labels = list(data["labels"])
        model._cache = {}
        return model
