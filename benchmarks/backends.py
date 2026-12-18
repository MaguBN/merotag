"""Compare the Python and C backends on synthetic data.

Run from the repository root: python benchmarks/backends.py
"""
import random
import time
import warnings

import numpy as np

from tn_seq_label import HMM, MEMM, LinearChainCRF, Sequence
from tn_seq_label import forward_backward_batch, viterbi

MAX_ITER = 30


def make_data(n_sequences, n_labels, seed=0, vocabulary=5000):
    """Return sentences of 5 to 40 tokens with Zipf-like word frequencies."""
    rng = random.Random(seed)
    frequencies = [1 / (k + 1) for k in range(vocabulary)]
    data = []
    for _ in range(n_sequences):
        ids = rng.choices(range(vocabulary), frequencies, k=rng.randint(5, 40))
        labels = [f"L{(7 * k + rng.randint(0, 1)) % n_labels}" for k in ids]
        data.append(Sequence([[f"w{k}" for k in ids]], [labels]))
    return data


def best_time(function, repeat):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


def report(name, run, repeat=3):
    python, c = (best_time(lambda: run(backend), repeat) for backend in ("python", "c"))
    print(f"| {name} | {python:.4f} | {c:.4f} | {python / c:.1f}x |", flush=True)


def main():
    warnings.simplefilter("ignore")  # training stops at MAX_ITER
    print("| Task | Python (s) | C (s) | Speed-up |\n| :--- | ---: | ---: | ---: |")
    rng = np.random.default_rng(0)
    for n_labels in (10, 40):
        emis = rng.normal(size=(50, 25, n_labels))
        trans = rng.normal(size=(n_labels, n_labels))
        start, end = rng.normal(size=(2, n_labels))
        name = f"{n_labels} labels"
        report(
            f"Forward-backward, {name}",
            lambda b: forward_backward_batch(emis, trans, start, end, backend=b),
        )
        report(
            f"Viterbi, {name}",
            lambda b: [viterbi(e, trans, start, end, backend=b) for e in emis],
        )
    for n_labels in (10, 40):
        train, test = make_data(500, n_labels), make_data(500, n_labels, seed=1)
        name = f"{n_labels} labels"
        for model in (HMM(), MEMM(max_iter=5), LinearChainCRF(max_iter=5)):
            model.fit(train[:200])

            def predict(backend):
                model.backend = backend
                model.predict(test)

            report(f"{type(model).__name__} predict, {name}", predict)
        report(
            f"LinearChainCRF fit, {name}, {MAX_ITER} iterations",
            lambda b: LinearChainCRF(max_iter=MAX_ITER, backend=b).fit(train),
            repeat=1,
        )


if __name__ == "__main__":
    main()
