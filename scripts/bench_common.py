"""What the benchmark scripts share: the models, their rows and the timing."""

import json
import statistics
import time

import numpy as np
import pandas as pd

from make_fixtures import OUT

MODELS = ["binary", "multiclass", "breast_cancer"]
N_SAMPLE_ROWS = 150
REPEATS = 7
MIN_TIME = 0.3


def sample_frame(name, X_train):
    """The benchmark rows as a DataFrame with the training dtypes, as a
    production caller would pass, and the whole cases file."""
    cases = json.loads((OUT / f"{name}.cases.json").read_text())
    rows = [[np.nan if v is None else v for v in r] for r in cases["rows"][:N_SAMPLE_ROWS]]
    X = pd.DataFrame(rows, columns=cases["columns"])
    return X.astype(X_train.dtypes.to_dict(), errors="ignore"), cases


def time_per_call(f):
    samples = []
    for _ in range(REPEATS):
        calls = 0
        start = time.perf_counter()
        while (elapsed := time.perf_counter() - start) < MIN_TIME:
            f()
            calls += 1
        samples.append(elapsed / calls)
    return statistics.median(samples)


def cycle(f, items, **kwargs):
    """A no-argument callable that calls f on the next item each time."""
    state = {"i": 0}

    def call():
        f(items[state["i"] % len(items)], **kwargs)
        state["i"] += 1

    return call
