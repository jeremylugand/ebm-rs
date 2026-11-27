"""Inference benchmark for interpret, mirroring examples/bench.rs.

    .venv/bin/python scripts/bench.py

Retrains the reference models (deterministic; checked against the fixtures
so we know they are the same models the Rust crate loads) and times
predict_proba on the same rows. Prints one JSON object per measurement.
"""

import json
import statistics
import sys
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fixtures import OUT, train_models

MODELS = ["binary", "multiclass", "breast_cancer"]
N_SAMPLE_ROWS = 150
BATCH_SIZES = [1_000, 100_000]
REPEATS = 7
MIN_TIME = 0.3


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


def cycling(f, items):
    """A no-argument callable that calls f on the next item each time."""
    state = {"i": 0}

    def call():
        f(items[state["i"] % len(items)])
        state["i"] += 1

    return call


def report(model, mode, rows, secs, variant):
    print(
        json.dumps(
            {
                "impl": f"interpret ({variant})",
                "model": model,
                "mode": mode,
                "rows": rows,
                "seconds_per_call": secs,
            }
        ),
        flush=True,
    )


def main():
    warnings.filterwarnings("ignore")
    for name, model, X_train in train_models(only=MODELS):
        cases = json.loads((OUT / f"{name}.cases.json").read_text())
        rows = [[np.nan if v is None else v for v in r] for r in cases["rows"]]
        rows = rows[:N_SAMPLE_ROWS]

        # Same dtypes as training, as a production caller would pass.
        X = pd.DataFrame(rows, columns=cases["columns"]).astype(
            X_train.dtypes.to_dict(), errors="ignore"
        )
        want = np.asarray(cases["predict_proba"][:N_SAMPLE_ROWS])
        assert np.allclose(model.predict_proba(X), want, rtol=0, atol=1e-12), name

        # Single row, as a 1-row DataFrame (the usual way to call it).
        singles = [X.iloc[[i]] for i in range(len(X))]
        secs = time_per_call(cycling(model.predict_proba, singles))
        report(name, "single", 1, secs, "DataFrame")

        # Single row, as a 1-row numpy array (less pandas overhead).
        arrays = [np.asarray(s, dtype=object) for s in singles]
        if all(dt.kind == "f" for dt in X.dtypes):
            arrays = [a.astype(np.float64) for a in arrays]
        secs = time_per_call(cycling(model.predict_proba, arrays))
        report(name, "single", 1, secs, "numpy")

        for n in BATCH_SIZES:
            batch = X.iloc[np.arange(n) % len(X)].reset_index(drop=True)
            secs = time_per_call(partial(model.predict_proba, batch))
            report(name, "batch", n, secs, "DataFrame")


if __name__ == "__main__":
    main()
