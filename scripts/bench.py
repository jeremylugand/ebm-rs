"""Inference benchmark for interpret, mirroring examples/bench.rs.

    .venv/bin/python scripts/bench.py

Retrains the reference models (deterministic; checked against the fixtures
so we know they are the same models the Rust crate loads) and times
predict_proba on the same rows. Prints one JSON object per measurement.
"""

import json
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import MODELS, N_SAMPLE_ROWS, cycle, sample_frame, time_per_call

from make_fixtures import train_models

BATCH_SIZES = [1_000, 100_000]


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
        X, cases = sample_frame(name, X_train)
        want = np.asarray(cases["predict_proba"][:N_SAMPLE_ROWS])
        assert np.allclose(model.predict_proba(X), want, rtol=0, atol=1e-12), name

        # Single row, as a 1-row DataFrame (the usual way to call it).
        singles = [X.iloc[[i]] for i in range(len(X))]
        secs = time_per_call(cycle(model.predict_proba, singles))
        report(name, "single", 1, secs, "DataFrame")

        # Single row, as a 1-row numpy array (less pandas overhead).
        arrays = [np.asarray(s, dtype=object) for s in singles]
        if all(dt.kind == "f" for dt in X.dtypes):
            arrays = [a.astype(np.float64) for a in arrays]
        secs = time_per_call(cycle(model.predict_proba, arrays))
        report(name, "single", 1, secs, "numpy")

        for n in BATCH_SIZES:
            batch = X.iloc[np.arange(n) % len(X)].reset_index(drop=True)
            secs = time_per_call(partial(model.predict_proba, batch))
            report(name, "batch", n, secs, "DataFrame")


if __name__ == "__main__":
    main()
