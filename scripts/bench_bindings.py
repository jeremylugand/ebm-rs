"""Benchmark the Python bindings against interpret, called from Python.

    .venv/bin/python scripts/bench_bindings.py

Needs the bindings installed in the venv (see python/README.md) plus polars.
Retrains the reference models (deterministic), checks that ebm-rs and
interpret agree on them, then times both on the same inputs. Prints one JSON
object per measurement.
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
import polars as pl

import ebm_rs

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


def report(model, mode, rows, impl, secs):
    print(
        json.dumps(
            {"impl": impl, "model": model, "mode": mode, "rows": rows, "seconds_per_call": secs}
        ),
        flush=True,
    )


def cycle(f, items):
    """A no-argument callable that calls f on the next item each time."""
    state = {"i": 0}

    def call():
        f(items[state["i"] % len(items)])
        state["i"] += 1

    return call


def main():
    warnings.filterwarnings("ignore")
    for name, ebm, X_train in train_models(only=MODELS):
        model = ebm_rs.Ebm.from_interpret(ebm)
        cases = json.loads((OUT / f"{name}.cases.json").read_text())
        rows = [[np.nan if v is None else v for v in r] for r in cases["rows"][:N_SAMPLE_ROWS]]
        X = pd.DataFrame(rows, columns=cases["columns"]).astype(
            X_train.dtypes.to_dict(), errors="ignore"
        )
        np.testing.assert_allclose(model.predict_proba(X), ebm.predict_proba(X), rtol=0, atol=1e-12)

        # ---- single rows ----
        singles = [X.iloc[[i]] for i in range(len(X))]
        report(
            name,
            "single",
            1,
            "interpret (1-row DataFrame)",
            time_per_call(cycle(ebm.predict_proba, singles)),
        )
        dicts = X.to_dict(orient="records")
        lists = [list(d.values()) for d in dicts]
        report(
            name,
            "single",
            1,
            "ebm-rs predict_proba_one(dict)",
            time_per_call(cycle(model.predict_proba_one, dicts)),
        )
        report(
            name,
            "single",
            1,
            "ebm-rs predict_proba_one(list)",
            time_per_call(cycle(model.predict_proba_one, lists)),
        )
        report(
            name,
            "single",
            1,
            "ebm-rs predict_proba(1-row DataFrame)",
            time_per_call(cycle(model.predict_proba, singles)),
        )

        # ---- batches ----
        for n in BATCH_SIZES:
            batch = X.iloc[np.arange(n) % len(X)].reset_index(drop=True)
            batch_pl = pl.from_pandas(batch)
            report(
                name,
                "batch",
                n,
                "interpret (DataFrame)",
                time_per_call(partial(ebm.predict_proba, batch)),
            )
            for parallel, label in [(False, "1 core"), (True, "all cores")]:
                report(
                    name,
                    "batch",
                    n,
                    f"ebm-rs pandas, {label}",
                    time_per_call(partial(model.predict_proba, batch, parallel=parallel)),
                )
                report(
                    name,
                    "batch",
                    n,
                    f"ebm-rs polars, {label}",
                    time_per_call(partial(model.predict_proba, batch_pl, parallel=parallel)),
                )
            if all(dt.kind == "f" for dt in batch.dtypes):
                arr = batch.to_numpy(dtype=np.float64)
                for parallel, label in [(False, "1 core"), (True, "all cores")]:
                    report(
                        name,
                        "batch",
                        n,
                        f"ebm-rs numpy, {label}",
                        time_per_call(partial(model.predict_proba, arr, parallel=parallel)),
                    )


if __name__ == "__main__":
    main()
