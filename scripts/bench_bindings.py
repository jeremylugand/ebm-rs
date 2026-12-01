"""Benchmark the Python bindings against interpret, both called from Python.

    .venv/bin/python scripts/bench_bindings.py

Needs the bindings installed in the venv (see python/README.md) plus polars.
Retrains the reference models (deterministic), then times both libraries on the
same inputs. Every comparison hands the *same Python object* to both: a pandas
DataFrame, a list of rows, a dict of lists or a numpy array, each checked to give
the same probabilities before it is timed. Batches of 100,000 rows also record
the cores each call keeps busy (CPU time over wall time).

Inputs interpret doesn't take (polars) and ebm-rs's single-row methods are timed
too, as ebm-rs only ("vs" is then null): they show what changing the input type
gains, not a like-for-like comparison.

Prints one JSON object per measurement.
"""

import json
import resource
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

import ebm_rs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fixtures import OUT, train_models

MODELS = ["binary", "multiclass", "breast_cancer"]
N_SAMPLE_ROWS = 150
SIZES = [1, 1_000, 100_000]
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


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def cores_used(f, calls=3):
    """CPU time over wall time across a few calls: 1.0 means one busy core."""
    f()
    cpu, start = cpu_seconds(), time.perf_counter()
    for _ in range(calls):
        f()
    return (cpu_seconds() - cpu) / (time.perf_counter() - start)


def formats(df, numeric):
    """The same rows in each input type that both libraries take."""
    out = {
        "pandas": df,
        "list of rows": df.to_numpy(dtype=object).tolist(),
        "dict of lists": {c: df[c].tolist() for c in df.columns},
    }
    if numeric:
        out["numpy float64"] = df.to_numpy(dtype=np.float64)
    else:
        out["numpy object"] = df.to_numpy(dtype=object)
    return out


def cycle(f, items, **kwargs):
    """A no-argument callable that calls f on the next item each time."""
    state = {"i": 0}

    def call():
        f(items[state["i"] % len(items)], **kwargs)
        state["i"] += 1

    return call


def report(model, rows, input_type, impl, f, interpret_secs=None):
    secs = time_per_call(f)
    record = {
        "model": model,
        "rows": rows,
        "input": input_type,
        "impl": impl,
        "seconds_per_call": secs,
        "vs_interpret": None if interpret_secs is None else interpret_secs / secs,
    }
    if rows >= 100_000:
        record["cores_used"] = cores_used(f)
    print(json.dumps(record), flush=True)
    return secs


def main():
    warnings.filterwarnings("ignore")
    for name, ebm, X_train in train_models(only=MODELS):
        model = ebm_rs.Ebm.from_interpret(ebm)
        cases = json.loads((OUT / f"{name}.cases.json").read_text())
        rows = [[np.nan if v is None else v for v in r] for r in cases["rows"][:N_SAMPLE_ROWS]]
        X = pd.DataFrame(rows, columns=cases["columns"]).astype(
            X_train.dtypes.to_dict(), errors="ignore"
        )
        numeric = all(dt.kind == "f" for dt in X.dtypes)

        for n in SIZES:
            if n == 1:  # cycle through 150 different single rows
                frames = [X.iloc[[i]].reset_index(drop=True) for i in range(len(X))]
            else:
                frames = [X.iloc[np.arange(n) % len(X)].reset_index(drop=True)]
            per_frame = [formats(f, numeric) for f in frames]

            # Like for like: the same object to both.
            for input_type in per_frame[0]:
                inputs = [p[input_type] for p in per_frame]
                np.testing.assert_allclose(
                    model.predict_proba(inputs[0]), ebm.predict_proba(inputs[0]), rtol=0, atol=1e-12
                )
                ref = report(name, n, input_type, "interpret", cycle(ebm.predict_proba, inputs))
                report(
                    name,
                    n,
                    input_type,
                    "ebm-rs, 1 core",
                    cycle(model.predict_proba, inputs, parallel=False),
                    ref,
                )
                if n > 1:
                    report(
                        name,
                        n,
                        input_type,
                        "ebm-rs, all cores",
                        cycle(model.predict_proba, inputs, parallel=True),
                        ref,
                    )

            # ebm-rs only: inputs interpret doesn't take.
            if n == 1:
                lists = [r for p in per_frame for r in p["list of rows"]]
                dicts = [dict(zip(X.columns, r, strict=True)) for r in lists]
                report(
                    name,
                    1,
                    "list",
                    "ebm-rs predict_proba_one",
                    cycle(model.predict_proba_one, lists),
                )
                report(
                    name,
                    1,
                    "dict",
                    "ebm-rs predict_proba_one",
                    cycle(model.predict_proba_one, dicts),
                )
            else:
                batch_pl = [pl.from_pandas(f) for f in frames]
                for parallel, label in [(False, "1 core"), (True, "all cores")]:
                    report(
                        name,
                        n,
                        "polars",
                        f"ebm-rs, {label}",
                        cycle(model.predict_proba, batch_pl, parallel=parallel),
                    )


if __name__ == "__main__":
    main()
