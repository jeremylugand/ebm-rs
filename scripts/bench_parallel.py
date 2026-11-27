"""Multi-core inference benchmark for interpret, mirroring the scaling runs
in examples/bench.rs.

    .venv/bin/python scripts/bench_parallel.py

Python threads can't run interpret's Python code in parallel (the GIL), so
this uses one worker process per core, the usual way to scale Python
inference (e.g. gunicorn workers). Each worker gets its own copy of the
model and its own rows *before* timing starts, and all workers start
together. Only scoring is timed, with no data transfer or process startup,
so these numbers are a best case for interpret.

Two measurements per worker count:
  scaling_single  every worker scores 1-row DataFrames in a loop; reported as
                  wall time per row overall (1 / combined rows per second)
  scaling_batch   a 100k-row batch split evenly across the workers; reported
                  as the time to score 100k rows at the combined throughput

Prints one JSON object per measurement, in the same format as the Rust bench.
"""

import json
import multiprocessing as mp
import pickle
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fixtures import OUT, train_models

MODELS = ["binary", "multiclass", "breast_cancer"]
N_SAMPLE_ROWS = 150
THREADS = [1, 2, 4, 6, 8, 10]
SCALING_BATCH = 100_000
REPEATS = 3
DURATION = 1.0  # seconds of scoring per worker per repeat


def sample_frame(name, X_train):
    """The benchmark rows as a DataFrame with the training dtypes."""
    cases = json.loads((OUT / f"{name}.cases.json").read_text())
    rows = [[np.nan if v is None else v for v in r] for r in cases["rows"]]
    X = pd.DataFrame(rows[:N_SAMPLE_ROWS], columns=cases["columns"])
    return X.astype(X_train.dtypes.to_dict(), errors="ignore"), cases


# ---- worker side ---------------------------------------------------------

_state = {}


def _init(payload, n_workers, barrier):
    warnings.filterwarnings("ignore")
    # Safe: the payload was pickled moments ago by our own parent process.
    models = pickle.loads(payload)  # noqa: S301
    _state["barrier"] = barrier
    _state["models"] = {}
    rows_each = SCALING_BATCH // n_workers
    for name, (model, X) in models.items():
        singles = [X.iloc[[i]] for i in range(len(X))]
        batch = X.iloc[np.arange(rows_each) % len(X)].reset_index(drop=True)
        _state["models"][name] = (model, singles, batch)


def _run(task):
    mode, name = task
    model, singles, batch = _state["models"][name]
    _state["barrier"].wait()  # all workers start together
    rows = 0
    start = time.perf_counter()
    if mode == "single":
        i = 0
        while time.perf_counter() - start < DURATION:
            model.predict_proba(singles[i % len(singles)])
            i += 1
        rows = i
    else:
        while time.perf_counter() - start < DURATION:
            model.predict_proba(batch)
            rows += len(batch)
    return rows / (time.perf_counter() - start)


# ---- driver --------------------------------------------------------------


def main():
    warnings.filterwarnings("ignore")
    models = {}
    for name, model, X_train in train_models(only=MODELS):
        X, cases = sample_frame(name, X_train)
        want = np.asarray(cases["predict_proba"][:N_SAMPLE_ROWS])
        assert np.allclose(model.predict_proba(X), want, rtol=0, atol=1e-12), name
        models[name] = (model, X)
    payload = pickle.dumps(models)

    ctx = mp.get_context("spawn")
    results = []
    for p in THREADS:
        barrier = ctx.Barrier(p)
        with ctx.Pool(p, initializer=_init, initargs=(payload, p, barrier)) as pool:
            for name in MODELS:
                for mode in ["single", "batch"]:
                    samples = []
                    for _ in range(REPEATS):
                        rates = pool.map(_run, [(mode, name)] * p, chunksize=1)
                        samples.append(sum(rates))
                    rate = statistics.median(samples)  # rows per second
                    if mode == "single":
                        rec = ("scaling_single", 1, 1 / rate)
                    else:
                        rec = ("scaling_batch", SCALING_BATCH, SCALING_BATCH / rate)
                    out = {
                        "impl": "interpret (processes)",
                        "model": name,
                        "mode": rec[0],
                        "rows": rec[1],
                        "threads": p,
                        "seconds_per_call": rec[2],
                    }
                    print(json.dumps(out), flush=True)
                    results.append(out)


if __name__ == "__main__":
    main()
