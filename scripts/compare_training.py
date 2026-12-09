"""Compare training in ebm-rs (`ebm::train`) with interpret: accuracy and time.

Both libraries train on the same rows with their defaults (pairs included:
`interactions="3x"` for classifiers, `"5x"` for regressors; `--interactions 0`
for main effects only), on every core: interpret with `n_jobs=-1`, ebm-rs
with one thread per core (rayon's default).

- **Public datasets** (default): split 80/20; both train on the same 80% and
  are scored on the same 20%. Prints accuracy and training time.
- **Scaling** (`--scaling`): synthetic binary data of growing size (10
  continuous and 2 nominal features); prints training time only.

Times are wall-clock seconds of training alone, the median of `--repeat`
runs: `fit()` for interpret, which includes binning its DataFrame; for
ebm-rs, `EbmTrainer::fit` as timed by the `train_json` example, which
includes binning the columns but not reading the JSON dataset.

    .venv/bin/python scripts/compare_training.py [--bags N] [--interactions N|Nx]
        [--repeat N] [--only NAME ...]
    .venv/bin/python scripts/compare_training.py --scaling [--sizes 10000 100000 ...]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from interpret.glassbox import (
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
)
from sklearn import datasets
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split

from ebm_rs import Ebm

ROOT = Path(__file__).resolve().parent.parent
CARGO = shutil.which("cargo") or "cargo"
BUILD = [CARGO, "build", "--quiet", "--release", "--features", "train", "--example", "train_json"]
TARGET_DIR = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
EXE = TARGET_DIR / "release" / "examples" / "train_json"

DATASETS = ["breast_cancer", "wine", "diabetes", "california", "adult"]


def load(name: str) -> tuple[pd.DataFrame, pd.Series, str]:
    if name == "breast_cancer":
        d = datasets.load_breast_cancer(as_frame=True)
        return d.data, d.target, "classification"
    if name == "wine":
        d = datasets.load_wine(as_frame=True)
        return d.data, d.target, "classification"
    if name == "diabetes":
        d = datasets.load_diabetes(as_frame=True)
        return d.data, d.target, "regression"
    if name == "california":
        d = datasets.fetch_california_housing(as_frame=True)
        return d.data, d.target, "regression"
    if name == "adult":
        d = datasets.fetch_openml("adult", version=2, as_frame=True)
        return d.data, (d.target == ">50K").astype(int), "classification"
    raise ValueError(name)


def synthetic(n: int, seed: int = 0) -> tuple[pd.DataFrame, pd.Series, str]:
    """Binary data with additive effects, 10 continuous and 2 nominal features."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(10)})
    X.loc[rng.random(n) < 0.05, "x0"] = np.nan
    X["c0"] = rng.choice([f"cat{i}" for i in range(8)], size=n)
    X["c1"] = rng.choice([f"level{i}" for i in range(40)], size=n)
    logit = (
        np.sin(X["x1"] * 2)
        + 0.5 * X["x2"] ** 2
        - X["x3"]
        + np.where(X["x0"].isna(), 1.0, np.tanh(X["x0"].fillna(0)))
        + X["c0"].str[3:].astype(int) * 0.2
        - 1.0
    )
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, pd.Series(y), "classification"


def column_values(s: pd.Series) -> list:
    if pd.api.types.is_numeric_dtype(s):
        return [None if pd.isna(v) else float(v) for v in s]
    return [None if pd.isna(v) else str(v) for v in s]


def markdown(rows: list[dict]) -> str:
    """A Markdown table, numbers aligned right."""
    keys = list(rows[0])
    right = [all(isinstance(r[k], (int, float)) for r in rows) for k in keys]
    lines = ["| " + " | ".join(keys) + " |"]
    lines.append("|" + "|".join("---:" if r else "---" for r in right) + "|")
    lines.extend("| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows)
    return "\n".join(lines)


def interpret_interactions(pairs: str) -> int | str:
    return pairs if pairs.endswith("x") else int(pairs)


class Settings(NamedTuple):
    bags: int | None
    interactions: str | None
    repeat: int


def train_interpret(X, y, task: str, settings: Settings):
    bags, pairs, repeat = settings
    kwargs = {"n_jobs": -1}
    if bags is not None:
        kwargs["outer_bags"] = bags
    if pairs is not None:
        kwargs["interactions"] = interpret_interactions(pairs)
    cls = ExplainableBoostingRegressor if task == "regression" else ExplainableBoostingClassifier
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        model = cls(**kwargs).fit(X, y)
        times.append(time.perf_counter() - start)
    return model, statistics.median(times)


def train_rust(X, y, task: str, settings: Settings):
    bags, pairs, repeat = settings
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data.json"
        model = Path(tmp) / "model.json"
        target = [float(v) for v in y] if task == "regression" else [int(v) for v in y]
        doc = {
            "task": task,
            "features": [{"name": c, "values": column_values(X[c])} for c in X.columns],
            "target": target,
        }
        data.write_text(json.dumps(doc))
        cmd = [str(EXE), str(data), str(model)]
        cmd.append(str(bags or 14))
        if pairs is not None:
            cmd.append(pairs)
        times = []
        for _ in range(repeat):
            run = subprocess.run(cmd, check=True, capture_output=True, text=True)  # noqa: S603
            match = re.search(r"trained in ([0-9.]+) s", run.stderr)
            assert match, run.stderr
            times.append(float(match.group(1)))
        return Ebm.load(str(model)), statistics.median(times)


def metrics(task: str, y: np.ndarray, out: np.ndarray) -> dict[str, float]:
    if task == "regression":
        return {"rmse": float(np.sqrt(mean_squared_error(y, out)))}
    result = {
        "logloss": float(log_loss(y, out, labels=np.unique(y))),
        "accuracy": float(accuracy_score(y, out.argmax(axis=1))),
    }
    if out.shape[1] == 2:
        result["auc"] = float(roc_auc_score(y, out[:, 1]))
    return result


def speedup(ref_time: float, rust_time: float) -> str:
    ratio = ref_time / rust_time
    return f"{ratio:.1f}x faster" if ratio >= 1 else f"{1 / ratio:.1f}x slower"


def compare_datasets(names: list[str], settings: Settings) -> None:
    accuracy_rows, time_rows = [], []
    for name in names:
        X, y, task = load(name)
        stratify = y if task == "classification" else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=0, stratify=stratify
        )
        ref, ref_time = train_interpret(X_train, y_train, task, settings)
        rust, rust_time = train_rust(X_train, y_train, task, settings)
        if task == "regression":
            ref_out, rust_out = ref.predict(X_test), rust.predict(X_test)
        else:
            ref_out, rust_out = ref.predict_proba(X_test), rust.predict_proba(X_test)
        m_ref = metrics(task, np.asarray(y_test), np.asarray(ref_out))
        m_rust = metrics(task, np.asarray(y_test), np.asarray(rust_out))
        label = f"{name} ({len(X_train)} rows, {X.shape[1]} features)"
        accuracy_rows.extend(
            {
                "dataset": label,
                "metric": key,
                "interpret": round(m_ref[key], 4),
                "ebm-rs": round(m_rust[key], 4),
            }
            for key in m_ref
        )
        time_rows.append(
            {
                "dataset": label,
                "interpret (s)": round(ref_time, 2),
                "ebm-rs (s)": round(rust_time, 2),
                "ebm-rs vs interpret": speedup(ref_time, rust_time),
            }
        )
        print(f"{label}: interpret {ref_time:.2f} s, ebm-rs {rust_time:.2f} s", flush=True)
    print("\n### Accuracy (test set)\n")
    print(markdown(accuracy_rows))
    print("\n### Training time\n")
    print(markdown(time_rows))


def compare_scaling(sizes: list[int], settings: Settings) -> None:
    rows = []
    for n in sizes:
        X, y, task = synthetic(n)
        _, ref_time = train_interpret(X, y, task, settings)
        _, rust_time = train_rust(X, y, task, settings)
        rows.append(
            {
                "rows": f"{n:,}",
                "interpret (s)": round(ref_time, 2),
                "ebm-rs (s)": round(rust_time, 2),
                "ebm-rs vs interpret": speedup(ref_time, rust_time),
            }
        )
        print(f"{n} rows: interpret {ref_time:.2f} s, ebm-rs {rust_time:.2f} s", flush=True)
    print("\n### Training time by number of rows (12 features, binary)\n")
    print(markdown(rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bags", type=int, default=None, help="outer bags (default 14)")
    parser.add_argument(
        "--interactions", default=None, help="pairs: N or Nx (default: each library's)"
    )
    parser.add_argument("--repeat", type=int, default=1, help="runs per timing (median)")
    parser.add_argument("--only", nargs="*", default=DATASETS)
    parser.add_argument("--scaling", action="store_true", help="time synthetic data instead")
    parser.add_argument("--sizes", nargs="*", type=int, default=[10_000, 30_000, 100_000])
    args = parser.parse_args()

    # Build once, so no timing includes compiling.
    subprocess.run(BUILD, check=True, cwd=ROOT)  # noqa: S603
    pairs = args.interactions or "defaults (3x / 5x)"
    print(
        f"{os.cpu_count()} cores; outer bags: {args.bags or 14}; interactions: {pairs}; "
        f"repeat: {args.repeat}\n"
    )
    settings = Settings(args.bags, args.interactions, args.repeat)
    if args.scaling:
        compare_scaling(args.sizes, settings)
    else:
        compare_datasets(args.only, settings)


if __name__ == "__main__":
    main()
