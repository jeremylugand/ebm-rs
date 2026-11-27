"""Train reference EBMs with interpret and record their outputs.

Writes, for each model, into tests/fixtures/:
  <name>.model.json   the model, exported with ebm.to_json()
  <name>.cases.json   input rows plus interpret's outputs for them

The Rust tests (tests/parity.rs) load both and check that the crate gives
the same answers. Re-run after upgrading interpret:

    uv venv && uv pip install -r scripts/requirements.txt
    .venv/bin/python scripts/make_fixtures.py
"""

import json
import math
from pathlib import Path

import interpret
import numpy as np
import pandas as pd
from interpret.glassbox import (
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
)
from sklearn.datasets import load_breast_cancer

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
SEED = 7
N_SAMPLE_ROWS = 150


def synthetic(n, rng):
    X = pd.DataFrame(
        {
            "age": rng.normal(45, 12, n).round(1),
            "color": rng.choice(["red", "green", "blue", "violet"], n),
            "visits": rng.poisson(3, n).astype(float),
            "code": rng.choice([10, 20, 30], n),  # numeric, but nominal
            "size": rng.choice(["S", "M", "L"], n),  # ordinal
        }
    )
    X.loc[rng.random(n) < 0.08, "age"] = np.nan
    X.loc[rng.random(n) < 0.05, "color"] = None
    signal = (
        (X["age"].fillna(45) - 45) / 12
        + (X["color"] == "red") * 1.0
        - (X["visits"] > 4) * 0.8
        + (X["code"] == 20) * 0.5
        + ((X["age"].fillna(45) > 50) & (X["color"] == "blue")) * 1.2
    )
    return X, signal.to_numpy()


FEATURE_TYPES = ["continuous", "nominal", "continuous", "nominal", ["S", "M", "L"]]


def edge_rows(model, X):
    """Rows that probe binning edge cases, built from a typical row."""
    base = X.iloc[0].tolist()
    rows = []
    for fi, (ftype, levels) in enumerate(zip(model.feature_types_in_, model.bins_)):
        probes = []
        if ftype == "continuous":
            for cuts in levels:
                for c in list(cuts[:3]) + list(cuts[-2:]):
                    probes += [c, np.nextafter(c, -np.inf), np.nextafter(c, np.inf)]
            probes += [-np.inf, np.inf, np.nan, "not a number", " 1.5 ", "-1e300", 1e300]
        else:
            cats = list(levels[0].keys())
            probes += cats + [None, "__never_seen__", ""]
            if all(c.lstrip("-").isdigit() for c in cats):
                probes += [float(cats[0]), int(cats[-1]), 12345.0]
        for p in probes:
            row = list(base)
            row[fi] = p
            rows.append(row)
    rows.append([None] * len(base))
    return rows


def encode(v):
    """Python input value -> JSON (null = missing, {"float": ...} = inf)."""
    if v is None:
        return None
    if isinstance(v, str):
        return v
    v = float(v)
    if math.isnan(v):
        return None
    if math.isinf(v):
        return {"float": "+inf" if v > 0 else "-inf"}
    return v


def write_fixture(name, model, X):
    sample = X.sample(min(N_SAMPLE_ROWS, len(X)), random_state=SEED)
    rows = [list(r) for r in sample.itertuples(index=False)] + edge_rows(model, X)
    Xt = pd.DataFrame(rows, columns=X.columns, dtype=object)

    contributions = np.asarray(model.eval_terms(Xt))
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(Xt))
    else:
        # Regressors have no decision_function; this is how interpret builds
        # the raw score before applying the inverse link in predict().
        scores = model.intercept_ + contributions.sum(axis=1)

    cases = {
        "interpret_version": interpret.__version__,
        "columns": list(X.columns),
        "rows": [[encode(v) for v in r] for r in rows],
        "decision_function": scores.tolist(),
        "contributions": contributions.tolist(),
        "predict": [
            p.item() if hasattr(p, "item") else p for p in model.predict(Xt)
        ],
    }
    if hasattr(model, "predict_proba"):
        cases["predict_proba"] = model.predict_proba(Xt).tolist()

    model.to_json(OUT / f"{name}.model.json", detail="minimal")
    with open(OUT / f"{name}.cases.json", "w") as f:
        json.dump(cases, f)
    print(f"{name}: {len(rows)} rows, {len(model.term_features_)} terms")


def train_models(only=None):
    """Yield (name, fitted model, training X) for each reference model.

    The models are deterministic (fixed seeds). `only` restricts which ones
    are fitted; the random draws still happen in the same order, so a model
    comes out identical whether or not the others are fitted.
    """
    want = lambda name: only is None or name in only
    rng = np.random.default_rng(SEED)
    common = dict(random_state=SEED, outer_bags=4, max_bins=128)

    X, s = synthetic(2000, rng)

    y = (s + rng.normal(0, 0.5, len(s)) > 0.3).astype(int)
    if want("binary"):
        m = ExplainableBoostingClassifier(
            feature_types=FEATURE_TYPES, interactions=4, **common
        )
        yield "binary", m.fit(X, y), X

    y = np.where(s < -0.3, "low", np.where(s < 0.6, "mid", "high"))
    if want("multiclass"):
        m = ExplainableBoostingClassifier(
            feature_types=FEATURE_TYPES, interactions=3, **common
        )
        yield "multiclass", m.fit(X, y), X

    y = 3.0 * s + rng.normal(0, 0.3, len(s))
    if want("regression"):
        m = ExplainableBoostingRegressor(
            feature_types=FEATURE_TYPES, interactions=4, **common
        )
        yield "regression", m.fit(X, y), X

    y = rng.poisson(np.exp(0.5 * s))
    if want("poisson"):
        m = ExplainableBoostingRegressor(
            feature_types=FEATURE_TYPES,
            objective="poisson_deviance",
            interactions=2,
            **common,
        )
        yield "poisson", m.fit(X, y), X

    if want("breast_cancer"):
        bc = load_breast_cancer(as_frame=True)
        m = ExplainableBoostingClassifier(random_state=SEED, interactions=10)
        yield "breast_cancer", m.fit(bc.data, bc.target), bc.data


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, model, X in train_models():
        write_fixture(name, model, X)


if __name__ == "__main__":
    main()
