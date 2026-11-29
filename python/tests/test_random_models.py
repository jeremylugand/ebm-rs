"""Randomized comparison against interpret.

Hypothesis draws a model specification (task, feature types, binning,
interactions, class labels, ...), interpret trains it on random data, and
ebm-rs must reproduce interpret's outputs on training rows, fresh rows and
binning edge cases: NaN, infinities, values on and next to cut points, unseen
categories, numbers written as text, and so on.

Each run tries `max_examples` models (see the profiles below). A failure prints
the smallest specification Hypothesis could find that still fails, plus a
`@reproduce_failure` line that replays it exactly.

    pytest python/tests/test_random_models.py                              # 200 models
    HYPOTHESIS_PROFILE=thorough pytest python/tests/test_random_models.py  # 10,000
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

pytest.importorskip("interpret")
pytest.importorskip("hypothesis")

import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from interpret.glassbox import (
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
)

import ebm_rs

TOL = 1e-12

# interpret warns about visualisation limits and its beta JSON format.
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

# "quick" runs on every push and pull request. It is derandomized, so a given
# commit always tries the same models and a failure there comes from the change.
# "thorough" runs weekly with fresh random models, to explore further.
settings.register_profile(
    "quick",
    max_examples=200,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "thorough",
    max_examples=10_000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))

# How a feature's training values are generated, and the type interpret is told.
# `None` lets interpret detect the type itself.
FEATURE_KINDS: dict[str, Any] = {
    "float": "continuous",  # continuous values, many distinct
    "int": "continuous",  # a handful of integer values
    "auto_int": None,  # integers; interpret decides continuous or nominal
    "text": "nominal",
    "int_codes": "nominal",  # numbers used as category codes
    "big_int_codes": "nominal",  # Python ints of 10^16 and more, up to 2^64 - 1
    "ordinal": ["lo", "mid", "hi", "top"],
}


@dataclass
class Spec:
    seed: int
    task: str  # "binary", "multiclass", "regression" or "poisson"
    n_classes: int
    label_type: str  # "int", "str", "float" or "bool"
    kinds: list[str]
    missing: list[float]  # fraction of missing training values per feature
    n_rows: int
    max_bins: int
    max_interaction_bins: int
    interactions: int
    triple: bool  # add a 3-feature term when there are 3+ features
    outer_bags: int
    max_rounds: int


@st.composite
def specs(draw: st.DrawFn) -> Spec:
    n_features = draw(st.integers(1, 5))
    task = draw(st.sampled_from(["binary", "multiclass", "regression", "poisson"]))
    label_types = ["int", "str", "float", "bool"] if task == "binary" else ["int", "str", "float"]
    return Spec(
        seed=draw(st.integers(0, 2**32 - 1)),
        task=task,
        n_classes=draw(st.integers(3, 5)) if task == "multiclass" else 2,
        label_type=draw(st.sampled_from(label_types)),
        kinds=draw(
            st.lists(
                st.sampled_from(sorted(FEATURE_KINDS)), min_size=n_features, max_size=n_features
            )
        ),
        missing=draw(
            st.lists(st.sampled_from([0.0, 0.05, 0.3]), min_size=n_features, max_size=n_features)
        ),
        n_rows=draw(st.integers(40, 400)),
        max_bins=draw(st.sampled_from([3, 8, 32, 256])),
        max_interaction_bins=draw(st.sampled_from([3, 8, 32])),
        interactions=draw(st.integers(0, 3)) if n_features > 1 else 0,
        triple=draw(st.booleans()),
        outer_bags=draw(st.integers(1, 3)),
        max_rounds=draw(st.sampled_from([10, 50, 200])),
    )


def column(kind: str, n: int, rng: np.random.Generator) -> list[Any]:
    if kind == "float":
        return list(rng.normal(0, rng.choice([1e-3, 1.0, 1e4]), n))
    if kind in ("int", "auto_int"):
        return list(rng.integers(-3, 4, n).astype(float))
    if kind == "text":
        return list(rng.choice(["a", "b", "c", "dd", "e e", "Ω"], n))
    if kind == "big_int_codes":
        codes = [2**53 + 1, 10**16, 10**17 + 3, 2**62, -(10**18), 2**63 + 11, 2**64 - 1, 5]
        return [codes[i] for i in rng.integers(0, len(codes), n)]
    if kind == "int_codes":
        return list(rng.choice([1, 2, 10, 20, 300], n).astype(float))
    if kind == "ordinal":
        return list(rng.choice(FEATURE_KINDS["ordinal"], n))
    raise AssertionError(kind)


def labels(spec: Spec, signal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if spec.task == "regression":
        return signal * 3 + rng.normal(0, 0.5, len(signal))
    if spec.task == "poisson":
        counts: np.ndarray = rng.poisson(np.exp(np.clip(signal, -3, 3)))
        return counts.astype(float)
    # Classes by quantile of a noisy signal, so every class appears.
    noisy = signal + rng.normal(0, 0.5, len(signal))
    edges = np.quantile(noisy, np.linspace(0, 1, spec.n_classes + 1)[1:-1])
    k = np.searchsorted(edges, noisy)
    names = {
        "int": [3 * i - 2 for i in range(spec.n_classes)],
        "str": [f"class {i}" for i in range(spec.n_classes)],
        "float": [0.5 + i for i in range(spec.n_classes)],
        "bool": [False, True],
    }[spec.label_type]
    return np.asarray(names, dtype=object)[k]


def train(spec: Spec) -> tuple[Any, pd.DataFrame]:
    rng = np.random.default_rng(spec.seed)
    names = [f"f{i}" for i in range(len(spec.kinds))]
    X = pd.DataFrame(
        {
            name: column(kind, spec.n_rows, rng)
            for name, kind in zip(names, spec.kinds, strict=True)
        },
        dtype=object,
    )
    signal = np.zeros(spec.n_rows)
    for name in names:
        codes = pd.factorize(X[name])[0]
        signal += rng.normal(0, 1, codes.max() + 1)[codes]
    for name, frac in zip(names, spec.missing, strict=True):
        X.loc[rng.random(spec.n_rows) < frac, name] = None
    y = labels(spec, signal, rng)

    interactions: int | list[tuple[int, ...]] = spec.interactions
    if spec.triple and len(names) >= 3:
        interactions = [(0, 1, 2), (0, 1)]
    common: dict[str, Any] = {
        "feature_types": [FEATURE_KINDS[k] for k in spec.kinds],
        "max_bins": spec.max_bins,
        "max_interaction_bins": spec.max_interaction_bins,
        "interactions": interactions,
        "outer_bags": spec.outer_bags,
        "max_rounds": spec.max_rounds,
        "random_state": spec.seed % 2**31,
        "n_jobs": 1,
    }
    if spec.task in ("binary", "multiclass"):
        model = ExplainableBoostingClassifier(**common)
        return model.fit(X, list(y)), X
    if spec.task == "poisson":
        common["objective"] = "poisson_deviance"
    return ExplainableBoostingRegressor(**common).fit(X, y), X


def probe_rows(model: Any, X: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Training rows, plus one row per edge-case value of each feature."""
    base = X.iloc[0].tolist()
    rows = X.sample(min(50, len(X)), random_state=0).to_numpy().tolist()
    for fi, (ftype, levels) in enumerate(zip(model.feature_types_in_, model.bins_, strict=True)):
        probes: list[Any] = []
        if ftype == "continuous":
            for cuts in levels:
                for c in cuts:
                    probes += [c, np.nextafter(c, -np.inf), np.nextafter(c, np.inf)]
            probes += [-np.inf, np.inf, np.nan, None, 0.0, -0.0, 1e300, -1e300]
            probes += ["not a number", "", " 1.5 ", "1e3", "inf", "-inf", "nan"]
            probes += rng.normal(0, 1e3, 5).tolist()
        else:
            cats = list(levels[0].keys())
            probes += [*cats, None, np.nan, "__never_seen__", "", " "]
            for c in cats:
                try:
                    x = float(c)
                except ValueError:
                    continue
                probes += [x, f"{x:.1f}", -x, x + 0.5]
                if x.is_integer():
                    probes.append(int(x))
                if c.lstrip("-").isdigit():
                    probes += [int(c), int(c) + 1, np.int64(int(c)) if abs(int(c)) < 2**63 else 0]
        for p in probes:
            row = list(base)
            row[fi] = p
            rows.append(row)
    rows.append([None] * len(base))
    out: pd.DataFrame = pd.DataFrame(rows, columns=X.columns, dtype=object)
    return out


def close(actual: Any, desired: Any, what: str, spec: Spec) -> None:
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(desired, dtype=float),
        rtol=TOL,
        atol=TOL,
        err_msg=f"{what} differs for {spec}",
    )


@given(specs())
def test_random_models_match_interpret(spec: Spec) -> None:
    ref, X = train(spec)
    rng = np.random.default_rng(spec.seed + 1)
    Xt = probe_rows(ref, X, rng)
    m = ebm_rs.Ebm.from_interpret(ref)

    contributions = np.asarray(ref.eval_terms(Xt))
    close(m.explain(Xt), contributions, "explain", spec)
    if spec.task in ("binary", "multiclass"):
        want = np.asarray(ref.decision_function(Xt))
        close(m.predict_proba(Xt), ref.predict_proba(Xt), "predict_proba", spec)
        assert list(m.predict(Xt)) == list(ref.predict(Xt)), f"predict differs for {spec}"
    else:
        want = ref.intercept_ + contributions.sum(axis=1)
        close(m.predict(Xt), ref.predict(Xt), "predict", spec)
    got = m.decision_function(Xt)
    close(got, want, "decision_function", spec)
    check_input_types(m, ref, Xt, want, spec)

    # Single-threaded batches give bit-identical results.
    np.testing.assert_array_equal(m.decision_function(Xt, parallel=False), got)
    # Single rows match batches.
    for i in range(0, len(Xt), max(1, len(Xt) // 20)):
        close(m.decision_function_one(Xt.iloc[i].tolist()), want[i], f"row {i}", spec)


def scores(ref: Any, X: Any) -> np.ndarray:
    """interpret's raw scores (regressors have no decision_function)."""
    if hasattr(ref, "decision_function"):
        return np.asarray(ref.decision_function(X))
    return np.asarray(ref.intercept_ + np.asarray(ref.eval_terms(X)).sum(axis=1))


def check_input_types(m: Any, ref: Any, Xt: pd.DataFrame, want: np.ndarray, spec: Spec) -> None:
    """The same data through every input type gives interpret's scores.

    Python objects (lists, dicts, object arrays) are compared with interpret on an
    object DataFrame. A single None anywhere makes numpy keep a whole list as
    objects, which would hide numpy's own conversions, so lists are also scored
    without the rows that have missing values, and as one-row batches."""
    rows = Xt.to_numpy().tolist()
    columns = list(Xt.columns)

    def as_dict(rs: list[list[Any]]) -> dict[str, list[Any]]:
        return {c: [r[j] for r in rs] for j, c in enumerate(columns)}

    close(m.decision_function(rows), want, "list of rows", spec)
    close(m.decision_function(as_dict(rows)), want, "dict of lists", spec)
    obj = np.empty((len(rows), len(columns)), dtype=object)
    obj[:] = rows
    close(m.decision_function(obj), want, "object array", spec)

    complete = [i for i, r in enumerate(rows) if not any(v is None for v in r)]
    if complete:
        sub = [rows[i] for i in complete]
        close(m.decision_function(sub), want[complete], "list of complete rows", spec)
        close(m.decision_function(as_dict(sub)), want[complete], "dict of complete rows", spec)
    for i in range(0, len(rows), max(1, len(rows) // 25)):
        close(m.decision_function([rows[i]]), want[i : i + 1], f"one-row list {i}", spec)
        close(m.decision_function(as_dict([rows[i]])), want[i : i + 1], f"one-row dict {i}", spec)

    # Typed columns: compared with interpret on the same typed frame.
    typed = Xt.infer_objects()
    if all(dt.kind == "O" for dt in typed.dtypes):
        return
    want_typed = scores(ref, typed)
    close(m.decision_function(typed), want_typed, "typed frame", spec)
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    for name, convert in [("polars", pl.from_pandas), ("arrow", pa.Table.from_pandas)]:
        frame = converted(convert, typed)
        if frame is not None:  # mixed object columns don't convert
            close(m.decision_function(frame), want_typed, name, spec)


def converted(convert: Any, frame: pd.DataFrame) -> Any:
    """`convert(frame)`, or None if the frame doesn't convert."""
    try:
        return convert(frame)
    except (TypeError, ValueError, OverflowError, ImportError) as e:
        if "pyarrow" in str(e) and isinstance(e, ImportError):
            raise
        return None


def test_numbers_match_categories_like_interpret() -> None:
    """A number on a categorical feature matches the category interpret would spell
    it as: Python's str(), minus a trailing ".0" ("2", "1e+16", "inf", ...)."""
    names = ["inf", "-inf", "1e+16", "1e-05", "0.30000000000000004", "2", "1", "0", "-0"]
    names += ["1.50", "1e16", "10000000000000000", "a"]
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"c": rng.choice(names, 2000)})
    y = rng.integers(0, 2, 2000)
    ref = ExplainableBoostingClassifier(
        feature_types=["nominal"], interactions=0, max_rounds=200, outer_bags=1, n_jobs=1
    ).fit(X, y)
    m = ebm_rs.Ebm.from_interpret(ref)
    values: list[Any] = [np.inf, -np.inf, 1e16, 1e-5, 0.1 + 0.2, 2.0, 2, -0.0, 0.0, 1.5, 1e300]
    values += [True, False, np.nan, None, *names]
    Xt = pd.DataFrame({"c": values}, dtype=object)
    want = ref.eval_terms(Xt)[:, 0]
    np.testing.assert_array_equal(m.explain(Xt)[:, 0], want)
    assert len(set(want.tolist())) > 5  # the values really hit different bins


def nullable_array(values: list[Any], dtype: str) -> Any:
    """A pandas nullable integer array (``Int64``, ``UInt64``)."""
    return pd.array(values, dtype=dtype)  # type: ignore[call-overload]


def test_large_integer_codes_in_every_container() -> None:
    """Integer inputs match categories by their exact digits, as in interpret, however
    they arrive. As floats, codes of 10^16 and more are spelled differently."""
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    signed = [10**16, 10**17 + 1, 2**60, -(10**18), 12345678901234567, 1, 2]
    unsigned = [10**16, 2**63 + 11, 2**64 - 1, 1, 2]
    rng = np.random.default_rng(0)
    for codes in (signed, unsigned):
        X = pd.DataFrame({"c": [codes[i] for i in rng.integers(0, len(codes), 1500)]}, dtype=object)
        y = rng.integers(0, 2, len(X))
        ref = ExplainableBoostingClassifier(
            feature_types=["nominal"], interactions=0, max_rounds=100, outer_bags=1, n_jobs=1
        ).fit(X, y)
        m = ebm_rs.Ebm.from_interpret(ref)
        want = ref.eval_terms(pd.DataFrame({"c": codes}, dtype=object))[:, 0]
        assert np.count_nonzero(want) == len(codes)  # every code has its own bin
        dtype = np.int64 if codes is signed else np.uint64
        pl_dtype = pl.Int64 if codes is signed else pl.UInt64
        pa_type = pa.int64() if codes is signed else pa.uint64()
        nullable = "Int64" if codes is signed else "UInt64"
        containers: dict[str, Any] = {
            "object frame": pd.DataFrame({"c": codes}, dtype=object),
            "typed frame": pd.DataFrame({"c": np.array(codes, dtype)}),
            "nullable frame": pd.DataFrame({"c": nullable_array(codes, nullable)}),
            "numpy": np.array(codes, dtype).reshape(-1, 1),
            "list of rows": [[c] for c in codes],
            "dict of lists": {"c": codes},
            "category frame": pd.DataFrame(
                {"c": pd.Series(codes, dtype=object).astype("category")}
            ),
            "polars": pl.DataFrame({"c": pl.Series(codes, dtype=pl_dtype)}),
            "pyarrow": pa.table({"c": pa.array(codes, pa_type)}),
            "pyarrow dictionary": pa.table({"c": pa.array(codes, pa_type).dictionary_encode()}),
        }
        for name, Xt in containers.items():
            np.testing.assert_array_equal(m.explain(Xt)[:, 0], want, err_msg=name)
        for c, w in zip(codes, want, strict=True):
            assert m.explain_one([c])["c"] == w
            assert m.explain_one([np.array(c, dtype)[()]])["c"] == w

        # With missing values: nullable pandas, polars and Arrow columns.
        with_na = [*codes, None]
        want_na = ref.eval_terms(pd.DataFrame({"c": with_na}, dtype=object))[:, 0]
        for name, Xt in {
            "nullable frame": pd.DataFrame({"c": nullable_array(with_na, nullable)}),
            "polars": pl.DataFrame({"c": pl.Series(with_na, dtype=pl_dtype)}),
            "pyarrow": pa.table({"c": pa.array(with_na, pa_type)}),
        }.items():
            np.testing.assert_array_equal(
                m.explain(Xt)[:, 0], want_na, err_msg=f"{name} with nulls"
            )
