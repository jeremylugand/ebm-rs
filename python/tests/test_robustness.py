"""Robustness of the Python bindings.

- Arbitrary Python values, in every supported container, either score or raise
  an ordinary Python error (ValueError, TypeError, KeyError, OverflowError).
  A Rust panic would surface as ``pyo3_runtime.PanicException``, which derives
  from ``BaseException`` and would escape ``except Exception`` in a service.
- When they score, containers holding the same Python objects agree with each
  other and with scoring row by row.
- One model shared by many threads gives the same results as sequential use.
"""

from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("hypothesis")

import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import ebm_rs

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
ALLOWED = (ValueError, TypeError, KeyError, OverflowError)

settings.register_profile(
    "quick",
    max_examples=300,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "thorough",
    max_examples=20_000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))

# Binary model: age (continuous), color (nominal), visits (continuous),
# code (nominal over 10/20/30), size (ordinal S/M/L).
MODEL = ebm_rs.Ebm.load(FIXTURES / "binary.model.json")
MULTI = ebm_rs.Ebm.load(FIXTURES / "multiclass.model.json")
N = len(MODEL.feature_names)


class Weird:
    """An object with no numeric or string meaning."""


scalars = st.one_of(
    st.none(),
    st.floats(allow_nan=True, allow_infinity=True),
    st.integers(min_value=-(2**130), max_value=2**130),
    st.sampled_from([10**16, 2**63 + 11, 2**64 - 1, -(2**63), 10**16 + 0.0, np.uint64(2**64 - 1)]),
    st.booleans(),
    st.text(max_size=8),
    st.sampled_from(["red", "blue", "10", "20", "S", "L", " 1.5 ", "nan", "-inf", ""]),
    st.sampled_from([pd.NA, pd.NaT, np.nan, np.float32(2.5), np.int64(20), np.str_("M")]),
    st.binary(max_size=4),
    st.builds(Weird),
    st.just(1 + 2j),
)


def outcome(fn: Any) -> tuple[str, Any]:
    """("ok", result) or ("error", exception type); anything else fails the test."""
    try:
        return "ok", fn()
    except ALLOWED as e:
        return "error", type(e)
    except BaseException as e:
        pytest.fail(f"unexpected {type(e).__module__}.{type(e).__name__}: {e}")


def same(a: Any, b: Any) -> bool:
    return bool(np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True))


@given(st.lists(st.lists(scalars, min_size=N, max_size=N), min_size=1, max_size=12))
def test_arbitrary_values_never_panic(rows: list[list[Any]]) -> None:
    rows_out = [outcome(lambda r=r: MODEL.decision_function_one(r)) for r in rows]

    X_obj = np.empty((len(rows), N), dtype=object)
    X_obj[:] = rows
    df = pd.DataFrame(rows, columns=MODEL.feature_names, dtype=object)
    containers = {
        "rows": rows,
        "object array": X_obj,
        "object frame": df,
        "dict of lists": {c: df[c].tolist() for c in df.columns},
    }
    for name, X in containers.items():
        for parallel in (True, False):
            kind, got = outcome(lambda X=X, p=parallel: MODEL.decision_function(X, parallel=p))
            if kind == "error":
                # A batch fails only if some row fails on its own.
                assert any(k == "error" for k, _ in rows_out), f"{name}: {got}"
                continue
            assert got.shape == (len(rows),), name
            want = [v if k == "ok" else None for k, v in rows_out]
            assert all(w is not None for w in want), f"{name} scored a row that fails alone"
            assert same(got, want), f"{name} (parallel={parallel}) differs from row by row"

    # Every method, on the multiclass model too; only errors are checked here.
    for m in (MODEL, MULTI):
        for method in (m.predict, m.predict_proba, m.explain):
            outcome(lambda f=method: f(rows))
        outcome(lambda m=m: m.explain_one(rows[0]))
        outcome(lambda m=m: m.predict_one(rows[0]))


columns = st.one_of(
    st.lists(st.floats(), min_size=3, max_size=3).map(lambda v: pd.Series(v, dtype="float64")),
    st.lists(st.floats(width=32), min_size=3, max_size=3).map(
        lambda v: pd.Series(v, dtype="float32")
    ),
    st.lists(st.one_of(st.none(), st.integers(-(2**62), 2**62)), min_size=3, max_size=3).map(
        lambda v: pd.Series(v, dtype="Int64")
    ),
    st.lists(st.integers(0, 2**64 - 1), min_size=3, max_size=3).map(
        lambda v: pd.Series(np.array(v, dtype=np.uint64))
    ),
    st.lists(st.one_of(st.none(), st.integers(0, 2**64 - 1)), min_size=3, max_size=3).map(
        lambda v: pd.Series(v, dtype="UInt64")
    ),
    st.lists(st.booleans(), min_size=3, max_size=3).map(lambda v: pd.Series(v, dtype=bool)),
    st.lists(st.one_of(st.none(), st.text(max_size=4)), min_size=3, max_size=3).map(
        lambda v: pd.Series(v, dtype="string")
    ),
    st.lists(st.one_of(st.none(), st.text(max_size=4)), min_size=3, max_size=3).map(
        lambda v: pd.Series(v, dtype="category")
    ),
    st.lists(st.integers(-5, 40), min_size=3, max_size=3).map(
        lambda v: pd.Series(v).astype("category")
    ),
    st.lists(st.datetimes(), min_size=3, max_size=3).map(pd.Series),
)


@given(st.lists(columns, min_size=N, max_size=N))
def test_typed_frames_never_panic(cols: list[Any]) -> None:
    df = pd.DataFrame(dict(zip(MODEL.feature_names, cols, strict=True)))
    kind, got = outcome(lambda: MODEL.decision_function(df))
    if kind == "ok":
        assert got.shape == (3,)
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    try:
        frame = pl.from_pandas(df)
    except Exception:
        return
    for X in (frame, frame.to_arrow()):
        kind, got_arrow = outcome(lambda X=X: MODEL.decision_function(X))
        if kind == "ok":
            assert got_arrow.shape == (3,)
    assert pa is not None


def test_concurrent_use_matches_sequential() -> None:
    """Many threads score with one shared model; the GIL is released while scoring."""
    rng = np.random.default_rng(0)
    n = 5_000
    frame = pd.DataFrame(
        {
            "age": rng.normal(45, 15, n),
            "color": rng.choice(["red", "green", "blue", "violet", "pink", None], n),
            "visits": rng.integers(0, 12, n).astype(float),
            "code": rng.choice([10, 20, 30, 40], n),
            "size": rng.choice(["S", "M", "L", "XL"], n),
        }
    )
    batches = [frame.iloc[i::8].reset_index(drop=True) for i in range(8)]
    want = [
        (MODEL.predict_proba(b, parallel=False), MODEL.explain(b, parallel=False)) for b in batches
    ]
    rows = frame.head(50).to_numpy().tolist()
    want_rows = [MODEL.decision_function_one(r) for r in rows]

    errors: list[str] = []
    barrier = threading.Barrier(16)

    def work(t: int) -> None:
        barrier.wait()
        for i in range(30):
            b = (t + i) % len(batches)
            proba = MODEL.predict_proba(batches[b], parallel=(i % 2 == 0))
            if not np.array_equal(proba, want[b][0]):
                errors.append(f"thread {t}: predict_proba differs on batch {b}")
            if not np.array_equal(MODEL.explain(batches[b]), want[b][1]):
                errors.append(f"thread {t}: explain differs on batch {b}")
            r = (t * 7 + i) % len(rows)
            if MODEL.decision_function_one(rows[r]) != want_rows[r]:
                errors.append(f"thread {t}: row {r} differs")

    threads = [threading.Thread(target=work, args=(t,)) for t in range(16)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors, errors[:5]


def test_huge_and_tiny_numbers() -> None:
    """Numbers far outside the training range land in the edge bins, as interpret does."""
    lo = MODEL.decision_function_one([-1e308, "red", -1e308, 10, "S"])
    hi = MODEL.decision_function_one([1e308, "red", 1e308, 10, "S"])
    assert isinstance(lo, float)
    assert isinstance(hi, float)
    assert math.isfinite(lo)
    assert math.isfinite(hi)
    assert MODEL.decision_function_one([-math.inf, "red", -math.inf, 10, "S"]) == lo
    assert MODEL.decision_function_one([math.inf, "red", math.inf, 10, "S"]) == hi


# A model whose categories spell integers and floats around every boundary where
# numpy, Python and interpret could disagree, with a different score per bin, so
# any input path that changes a value's type or precision changes the score.
SENSITIVE_CATEGORIES = [
    "9007199254740992",  # 2^53
    "9007199254740993",  # 2^53 + 1, not a float
    "10000000000000000",  # 10^16 as an integer
    "1e+16",  # 10^16 as a float
    "9223372036854775807",  # 2^63 - 1
    "9223372036854775808",  # 2^63
    "18446744073709551615",  # 2^64 - 1
    "-9223372036854775808",
    "2",
    "2.5",
    "1",
    "0",
    "inf",
    "-inf",
    "a",
]
SENSITIVE = ebm_rs.Ebm.from_json(
    json.dumps(
        {
            "version": "1.0",
            "ebm": {
                "outputs": [{"task": "regression", "link": "identity"}],
                "intercept": [0.0],
                "features": [
                    {"name": "x", "type": "continuous", "cuts": [[0.5, 2.0**53, 1e16]]},
                    {"name": "c", "type": "nominal", "categories": [SENSITIVE_CATEGORIES]},
                ],
                "terms": [
                    {"term_features": ["x"], "scores": [float(i) for i in range(6)]},
                    {
                        "term_features": ["c"],
                        "scores": [100.0 * i for i in range(len(SENSITIVE_CATEGORIES) + 2)],
                    },
                ],
            },
        }
    )
)

boundaries = [2**53, 10**16, 2**63, 2**64]
numbers = st.one_of(
    st.floats(),
    st.integers(-(2**65), 2**65),
    st.sampled_from(boundaries).flatmap(lambda b: st.integers(b - 3, b + 3)),
    st.sampled_from(boundaries).flatmap(lambda b: st.integers(-b - 3, -b + 3)),
    st.sampled_from([float(b) for b in boundaries] + [1e16, 2.5, 2.0, 0.0, -0.0]),
    st.booleans(),
).flatmap(
    # Also as numpy scalars, where the value fits.
    lambda v: st.sampled_from([v, *_numpy_forms(v)])
)


def _numpy_forms(v: Any) -> list[Any]:
    forms: list[Any] = []
    if isinstance(v, bool):
        return [np.bool_(v)]
    if isinstance(v, int):
        if -(2**63) <= v < 2**63:
            forms.append(np.int64(v))
        if 0 <= v < 2**64:
            forms.append(np.uint64(v))
    if isinstance(v, float):
        forms += [np.float64(v), np.float32(v)] if abs(v) < 3e38 or not math.isfinite(v) else []
    return forms


def check_paths_agree(m: Any, rows: list[list[Any]]) -> None:
    """Every container, and every row as a one-row batch, scores like row by row."""
    want = [m.decision_function_one(r) for r in rows]
    obj = np.empty((len(rows), 2), dtype=object)
    obj[:] = rows
    containers: dict[str, Any] = {
        "rows": rows,
        "object array": obj,
        "object frame": pd.DataFrame(rows, columns=["x", "c"], dtype=object),
        "dict of lists": {"x": [r[0] for r in rows], "c": [r[1] for r in rows]},
    }
    for name, X in containers.items():
        assert same(m.decision_function(X), want), name
    for r, w in zip(rows, want, strict=True):
        assert same(m.decision_function([r]), [w]), f"one-row list {r!r}"
        assert same(m.decision_function({"x": [r[0]], "c": [r[1]]}), [w]), f"one-row dict {r!r}"


@given(st.lists(st.lists(numbers, min_size=2, max_size=2), min_size=1, max_size=6))
def test_numeric_rows_agree_on_a_sensitive_model(rows: list[list[Any]]) -> None:
    check_paths_agree(SENSITIVE, rows)


@given(st.lists(st.lists(scalars, min_size=2, max_size=2), min_size=1, max_size=6))
def test_mixed_rows_agree_on_a_sensitive_model(rows: list[list[Any]]) -> None:
    rows_out = [outcome(lambda r=r: SENSITIVE.decision_function_one(r)) for r in rows]
    if all(k == "ok" for k, _ in rows_out):
        check_paths_agree(SENSITIVE, rows)
