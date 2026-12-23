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
from concurrent.futures import ThreadPoolExecutor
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
    want_parallel = MODEL.predict_proba(frame, parallel=False)
    rows = frame.head(50).to_numpy().tolist()
    want_rows = [MODEL.decision_function_one(r) for r in rows]

    barrier = threading.Barrier(16)

    def work(t: int) -> None:
        barrier.wait()
        # The full frame exceeds the Rayon threshold, unlike the slices below.
        np.testing.assert_array_equal(MODEL.predict_proba(frame, parallel=True), want_parallel)
        for i in range(30):
            b = (t + i) % len(batches)
            proba = MODEL.predict_proba(batches[b], parallel=(i % 2 == 0))
            np.testing.assert_array_equal(proba, want[b][0], err_msg=f"thread {t}, batch {b}")
            np.testing.assert_array_equal(
                MODEL.explain(batches[b]), want[b][1], err_msg=f"thread {t}, batch {b}"
            )
            r = (t * 7 + i) % len(rows)
            assert MODEL.decision_function_one(rows[r]) == want_rows[r], f"thread {t}, row {r}"

    with ThreadPoolExecutor(max_workers=barrier.parties) as executor:
        workers = [executor.submit(work, t) for t in range(barrier.parties)]
        for worker in workers:
            worker.result()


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


# ---- a row's score doesn't depend on the other rows ---------------------------
#
# An EBM scores each row on its own, so a row must score the same alone and in
# any batch: next to missing values, text or huge numbers, at any position,
# shuffled, past chunk boundaries (512 rows) and on the multi-threaded path. Most
# input bugs so far broke exactly this (a None elsewhere changed how numpy
# converted a whole list), and it needs no expected values to check.

ROW_MODELS = {"sensitive": SENSITIVE, "binary": MODEL, "multiclass": MULTI}
any_value = st.one_of(numbers, scalars)


@st.composite
def row_in_batch(draw: st.DrawFn) -> tuple[str, list[Any], list[list[Any]], int, int, int]:
    name = draw(st.sampled_from(sorted(ROW_MODELS)))
    n = len(ROW_MODELS[name].feature_names)
    row = st.lists(any_value, min_size=n, max_size=n)
    target = draw(row)
    others = draw(st.lists(row, max_size=20))
    size = draw(st.sampled_from([0, 0, 0, 0, 0, 0, 700, 13_000]))
    position = draw(st.integers(0, max(0, size or len(others))))
    seed = draw(st.integers(0, 2**32 - 1))
    return name, target, others, size, position, seed


def _scores_alone(m: Any, row: list[Any]) -> bool:
    return outcome(lambda: m.decision_function_one(row))[0] == "ok"


@given(row_in_batch())
def test_a_rows_score_does_not_depend_on_other_rows(
    case: tuple[str, list[Any], list[list[Any]], int, int, int],
) -> None:
    name, target, others, size, position, seed = case
    m = ROW_MODELS[name]
    columns = m.feature_names
    if not _scores_alone(m, target):
        return
    others = [r for r in others if _scores_alone(m, r)] or [target]
    if size:
        others = [others[i % len(others)] for i in range(size)]
    position = min(position, len(others))
    batch = [*others[:position], target, *others[position:]]
    alone = m.decision_function([target])
    assert same(alone, [m.decision_function_one(target)])

    obj = np.empty((len(batch), len(columns)), dtype=object)
    obj[:] = batch
    containers: dict[str, Any] = {
        "list of rows": batch,
        "dict of lists": {c: [r[j] for r in batch] for j, c in enumerate(columns)},
        "object array": obj,
        "object frame": pd.DataFrame(batch, columns=columns, dtype=object),
    }
    for kind, X in containers.items():
        for parallel in (False, True):
            got = m.decision_function(X, parallel=parallel)
            assert same(got[position], alone[0]), f"{kind} (parallel={parallel}), row {position}"

    # Shuffling the batch only reorders the scores.
    full = m.decision_function(batch)
    order = np.random.default_rng(seed).permutation(len(batch))
    shuffled = m.decision_function([batch[i] for i in order])
    assert same(shuffled[np.argsort(order)], full), "shuffled batch"

    # The same for classifiers' probabilities and explanations.
    if m.task == "classification":
        assert same(m.predict_proba(batch)[position], m.predict_proba([target])[0])
        assert same(m.explain(batch)[position], m.explain([target])[0])

    # Typed frames: their library picks each column's type from all its rows,
    # as it would for interpret too; with the types fixed, one row sliced out
    # must score as it does inside the frame.
    typed = pd.DataFrame(batch, columns=columns, dtype=object).infer_objects()
    if all(dt.kind == "O" for dt in typed.dtypes):
        return
    want = m.decision_function(typed)[position]
    assert same(m.decision_function(typed.iloc[[position]]), [want]), "typed frame slice"
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    for kind, frame in [
        ("polars", _converted(pl.from_pandas, typed)),
        ("arrow", _converted(lambda t: pa.Table.from_pandas(t, preserve_index=False), typed)),
    ]:
        if frame is not None and _keeps_types(typed, frame) and _keeps_numbers(typed, frame):
            got = m.decision_function(frame)
            assert same(got[position], want), f"{kind} frame"
            one = m.decision_function(frame.slice(position, 1))
            assert same(one, [want]), f"{kind} slice"


def _keeps_types(typed: Any, frame: Any) -> bool:
    """Whether converting to Arrow/polars kept text as text: both make a column
    mixing str and bytes binary, encoding the text, which changes the values."""
    for name in typed.columns:
        dtype = str(
            frame.schema.field(name).type if hasattr(frame.schema, "field") else frame.schema[name]
        )
        if "binary" in dtype.lower() and any(isinstance(v, str) for v in typed[name]):
            return False
    return True


def _keeps_numbers(typed: Any, frame: Any) -> bool:
    """Whether converting to Arrow/polars kept each number, up to rounding to a
    float. pyarrow casts an object column mixing np.uint64 and floats through
    int64, so 2**64 - 1 becomes -1.0: the frame then holds other values."""
    for name in typed.columns:
        col = frame[name]
        got = col.to_list() if hasattr(col, "to_list") else col.to_pylist()
        for want, have in zip(typed[name], got, strict=True):
            if not isinstance(want, (int, float, np.integer, np.floating)):
                continue
            try:
                want = float(want)
            except OverflowError:
                return False
            if have is None:  # polars and Arrow turn NaN into null
                if not math.isnan(want):
                    return False
            elif not isinstance(have, (int, float)) or not (
                want == float(have) or (math.isnan(want) and math.isnan(have))
            ):
                return False
    return True


def _converted(convert: Any, frame: Any) -> Any:
    """`convert(frame)`, or None if the frame doesn't convert."""
    try:
        return convert(frame)
    except (TypeError, ValueError, OverflowError, NotImplementedError):
        return None


def _layouts(X: np.ndarray) -> dict[str, np.ndarray]:
    """The same matrix laid out in memory in every way numpy can."""
    n, k = X.shape
    wide = np.zeros((2 * n, 2 * k), X.dtype)
    wide[::2, :k] = X
    spread = np.zeros((n, 2 * k), X.dtype)
    spread[:, ::2] = X
    unaligned = np.ndarray(X.shape, X.dtype, bytearray(X.nbytes + 1), offset=1)
    unaligned[:] = X
    read_only = X.copy(order="C")
    read_only.flags.writeable = False
    return {
        "C": X.copy(order="C"),
        "F": X.copy(order="F"),
        "some rows and columns of a larger one": wide[::2, :k],
        "values apart": spread[:, ::2],
        "rows reversed": X[::-1].copy(order="C")[::-1],
        "columns reversed": X[:, ::-1].copy(order="C")[:, ::-1],
        "unaligned": unaligned,
        "read-only": read_only,
        "other byte order": X.astype(X.dtype.newbyteorder()),
    }


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("n_rows", [0, 1, 31, 513, 20_000])
def test_matrix_layout_does_not_change_scores(n_rows: int, dtype: type) -> None:
    """20,000 rows are transposed on several threads, the others on one."""
    model = ebm_rs.Ebm.load(FIXTURES / "breast_cancer.model.json")
    k = len(model.feature_names)
    rng = np.random.default_rng(0)
    X: np.ndarray = (rng.lognormal(size=(n_rows, k)) * rng.choice([0.01, 1, 100], k)).astype(dtype)
    X[rng.random(X.shape) < 0.05] = np.nan
    columns = {name: X[:, j].astype(np.float64) for j, name in enumerate(model.feature_names)}
    want = model.explain(columns, parallel=False)
    for name, x in _layouts(X).items():
        np.testing.assert_array_equal(x, X, err_msg=name)
        for parallel in (True, False):
            got = model.explain(x, parallel=parallel)
            np.testing.assert_array_equal(got, want, err_msg=f"{name}, parallel={parallel}")


def test_transpose_into_checks_its_arrays() -> None:
    from ebm_rs._ebm_rs import transpose_into

    x = np.arange(6.0).reshape(2, 3)
    out = np.zeros((3, 2))
    transpose_into(x, out)
    np.testing.assert_array_equal(out, x.T)
    for bad_x, bad_out in [(x, np.zeros((2, 3))), (x[:, ::2], np.zeros((2, 2)))]:
        with pytest.raises(ValueError, match="contiguous rows"):
            transpose_into(bad_x, bad_out)


@pytest.mark.parametrize("op", ["decision_function", "predict_proba", "predict", "explain"])
@pytest.mark.parametrize("name", ["binary", "multiclass", "regression"])
def test_small_arrow_batches_keep_their_order(name: str, op: str) -> None:
    """Many small batches are scored on several threads, one batch per task."""
    pa = pytest.importorskip("pyarrow")
    model = ebm_rs.Ebm.load(FIXTURES / f"{name}.model.json")
    if op == "predict_proba" and model.classes is None:
        return
    rng = np.random.default_rng(0)
    n = 20_000
    columns = {}
    for feature, kind, levels in zip(
        model.feature_names, model.feature_types, model.bins, strict=True
    ):
        if kind == "continuous":
            columns[feature] = pa.array(rng.choice(np.append(levels[0], np.nan), n))
        else:
            columns[feature] = pa.array(rng.choice([*levels[0], "never seen"], n).tolist())
    table = pa.table(columns)
    score = getattr(model, op)
    want = score(table, parallel=False)
    for size in (n, 5_000, 97):
        batches = table.to_batches(max_chunksize=size)
        batches.insert(1, batches[0].slice(0, 0))  # an empty one changes nothing
        chunked = pa.Table.from_batches(batches)
        for parallel in (True, False):
            np.testing.assert_array_equal(score(chunked, parallel=parallel), want)


def test_the_first_bad_arrow_batch_is_reported() -> None:
    pa = pytest.importorskip("pyarrow")
    model = ebm_rs.Ebm.load(FIXTURES / "breast_cancer.model.json")
    n = 20_000
    first, *others = model.feature_names
    text = pa.array([b"1"] * 5_000 + ["é".encode()] + [b"1"] * (n - 5_001))
    table = pa.table({first: text, **{f: np.zeros(n) for f in others}})
    chunked = pa.Table.from_batches(table.to_batches(max_chunksize=100))
    for parallel in (True, False):
        with pytest.raises(ValueError, match="binary values must be ASCII"):
            model.predict(chunked, parallel=parallel)
