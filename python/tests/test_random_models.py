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
    # Degenerate features: one value in training, so no cuts or a single category.
    "constant": "continuous",
    "constant_text": "nominal",
}


@dataclass
class Spec:
    seed: int
    task: str  # "binary", "multiclass", "single_class", "regression" or "poisson"
    n_classes: int
    label_type: str  # "int", "str", "float" or "bool"
    kinds: list[str]
    missing: list[float]  # fraction of missing training values per feature (1: all)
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
    task = draw(st.sampled_from(["binary", "multiclass", "single_class", "regression", "poisson"]))
    with_bool = task in ("binary", "single_class")
    label_types = ["int", "str", "float", "bool"] if with_bool else ["int", "str", "float"]
    n_classes = {"multiclass": draw(st.integers(3, 5)), "single_class": 1}.get(task, 2)
    return Spec(
        seed=draw(st.integers(0, 2**32 - 1)),
        task=task,
        n_classes=n_classes,
        label_type=draw(st.sampled_from(label_types)),
        kinds=draw(
            st.lists(
                st.sampled_from(sorted(FEATURE_KINDS)), min_size=n_features, max_size=n_features
            )
        ),
        # Rarely, a feature that is missing in every training row.
        missing=draw(
            st.lists(
                st.sampled_from([0.0, 0.05, 0.3, 0.0, 0.05, 0.3, 1.0]),
                min_size=n_features,
                max_size=n_features,
            )
        ),
        # Rarely, a few rows only: classes may go missing, bins stay few.
        n_rows=draw(
            st.sampled_from([st.integers(40, 400)] * 4 + [st.integers(4, 12)]).flatmap(lambda s: s)
        ),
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
    if kind == "constant":
        return [1.5] * n
    if kind == "constant_text":
        return ["z"] * n
    raise AssertionError(kind)


def labels(spec: Spec, signal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if spec.task == "regression":
        values: np.ndarray = signal * 3 + rng.normal(0, 0.5, len(signal))
        return values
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
    chosen: np.ndarray = np.asarray(names, dtype=object)[k]
    return chosen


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
    if spec.task in ("binary", "multiclass", "single_class"):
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
    if spec.task in ("binary", "multiclass", "single_class"):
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
    """Every input type gives interpret's scores, with interpret given the same input.

    Lists, dicts and object arrays, then frames with inferred, nullable and
    categorical dtypes (also as polars and Arrow, which interpret doesn't take,
    so they are compared with interpret on the pandas frame they came from), and
    typed numpy arrays. A single None anywhere would keep a whole list as Python
    objects, so lists are also scored without the rows with missing values, and
    as one-row batches."""
    rows = Xt.to_numpy().tolist()
    columns = list(Xt.columns)

    def as_dict(rs: list[list[Any]]) -> dict[str, list[Any]]:
        return {c: [r[j] for r in rs] for j, c in enumerate(columns)}

    def compare(X: Any, what: str, ref_X: Any = None) -> None:
        """ebm-rs on X against interpret on ref_X (X itself by default)."""
        try:
            expected = scores(ref, X if ref_X is None else ref_X)
        except Exception:  # an input interpret refuses isn't compared
            return
        close(m.decision_function(X), expected, what, spec)

    obj = np.empty((len(rows), len(columns)), dtype=object)
    obj[:] = rows
    compare(rows, "list of rows")
    compare(as_dict(rows), "dict of lists")
    compare(obj, "object array")
    close(scores(ref, rows), want, "interpret: list of rows vs object frame", spec)

    complete = [r for r in rows if not any(v is None for v in r)]
    if complete:
        compare(complete, "list of complete rows")
        compare(as_dict(complete), "dict of complete rows")
    for i in range(0, len(rows), max(1, len(rows) // 25)):
        compare([rows[i]], f"one-row list {i}")
        compare(as_dict([rows[i]]), f"one-row dict {i}")

    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    inferred = Xt.infer_objects()
    frames = {
        "inferred dtypes": inferred,
        "nullable dtypes": Xt.convert_dtypes(),
        "category dtypes": inferred.astype(
            {c: "category" for c in columns if inferred[c].dtype.kind == "O"}
        ),
    }
    for name, frame in frames.items():
        if all(dt.kind == "O" for dt in frame.dtypes):
            continue
        compare(frame, f"frame with {name}")
        for lib, convert in [("polars", pl.from_pandas), ("arrow", pa.Table.from_pandas)]:
            converted_frame = converted(convert, frame)
            if converted_frame is not None:  # mixed object columns don't convert
                compare(converted_frame, f"{lib} from {name}", ref_X=frame)
    if all(dt.kind in "biuf" for dt in inferred.dtypes):
        compare(inferred.to_numpy(), "typed numpy array")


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


def test_input_rules_match_interpret() -> None:
    """Inputs that exercise interpret's rarer input rules, found by measuring which
    of its prediction-time code our other comparisons never reach (see
    scripts/oracle_coverage.py): each gives interpret's result, or both raise."""
    import datetime
    import enum
    import uuid
    from decimal import Decimal
    from fractions import Fraction

    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    sp = pytest.importorskip("scipy.sparse")

    cats = ["1", "0", "2", "2.5", "2.50", "2.0", "1/2", "a", "b", "True", "-3"]
    cats += ["2024-01-02", "2024-01-02 00:00:00", "0.10000000149011612"]
    cats += ["00000000-0000-0000-0000-000000000001", "1 days"]
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({"x": rng.normal(0, 3, n), "c": rng.choice(cats, n)})
    y = rng.normal(size=n) + X["c"].map({c: i for i, c in enumerate(cats)}) * 0.3 + X["x"] * 0.2
    ref = ExplainableBoostingRegressor(
        feature_types=["continuous", "nominal"],
        interactions=0,
        n_jobs=1,
        outer_bags=1,
        max_rounds=300,
    ).fit(X, y)
    m = ebm_rs.Ebm.from_interpret(ref)

    def check(name: str, X_in: Any, ref_in: Any = None) -> None:
        try:
            want: Any = scores(ref, X_in if ref_in is None else ref_in)
        except Exception:  # interpret refuses it: ebm-rs must refuse it too
            with pytest.raises((TypeError, ValueError, OverflowError)):
                m.decision_function(X_in)
            return
        got = m.decision_function(X_in)
        np.testing.assert_allclose(got, want, rtol=TOL, atol=TOL, err_msg=name)

    class Text:
        def __str__(self) -> str:
            return "a"

    class Plain:
        pass

    class Choice(enum.Enum):
        A = "a"

    objects: list[Any] = [
        Decimal("2.50"),
        Decimal("2"),
        Decimal("2.0"),
        Decimal("NaN"),
        Decimal("-0"),
        Fraction(1, 2),
        datetime.datetime(2024, 1, 2),
        datetime.date(2024, 1, 2),
        pd.Timestamp("2024-01-02"),
        uuid.UUID(int=1),
        Text(),
        Plain(),
        Choice.A,
        b"a",
        b"1.5",
        np.bytes_(b"2.5"),
        complex(1, 2),
        np.datetime64("2024-01-02"),
        np.timedelta64(1, "D"),
        np.str_("a"),
        True,
        np.bool_(False),
        np.float32(0.1),
        np.float16(2.5),
        np.int8(-3),
        np.uint64(2**64 - 1),
        10**400,
        -(10**18),
    ]
    for v in objects:
        for col in ("c", "x"):
            row = {"x": 0.5, "c": "a", col: v}
            check(f"{col}={v!r}", pd.DataFrame([row], dtype=object))
            check(f"{col}={v!r} as object array", np.array([[row["x"], row["c"]]], dtype=object))

    for size in (5, 800):  # interpret switches implementation above 500 rows
        xs = np.resize([0.5, 1.5, -2.0, 3.25, np.nan], size)
        cs = np.resize(["1", "2", "a", "2.5", "zz"], size)
        check(f"[{size}] str array", np.column_stack([xs.astype(str), cs]))
        check(f"[{size}] bytes array", np.column_stack([xs.astype(str), cs]).astype("S"))
        # No bools or float32 here: in a continuous object column that also holds
        # text, interpret converts them to text ("True" -> unknown, "0.1"), unlike
        # in other columns; ebm-rs reads each value the same way everywhere.
        mixed_x = np.resize([0.5, "1.5", b"2", None, 7, Decimal("2.5")], size)
        mixed_c = np.resize([1, "a", 2.0, np.float32(0.1), None, Decimal("2.50")], size)
        check(
            f"[{size}] mixed object array",
            np.array(list(zip(mixed_x, mixed_c, strict=True)), dtype=object),
        )
        for dtype in ("bool", "int8", "int64", "uint64", "float16", "float32", "float64"):
            values = np.column_stack([np.resize([0, 1, 2, -3, 1], size)] * 2)
            check(f"[{size}] {dtype} array", values.astype(dtype))
        mask = np.column_stack(
            [np.resize([True, False, False], size), np.resize([False, True], size)]
        )
        floats = np.column_stack(
            [np.resize([0.5, 1.5, 2.5], size), np.resize([1.0, 2.0, 0.0], size)]
        )
        check(f"[{size}] masked float array", np.ma.array(floats, mask=mask))
        for dtype in ("bool", "int8", "int64", "uint64", "float16", "float32"):
            check(f"[{size}] masked {dtype} array", np.ma.array(floats.astype(dtype), mask=mask))
        strings = np.column_stack([xs.astype(str), cs])
        check(f"[{size}] masked str array", np.ma.array(strings, mask=mask))
        check(f"[{size}] masked object array", np.ma.array(strings.astype(object), mask=mask))
        check(f"[{size}] masked array, nothing masked", np.ma.array(floats))
        whole = np.column_stack([np.ones(size, bool), np.zeros(size, bool)])
        for dtype in ("float64", "float32", "int64", "bool", "str", "object"):
            values = (strings if dtype in ("str", "object") else floats).astype(dtype)
            check(f"[{size}] {dtype} array, column 0 all masked", np.ma.array(values, mask=whole))
            check(
                f"[{size}] {dtype} array, column 1 all masked",
                np.ma.array(values, mask=whole[:, ::-1]),
            )
        with_nan = floats.copy()
        with_nan[::4, 0] = np.nan
        check(f"[{size}] masked array with NaN", np.ma.array(with_nan, mask=mask))
        check(
            f"[{size}] masked float32 with NaN", np.ma.array(with_nan.astype("float32"), mask=mask)
        )
        check(
            f"[{size}] object array, no missing",
            np.column_stack([xs.astype(str), cs]).astype(object)[~np.isnan(xs)],
        )
        check(f"[{size}] complex array", floats.astype(complex))
        frames = {
            "nullable": pd.DataFrame(
                {
                    "x": pd.array(np.resize([1, None, 3], size), "Int64"),
                    "c": pd.array(np.resize(["a", None, "1"], size), "string"),
                }
            ),
            "boolean": pd.DataFrame(
                {
                    "x": pd.array(np.resize([0.5, None], size), "Float64"),
                    "c": pd.array(np.resize([True, False, None], size), "boolean"),
                }
            ),
            "categories": pd.DataFrame(
                {
                    "x": np.resize([0.5, 1.5], size),
                    "c": pd.Categorical(np.resize(cats, size), categories=cats),
                }
            ),
            "int categories": pd.DataFrame(
                {
                    "x": np.resize([0.5, 1.5], size),
                    "c": pd.Categorical(np.resize([1, 2, -3, 7], size)),
                }
            ),
            "float categories": pd.DataFrame(
                {
                    "x": np.resize([0.5, 1.5], size),
                    "c": pd.Categorical(np.resize([1.0, 2.5, 0.1], size)),
                }
            ),
            "datetime": pd.DataFrame(
                {
                    "x": np.resize([0.5, 1.5], size),
                    "c": pd.to_datetime(np.resize(["2024-01-02", "2024-03-04"], size)),
                }
            ),
        }
        for name, frame in frames.items():
            check(f"[{size}] {name} frame", frame)
            for lib, convert in [("polars", pl.from_pandas), ("arrow", pa.Table.from_pandas)]:
                converted_frame = converted(convert, frame)
                if converted_frame is not None:
                    check(f"[{size}] {name} {lib}", converted_frame, ref_in=frame)
    dense = np.array([[0.5, 0.0], [0.0, 1.5], [np.nan, 2.0]])
    check("sparse matrix", sp.csr_matrix(dense))

    # pandas dtypes on the "other" feature type: text and categories on the
    # continuous feature, numeric and boolean columns on the categorical one.
    for size in (5, 800):
        texts = np.resize(["0.5", " 1.5 ", "abc", None, "1e3", "-2"], size)
        nums = np.resize([0.0, 1.0, 2.0, 2.5, -3.0, np.nan], size)
        floats = pd.Series(nums)
        x_cols: dict[str, Any] = {
            "string": pd.array(texts, "string"),
            "category of text": pd.Categorical(texts),
            "category of floats": pd.Categorical(np.resize([0.5, 1.5, -2.0], size)),
        }
        for name, x_col in x_cols.items():
            check(f"[{size}] x as {name}", pd.DataFrame({"x": x_col, "c": "a"}))
        c_cols: dict[str, Any] = {
            "float64": floats,
            "float32": floats.astype("float32"),
            "int64": pd.Series(np.resize([0, 1, 2, -3], size)),
            "bool": pd.Series(np.resize([True, False], size)),
            "Float64": floats.astype("Float64"),
            "Int64": pd.array(np.resize([0, 1, None, -3], size), "Int64"),
            "boolean": pd.array(np.resize([True, None, False], size), "boolean"),
        }
        for name, c_col in c_cols.items():
            check(f"[{size}] c as {name}", pd.DataFrame({"x": 0.5, "c": c_col}))

    # Containers of rows: rows as numpy, masked, pandas Series (interpret reads
    # them by position, ignoring their labels) or one-row DataFrames, and 1-D
    # input (one row, or one value per row for a one-feature model).
    rows: list[list[Any]] = [[0.5, "a"], [1.5, Decimal("2.50")], [-2.0, None], [3.25, 7]]
    shapes: dict[str, Any] = {
        "numpy rows": [np.array(r, dtype=object) for r in rows],
        "masked rows": [
            np.ma.array(np.array(r, dtype=object), mask=[i == 0, i == 1])
            for i, r in enumerate(rows)
        ],
        "Series rows": [pd.Series(r, dtype=object) for r in rows],
        "labelled Series rows": [pd.Series(r, index=["x", "c"], dtype=object) for r in rows],
        "reversed Series rows": [pd.Series(r[::-1], index=["c", "x"], dtype=object) for r in rows],
        "one-row DataFrames": [pd.DataFrame([r], columns=["x", "c"], dtype=object) for r in rows],
        "tuple of tuples": tuple(tuple(r) for r in rows),
        "1-D object array": np.array(rows[0], dtype=object),
        "flat list": list(rows[1]),
    }
    for name, X_in in shapes.items():
        check(name, X_in)
    check("generator", (r for r in rows), ref_in=rows)
    ref_1 = ExplainableBoostingRegressor(
        interactions=0, n_jobs=1, outer_bags=1, max_rounds=100
    ).fit(X[["x"]], y)
    m_1 = ebm_rs.Ebm.from_interpret(ref_1)
    for name, X_in in {
        "1-D floats": np.array([0.5, -2.0, 3.25]),
        "flat list": [0.5, "1.5", None],
    }.items():
        np.testing.assert_allclose(
            m_1.decision_function(X_in), scores(ref_1, X_in), rtol=TOL, atol=TOL, err_msg=name
        )

    # An ordinal feature given categories: exact, reordered, partial and extra.
    levels = ["lo", "mid", "hi"]
    Xo = pd.DataFrame({"o": rng.choice(levels, n)})
    yo = Xo["o"].map({"lo": 0, "mid": 1, "hi": 2}) + rng.normal(size=n)
    ref_o = ExplainableBoostingRegressor(
        feature_types=[levels], interactions=0, n_jobs=1, outer_bags=1, max_rounds=200
    ).fit(Xo, yo)
    m_o = ebm_rs.Ebm.from_interpret(ref_o)
    ordinal_values = ["lo", "hi", "mid", None, "zz"]
    for name, cats_o in {
        "exact": levels,
        "reordered": ["hi", "lo", "mid"],
        "partial": ["lo", "hi"],
        "extra": [*levels, "zz"],
    }.items():
        for ordered in (False, True):
            ordinal_col = pd.Categorical(
                [v if v in cats_o else None for v in ordinal_values],
                categories=cats_o,
                ordered=ordered,
            )
            frame = pd.DataFrame({"o": ordinal_col})
            want = scores(ref_o, frame)
            got = m_o.decision_function(frame)
            np.testing.assert_allclose(got, want, rtol=TOL, atol=TOL, err_msg=f"ordinal {name}")
