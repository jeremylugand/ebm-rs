"""Pairwise tests against interpret.

Every pair of conditions that can change how a value is read is tested together
at least once (see pairwise.py): the value, how it is represented, the container,
the other rows, the feature type and the model. By default the most sensitive
three (value x representation x container, value x dtype x neighbours) are
tested in every combination too; EBM_PAIRWISE_STRENGTH=2 keeps pairs only.
Each case checks that ebm-rs gives interpret's result on the same input (or that
both refuse it), and that the row scores the same alone as in its batch.

- Suite A: values as Python objects in lists, tuples, dicts, numpy object arrays,
  pandas object frames and masked arrays and columns (with the value itself
  masked out too, over a fill value that would score differently).
- Suite B: typed columns (numpy, pandas, polars and Arrow dtypes), pairing each
  value only with dtypes that can hold it.
- Suite C: values Hypothesis generates instead of the lists above, mostly text
  that looks like a number, to catch readings nobody thought to list.

The models' categorical feature has a category for each way interpret can spell
a catalog value (an integer's digits, a float's text), so reading a value with
the wrong type or precision lands in a different bin and changes the score.
"""

from __future__ import annotations

import contextlib
import math
import os
from decimal import Decimal
from functools import cache
from itertools import permutations
from typing import Any

import numpy as np
import pytest

pytest.importorskip("interpret")
pytest.importorskip("polars")
pytest.importorskip("pyarrow")
pytest.importorskip("hypothesis")

import pandas as pd
import polars as pl
import pyarrow as pa
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from pairwise import add_uncovered_pairs, assert_pair_coverage, covering_cases

import ebm_rs

TOL = 1e-12
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

NUMBERS: list[Any] = [
    0,
    -0.0,
    1,
    2.5,
    0.1,
    2**24 + 1,
    2**53,
    2**53 + 1,
    10**16,
    1e16,
    2**63 - 1,
    2**63,
    2**64 - 1,
    -(2**63),
    10**20,
    1e-5,
    1.5e300,
    math.inf,
    -math.inf,
    math.nan,
    True,
    False,
]
TEXTS = [
    "a",
    "",
    " ",
    "2.50",
    "1e+16",
    "10000000000000000",
    "inf",
    "nan",
    " 1.5 ",
    "9007199254740993",
]
VALUES: list[Any] = [*NUMBERS, *TEXTS, None]
FEATURES = ["x", "c", "o"]  # continuous, nominal, ordinal
ORDINAL_LEVELS = ["lo", "mid", "hi", "1", "2.5", "a"]
DEFAULTS = {"x": 0.5, "c": "a", "o": "lo"}


def interpret_spelling(v: Any) -> list[str]:
    """The category names interpret could give `v` (as an int, a float, text)."""
    if isinstance(v, bool):
        return ["1" if v else "0", str(v)]
    if isinstance(v, int):
        out = [str(v)]
        f = float(v)
        s = repr(f)
        out.append(s[:-2] if s.endswith(".0") else s)
        return out
    if isinstance(v, float):
        s = repr(v + 0.0)
        with np.errstate(over="ignore"):
            as_float32 = repr(float(np.float32(v)))
        return [s[:-2] if s.endswith(".0") else s, as_float32]
    return [v] if isinstance(v, str) else []


CATEGORIES = sorted({s for v in VALUES for s in interpret_spelling(v) if s not in ("nan",)} | {"b"})


@cache
def model(kind: str) -> tuple[Any, ebm_rs.Ebm]:
    rng = np.random.default_rng(0)
    n = 12_000
    X = pd.DataFrame(
        {
            "x": rng.normal(0, 3, n),
            "c": rng.choice(CATEGORIES, n),
            "o": rng.choice(ORDINAL_LEVELS, n),
        }
    )
    effect = dict(zip(CATEGORIES, rng.normal(0, 1, len(CATEGORIES)), strict=True))
    signal = X["c"].map(effect) + X["o"].map(ORDINAL_LEVELS.index) * 0.3 + X["x"] * 0.2
    common: dict[str, Any] = {
        "feature_types": ["continuous", "nominal", ORDINAL_LEVELS],
        "interactions": 0,
        "outer_bags": 1,
        "max_rounds": 400,
        "n_jobs": 1,
        "random_state": 0,
    }
    if kind == "regression":
        ref: Any = ExplainableBoostingRegressor(**common).fit(X, signal + rng.normal(0, 0.1, n))
    else:
        k = 2 if kind == "binary" else 3
        edges = np.quantile(signal, np.linspace(0, 1, k + 1)[1:-1])
        ref = ExplainableBoostingClassifier(**common).fit(X, np.searchsorted(edges, signal))
    return ref, ebm_rs.Ebm.from_interpret(ref)


def interpret_scores(ref: Any, X: Any) -> np.ndarray:
    if hasattr(ref, "decision_function"):
        return np.asarray(ref.decision_function(X))
    return np.asarray(ref.intercept_ + np.asarray(ref.eval_terms(X)).sum(axis=1))


def compare(m: ebm_rs.Ebm, ref: Any, X: Any, ref_X: Any, what: str) -> np.ndarray | None:
    """ebm-rs on X matches interpret on ref_X, or both refuse. ebm-rs's scores."""
    try:
        want = interpret_scores(ref, ref_X)
    except Exception:  # interpret refuses the input: ebm-rs must refuse it too
        with pytest.raises((TypeError, ValueError, OverflowError)):
            m.decision_function(X)
        return None
    got = m.decision_function(X)
    np.testing.assert_allclose(got, want, rtol=TOL, atol=TOL, err_msg=what)
    return got


# ---- suite A: values as Python objects ---------------------------------------


def represent(v: Any, form: str) -> Any:
    """`v` in the given form, or a marker that the form doesn't apply."""
    number = isinstance(v, (int, float)) and not isinstance(v, bool)
    if form == "native":
        return v
    if form == "numpy" and (number or isinstance(v, bool)):
        if isinstance(v, bool):
            return np.bool_(v)
        if isinstance(v, float):
            return np.float64(v)
        if -(2**63) <= v < 2**63:
            return np.int64(v)
        return np.uint64(v) if 0 <= v < 2**64 else NOT_APPLICABLE
    if form == "numpy32" and number:
        if isinstance(v, float):
            return np.float32(v) if abs(v) < 3e38 or not math.isfinite(v) else NOT_APPLICABLE
        return np.int32(v) if -(2**31) <= v < 2**31 else NOT_APPLICABLE
    if form == "decimal" and number and math.isfinite(v):
        return Decimal(repr(v)) if isinstance(v, float) else Decimal(v)
    if form == "padded decimal" and number and math.isfinite(v) and abs(v) < 1e15:
        text = repr(float(v))  # "2.5" -> "2.50", "1.0" -> "1.00": same number, other text
        return Decimal(text + "0")
    if form == "text" and (number or isinstance(v, bool)):
        return str(v)
    if form == "bytes" and (number or isinstance(v, (bool, str))):
        return str(v).encode("ascii")
    if form == "pandas missing" and v is None:
        return pd.NA
    return NOT_APPLICABLE


NOT_APPLICABLE = object()
FORMS = [
    "native",
    "numpy",
    "numpy32",
    "decimal",
    "padded decimal",
    "text",
    "bytes",
    "pandas missing",
]
CONTAINERS_A = [
    "list",
    "tuple",
    "dict",
    "numpy object",
    "pandas object",
    "masked object",
    "masked value",
    "masked columns",
]
NEIGHBOURS = ["alone", "missing", "text", "huge", "float", "int", "many"]
MODELS = ["regression", "binary", "multiclass"]


def neighbour_rows(kind: str) -> list[list[Any]]:
    rows: dict[str, list[list[Any]]] = {
        "alone": [],
        "missing": [[None, None, None]],
        "text": [["1.5", "b", "mid"]],
        "huge": [[1e300, 2**64 - 1, "hi"]],
        "float": [[-1.25, 2.5, "lo"]],
        "int": [[3, 7, "mid"]],
        "many": [
            [0.25 * (i % 9), ["a", "b", "2.5"][i % 3], ORDINAL_LEVELS[i % 6]] for i in range(700)
        ],
    }
    return rows[kind]


def allowed_a(f1: str, l1: Any, f2: str, l2: Any) -> bool:
    pair = {f1: l1, f2: l2}
    if "value" in pair and "form" in pair:
        return represent(pair["value"], pair["form"]) is not NOT_APPLICABLE
    return True


FACTORS_A = {
    "value": VALUES,
    "form": FORMS,
    "container": CONTAINERS_A,
    "neighbours": NEIGHBOURS,
    "feature": FEATURES,
    "model": MODELS,
}
CASES_A, IMPOSSIBLE_A = covering_cases(FACTORS_A, allowed_a)


def triples(
    factors: dict[str, list[Any]], three: tuple[str, str, str], allowed: Any
) -> list[dict[str, Any]]:
    """Every allowed combination of three factors (the others in turn): stronger
    than pairs where interactions of three conditions matter most."""
    a, b, c = three
    rest = [f for f in factors if f not in three]
    cases: list[dict[str, Any]] = []
    for la in factors[a]:
        for lb in factors[b]:
            if not allowed(a, la, b, lb):
                continue
            for lc in factors[c]:
                if not (allowed(a, la, c, lc) and allowed(b, lb, c, lc)):
                    continue
                case = {a: la, b: lb, c: lc}
                for f in rest:
                    options = [
                        lv for lv in factors[f] if all(allowed(f, lv, g, case[g]) for g in case)
                    ]
                    case[f] = options[len(cases) % len(options)]
                cases.append(case)
    return cases


# Triples by default: cheap enough (a few seconds). EBM_PAIRWISE_STRENGTH=2 for pairs.
STRENGTH = int(os.environ.get("EBM_PAIRWISE_STRENGTH", "3"))
if STRENGTH >= 3:
    CASES_A = add_uncovered_pairs(
        triples(FACTORS_A, ("value", "form", "container"), allowed_a), CASES_A
    )


def known_difference(feature: str, column: list[Any]) -> bool:
    """interpret's documented row-dependent readings (README: known differences),
    where its result for a value depends on the column's other values:

    - continuous: in an object column that also holds text, every value is read
      as text, so bools and float32/float16 values read differently there;
    - categorical: a Python bool is "1"/"0", except when every other value is
      text, bytes or an int, where it is "True"/"False" (np.bool_ never is, and a
      column holding one reads the Python bools next to it as "1"/"0" too).

    interpret drops missing values (None, NaN, NaT, NA) before either reading, so
    they don't count as other values: a NaN is not a float here.
    """
    present = [v for v in column if pd.notna(v)]
    if feature == "x":
        has_text = any(isinstance(v, (str, bytes)) for v in present)
        odd = any(isinstance(v, (bool, np.bool_, np.float32, np.float16)) for v in present)
        return has_text and odd
    is_bool = [isinstance(v, bool) for v in present]
    return (
        any(is_bool)
        and not all(is_bool)
        and all(isinstance(v, (str, bytes, int, np.integer)) for v in present)
    )


@pytest.mark.parametrize("missing", [None, math.nan, np.float32("nan"), pd.NA, pd.NaT], ids=repr)
@pytest.mark.parametrize("other", ["inf", "b", b"b", 7], ids=repr)
@pytest.mark.parametrize("value", [False, True])
def test_bool_category_does_not_depend_on_other_rows(value: bool, other: Any, missing: Any) -> None:
    """The categorical known difference, pinned on both sides: next to text, bytes
    or ints only, interpret reads a Python bool as "True"/"False", whatever is
    missing in the column and in any row order; ebm-rs reads "1"/"0", as interpret does for
    the bool alone, next to missing values only or a float, or for a np.bool_."""
    ref, m = model("regression")

    def frame(column: Any) -> pd.DataFrame:
        rows = [[DEFAULTS["x"], v, DEFAULTS["o"]] for v in column]
        X: pd.DataFrame = pd.DataFrame(rows, columns=FEATURES, dtype=object)
        return X

    digit, word = interpret_scores(ref, frame([str(int(value)), str(value)]))
    assert abs(digit - word) > 1e-3  # the two readings can be told apart

    for column in permutations([other, missing, value]):
        i = next(i for i, v in enumerate(column) if v is value)
        assert known_difference("c", list(column))
        want = interpret_scores(ref, frame(column))
        np.testing.assert_allclose(want[i], word, rtol=TOL, atol=TOL, err_msg=str(column))
        want[i] = digit
        got = m.decision_function(frame(column))
        np.testing.assert_allclose(got, want, rtol=TOL, atol=TOL, err_msg=str(column))

    for same in (
        [value],
        [missing, value],
        [other, missing, 2.5, value],
        [other, missing, np.bool_(value)],
        [other, missing, np.bool_(value), value],
    ):
        assert not known_difference("c", same)
        both = compare(m, ref, frame(same), frame(same), str(same))
        assert both is not None
        np.testing.assert_allclose(both[-1], digit, rtol=TOL, atol=TOL, err_msg=str(same))


def build_a(rows: list[list[Any]], container: str, position: int, column: int) -> Any:
    if container == "list":
        return rows
    if container == "tuple":
        return tuple(tuple(r) for r in rows)
    if container == "dict":
        return {f: [r[j] for r in rows] for j, f in enumerate(FEATURES)}
    obj = np.empty((len(rows), 3), dtype=object)
    obj[:] = rows
    if container == "numpy object":
        return obj
    if container == "pandas object":
        return pd.DataFrame(rows, columns=FEATURES, dtype=object)
    # masked object: one neighbour row (not the target's) is masked out entirely;
    # masked value / columns: the value itself is masked too, so whatever is stored
    # under the mask, and the fill value, must be ignored and the cell read as missing
    mask = np.zeros(obj.shape, bool)
    if len(rows) > 1:
        mask[1 if position == 0 else 0] = True
    if container == "masked object":
        return np.ma.array(obj, mask=mask)
    mask[position, column] = True
    masked = np.ma.array(obj, mask=mask, fill_value="b")  # "b" is a category with a score
    if container == "masked value":
        return masked
    return {f: masked[:, j] for j, f in enumerate(FEATURES)}


def test_pairwise_cases_cover_all_pairs() -> None:
    assert not IMPOSSIBLE_A, IMPOSSIBLE_A
    assert_pair_coverage(CASES_A, FACTORS_A, allowed_a)


@pytest.mark.parametrize(
    "case",
    CASES_A,
    ids=[
        f"{c['model']}-{c['feature']}-{c['container']}-{c['neighbours']}-{c['form']}-{c['value']!r}"
        for c in CASES_A
    ],
)
def test_values_in_python_containers(case: dict[str, Any]) -> None:
    ref, m = model(case["model"])
    value = represent(case["value"], case["form"])
    target = [DEFAULTS[f] for f in FEATURES]
    target[FEATURES.index(case["feature"])] = value
    others = neighbour_rows(case["neighbours"])
    position = len(others) // 2
    rows = [*others[:position], target, *others[position:]]
    column = FEATURES.index(case["feature"])
    X = build_a(rows, case["container"], position, column)
    what = str(case)

    masked_value = case["container"] in ("masked value", "masked columns")
    if masked_value:  # the row reads as if the value were missing
        target = [*target]
        target[column] = None
        rows[position] = target
    alone = None
    with contextlib.suppress(TypeError, ValueError, OverflowError):
        alone = m.decision_function([target])
    if masked_value and alone is not None:  # the masked row alone, as a row and in a list
        row = X[position] if case["container"] == "masked value" else None
        if row is None:
            row = np.ma.array(
                np.array(target, dtype=object), mask=[f == case["feature"] for f in FEATURES]
            )
            row.data[column] = value
            row.fill_value = "b"
        np.testing.assert_array_equal(
            m.decision_function([row]), alone, err_msg=f"masked row: {what}"
        )
        np.testing.assert_array_equal(
            m.decision_function_one(row), alone[0], err_msg=f"masked single row: {what}"
        )
    if known_difference(case["feature"], [r[column] for r in rows]):
        got = m.decision_function(X) if alone is not None else None
    else:
        got = compare(m, ref, X, X, what)
    if got is not None and alone is not None:
        np.testing.assert_array_equal(got[position], alone[0], err_msg=f"row independence: {what}")


# ---- suite B: typed columns ----------------------------------------------------

DTYPES = [
    "numpy int8",
    "numpy int64",
    "numpy uint64",
    "numpy float16",
    "numpy float32",
    "numpy float64",
    "numpy bool",
    "numpy str",
    "numpy bytes",
    "masked int64",
    "masked float64",
    "masked float32",
    "masked bool",
    "masked str",
    "pandas Int64",
    "pandas UInt64",
    "pandas Float64",
    "pandas boolean",
    "pandas string",
    "pandas category",
    "pandas int64",
    "pandas float64",
    "polars Int64",
    "polars UInt64",
    "polars Float64",
    "polars Boolean",
    "polars String",
    "polars Binary",
    "polars Categorical",
    "arrow int64",
    "arrow uint64",
    "arrow float64",
    "arrow bool",
    "arrow string",
    "arrow binary",
    "arrow dictionary",
]
NEIGHBOURS_B = ["alone", "missing", "other", "many"]


def _column(values: list[Any], dtype: str) -> Any:
    """A typed column holding `values` (None = missing), or raise if it can't."""
    lib, name = dtype.split(" ", 1)
    if lib == "masked":
        # Missing values are masked entries; the data under them is a valid value.
        present = [v for v in values if v is not None]
        under = present[0] if present else {"str": "a", "bool": False}.get(name, 0)
        data = _column([under if v is None else v for v in values], f"numpy {name}")
        return np.ma.array(data, mask=[v is None for v in values])
    if lib == "numpy":
        np_dtype = {"str": "U", "bytes": "S"}.get(name, name)
        if any(v is None for v in values):
            if name not in ("float16", "float32", "float64"):
                raise ValueError("no missing values in this numpy dtype")
            values = [math.nan if v is None else v for v in values]
        if name in ("str", "bytes"):
            if any(not isinstance(v, str) for v in values):
                raise ValueError("text only")
            arr = np.array(values, dtype=np_dtype)
        elif name == "bool":
            if any(not isinstance(v, bool) for v in values):
                raise ValueError("bools only")
            arr = np.array(values, dtype=bool)
        else:
            if any(isinstance(v, str) for v in values):
                raise ValueError("numbers only")
            if name.startswith(("int", "uint")) and any(isinstance(v, float) for v in values):
                raise ValueError("ints only")
            with np.errstate(over="raise", invalid="raise"):
                arr = np.array(values, dtype=np_dtype)
            if name.startswith(("int", "uint")) and any(
                int(a) != v for a, v in zip(arr, values, strict=True)
            ):
                raise ValueError("doesn't fit")
        return arr
    if lib == "pandas":
        if name == "category":
            return pd.Categorical(values)
        kinds = {
            "Int64": int,
            "UInt64": int,
            "int64": int,
            "Float64": float,
            "float64": float,
            "boolean": bool,
            "string": str,
        }
        want = kinds[name]
        if any(
            v is not None
            and not (isinstance(v, want) and not (want is int and isinstance(v, bool)))
            for v in values
        ):
            raise ValueError("wrong kind")
        if name in ("int64",) and any(v is None for v in values):
            raise ValueError("no missing values")
        make: Any = pd.array
        if name in ("int64", "float64"):
            return pd.Series(values, dtype=name).array
        return make(values, dtype=name)
    if lib == "polars":
        pl_dtype = {
            "Int64": pl.Int64,
            "UInt64": pl.UInt64,
            "Float64": pl.Float64,
            "Boolean": pl.Boolean,
            "String": pl.String,
            "Binary": pl.Binary,
            "Categorical": pl.Categorical,
        }[name]
        if name == "Binary":
            if any(v is not None and not isinstance(v, str) for v in values):
                raise ValueError("text only")
            values = [None if v is None else v.encode("ascii") for v in values]
        if name in ("Int64", "UInt64") and any(isinstance(v, (float, bool)) for v in values):
            raise ValueError("ints only")
        if name == "Boolean" and any(v is not None and not isinstance(v, bool) for v in values):
            raise ValueError("bools only")
        if name in ("String", "Categorical") and any(
            v is not None and not isinstance(v, str) for v in values
        ):
            raise ValueError("text only")
        if name == "Float64" and any(isinstance(v, (str, bool)) for v in values):
            raise ValueError("floats only")
        return pl.Series(values, dtype=pl_dtype, strict=True)
    pa_type = {
        "int64": pa.int64(),
        "uint64": pa.uint64(),
        "float64": pa.float64(),
        "bool": pa.bool_(),
        "string": pa.string(),
        "binary": pa.binary(),
    }.get(name)
    if name == "dictionary":
        if any(v is not None and not isinstance(v, str) for v in values):
            raise ValueError("text only")
        return pa.array(values, pa.string()).dictionary_encode()
    if name == "binary":
        if any(v is not None and not isinstance(v, str) for v in values):
            raise ValueError("text only")
        values = [None if v is None else v.encode("ascii") for v in values]
    if name in ("int64", "uint64") and any(isinstance(v, (float, bool)) for v in values):
        raise ValueError("ints only")
    if name == "float64" and any(isinstance(v, (str, bool)) for v in values):
        raise ValueError("floats only")
    if name == "bool" and any(v is not None and not isinstance(v, bool) for v in values):
        raise ValueError("bools only")
    return pa.array(values, pa_type)


@cache
def holds(dtype: str, key: str) -> bool:
    """Whether the dtype can hold the value (given by its repr key)."""
    value = VALUE_BY_KEY[key]
    try:
        _column([value], dtype)
        return True
    except Exception:
        return False


OTHER_CANDIDATES: list[Any] = [7, 2.5, "b", True, 0, "2.5", False, 1.0]
VALUE_BY_KEY = {repr(v): v for v in [*VALUES, *OTHER_CANDIDATES]}


def other_value(dtype: str, avoid: Any) -> Any:
    """A different value the dtype holds, for the neighbour rows."""
    for v in OTHER_CANDIDATES:
        if repr(v) != repr(avoid) and holds(dtype, repr(v)):
            return v
    return avoid


def allowed_b(f1: str, l1: Any, f2: str, l2: Any) -> bool:
    pair = {f1: l1, f2: l2}
    if "value" in pair and "dtype" in pair:
        return holds(pair["dtype"], repr(pair["value"]))
    if "neighbours" in pair and "dtype" in pair and pair["neighbours"] == "missing":
        return holds(pair["dtype"], repr(None))
    return True


FACTORS_B = {
    "value": VALUES,
    "dtype": DTYPES,
    "neighbours": NEIGHBOURS_B,
    "feature": FEATURES,
    "model": MODELS,
}
CASES_B, IMPOSSIBLE_B = covering_cases(FACTORS_B, allowed_b)
if STRENGTH >= 3:
    CASES_B = add_uncovered_pairs(
        triples(FACTORS_B, ("value", "dtype", "neighbours"), allowed_b), CASES_B
    )


def test_typed_pairwise_cases_cover_all_pairs() -> None:
    assert not IMPOSSIBLE_B, IMPOSSIBLE_B
    assert_pair_coverage(CASES_B, FACTORS_B, allowed_b)


def build_b(case: dict[str, Any]) -> tuple[Any, Any, int, list[Any]]:
    """The typed input, the input interpret is compared on, the target's row,
    and the target row as Python values."""
    dtype, feature, value = case["dtype"], case["feature"], case["value"]
    other = other_value(dtype, value)
    column = {
        "alone": [value],
        "missing": [None, value],
        "other": [other, value],
        "many": [other] * 350 + [value] + [other] * 350,
    }[case["neighbours"]]
    position = column.index(value) if value is not None else len(column) - 1
    if case["neighbours"] == "many":
        position = 350
    n = len(column)
    lib = dtype.split(" ", 1)[0]
    typed = _column(column, dtype)
    X: Any
    ref_X: Any
    if lib in ("numpy", "masked"):
        # numpy arrays hold one dtype: the other features get a value of that dtype
        filler = {"U": "a", "S": "a", "b": True}.get(np.asarray(typed).dtype.kind, 1)
        others = [_column([filler] * n, dtype) for _ in FEATURES]
        others[FEATURES.index(feature)] = typed
        X = np.ma.column_stack(others) if lib == "masked" else np.column_stack(others)
        ref_X = X
        target = list(X[position])
    else:
        data: dict[str, Any] = {f: [DEFAULTS[f]] * n for f in FEATURES}
        data[feature] = typed
        if lib == "pandas":
            X = pd.DataFrame(data)
            ref_X = X
        else:
            frame = pl.DataFrame({f: data[f] for f in FEATURES})
            X = frame if lib == "polars" else frame.to_arrow()
            if lib == "arrow":
                X = X.set_column(FEATURES.index(feature), feature, typed)
            # interpret doesn't take polars or Arrow: compare with interpret on
            # the same values as Python objects.
            columns = X.to_pylist() if lib == "arrow" else X.to_dicts()
            ref_X = pd.DataFrame(columns, columns=FEATURES, dtype=object)
        target = [ref_X.iloc[position][f] if hasattr(ref_X, "iloc") else None for f in FEATURES]
    return X, ref_X, position, target


@pytest.mark.parametrize(
    "case",
    CASES_B,
    ids=[
        f"{c['model']}-{c['feature']}-{c['dtype']}-{c['neighbours']}-{c['value']!r}"
        for c in CASES_B
    ],
)
def test_values_in_typed_columns(case: dict[str, Any]) -> None:
    ref, m = model(case["model"])
    X, ref_X, position, _ = build_b(case)
    column = list(ref_X[case["feature"]]) if isinstance(ref_X, pd.DataFrame) else []
    if case["dtype"] == "pandas category":
        column = list(X[case["feature"]].cat.categories)
    if known_difference(case["feature"], column):
        return
    got = compare(m, ref, X, ref_X, str(case))
    if got is not None:
        # The row on its own (as a one-row slice of the same typed input).
        if isinstance(X, np.ndarray):
            one = X[position : position + 1]
        elif isinstance(X, pd.DataFrame):
            one = X.iloc[[position]]
        else:
            one = X.slice(position, 1)
        np.testing.assert_array_equal(m.decision_function(one)[0], got[position], err_msg=str(case))


# ---- suite C: generated values -------------------------------------------------
#
# Suites A and B take values from hand-written lists. Here Hypothesis builds them,
# above all text that looks like a number (signs, Unicode digits and spaces,
# underscores, exponents, NUL padding, "inf"/"nan" in any case), plus numbers of
# any size and arbitrary text, so readings nobody thought to list are compared too.


THOROUGH = os.environ.get("HYPOTHESIS_PROFILE") == "thorough"
GENERATED = settings(
    max_examples=5_000 if THOROUGH else 300,
    derandomize=not THOROUGH,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# Decimal digits from several scripts: ASCII, Arabic-Indic, fullwidth, NKo.
DIGITS = "".join(chr(base + i) for base in (0x30, 0x660, 0xFF10, 0x7C0) for i in range(10))
# ASCII whitespace, no-break, em and ideographic spaces, and NUL padding.
SPACES = [" ", "\t", "\n", "\r", "\x0b", "\x0c", "\xa0", "\u2003", "\u3000", "\x00"]
digits = st.text(st.sampled_from(DIGITS), min_size=1, max_size=20)


@st.composite
def numeric_text(draw: st.DrawFn) -> str:
    sign = draw(st.sampled_from(["", "", "-", "+", "\u2212"]))  # U+2212 MINUS: not a sign
    if draw(st.integers(0, 5)) == 0:
        body = draw(st.sampled_from(["inf", "nan", "infinity", "Infinity", "INF", "NaN", "iNf"]))
    else:
        whole = draw(st.one_of(st.just(""), digits))
        if draw(st.booleans()) and len(whole) > 1:  # an underscore between digits
            i = draw(st.integers(1, len(whole) - 1))
            whole = whole[:i] + draw(st.sampled_from(["_", "__"])) + whole[i:]
        frac = draw(st.one_of(st.just(""), st.just("."), digits.map(lambda d: "." + d)))
        exp = draw(
            st.one_of(
                st.just(""),
                st.tuples(st.sampled_from("eE"), st.sampled_from(["", "-", "+"]), digits).map(
                    "".join
                ),
            )
        )
        body = (whole + frac + exp) or "0"
    pad = st.text(st.sampled_from(SPACES), max_size=3)
    return draw(pad) + sign + body + draw(pad)


def scalar_forms(x: float) -> st.SearchStrategy[Any]:
    return st.sampled_from([x, np.float64(x), np.float32(x), str(x)])


generated_values = st.one_of(
    numeric_text(),
    numeric_text().map(lambda s: s.encode("utf-8")),
    st.integers(-(2**70), 2**70),
    st.integers(-(2**64), 2**64).map(lambda i: Decimal(i).scaleb(-3)),
    st.floats(allow_subnormal=True, width=64).flatmap(scalar_forms),
    st.booleans(),
    st.text(max_size=8),
    st.none(),
)


@given(
    feature=st.sampled_from(["x", "c"]),
    values=st.lists(generated_values, min_size=1, max_size=8),
)
@example(feature="c", values=["inf", math.nan, False])
@GENERATED
def test_generated_values_match_interpret(feature: str, values: list[Any]) -> None:
    ref, m = model("regression")
    column = FEATURES.index(feature)
    rows = []
    for v in values:
        row: list[Any] = [DEFAULTS[f] for f in FEATURES]
        row[column] = v
        rows.append(row)
    X = pd.DataFrame(rows, columns=FEATURES, dtype=object)
    what = f"{feature}: {values!r}"
    got: np.ndarray | None = None
    if known_difference(feature, values):  # compare the rows alone only
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            got = m.decision_function(X)
    else:
        got = compare(m, ref, X, X, what)
    if got is None:
        return
    for i, row in enumerate(rows):  # each row scores the same alone
        alone = compare(m, ref, [row], pd.DataFrame([row], columns=FEATURES, dtype=object), what)
        if alone is not None:
            np.testing.assert_array_equal(got[i], alone[0], err_msg=f"row {i} alone: {what}")
