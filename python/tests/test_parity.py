"""The Python bindings give interpret's outputs, whatever the input type.

Expected outputs come from the same fixtures the Rust tests use
(tests/fixtures/*.cases.json, made by scripts/make_fixtures.py).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import ebm_rs

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
MODELS = ["binary", "multiclass", "regression", "poisson", "breast_cancer"]
N_SAMPLE = 150  # ordinary rows at the start of each cases file; the rest are edge cases
TOL = 1e-12


def close(actual: Any, desired: Any) -> None:
    """Equal to within floating-point rounding."""
    np.testing.assert_allclose(actual, desired, rtol=TOL, atol=TOL)


def decode(v):
    if isinstance(v, dict):
        return math.inf if v["float"] == "+inf" else -math.inf
    return v


class Case:
    def __init__(self, name: str):
        self.name = name
        self.model = ebm_rs.Ebm.load(FIXTURES / f"{name}.model.json")
        raw = json.loads((FIXTURES / f"{name}.cases.json").read_text())
        self.columns = raw["columns"]
        self.rows = [[decode(v) for v in r] for r in raw["rows"]]
        self.scores = np.asarray(raw["decision_function"])
        self.contributions = np.asarray(raw["contributions"])
        self.predict = np.asarray(raw["predict"])
        self.proba = np.asarray(raw.get("predict_proba", []))

    def check(self, X, rows=slice(None), parallel=True):
        """All four batch methods on X match the expected outputs for `rows`."""
        m = self.model
        close(m.decision_function(X, parallel=parallel), self.scores[rows])
        close(m.explain(X, parallel=parallel), self.contributions[rows])
        got = m.predict(X, parallel=parallel)
        if m.task == "classification":
            assert (got == self.predict[rows]).all()
            close(m.predict_proba(X, parallel=parallel), self.proba[rows])
        else:
            close(got, self.predict[rows])

    def numeric_or_text(self, rows):
        """Per column: 'number' if every non-missing value is a number, else 'text'
        if every one is a string, else 'mixed'."""
        kinds = []
        for j in range(len(self.columns)):
            vals = [r[j] for r in rows if r[j] is not None]
            if all(isinstance(v, (int, float)) for v in vals):
                kinds.append("number")
            elif all(isinstance(v, str) for v in vals):
                kinds.append("text")
            else:
                kinds.append("mixed")
        return kinds


@pytest.fixture(params=MODELS)
def case(request):
    return Case(request.param)


# ---- single rows ---------------------------------------------------------


def test_single_rows_as_lists_and_dicts(case):
    m = case.model
    for i, row in enumerate(case.rows):
        want = case.scores[i]
        close(m.decision_function_one(row), want)
        as_dict = dict(zip(case.columns, row, strict=True))
        close(m.decision_function_one(as_dict), want)
        if m.task == "regression":
            assert m.predict_one(row) == pytest.approx(case.predict[i], rel=1e-12)
        else:
            assert m.predict_one(row) == case.predict[i]
        if m.task == "classification":
            close(m.predict_proba_one(row), case.proba[i])
        explained = m.explain_one(row)
        assert list(explained) == m.term_names
        close(list(explained.values()), case.contributions[i])


# ---- numpy ---------------------------------------------------------------


def test_numpy_object_array_all_rows(case):
    X = np.empty((len(case.rows), len(case.columns)), dtype=object)
    X[:] = case.rows
    case.check(X)


def test_numpy_float_array():
    case = Case("breast_cancer")  # all-numeric model
    rows = case.rows[:N_SAMPLE]
    X = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=np.float64)
    case.check(X, slice(0, N_SAMPLE))
    case.check(np.ascontiguousarray(X.astype(np.float32).astype(np.float64)), slice(0, N_SAMPLE))
    case.check(X, slice(0, N_SAMPLE), parallel=False)


def test_nested_list(case):
    case.check(case.rows[:N_SAMPLE], slice(0, N_SAMPLE))


def test_dict_of_columns(case):
    rows = case.rows[:N_SAMPLE]
    cols = {name: [r[j] for r in rows] for j, name in enumerate(case.columns)}
    cols["unused_extra_column"] = list(range(len(rows)))
    case.check(cols, slice(0, N_SAMPLE))


# ---- pandas --------------------------------------------------------------


def test_pandas_object_frame_all_rows(case):
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(case.rows, columns=case.columns, dtype=object)
    case.check(df)


def test_pandas_typed_frame(case):
    pd = pytest.importorskip("pandas")
    rows = case.rows[:N_SAMPLE]
    df = pd.DataFrame(rows, columns=case.columns)
    for j, kind in enumerate(case.numeric_or_text(rows)):
        if kind == "number":
            assert df[case.columns[j]].dtype.kind == "f"
    df = df[list(reversed(case.columns))]  # column order must not matter
    df["unused_extra_column"] = 1.0
    case.check(df, slice(0, N_SAMPLE))
    case.check(df, slice(0, N_SAMPLE), parallel=False)


def test_pandas_categorical_and_nullable(case):
    pd = pytest.importorskip("pandas")
    rows = case.rows[:N_SAMPLE]
    df = pd.DataFrame(rows, columns=case.columns)
    for j, kind in enumerate(case.numeric_or_text(rows)):
        name = case.columns[j]
        if kind == "text":
            df[name] = df[name].astype("category")
        elif kind == "number":
            df[name] = df[name].astype("Float64")  # nullable, pd.NA for missing
    case.check(df, slice(0, N_SAMPLE))


def test_pandas_string_dtype(case):
    pd = pytest.importorskip("pandas")
    rows = case.rows[:N_SAMPLE]
    df = pd.DataFrame(rows, columns=case.columns)
    for j, kind in enumerate(case.numeric_or_text(rows)):
        if kind == "text":
            df[case.columns[j]] = df[case.columns[j]].astype("string")
    case.check(df, slice(0, N_SAMPLE))


# ---- polars / pyarrow ----------------------------------------------------


def polars_frame(case, rows, categorical=None):
    pl = pytest.importorskip("polars")
    kinds = case.numeric_or_text(rows)
    data = {}
    for j, name in enumerate(case.columns):
        vals = [r[j] for r in rows]
        if kinds[j] == "number":
            data[name] = pl.Series(
                name, [None if v is None else float(v) for v in vals], dtype=pl.Float64
            )
        elif categorical == "categorical":
            data[name] = pl.Series(name, vals, dtype=pl.Categorical)
        elif categorical == "enum":
            cats = sorted({v for v in vals if v is not None})
            data[name] = pl.Series(name, vals, dtype=pl.Enum(cats))
        else:
            data[name] = pl.Series(name, vals, dtype=pl.String)
    return pl.DataFrame(data)


@pytest.mark.parametrize("categorical", [None, "categorical", "enum"])
def test_polars(case, categorical):
    rows = case.rows[:N_SAMPLE]
    df = polars_frame(case, rows, categorical)
    df = df.select(list(reversed(case.columns)))
    case.check(df, slice(0, N_SAMPLE))
    case.check(df, slice(0, N_SAMPLE), parallel=False)


def test_polars_many_chunks(case):
    pl = pytest.importorskip("polars")
    rows = case.rows[:N_SAMPLE]
    parts = [polars_frame(case, rows[i : i + 40]) for i in range(0, len(rows), 40)]
    df = pl.concat(parts, rechunk=False)
    assert df.n_chunks() > 1
    case.check(df, slice(0, N_SAMPLE))


def typed_rows(case):
    """Indices of every row (edge cases included) whose values fit typed columns.

    Each column gets the type its ordinary rows have (number or text), and a row is
    kept only if all its values are of that type or missing. This keeps cut points
    and the values one ULP either side, +-inf, nulls and unseen categories, and drops
    rows with text in a numeric column, which a typed DataFrame can't hold.
    """
    kinds = case.numeric_or_text(case.rows[:N_SAMPLE])
    want = {"number": (int, float), "text": (str,)}
    return [
        i
        for i, row in enumerate(case.rows)
        if all(v is None or isinstance(v, want[k]) for v, k in zip(row, kinds, strict=True))
    ]


def test_polars_edge_rows(case):
    keep = typed_rows(case)
    assert len(keep) > N_SAMPLE  # some edge rows are included
    rows = [case.rows[i] for i in keep]
    kinds = case.numeric_or_text(case.rows[:N_SAMPLE])
    df = polars_frame(case, rows)
    assert any(v in (math.inf, -math.inf) for r in rows for v in r)
    case.check(df, keep)
    case.check(polars_frame(case, rows, "categorical"), keep)
    if "text" in kinds:
        assert any(r[kinds.index("text")] == "__never_seen__" for r in rows)


def test_polars_nan_ints_and_bools(case):
    pl = pytest.importorskip("polars")
    keep = typed_rows(case)  # includes rows with missing values in every model
    rows = [case.rows[i] for i in keep]
    df = polars_frame(case, rows)
    floats = [n for n, dt in df.schema.items() if dt == pl.Float64]

    # NaN and null in a float column are both missing.
    as_nan = df.with_columns(pl.col(floats).fill_null(math.nan))
    assert as_nan.select(pl.sum_horizontal(pl.col(floats).is_nan().sum())).item() > 0
    case.check(as_nan, keep)

    # Whole-number columns as integers of several widths, including a nominal
    # feature whose categories are numbers ("10" matches 10).
    def is_whole(name):
        vals = df[name].drop_nulls().to_list()
        return all(math.isfinite(v) and v == int(v) for v in vals)

    whole = [n for n in floats if is_whole(n)]
    if "code" in df.columns:  # the synthetic models' numeric nominal feature
        assert "code" in whole
    for dtype in [pl.Int64, pl.Int32, pl.UInt16]:
        case.check(df.with_columns(pl.col(whole).cast(dtype)), keep)

    # A Boolean column scores like the same values as 0.0 / 1.0.
    m = case.model
    name = floats[0]
    flags = pl.Series(name, [i % 3 == 0 if i % 7 else None for i in range(len(rows))])
    as_bool = df.with_columns(flags)
    as_float = df.with_columns(flags.cast(pl.Float64))
    np.testing.assert_array_equal(m.decision_function(as_bool), m.decision_function(as_float))


def test_polars_large_batch_multi_threaded(case):
    """Big enough that parallel=True really spreads over threads (the cut-off is
    50,000 units of rows x (features + terms))."""
    pl = pytest.importorskip("polars")
    rows = case.rows[:N_SAMPLE]
    repeats = 400  # 60,000 rows
    part = polars_frame(case, rows)
    df = pl.concat([part] * repeats, rechunk=False)  # also many Arrow chunks
    m = case.model
    tiled = np.tile(np.arange(N_SAMPLE), repeats)
    serial = m.decision_function(df, parallel=False)
    parallel = m.decision_function(df, parallel=True)
    np.testing.assert_array_equal(parallel, serial)  # bit-identical
    close(parallel, case.scores[tiled])
    np.testing.assert_array_equal(m.explain(df), m.explain(df, parallel=False))
    if m.task == "classification":
        close(m.predict_proba(df), case.proba[tiled])
        assert (m.predict(df) == case.predict[tiled]).all()
    else:
        close(m.predict(df), case.predict[tiled])


def test_pyarrow_table_and_batch(case):
    pa = pytest.importorskip("pyarrow")
    rows = case.rows[:N_SAMPLE]
    table = polars_frame(case, rows).to_arrow()
    assert isinstance(table, pa.Table)
    case.check(table, slice(0, N_SAMPLE))
    case.check(table.combine_chunks().to_batches()[0], slice(0, N_SAMPLE))

    # Plain and large (64-bit offset) strings, not just string views.
    for string_type in [pa.string(), pa.large_string()]:
        fields = [
            f.with_type(string_type) if pa.types.is_string_view(f.type) else f for f in table.schema
        ]
        case.check(table.cast(pa.schema(fields)), slice(0, N_SAMPLE))


def test_pyarrow_dictionary_and_ints(case):
    pa = pytest.importorskip("pyarrow")
    rows = case.rows[:N_SAMPLE]
    kinds = case.numeric_or_text(rows)
    arrays = []
    for j in range(len(case.columns)):
        vals = [r[j] for r in rows]
        if kinds[j] == "text":
            arrays.append(pa.array(vals, pa.string()).dictionary_encode())
        elif all(v is None or float(v).is_integer() for v in vals):
            arrays.append(pa.array([None if v is None else int(v) for v in vals], pa.int64()))
        else:
            arrays.append(pa.array(vals, pa.float64()))
    case.check(pa.table(arrays, names=case.columns), slice(0, N_SAMPLE))


# ---- conversions and errors -----------------------------------------------


def test_from_interpret_matches_interpret():
    pytest.importorskip("interpret")
    pd = pytest.importorskip("pandas")
    from interpret.glassbox import ExplainableBoostingClassifier

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=300), "c": rng.choice(["a", "b", "c"], 300)})
    y = (X["x"] + (X["c"] == "a") > 0.2).astype(int)
    ebm = ExplainableBoostingClassifier(max_rounds=50, outer_bags=2, random_state=0).fit(X, y)
    model = ebm_rs.Ebm.from_interpret(ebm)
    close(model.predict_proba(X), ebm.predict_proba(X))
    assert (model.predict(X) == ebm.predict(X)).all()


@pytest.mark.parametrize("link", ["monoclassification", "mlogit"])
def test_small_class_exports_match_interpret(link):
    glassbox = pytest.importorskip("interpret.glassbox")
    X = np.arange(30, dtype=np.float64).reshape(-1, 1)
    y = (X[:, 0] >= 15).astype(int) if link == "mlogit" else np.ones(len(X), dtype=int)
    ebm = glassbox.ExplainableBoostingClassifier(
        interactions=0, max_rounds=4, outer_bags=1, validation_size=0, n_jobs=1
    ).fit(X, y)
    if link == "mlogit":
        # Express the two-class log odds as two scores, which InterpretML accepts.
        ebm.link_ = link
        ebm.intercept_ = np.array([0.0, ebm.intercept_[0]])
        ebm.term_scores_ = [np.stack([np.zeros_like(t), t], axis=-1) for t in ebm.term_scores_]
    m = ebm_rs.Ebm.from_interpret(ebm)
    assert m.link == link
    np.testing.assert_allclose(m.predict_proba(X), ebm.predict_proba(X), atol=1e-14)
    np.testing.assert_array_equal(m.predict(X), ebm.predict(X))


def test_metadata():
    m = Case("multiclass").model
    assert m.task == "classification"
    assert m.classes is not None
    assert sorted(m.classes.tolist()) == ["high", "low", "mid"]
    assert m.feature_types == ["continuous", "nominal", "continuous", "nominal", "ordinal"]
    assert any(" & " in t for t in m.term_names)
    assert m.intercept.shape == (3,)
    assert "classification" in repr(m)
    assert Case("regression").model.classes is None


def test_errors():
    pd = pytest.importorskip("pandas")
    case = Case("binary")
    m = case.model
    with pytest.raises(KeyError, match="age"):
        m.predict_proba(pd.DataFrame({"color": ["red"]}))
    with pytest.raises(KeyError, match="age"):
        m.predict_one({"color": "red"})
    with pytest.raises(ValueError, match="5 features"):
        m.predict_proba(np.zeros((2, 3)))
    # 1-D input is one row when the model has several features, as in interpret.
    close(m.predict_proba(np.zeros(5)), m.predict_proba(np.zeros((1, 5))))
    with pytest.raises(ValueError, match="5 features"):
        m.predict_proba(np.zeros(3))
    with pytest.raises(ValueError, match="2-D"):
        m.predict_proba(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="5 features"):
        m.predict_one([1.0, "red"])
    # An object without its own __str__ is refused on a categorical feature, as
    # interpret does; on a continuous one it's unparseable, so in the unknown bin.
    with pytest.raises(TypeError, match="unsupported value"):
        m.predict_one([40.0, object(), 1.0, 10, "S"])
    unknown = m.decision_function_one([40.0, "red", "not a number", 10, "S"])
    assert m.decision_function_one([40.0, "red", object(), 10, "S"]) == unknown
    with pytest.raises(ValueError, match="regression model: use predict"):
        Case("regression").model.predict_proba([[40.0, "red", 1.0, 10, "S"]])
    with pytest.raises(ValueError, match="invalid JSON"):
        ebm_rs.Ebm.from_json("{not json")
    pl = pytest.importorskip("polars")
    with pytest.raises(TypeError, match="collect"):
        m.predict(pl.DataFrame({"age": [1.0]}).lazy())
    with pytest.raises(ValueError, match="no column named 'color'"):
        m.predict(pl.DataFrame({"age": [1.0]}))


def test_empty_batch():
    pd = pytest.importorskip("pandas")
    case = Case("multiclass")
    df = pd.DataFrame(case.rows[:N_SAMPLE], columns=case.columns).iloc[:0]
    assert case.model.predict_proba(df).shape == (0, 3)
    assert case.model.explain(df).shape == (0, len(case.model.term_names), 3)
