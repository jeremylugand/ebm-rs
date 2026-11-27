"""The Python bindings give interpret's outputs, whatever the input type.

Expected outputs come from the same fixtures the Rust tests use
(tests/fixtures/*.cases.json, made by scripts/make_fixtures.py).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import ebm_rs

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
MODELS = ["binary", "multiclass", "regression", "poisson", "breast_cancer"]
N_SAMPLE = 150  # ordinary rows at the start of each cases file; the rest are edge cases
TOL = dict(rtol=1e-12, atol=1e-12)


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
        self.proba = np.asarray(raw["predict_proba"]) if "predict_proba" in raw else None

    def check(self, X, rows=slice(None), parallel=True):
        """All four batch methods on X match the expected outputs for `rows`."""
        m = self.model
        np.testing.assert_allclose(m.decision_function(X, parallel=parallel), self.scores[rows], **TOL)
        np.testing.assert_allclose(m.explain(X, parallel=parallel), self.contributions[rows], **TOL)
        got = m.predict(X, parallel=parallel)
        if m.task == "classification":
            assert (got == self.predict[rows]).all()
            np.testing.assert_allclose(m.predict_proba(X, parallel=parallel), self.proba[rows], **TOL)
        else:
            np.testing.assert_allclose(got, self.predict[rows], **TOL)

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
        np.testing.assert_allclose(m.decision_function_one(row), want, **TOL)
        as_dict = dict(zip(case.columns, row))
        np.testing.assert_allclose(m.decision_function_one(as_dict), want, **TOL)
        if m.task == "regression":
            assert m.predict_one(row) == pytest.approx(case.predict[i], rel=1e-12)
        else:
            assert m.predict_one(row) == case.predict[i]
        if case.proba is not None:
            np.testing.assert_allclose(m.predict_proba_one(row), case.proba[i], **TOL)
        explained = m.explain_one(row)
        assert list(explained) == m.term_names
        np.testing.assert_allclose(list(explained.values()), case.contributions[i], **TOL)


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
            data[name] = pl.Series(name, [None if v is None else float(v) for v in vals], dtype=pl.Float64)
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
            f.with_type(string_type) if pa.types.is_string_view(f.type) else f
            for f in table.schema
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
    np.testing.assert_allclose(model.predict_proba(X), ebm.predict_proba(X), **TOL)
    assert (model.predict(X) == ebm.predict(X)).all()


def test_metadata():
    m = Case("multiclass").model
    assert m.task == "classification"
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
    with pytest.raises(ValueError, match="2-D"):
        m.predict_proba(np.zeros(5))
    with pytest.raises(ValueError, match="5 features"):
        m.predict_one([1.0, "red"])
    with pytest.raises(TypeError, match="unsupported value"):
        m.predict_one([object(), "red", 1.0, 10, "S"])
    with pytest.raises(ValueError, match="classification"):
        Case("regression").model.predict_proba([[40.0, "red", 1.0, 10, "S"]])
    with pytest.raises(ValueError):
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
