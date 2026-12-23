"""Input conversions and errors of the Python bindings, on a small hand-written model.

The model mirrors the one in tests/models.rs. A row's score is
``bin(x) + 10 * bin(c)``, where:

- ``x`` is continuous with cuts 1 and 2: bins missing, (<1), [1, 2), (>=2), unknown;
- ``c`` is nominal with categories ``a``, ``b``/``c`` (one shared bin) and ``10``:
  bins missing, a, b|c, 10, unknown.
"""

from __future__ import annotations

import copy
import io
import json
import math
import sys
from collections import UserDict
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

import ebm_rs

BASE: dict[str, Any] = {
    "version": "1.0",
    "ebm": {
        "outputs": [{"task": "regression", "link": "identity", "link_param": "nan"}],
        "intercept": [0.0],
        "features": [
            {"name": "x", "type": "continuous", "cuts": [[1.0, 2.0]]},
            {"name": "c", "type": "nominal", "categories": [["a", ["b", "c"], "10"]]},
        ],
        "terms": [
            {"term_features": ["x"], "scores": [0.0, 1.0, 2.0, 3.0, 4.0]},
            {"term_features": ["c"], "scores": [0.0, 10.0, 20.0, 30.0, 40.0]},
        ],
    },
}


def model(**outputs: Any) -> ebm_rs.Ebm:
    """The base model; with `outputs`, a classifier with no terms."""
    j = copy.deepcopy(BASE)
    if outputs:
        j["ebm"]["outputs"] = [{"task": "classification", "link": "logit", **outputs}]
        j["ebm"]["intercept"] = [outputs.pop("intercept", 0.0)]
        j["ebm"]["outputs"][0].pop("intercept", None)
        j["ebm"]["terms"] = []
    return ebm_rs.Ebm.from_json(json.dumps(j))


@pytest.fixture
def m() -> ebm_rs.Ebm:
    return model()


# ---- single-row values ------------------------------------------------------


def test_row_value_types(m: ebm_rs.Ebm) -> None:
    pd = pytest.importorskip("pandas")
    assert m.decision_function_one([1, "a"]) == 12.0  # Python int
    assert m.decision_function_one([True, None]) == 2.0  # bool counts as 1
    assert m.decision_function_one([np.float32(0.5), "b"]) == 21.0  # numpy scalars
    assert m.decision_function_one([np.int64(5), np.str_("c")]) == 23.0
    assert m.decision_function_one([np.nan, 10]) == 30.0  # number matched to "10"
    assert m.decision_function_one([pd.NA, pd.NA]) == 0.0  # pandas missing values
    assert m.decision_function_one([pd.NaT, "zzz"]) == 40.0
    assert m.decision_function_one({"x": "1.5", "c": None}) == 2.0


def test_object_array_with_pandas_missing(m: ebm_rs.Ebm) -> None:
    pd = pytest.importorskip("pandas")
    X = np.array([[pd.NA, "a"], [np.int64(3), pd.NaT], [1.5, 10]], dtype=object)
    np.testing.assert_array_equal(m.decision_function(X), [10.0, 3.0, 32.0])


@pytest.mark.parametrize("container", ["matrix", "rows", "columns"])
def test_masked_array_uses_missing_bins(m: ebm_rs.Ebm, container: str) -> None:
    data = np.array([[0.5, "a"], [2.5, "b"]], dtype=object)
    mask = [[True, False], [False, True]]
    masked = np.ma.array(data, mask=mask, fill_value="10")
    X: Any = masked
    if container == "rows":
        X = [masked[0], masked[1]]
    elif container == "columns":
        X = {"x": masked[:, 0], "c": masked[:, 1]}

    np.testing.assert_array_equal(m.decision_function(X), [10.0, 3.0])
    assert masked.data.tolist() == [[0.5, "a"], [2.5, "b"]]
    np.testing.assert_array_equal(masked.mask, mask)


def test_single_row_mapping_and_masked_values(m: ebm_rs.Ebm) -> None:
    assert m.decision_function_one(UserDict(x=0.5, c="a")) == 11.0
    row = np.ma.array([0.5, "a"], dtype=object, mask=[False, True], fill_value="10")
    assert m.decision_function_one(row) == 1.0
    assert m.predict_one(row) == 1.0
    assert m.explain_one(row) == {"x": 1.0, "c": 0.0}
    assert m.decision_function_one([b"0.5", b"a"]) == 11.0


def test_single_row_list_subclass_keeps_custom_indexing(m: ebm_rs.Ebm) -> None:
    class Row(list[Any]):
        def __getitem__(self, index: Any) -> Any:
            return 2.5 if index == 0 else super().__getitem__(index)

    assert m.decision_function_one(Row([0.5, "a"])) == 13.0


def test_pandas_series_as_top_level_input_is_rejected(m: ebm_rs.Ebm) -> None:
    pd = pytest.importorskip("pandas")
    row = pd.Series([0.5, "a"], index=["c", "x"])
    for predict in (m.predict_one, m.predict):
        with pytest.raises(ValueError, match="pandas Series is unsupported"):
            predict(row)
    np.testing.assert_array_equal(m.predict([row]), [11.0])


def test_scalar_text_is_not_a_row_or_column(m: ebm_rs.Ebm) -> None:
    with pytest.raises(TypeError, match="expected a row of feature values"):
        m.predict_one("1a")
    with pytest.raises(TypeError, match="column 'x': expected a 1-D array"):
        m.predict({"x": "1", "c": ["a"]})


@pytest.mark.parametrize("text", ["1a", b"1a", bytearray(b"1a"), "", np.str_("1a")])
def test_scalar_text_is_not_a_batch(m: ebm_rs.Ebm, text: Any) -> None:
    with pytest.raises(TypeError, match="expected a batch of feature values"):
        m.predict(text)


@pytest.mark.parametrize("value", [np.longlong(10), np.ulonglong(2**64 - 1)])
def test_numpy_longlong_scalars_stay_exact(value: np.integer[Any]) -> None:
    j = copy.deepcopy(BASE)
    j["ebm"]["features"][1]["categories"] = [["a", str(2**64 - 1), "10"]]
    m = ebm_rs.Ebm.from_json(json.dumps(j))
    row = [0.5, value]
    want = m.predict_one([0.5, int(value)])
    assert want in (21.0, 31.0)
    assert m.predict_one(row) == want
    np.testing.assert_array_equal(m.predict([row]), [want])


def test_non_native_uint64_keeps_large_values_exact() -> None:
    dtype = np.dtype(np.uint64).newbyteorder("S")
    large = 2**63
    j = copy.deepcopy(BASE)
    j["ebm"]["features"][1]["categories"] = [[str(large), str(-large), "10"]]
    m = ebm_rs.Ebm.from_json(json.dumps(j))
    X = np.array([[1, large], [2, 10]], dtype=dtype)
    np.testing.assert_array_equal(m.predict(X), [12.0, 33.0])
    np.testing.assert_array_equal(m.predict({"x": X[:, 0], "c": X[:, 1]}), [12.0, 33.0])


@pytest.mark.parametrize("dtype", [np.float64, np.int64])
def test_unaligned_contiguous_numpy_input(m: ebm_rs.Ebm, dtype: Any) -> None:
    X = np.ndarray((2, 2), dtype=dtype, offset=1, buffer=bytearray(33), order="F")
    X[:] = [[0, 10], [2, 10]]
    assert X.flags.f_contiguous
    assert not X.flags.aligned
    np.testing.assert_array_equal(m.predict(X), [31.0, 33.0])
    np.testing.assert_array_equal(m.predict({"x": X[:, 0], "c": X[:, 1]}), [31.0, 33.0])


@pytest.mark.parametrize("dtype", [np.int64, object])
def test_numpy_subclass_with_two_dimensional_column_slices(m: ebm_rs.Ebm, dtype: Any) -> None:
    X = np.array([[0, 10], [2, 10]], dtype=dtype).view(np.matrix)
    assert X[:, 0].ndim == 2
    np.testing.assert_array_equal(m.predict(X), [31.0, 33.0])


def test_explain_one_reports_colliding_term_names() -> None:
    j = copy.deepcopy(BASE)
    j["ebm"]["terms"].append({"term_features": ["x"], "scores": [0.0, -1.0, -2.0, -3.0, -4.0]})
    m = ebm_rs.Ebm.from_json(json.dumps(j))
    with pytest.raises(ValueError, match="more than one term is named 'x'"):
        m.explain_one([0.5, "a"])
    np.testing.assert_array_equal(m.explain([[0.5, "a"]]), [[1.0, 10.0, -1.0]])


def test_lists_mixing_numbers_and_text(m: ebm_rs.Ebm) -> None:
    """numpy would turn these into strings ("10.0", "True"); they must stay numbers."""
    rows: list[list[Any]] = [[0.5, 10.0], [True, "a"], [2.5, 10]]
    want = [31.0, 12.0, 33.0]
    assert [m.decision_function_one(r) for r in rows] == want
    np.testing.assert_array_equal(m.decision_function(rows), want)
    np.testing.assert_array_equal(m.decision_function(tuple(tuple(r) for r in rows)), want)
    np.testing.assert_array_equal(
        m.decision_function({"x": [0.5, True, 2.5], "c": [10.0, "a", 10]}), want
    )


# ---- class labels -------------------------------------------------------------


@pytest.mark.parametrize(
    ("classes", "intercept", "want"),
    [([False, True], 5.0, True), ([0.5, 2.5], -5.0, 0.5), ([3, 7], 5.0, 7)],
)
def test_class_label_types(classes: list[Any], intercept: float, want: Any) -> None:
    m = model(classes=classes, intercept=intercept)
    got = m.predict_one([None, None])
    assert got == want
    assert type(got) is type(want)
    assert m.classes is not None
    assert m.classes.tolist() == classes
    assert m.predict([[None, None]]).tolist() == [want]
    assert m.link == "logit"


@pytest.mark.parametrize("other", [0.5, "other", True])
def test_mixed_classes_preserve_types_and_cannot_change_predictions(other: Any) -> None:
    label = 2**53 + 1
    m = model(classes=[label, other], intercept=-1.0)
    assert m.predict_one([None, None]) == label
    assert m.predict([[None, None]]).tolist() == [label]
    classes = m.classes
    assert classes is not None
    assert classes.tolist() == [label, other]
    assert type(classes[0]) is int
    assert type(classes[1]) is type(other)
    classes[0] = 99
    assert m.predict([[None, None]]).tolist() == [label]


@pytest.mark.parametrize(
    ("scores", "probabilities", "label"),
    [
        (["inf", 1, "-inf"], [1.0, 0.0, 0.0], 0),
        ([0, "inf", "inf"], [0.0, 0.5, 0.5], 1),
        (["-inf"] * 3, [1 / 3] * 3, 0),
        ([0, "nan", 1], [math.nan] * 3, 1),
        (["inf", "nan", 0], [math.nan] * 3, 1),
    ],
)
def test_multiclass_nonfinite_scores(
    scores: list[Any], probabilities: list[float], label: int
) -> None:
    j = copy.deepcopy(BASE)
    j["ebm"]["outputs"] = [{"task": "classification", "classes": [0, 1, 2], "link": "mlogit"}]
    j["ebm"]["intercept"] = scores
    j["ebm"]["terms"] = []
    m = ebm_rs.Ebm.from_json(json.dumps(j))
    row = [None, None]
    assert m.predict_one(row) == label
    np.testing.assert_array_equal(m.predict_proba_one(row), probabilities)
    np.testing.assert_array_equal(m.predict([row]), [label])
    np.testing.assert_array_equal(m.predict_proba([row]), [probabilities])


def test_link_names() -> None:
    assert model().link == "identity"
    j = copy.deepcopy(BASE)
    j["ebm"]["outputs"][0]["link"] = "log"
    assert ebm_rs.Ebm.from_json(json.dumps(j)).link == "log"
    j["ebm"]["outputs"] = [{"task": "classification", "classes": [0, 1, 2], "link": "mlogit"}]
    j["ebm"]["intercept"] = [0.0, 0.0, 0.0]
    j["ebm"]["terms"] = []
    assert ebm_rs.Ebm.from_json(json.dumps(j)).link == "mlogit"


@pytest.mark.parametrize("container", ["numpy", "rows", "mapping", "pandas", "arrow"])
def test_intercept_only_model_preserves_batch_size(container: str) -> None:
    j = copy.deepcopy(BASE)
    j["ebm"].update(features=[], terms=[], intercept=[7.0])
    m = ebm_rs.Ebm.from_json(json.dumps(j))
    X: Any = np.empty((3, 0))
    if container == "rows":
        X = [[], [], []]
    elif container == "mapping":
        X = {"extra": [1, 2, 3]}
        np.testing.assert_array_equal(m.predict({"extra": iter(range(3))}), [7.0] * 3)
        assert m.predict({}).shape == (0,)
        with pytest.raises(TypeError, match="expected a 1-D array of values for a column"):
            m.predict({"extra": "123"})
    elif container == "pandas":
        pd = pytest.importorskip("pandas")
        X = pd.DataFrame(index=range(3))
    elif container == "arrow":
        pa = pytest.importorskip("pyarrow")
        X = pa.record_batch({"extra": [1, 2, 3]}).select([])
    np.testing.assert_array_equal(m.predict(X), [7.0, 7.0, 7.0])
    np.testing.assert_array_equal(m.decision_function(X), [7.0, 7.0, 7.0])
    assert m.explain(X).shape == (3, 0)
    with pytest.raises(ValueError, match="predict_proba needs a classification model"):
        m.predict_proba(X)


def test_intercept_only_classifier_preserves_multiclass_output_shapes() -> None:
    j = copy.deepcopy(BASE)
    j["ebm"]["outputs"] = [{"task": "classification", "classes": ["a", "b", "c"], "link": "mlogit"}]
    j["ebm"].update(features=[], terms=[], intercept=[0.0, 2.0, 1.0])
    m = ebm_rs.Ebm.from_json(json.dumps(j))
    rows: list[list[Any]] = [[], []]
    np.testing.assert_array_equal(m.predict(rows), ["b", "b"])
    np.testing.assert_array_equal(m.predict_proba(rows), [m.predict_proba_one([])] * 2)
    assert m.explain(rows).shape == (2, 0, 3)


def test_empty_1d_numpy_array_is_empty_batch(m: ebm_rs.Ebm) -> None:
    assert m.predict(np.array([])).shape == (0,)
    assert m.explain(np.array([])).shape == (0, 2)


def test_intercept_only_model_rejects_unallocatable_output() -> None:
    j = copy.deepcopy(BASE)
    j["ebm"].update(features=[], terms=[], intercept=[7.0])
    m = ebm_rs.Ebm.from_json(json.dumps(j))
    X = np.empty((sys.maxsize // 2, 0), dtype=np.uint8)
    with pytest.raises(ValueError, match="prediction output is too large to allocate"):
        m.predict(X)


@pytest.mark.parametrize("link", ["log", "logit", "mlogit"])
def test_inverse_links_at_interpret_exponential_limits(link: str) -> None:
    utils = pytest.importorskip("interpret.utils")
    for score in [-709.0, -708.25, 708.25, 709.0]:
        j = copy.deepcopy(BASE)
        j["ebm"]["terms"] = []
        j["ebm"]["outputs"][0]["link"] = link
        j["ebm"]["intercept"] = [score]
        if link == "logit":
            j["ebm"]["outputs"][0].update(task="classification", classes=[0, 1])
        elif link == "mlogit":
            j["ebm"]["outputs"][0].update(task="classification", classes=[0, 1, 2])
            j["ebm"]["intercept"] = [0.0, -abs(score), -1.0]
        m = ebm_rs.Ebm.from_json(json.dumps(j))
        row = [None, None]
        scores = m.decision_function([row])
        want = utils.inv_link(scores, link)
        batch = m.predict([row]) if link == "log" else m.predict_proba([row])
        single = m.predict_one(row) if link == "log" else m.predict_proba_one(row)
        np.testing.assert_allclose(batch, want, rtol=1e-14, atol=0)
        np.testing.assert_allclose(single, want[0], rtol=1e-14, atol=0)


@pytest.mark.parametrize("score", ["-inf", "nan", 0.0])
def test_monoclassification_score_validation_and_shape(score: str | float) -> None:
    m = model(classes=["only"], link="monoclassification", intercept=score)
    row = [None, None]
    assert m.predict_one(row) == "only"
    assert m.predict([row, row]).tolist() == ["only", "only"]
    assert m.predict_proba([]).shape == (0, 1)
    if score == 0.0:
        for predict in (lambda: m.predict_proba_one(row), lambda: m.predict_proba([row])):
            with pytest.raises(ValueError, match="scores must be negative infinity or NaN"):
                predict()
    else:
        value = 1.0 if score == "-inf" else math.nan
        np.testing.assert_array_equal(m.predict_proba_one(row), [value])
        np.testing.assert_array_equal(m.predict_proba([row, row]), [[value], [value]])


# ---- Arrow ----------------------------------------------------------------


def test_arrow_numeric_dictionary_and_null_columns(m: ebm_rs.Ebm) -> None:
    pa = pytest.importorskip("pyarrow")
    table = pa.table(
        {
            "x": pa.nulls(3),
            "c": pa.array([10, None, 99], pa.int64()).dictionary_encode(),
        }
    )
    np.testing.assert_array_equal(m.decision_function(table), [30.0, 0.0, 40.0])
    # Float dictionary values are matched like floats: 10.0 is "10", 10.5 unknown.
    floats = pa.table(
        {"x": [0.5, 1.5, 2.5], "c": pa.array([10.0, None, 10.5], pa.float64()).dictionary_encode()}
    )
    np.testing.assert_array_equal(m.decision_function(floats), [31.0, 2.0, 43.0])


def test_arrow_boolean_and_null_dictionary_values(m: ebm_rs.Ebm) -> None:
    pa = pytest.importorskip("pyarrow")
    for values in (pa.array([True, False, None]), pa.nulls(3)):
        encoded = pa.DictionaryArray.from_arrays([0, 1, 2, None], values)
        rows = [[1.5, val] for val in encoded.to_pylist()]
        table = pa.table({"x": [1.5] * len(rows), "c": encoded})
        np.testing.assert_array_equal(m.predict(table), m.predict(rows))


@pytest.mark.parametrize("factory", ["decimal32", "decimal64", "decimal128", "decimal256"])
@pytest.mark.parametrize("scale", [-2, 2, 8])
def test_arrow_decimals_keep_digits_and_scale(factory: str, scale: int) -> None:
    pa = pytest.importorskip("pyarrow")
    values = [Decimal((0, (2, 5, 0), -scale)), Decimal((1, (6, 0), -scale)), None]
    arr = pa.array(values, type=getattr(pa, factory)(9, scale))
    j = copy.deepcopy(BASE)
    j["ebm"]["features"][1]["categories"] = [[str(values[0]), str(values[1]), "10"]]
    m = ebm_rs.Ebm.from_json(json.dumps(j))
    encoded = pa.DictionaryArray.from_arrays([0, 1, None], arr)
    for categorical in (arr, encoded):
        table = pa.table({"x": [0.5] * len(arr), "c": categorical})
        np.testing.assert_array_equal(m.predict(table), [11.0, 21.0, 1.0])
        table_continuous = pa.table({"x": categorical, "c": ["a"] * len(arr)})
        rows = [[v, "a"] for v in values]
        np.testing.assert_array_equal(m.predict(table_continuous), m.predict(rows))


def test_dict_of_numpy_arrays(m: ebm_rs.Ebm) -> None:
    columns = {"x": np.array([0.5, 2.5]), "c": np.array([10, 99], dtype=np.int64)}
    np.testing.assert_array_equal(m.decision_function(columns), [31.0, 43.0])
    texts = {"x": np.array(["0.5", "2.5"]), "c": np.array(["a", "b"])}
    np.testing.assert_array_equal(m.decision_function(texts), [11.0, 23.0])


def test_arrow_unsupported_types(m: ebm_rs.Ebm) -> None:
    pa = pytest.importorskip("pyarrow")
    dates = pa.array([0, 1], pa.date32())
    with pytest.raises(TypeError, match="column 'x': unsupported type Date32"):
        m.decision_function(pa.table({"x": dates, "c": ["a", "b"]}))
    with pytest.raises(TypeError, match="unsupported dictionary values of type Date32"):
        m.decision_function(pa.table({"x": [1.0, 2.0], "c": dates.dictionary_encode()}))


def test_arrow_validates_empty_and_ambiguous_schemas(m: ebm_rs.Ebm) -> None:
    pa = pytest.importorskip("pyarrow")
    empty = pa.Table.from_batches([], schema=pa.schema([("x", pa.float64()), ("c", pa.string())]))
    assert m.decision_function(empty).shape == (0,)
    with pytest.raises(ValueError, match="predict_proba needs a classification model"):
        m.predict_proba(empty)
    with pytest.raises(KeyError, match="no column named 'c'"):
        m.predict(empty.select(["x"]))
    bad = pa.Table.from_batches([], schema=pa.schema([("x", pa.date32()), ("c", pa.string())]))
    with pytest.raises(TypeError, match="column 'x': unsupported type Date32"):
        m.predict(bad)
    duplicates = pa.Table.from_arrays([[0.5], [2.5], ["a"]], names=["x", "x", "c"])
    with pytest.raises(ValueError, match="more than one column named 'x'"):
        m.predict(duplicates)


def test_polars_all_null_column(m: ebm_rs.Ebm) -> None:
    """An all-None polars column has dtype Null; it scores as missing."""
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame({"x": [None, None], "c": ["a", "b"]})
    assert frame.schema["x"] == pl.Null
    np.testing.assert_array_equal(m.decision_function(frame), [10.0, 20.0])
    np.testing.assert_array_equal(m.decision_function(frame.lazy().collect()), [10.0, 20.0])


def test_arrow_binary_columns(m: ebm_rs.Ebm) -> None:
    """Binary columns are ASCII text, as Python bytes are (and as in interpret)."""
    pa = pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    want = m.decision_function([[0.5, "a"], [2.5, "b"]])
    for binary in (pa.binary(), pa.large_binary(), pa.binary_view()):
        table = pa.table(
            {"x": pa.array([b"0.5", b"2.5"], binary), "c": pa.array([b"a", b"b"], binary)}
        )
        np.testing.assert_array_equal(m.decision_function(table), want, err_msg=str(binary))
    codes = pa.array([b"a", b"b"], pa.binary()).dictionary_encode()
    np.testing.assert_array_equal(
        m.decision_function(pa.table({"x": [0.5, 2.5], "c": codes})), want
    )
    np.testing.assert_array_equal(
        m.decision_function(pl.DataFrame({"x": [0.5, 2.5], "c": [b"a", b"b"]})), want
    )
    with pytest.raises(ValueError, match="binary values must be ASCII"):
        m.decision_function(pa.table({"x": [0.5], "c": pa.array(["é".encode()], pa.binary())}))
    with pytest.raises(ValueError, match="bytes values must be ASCII"):
        m.decision_function([[0.5, "é".encode()]])


def test_rows_that_are_not_lists(m: ebm_rs.Ebm) -> None:
    pd = pytest.importorskip("pandas")
    rows = [np.array([0.5, "a"], dtype=object), pd.Series([2.5, "b"]), [1.5, "c"]]
    np.testing.assert_array_equal(m.decision_function(rows), [11.0, 23.0, 22.0])
    with pytest.raises(ValueError, match="a row must be 1-D"):
        m.decision_function([np.zeros((2, 2)), np.zeros((2, 2))])


def test_arrow_record_batch_without_pyarrow_import(
    m: ebm_rs.Ebm, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Objects with only ``__arrow_c_array__`` (no stream), as some libraries give."""
    pa = pytest.importorskip("pyarrow")
    batch = pa.record_batch({"x": [0.5, 2.5], "c": ["a", None]})

    class OnlyArray:
        def __arrow_c_array__(self, requested_schema: Any = None) -> Any:
            return batch.__arrow_c_array__(requested_schema)

    monkeypatch.setitem(sys.modules, "pyarrow", None)
    np.testing.assert_array_equal(m.decision_function(OnlyArray()), [11.0, 3.0])


# ---- errors -------------------------------------------------------------------


def test_input_shape_errors(m: ebm_rs.Ebm) -> None:
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame([[1.0, "a", 2.0]], columns=["x", "c", "x"])
    with pytest.raises(ValueError, match="more than one column named 'x'"):
        m.decision_function(df)
    with pytest.raises(ValueError, match="each column must be 1-D"):
        m.decision_function({"x": np.array([[1.0]]), "c": ["a"]})
    with pytest.raises(TypeError, match="each column must be 1-D"):
        m.decision_function({"x": [[1.0]], "c": ["a"]})
    with pytest.raises(TypeError, match="flat sequence"):
        m.decision_function([[[1.0], "a"]])
    # A flat sequence is one row (interpret's rule for 1-D input)...
    np.testing.assert_array_equal(
        m.decision_function(["ab", "cd"]), m.decision_function([["ab", "cd"]])
    )
    np.testing.assert_array_equal(m.decision_function([0.5, "b"]), [21.0])
    with pytest.raises(ValueError, match="single row of 1 values"):
        m.decision_function([1.0])
    with pytest.raises(ValueError, match="mixes rows and single values"):
        m.decision_function([[0.5, "a"], 2.0])
    with pytest.raises(ValueError, match="3 columns but the model has 2"):
        m.decision_function([[1.0, "a"], [1.0, "a", 3]])
    with pytest.raises(KeyError, match="no column named 'c'"):
        m.decision_function({"x": [1.0]})


def test_lists_mixing_floats_and_large_integers() -> None:
    """numpy turns [0.5, 10**16] into floats; the integer must stay exact."""
    j = copy.deepcopy(BASE)
    j["ebm"]["features"][1]["categories"] = [
        [
            "10000000000000000",
            "1e+16",
            "1152921504606846976",
            "9007199254740992",
            "9007199254740993",
        ]
    ]
    j["ebm"]["terms"][1]["scores"] = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    m = ebm_rs.Ebm.from_json(json.dumps(j))
    # From 2^53 (where floats stop being exact) to 2^63 (where numpy stops
    # converting to float64).
    rows = [[0.5, 10**16], [0.5, 1e16], [2.5, 2**60], [0.5, 2**53 + 1], [1.5, 2**63 + 1]]
    want = [11.0, 21.0, 33.0, 51.0, 62.0]
    assert [m.decision_function_one(r) for r in rows] == want
    # Each row on its own too: one large value in a batch would keep the whole
    # list as objects and hide the conversion of the others.
    for r, w in zip(rows, want, strict=True):
        np.testing.assert_array_equal(m.decision_function([r]), [w], err_msg=str(r))
        np.testing.assert_array_equal(m.decision_function({"x": [r[0]], "c": [r[1]]}), [w])
    np.testing.assert_array_equal(m.decision_function(rows), want)


def test_object_columns_keep_values_python_considers_equal() -> None:
    """pandas would merge values that compare equal in Python (10**16 == 1e16, and
    np.float32(0) == -5e-85 under numpy's float32 comparison) but bin apart."""
    pd = pytest.importorskip("pandas")
    j = copy.deepcopy(BASE)
    j["ebm"]["features"][1]["categories"] = [["10000000000000000", "1e+16", "0"]]
    m = ebm_rs.Ebm.from_json(json.dumps(j))
    # One frame per pair: a value that takes the exact path for the whole column
    # would hide a merge in the other pair.
    # The float32 merge also needs a hash collision: this value (found by
    # Hypothesis) has one with np.float32(0) in pandas' hash table.
    tiny = -4.969795291171208e-85
    for pair, want in [([10**16, 1e16], [11.0, 21.0]), ([np.float32(0.0), tiny], [31.0, 41.0])]:
        frame = pd.DataFrame({"x": [0.5, 0.5], "c": pair}, dtype=object)
        assert [m.decision_function_one(r) for r in frame.to_numpy().tolist()] == want
        np.testing.assert_array_equal(m.decision_function(frame), want, err_msg=str(pair))


def test_integer_columns(m: ebm_rs.Ebm) -> None:
    """Integer columns stay exact; the category "10" is matched by its digits."""
    pd = pytest.importorskip("pandas")
    want = [31.0, 2.0, 40.0]
    X = np.array([[0, 10], [1, 11], [7, -10]], dtype=np.int64)
    np.testing.assert_array_equal(m.decision_function(X), [31.0, 42.0, 43.0])
    frame = pd.DataFrame(
        {"x": pd.array([0, 1, None], "Int64"), "c": pd.array([10, None, 3], "Int64")}
    )
    np.testing.assert_array_equal(m.decision_function(frame), [31.0, 2.0, 40.0])
    raw: Any = m._model
    ints = ("integers", np.array([0, 1, 2], np.int64), np.array([False, False, True]))
    codes = ("integers", np.array([10, 0, 3], np.int64), np.array([False, True, False]))
    np.testing.assert_array_equal(raw.score_columns("decision_function", [ints, codes]), want)
    with pytest.raises(ValueError, match="missing mask of length 2"):
        raw.score_columns(
            "decision_function",
            [("integers", np.array([0, 1, 2], np.int64), np.array([False, True])), codes],
        )


def test_other_sequences_and_array_likes(m: ebm_rs.Ebm) -> None:
    """Any iterable of rows is read value by value; array-likes use their dtype."""

    class ArrayLike:
        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
            return np.array([[0.5, 10.0], [2.5, 99.0]])

    np.testing.assert_array_equal(m.decision_function(ArrayLike()), [31.0, 43.0])
    rows = ([0.5, 10], [2.5, "a"])
    np.testing.assert_array_equal(m.decision_function(iter(rows)), [31.0, 13.0])
    np.testing.assert_array_equal(m.decision_function(r for r in rows), [31.0, 13.0])
    with pytest.raises(TypeError, match="list or tuple of rows"):
        m._model.score_rows("decision_function", 5)  # type: ignore[arg-type]


def test_low_level_errors(m: ebm_rs.Ebm) -> None:
    """Checks in the compiled module that the Python wrapper normally guards."""
    raw: Any = m._model  # deliberately bypasses the typed wrapper
    x = ("numbers", np.array([1.0]))
    c = ("values", ["a"])
    assert raw.n_scores == 1
    assert "regression" in repr(raw)
    with pytest.raises(ValueError, match="unknown operation 'bogus'"):
        raw.score_columns("bogus", [x, c])
    with pytest.raises(ValueError, match="got 1 columns but the model has 2 features"):
        raw.score_columns("decision_function", [x])
    with pytest.raises(ValueError, match="unknown column kind 'weird'"):
        raw.score_columns("decision_function", [x, ("weird", [])])
    with pytest.raises(TypeError, match="column spec must be a tuple"):
        raw.score_columns("decision_function", [x, ["values", ["a"]]])


def test_nan_and_inf_scores_survive_the_round_trip() -> None:
    j = copy.deepcopy(BASE)
    j["ebm"]["terms"][0]["scores"] = ["nan", "+inf", "-inf", 3, 4]
    m = ebm_rs.Ebm.from_json(json.dumps(j))
    out = m.decision_function([[0.5, None], [1.5, None], [None, None]])
    assert out[0] == math.inf
    assert out[1] == -math.inf
    assert math.isnan(out[2])


@pytest.mark.parametrize(
    "kind",
    ["cut", "timestamp", "timestamp ns", "zoned", "timedelta", "date", "floats and text", "bools"],
)
def test_pandas_categories_are_named_as_in_interpret(kind: str) -> None:
    """Else a model trained on such a column would find every row unknown."""
    glassbox = pytest.importorskip("interpret.glassbox")
    pd = pytest.importorskip("pandas")
    codes = np.arange(200) * 7 % 4
    days = pd.date_range("2024-01-01 10:30", periods=4)
    categories = {
        "cut": pd.cut(np.linspace(0.0, 1.7, 9), 4).categories,
        "timestamp": days,
        "timestamp ns": pd.DatetimeIndex(days.to_numpy().astype("datetime64[ns]")),
        "zoned": days.tz_localize("Europe/Paris"),
        "timedelta": pd.timedelta_range("1h", periods=4),
        "date": pd.Index(days.date, dtype=object),
        "floats and text": pd.Index([2.0, "a", np.float32(0.1), -0.0], dtype=object),
        "bools": pd.Index([True, "a", 7, np.False_], dtype=object),
    }[kind]
    X = pd.DataFrame({"x": pd.Categorical.from_codes(codes, categories)})
    y = codes.astype(float)
    settings: dict[str, Any] = {"outer_bags": 1, "interactions": 0, "max_rounds": 300}
    reference = glassbox.ExplainableBoostingRegressor(n_jobs=1, **settings).fit(X, y)
    text = io.StringIO()
    reference.to_json(text)
    expected = reference.predict(X)
    assert np.ptp(expected) > 1
    np.testing.assert_allclose(
        ebm_rs.Ebm.from_json(text.getvalue()).predict(X), expected, rtol=1e-9
    )
    ours = ebm_rs.ExplainableBoostingRegressor(**settings).fit(X, y)
    assert ours.ebm_.bins[0][0] == reference.bins_[0][0]
    np.testing.assert_allclose(ours.predict(X), expected, atol=0.2)


def test_missing_columns_raise_key_errors(m: ebm_rs.Ebm) -> None:
    """Of the same type and message for every input matched by name."""
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    columns = {"x": [0.5, 1.5]}
    table = pa.table(columns)
    many = pa.table({"x": np.zeros(100_000)}).to_batches(max_chunksize=1_000)
    for x in (
        columns,
        pd.DataFrame(columns),
        pl.DataFrame(columns),
        table,
        table[:0],
        table.to_batches()[0],
        pa.Table.from_batches(many),
    ):
        for call in (m.predict, m.explain, m.bin_rows, lambda x: m.predict(x, init_score=m)):
            for parallel in (True, False):
                method: Any = call
                options = {} if call.__name__ == "<lambda>" else {"parallel": parallel}
                with pytest.raises(KeyError) as missing:
                    method(x, **options)
                assert missing.value.args == ("input has no column named 'c'",)
    for row in ({"x": 0.5}, UserDict(x=0.5)):
        with pytest.raises(KeyError) as missing:
            m.predict_one(row)
        assert missing.value.args == ("row has no value for feature 'c'",)


def test_errors_of_a_row_mapping_are_kept(m: ebm_rs.Ebm) -> None:
    class Broken(UserDict):  # type: ignore[type-arg]
        def __getitem__(self, key: str) -> float:
            raise RuntimeError(f"can't read {key}")

    with pytest.raises(RuntimeError, match="can't read x"):
        m.predict_one(Broken(x=0.5, c="a"))


def test_unsupported_types_raise_type_errors(m: ebm_rs.Ebm) -> None:
    """For every kind of table; values that can't be read stay value errors."""
    pa = pytest.importorskip("pyarrow")
    pd = pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    df = pd.DataFrame({"x": pd.to_datetime(["2024-01-01", "2024-01-02"]), "c": ["a", "b"]})
    y = [1.0, 2.0]
    for table in (df, pa.Table.from_pandas(df), pl.from_pandas(df)):
        with pytest.raises(TypeError, match="column 'x': unsupported"):
            m.predict(table)
        with pytest.raises(TypeError, match="column 'x': unsupported"):
            m.bin_rows(table)
        with pytest.raises(TypeError, match="column 'x': unsupported"):
            ebm_rs.ExplainableBoostingRegressor(max_rounds=2, outer_bags=1).fit(table, y)
    binary = pa.table({"x": [1.0], "c": pa.array([b"\xff"])})
    with pytest.raises(ValueError, match="column 'c': binary values must be ASCII"):
        m.predict(binary)


def test_row_keys_go_by_their_text() -> None:
    """As the keys of a dict of columns do."""
    X = np.array([[0.0, 1.0], [2.0, 5.0], [4.0, 3.0], [6.0, 7.0]] * 25)
    trained = ebm_rs.ExplainableBoostingRegressor(max_rounds=20, outer_bags=1, interactions=0)
    model = trained.fit({0: X[:, 0], 1: X[:, 1]}, X[:, 0] - X[:, 1]).ebm_
    assert model.feature_names == ["0", "1"]
    expected = model.predict_one([2.0, 5.0])
    assert expected == model.predict({0: [2.0], 1: [5.0]})[0]
    assert expected != model.predict_one([5.0, 2.0])
    rows: list[Any] = [{0: 2.0, 1: 5.0}, {"0": 2.0, 1: 5.0}, {np.int64(0): 2.0, "1": 5.0}]
    # The text itself comes first.
    rows.append({0: 9.0, "0": 2.0, 1: 5.0})
    for row in rows:
        for one in (row, UserDict(row)):
            assert model.predict_one(one) == expected
            assert model.explain_one(one) == model.explain_one([2.0, 5.0])
    for one in ({0: 2.0}, UserDict({0: 2.0})):
        with pytest.raises(KeyError) as missing:
            model.predict_one(one)
        assert missing.value.args == ("row has no value for feature '1'",)
