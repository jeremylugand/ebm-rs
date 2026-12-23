"""Features no term reads: they aren't needed in ``X``, nor read."""

from __future__ import annotations

import copy
import pickle
import warnings
from collections import UserDict
from typing import Any

import numpy as np
import pandas as pd
import pytest

import ebm_rs

glassbox = pytest.importorskip("interpret.glassbox")

N = 600


@pytest.fixture(scope="module")
def trained() -> tuple[pd.DataFrame, Any, ebm_rs.Ebm]:
    """Rows, and interpret's model of them that reads ``b`` and ``c`` only."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(N, 3)), columns=["a", "b", "z"])
    X.insert(2, "c", rng.choice(["u", "v"], N))
    y = X["a"] + X["b"] + (X["c"] == "u")
    reference = glassbox.ExplainableBoostingRegressor(
        interactions=0, outer_bags=2, max_rounds=20, n_jobs=1
    ).fit(X, y)
    reference.remove_terms(["a", "z"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return X, reference, ebm_rs.Ebm.from_interpret(reference, keep_all_fields=True)


def tables(X: pd.DataFrame) -> list[Any]:
    pa = pytest.importorskip("pyarrow")
    table = pa.Table.from_pandas(X, preserve_index=False)
    return [X, X.to_dict("list"), table, table.to_batches()[0]]


def test_they_can_be_left_out(trained: tuple[pd.DataFrame, Any, ebm_rs.Ebm]) -> None:
    X, reference, model = trained
    few = X[["c", "b"]]
    want = reference.predict(few.to_dict("list"))
    np.testing.assert_allclose(want, reference.predict(X), rtol=1e-12)
    for x in tables(few):
        np.testing.assert_allclose(model.predict(x), want, rtol=1e-12)
        for method in (model.explain, model.predict_with_uncertainty):
            np.testing.assert_array_equal(method(x), method(X))
        np.testing.assert_array_equal(model.predict(model.bin_rows(x)), model.predict(X))
        np.testing.assert_array_equal(model.predict(x, model), model.predict(X, model))
        np.testing.assert_array_equal(model.predict(x[:0] if x is few else {"b": [], "c": []}), [])
    row = few.iloc[0].to_dict()
    for one in (row, UserDict(row)):
        for m in (model, copy.copy(model), pickle.loads(pickle.dumps(model))):  # noqa: S301
            assert m.predict_one(one) == model.predict(X)[0]


def test_their_values_are_not_read(trained: tuple[pd.DataFrame, Any, ebm_rs.Ebm]) -> None:
    X, reference, model = trained
    want = model.predict(X)
    lists: Any = [[1]] * N
    unreadable = X.assign(a=pd.Timestamp("2024-01-01"), z=lists)
    np.testing.assert_allclose(reference.predict(unreadable), want, rtol=1e-12)
    rows = unreadable.astype(object).to_numpy()
    for x in (*tables(unreadable), rows, rows.tolist()):
        np.testing.assert_array_equal(model.predict(x), want)
    assert model.predict_one(rows[0].tolist()) == want[0]
    assert model.predict_one(unreadable.iloc[0].to_dict()) == want[0]


def test_the_others_are_still_needed(trained: tuple[pd.DataFrame, Any, ebm_rs.Ebm]) -> None:
    X, _, model = trained
    for x in tables(X[["a", "b", "z"]]):
        with pytest.raises((KeyError, ValueError), match="no column named 'c'"):
            model.predict(x)
    with pytest.raises(KeyError, match="no value for feature 'c'"):
        model.predict_one({"b": 1.0})
    # By position, every feature keeps its place.
    with pytest.raises(ValueError, match="X has 2 columns but the model has 4 features"):
        model.predict(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="row has 2 values but the model has 4 features"):
        model.predict_one([1.0, "u"])


def test_a_model_without_terms(trained: tuple[pd.DataFrame, Any, ebm_rs.Ebm]) -> None:
    X, reference, _ = trained
    reference = copy.deepcopy(reference)
    reference.remove_terms(["b", "c"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ebm_rs.Ebm.from_interpret(reference)
    for x in (*tables(X), *tables(X[["b"]]), {"other": range(N)}):
        np.testing.assert_array_equal(model.predict(x), np.full(N, model.intercept[0]))
        assert model.explain(x).shape == (N, 0)
    assert model.predict_one({}) == model.intercept[0]
