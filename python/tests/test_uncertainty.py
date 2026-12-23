"""``predict_with_uncertainty``, compared with interpret's."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import ebm_rs

glassbox = pytest.importorskip("interpret.glassbox")

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
N = 700  # past one chunk of 512 rows


def fitted(kind: str, seed: int = 0, bags: int = 5) -> tuple[pd.DataFrame, Any]:
    """Rows with missing values and categories, and interpret's model of them."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "a": np.where(rng.random(N) < 0.1, np.nan, rng.normal(size=N)),
            "b": rng.normal(size=N),
            "c": rng.choice(["x", "y", "z"], N),
        }
    )
    z = X["a"].fillna(1) * X["b"] + (X["c"] == "x") + rng.normal(size=N)
    settings: dict[str, Any] = {"outer_bags": bags, "max_rounds": 30, "interactions": 2}
    if kind == "binary":
        model = glassbox.ExplainableBoostingClassifier(n_jobs=1, **settings)
        y = (z > 0).astype(int)
    elif kind == "multiclass":
        model = glassbox.ExplainableBoostingClassifier(n_jobs=1, **settings)
        y = np.digitize(z, [-1, 1])
    else:
        objective = "rmse" if kind == "regression" else "poisson_deviance"
        model = glassbox.ExplainableBoostingRegressor(n_jobs=1, objective=objective, **settings)
        y = z if kind == "regression" else rng.poisson(np.exp(z / 4))
    return X, model.fit(X, y)


def converted(model: Any) -> ebm_rs.Ebm:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ebm_rs.Ebm.from_interpret(model, keep_all_fields=True)


def close(got: Any, want: Any) -> None:
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("bags", [1, 5])
@pytest.mark.parametrize("kind", ["binary", "regression", "poisson"])
def test_matches_interpret(kind: str, bags: int) -> None:
    pa = pytest.importorskip("pyarrow")
    X, reference = fitted(kind, bags=bags)
    model = converted(reference)
    init = np.random.default_rng(1).normal(size=N)
    unseen = X.assign(c="never seen")
    table = pa.Table.from_pandas(X)
    chunked = pa.Table.from_batches(table.to_batches(max_chunksize=97))
    for parallel in (True, False):
        for x in (X, table, chunked, X.to_numpy(object).tolist()):
            got = model.predict_with_uncertainty(x, parallel=parallel)
            assert got.shape == (N, 2)
            close(got, reference.predict_with_uncertainty(X))
            got = model.predict_with_uncertainty(x, init, parallel=parallel)
            close(got, reference.predict_with_uncertainty(X, init))
        got = model.predict_with_uncertainty(unseen, parallel=parallel)
        close(got, reference.predict_with_uncertainty(unseen))
    close(
        model.predict_with_uncertainty(X, model),
        reference.predict_with_uncertainty(X, reference),
    )
    assert model.predict_with_uncertainty(X[:0]).shape == (0, 2)
    assert (got[:, 1] > 0).all() == (bags > 1)


def test_many_rows_give_the_same_on_every_core() -> None:
    X, reference = fitted("binary")
    model = converted(reference)
    many = pd.concat([X] * 60, ignore_index=True)
    want = np.tile(model.predict_with_uncertainty(X, parallel=False), (60, 1))
    for parallel in (True, False):
        np.testing.assert_array_equal(model.predict_with_uncertainty(many, parallel=parallel), want)


def test_infinite_initial_scores_have_no_deviation() -> None:
    """As in interpret: a model certain of a row gives it an infinite score."""
    tree = pytest.importorskip("sklearn.tree")
    X, reference = fitted("binary")
    X = X.assign(a=X["a"].fillna(0), c=0.0)
    base = tree.DecisionTreeClassifier(random_state=0).fit(X, X["b"] > 0)
    want = reference.predict_with_uncertainty(X, base)
    assert np.isnan(want[:, 1]).all()
    close(converted(reference).predict_with_uncertainty(X, base), want)


def test_edited_copied_and_saved_models(tmp_path: Path) -> None:
    X, reference = fitted("regression")
    model = converted(reference)
    before = model.predict_with_uncertainty(X)
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(model)).predict_with_uncertainty(X),  # noqa: S301
        before,
    )
    for term in range(len(model.term_names)):
        model.set_term_scores(term, model.term_scores(term))
    model.set_intercept(model.intercept)
    after = model.predict_with_uncertainty(X)
    close(after, np.c_[model.decision_function(X), np.zeros(N)])
    model.save(tmp_path / "edited.json")
    saved = ebm_rs.Ebm.load(tmp_path / "edited.json", keep_all_fields=True)
    np.testing.assert_array_equal(saved.predict_with_uncertainty(X), after)


def test_estimators_have_it() -> None:
    X, _ = fitted("regression")
    reg = ebm_rs.ExplainableBoostingRegressor(outer_bags=3, max_rounds=30).fit(X, X["b"])
    got = reg.predict_with_uncertainty(X)
    close(got[:, 0], reg.predict(X))
    assert (got[:, 1] > 0).all()
    close(reg.predict_with_uncertainty(X, np.ones(N)), np.add(got, [1, 0]))


def test_models_that_cant() -> None:
    X, reference = fitted("binary")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ebm_rs.Ebm.from_interpret(reference)
    with pytest.raises(ValueError, match="keep_all_fields"):
        model.predict_with_uncertainty(X)
    X, reference = fitted("multiclass")
    with pytest.raises(ValueError, match="one score per row, and this one has 3"):
        converted(reference).predict_with_uncertainty(X)


def test_a_model_without_features() -> None:
    model = ebm_rs.Ebm.from_json(
        '{"version": "1.0", "ebm": {"outputs": [{"task": "regression", "link": "identity"}],'
        '"intercept": [2.0], "bagged_intercept": [1.0, 3.0], "features": [], "terms": []}}',
        keep_all_fields=True,
    )
    np.testing.assert_array_equal(
        model.predict_with_uncertainty({"x": [0, 0, 0]}, [0, 1, 2]), [[2, 1], [3, 1], [4, 1]]
    )
