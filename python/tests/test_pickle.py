"""Pickling and copying models and fitted estimators: the same scores to the
bit, the same fields, edits kept, and copies that don't share edits."""

from __future__ import annotations

import copy
import io
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ebm_rs import Ebm, ExplainableBoostingClassifier, ExplainableBoostingRegressor

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
MODELS = sorted(p.name.removesuffix(".model.json") for p in FIXTURES.glob("*.model.json"))


def by_pickle(protocol: int) -> Callable[[Any], Any]:
    return lambda obj: pickle.loads(pickle.dumps(obj, protocol=protocol))  # noqa: S301 - our own bytes


COPIES: list[Any] = [
    *(pytest.param(by_pickle(p), id=f"pickle{p}") for p in range(pickle.HIGHEST_PROTOCOL + 1)),
    pytest.param(copy.deepcopy, id="deepcopy"),
    pytest.param(copy.copy, id="copy"),
]


def rows(model: Ebm, n: int = 200) -> list[list[Any]]:
    """Rows of values from each feature's bins, missing and unknown included."""
    rng = np.random.default_rng(0)
    columns: list[list[Any]] = []
    for bins in model.bins:
        b = bins[0]
        pool = [*b, "never seen"] if isinstance(b, dict) else [*b.tolist(), 1e300, -1e300]
        columns.append([[*pool, None][i] for i in rng.integers(len(pool) + 1, size=n)])
    return [list(r) for r in zip(*columns, strict=True)]


def assert_same(a: Ebm, b: Ebm) -> None:
    X = rows(a)
    # Bytes: -0.0 and 0.0 differ, and NaN equals itself.
    assert a.decision_function(X).tobytes() == b.decision_function(X).tobytes()
    assert a.explain(X).tobytes() == b.explain(X).tobytes()
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert a.predict(X).dtype == b.predict(X).dtype
    assert a.to_json() == b.to_json()
    for t in range(len(a.term_names)):
        for get in (Ebm.standard_deviations, Ebm.bin_weights):
            x, y = get(a, t), get(b, t)
            assert (x is None) == (y is None)
            if x is not None and y is not None:
                assert x.tobytes() == y.tobytes()


@pytest.mark.parametrize("duplicate", COPIES)
@pytest.mark.parametrize("keep_all_fields", [False, True])
@pytest.mark.parametrize("name", MODELS)
def test_models(name: str, keep_all_fields: bool, duplicate: Callable[[Any], Any]) -> None:
    model = Ebm.load(FIXTURES / f"{name}.model.json", keep_all_fields=keep_all_fields)
    back = duplicate(model)
    assert type(back) is Ebm
    assert_same(model, back)


@pytest.mark.parametrize("duplicate", COPIES)
@pytest.mark.parametrize("keep_all_fields", [False, True])
def test_edits_survive_and_are_not_shared(
    keep_all_fields: bool, duplicate: Callable[[Any], Any]
) -> None:
    model = Ebm.load(FIXTURES / "multiclass.model.json", keep_all_fields=keep_all_fields)
    original = model.to_json()
    scores = model.term_scores(0).copy()
    scores[1:] = 0.1 + 0.2
    scores[0] = -0.0
    model.set_term_scores(0, scores)
    model.set_intercept(model.intercept + 1 / 3)
    edited = model.to_json()
    assert edited != original

    back = duplicate(model)
    assert back.term_scores(0).tobytes() == scores.tobytes()
    assert_same(model, back)
    # Editing either one leaves the other as it was.
    back.set_term_scores(0, np.ones_like(scores))
    assert model.to_json() == edited
    model.set_intercept(np.zeros_like(model.intercept))
    np.testing.assert_array_equal(back.term_scores(0), 1.0)
    assert (back.intercept != 0.0).any()


@pytest.mark.parametrize("duplicate", COPIES)
@pytest.mark.parametrize("task", ["binary", "text", "regression"])
def test_fitted_estimators(task: str, duplicate: Callable[[Any], Any]) -> None:
    rng = np.random.default_rng(0)
    X = {"x": rng.normal(size=300), "color": rng.choice(["red", "green"], 300)}
    signal = X["x"] + (X["color"] == "red")
    settings: dict[str, Any] = {"outer_bags": 2, "max_rounds": 50}
    if task == "regression":
        estimator: Any = ExplainableBoostingRegressor(**settings).fit(X, signal)
    else:
        y = signal > 0 if task == "binary" else np.where(signal > 0, "yes", "no")
        estimator = ExplainableBoostingClassifier(**settings).fit(X, y)
    back = duplicate(estimator)
    assert back.get_params() == estimator.get_params()
    np.testing.assert_array_equal(back.predict(X), estimator.predict(X))
    np.testing.assert_array_equal(back.feature_names_in_, estimator.feature_names_in_)
    if task != "regression":
        np.testing.assert_array_equal(back.classes_, estimator.classes_)
    assert_same(estimator.ebm_, back.ebm_)
    assert back.ebm_.standard_deviations(0) is not None


def test_unfitted_estimator() -> None:
    back = by_pickle(5)(ExplainableBoostingClassifier(outer_bags=3))
    assert back.outer_bags == 3
    assert not hasattr(back, "ebm_")


def test_joblib() -> None:
    joblib = pytest.importorskip("joblib")
    model = Ebm.load(FIXTURES / "binary.model.json", keep_all_fields=True)
    file = io.BytesIO()
    joblib.dump(model, file)
    file.seek(0)
    assert_same(model, joblib.load(file))
