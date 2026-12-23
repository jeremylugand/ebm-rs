"""Training with other objectives than squared error, and from initial scores
(offsets): against interpret, and through every way to give them."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ebm_rs import Ebm, ExplainableBoostingClassifier, ExplainableBoostingRegressor

FAST: dict[str, Any] = {"outer_bags": 2, "max_rounds": 300}
OBJECTIVES = ["poisson_deviance", "gamma_deviance", "tweedie_deviance:variance_power=1.4"]
POWERS = dict(zip(OBJECTIVES, [1.0, 2.0, 1.4], strict=True))


def claims(n: int, seed: int = 0) -> dict[str, Any]:
    """Policies with an exposure, their number of claims, the mean cost of a
    claim, and the total cost."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 3))
    rate = np.exp(-1.0 + np.sin(6 * X[:, 0]) + (X[:, 1] > 0.7) * 0.8)
    exposure = rng.uniform(0.1, 1, n)
    count = rng.poisson(rate * exposure)
    return {
        "X": X,
        "offset": np.log(exposure),
        "exposure": exposure,
        "poisson_deviance": count.astype(float),
        "gamma_deviance": rng.gamma(2, rate * exposure / 2) + 1e-9,
        "tweedie_deviance:variance_power=1.4": rng.gamma(2 * count + 1e-300, 1.0) * (count > 0),
    }


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("offset", [False, True])
def test_as_accurate_as_interpret(objective: str, offset: bool) -> None:
    glassbox = pytest.importorskip("interpret.glassbox")
    metrics = pytest.importorskip("sklearn.metrics")
    d = claims(8000)
    train, test = slice(0, 4000), slice(4000, None)
    X, y = d["X"], d[objective]
    init = d["offset"] if offset else np.zeros(8000)
    settings: dict[str, Any] = {"objective": objective, "outer_bags": 4, "interactions": 1}
    deviances = []
    for model in (
        ExplainableBoostingRegressor(**settings),
        glassbox.ExplainableBoostingRegressor(**settings, n_jobs=1),
    ):
        model.fit(X[train], y[train], init_score=init[train])
        predicted = model.predict(X[test], init[test])
        assert (predicted > 0).all()
        deviances.append(metrics.mean_tweedie_deviance(y[test], predicted, power=POWERS[objective]))
    constant = metrics.mean_tweedie_deviance(
        y[test], np.full(4000, y[train].mean()), power=POWERS[objective]
    )
    ours, reference = deviances
    assert ours < constant
    assert ours < reference + 0.05 * (constant - reference)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_one_step_matches_interpret(objective: str) -> None:
    """Without bags nor random splits, a single step on a feature with two
    values is the same Newton step, from the same intercept."""
    glassbox = pytest.importorskip("interpret.glassbox")
    d = claims(400, seed=1)
    X = (d["X"][:, 1:2] > 0.7).astype(float)
    settings: dict[str, Any] = {
        "objective": objective,
        "outer_bags": 1,
        "validation_size": 0,
        "max_rounds": 1,
        "smoothing_rounds": 0,
        "interactions": 0,
        "early_stopping_rounds": 0,
    }
    ours = ExplainableBoostingRegressor(**settings).fit(X, d[objective], init_score=d["offset"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = glassbox.ExplainableBoostingRegressor(**settings)
        reference.fit(X, d[objective], init_score=d["offset"])
    # interpret starts from an intercept that 25 damped steps bring within
    # 0.1% of the best one, and computes with coarser exponentials.
    scores = ours.term_scores(0)
    np.testing.assert_allclose(scores[1:3], reference.term_scores_[0][1:3], rtol=2e-2)
    assert ours.intercept_ == pytest.approx(reference.intercept_, abs=1e-4)


def test_an_offset_is_the_exposure_as_a_weight() -> None:
    """For Poisson, claims with the log of the exposure as an offset have the
    same likelihood as the frequency with the exposure as a weight."""
    d = claims(6000)
    settings: dict[str, Any] = {"objective": "poisson_deviance", "outer_bags": 4, "interactions": 0}
    offset = ExplainableBoostingRegressor(**settings)
    offset.fit(d["X"], d["poisson_deviance"], init_score=d["offset"])
    weight = ExplainableBoostingRegressor(**settings)
    weight.fit(d["X"], d["poisson_deviance"] / d["exposure"], sample_weight=d["exposure"])
    # Cuts and early stopping follow the weights, so not exactly.
    ratio = offset.predict(d["X"]) / weight.predict(d["X"])
    assert np.abs(np.log(ratio)).mean() < 0.05
    # Both add up to the claims.
    total = d["poisson_deviance"].sum()
    assert offset.predict(d["X"], d["offset"]).sum() == pytest.approx(total)
    assert (weight.predict(d["X"]) * d["exposure"]).sum() == pytest.approx(total)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_loads_in_interpret(objective: str, tmp_path: Path) -> None:
    glassbox = pytest.importorskip("interpret.glassbox")
    d = claims(600)
    model = ExplainableBoostingRegressor(objective=objective, **FAST)
    model.fit(d["X"], d[objective], init_score=d["offset"])
    assert model.ebm_.link == "log"
    path = tmp_path / "model.json"
    model.save(path)
    predicted = model.predict(d["X"], d["offset"])
    np.testing.assert_array_equal(Ebm.load(path).predict(d["X"], d["offset"]), predicted)
    if not hasattr(glassbox.ExplainableBoostingRegressor, "_from_json"):
        pytest.skip("interpret no longer has _from_json")
    reference = glassbox.ExplainableBoostingRegressor()._from_json(str(path))
    np.testing.assert_allclose(reference.predict(d["X"], d["offset"]), predicted, rtol=1e-12)


def test_a_model_as_initial_scores() -> None:
    """A model gives the same as its scores, for each kind of model."""
    linear = pytest.importorskip("sklearn.linear_model")
    d = claims(600)
    X, count = d["X"], d["poisson_deviance"]
    poisson = {"objective": "poisson_deviance"}
    logistic = linear.LogisticRegression
    cases: list[tuple[type[Any], dict[str, Any], Any, Any, Any]] = [
        (ExplainableBoostingRegressor, {}, count, linear.LinearRegression(), lambda p: p),
        (ExplainableBoostingRegressor, poisson, count, linear.PoissonRegressor(), np.log),
        (
            ExplainableBoostingClassifier,
            {},
            count > 0,
            logistic(),
            lambda p: np.log(p[:, 1] / p[:, 0]),
        ),
        (ExplainableBoostingClassifier, {}, np.minimum(count, 2), logistic(), np.log),
    ]
    for estimator, settings, y, base, link in cases:
        base.fit(X, y)
        classifier = estimator is ExplainableBoostingClassifier
        scores = link(base.predict_proba(X) if classifier else base.predict(X))
        from_scores = estimator(**settings, **FAST).fit(X, y, init_score=scores)
        from_model = estimator(**settings, **FAST).fit(X, y, init_score=base)
        predict = "predict_proba" if classifier else "predict"
        np.testing.assert_allclose(
            getattr(from_model, predict)(X, base),
            getattr(from_scores, predict)(X, scores),
            rtol=1e-6,
        )
        # Fitted on top of the scores: they are needed to predict well.
        assert not np.allclose(
            getattr(from_model, predict)(X), getattr(from_model, predict)(X, base)
        )


def test_every_input_type_takes_initial_scores() -> None:
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    d = claims(500)
    columns = {name: d["X"][:, j] for j, name in enumerate("abc")}
    y, offset = d["poisson_deviance"], d["offset"]
    models = [
        ExplainableBoostingRegressor(objective="poisson_deviance", **FAST)
        .fit(X, y, init_score=init)
        .to_json()
        for X, init in [
            (columns, offset),
            (pd.DataFrame(columns), pd.Series(offset)),
            (pa.table(columns), offset.reshape(-1, 1)),
            (columns, offset.tolist()),
        ]
    ]
    assert len(set(models)) == 1


@pytest.mark.parametrize(
    ("objective", "y", "init", "match"),
    [
        ("poisson_deviance", [1, -1, 0], None, "0 or more"),
        ("tweedie_deviance", [1, -1, 0], None, "0 or more"),
        ("gamma_deviance", [1, 0, 1], None, "positive"),
        ("tweedie_deviance:variance_power=2", [1, 0, 1], None, "variance_power"),
        ("poisson", [1, 0, 1], None, "unsupported objective"),
        ("poisson_deviance", [1, 0, 1], [0.0, np.nan, 0.0], "missing values or infinities"),
        ("poisson_deviance", [1, 0, 1], [0.0, 0.0], "2 initial scores for 3 rows"),
        ("rmse", [1, 0, 1], np.zeros((3, 2)), "expected"),
    ],
)
def test_bad_input(objective: str, y: Any, init: Any, match: str) -> None:
    model = ExplainableBoostingRegressor(objective=objective)
    with pytest.raises(ValueError, match=match):
        model.fit(np.arange(3.0).reshape(-1, 1), y, init_score=init)


def test_classifier_objective() -> None:
    X = np.arange(20.0).reshape(-1, 1)
    y = np.arange(20) % 2
    ExplainableBoostingClassifier(objective="log_loss", **FAST).fit(X, y)
    ExplainableBoostingClassifier(objective=None, **FAST).fit(X, y)
    with pytest.raises(ValueError, match="log_loss"):
        ExplainableBoostingClassifier(objective="poisson_deviance").fit(X, y)
    assert ExplainableBoostingRegressor(objective=None, **FAST).fit(X, y).ebm_.link == "identity"
