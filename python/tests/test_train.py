"""Training with ebm-rs (experimental): the scikit-learn estimators, every
input type giving the same model, settings, errors, and accuracy against
interpret."""

from __future__ import annotations

import decimal
import io
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ebm_rs import (
    Ebm,
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
    Progress,
)

FAST: dict[str, Any] = {"outer_bags": 2, "max_rounds": 300}


def data(n: int = 600, seed: int = 0) -> dict[str, Any]:
    """A continuous feature (with missing values), a text feature and an
    integer feature; a binary target, a 3-class target and a value."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    x[rng.random(n) < 0.05] = np.nan
    color = rng.choice(["red", "green", "blue"], n)
    count = rng.integers(0, 5, n)
    effect = np.nan_to_num(x - 5, nan=1.0) * 0.5 + (color == "red") * 1.5 - count * 0.3
    return {
        "columns": {"x": x, "color": color, "count": count},
        "binary": (effect + rng.normal(0, 1, n) > 0).astype(int),
        "classes": np.select([effect < -1, effect < 1], ["low", "mid"], "high"),
        "value": effect + rng.normal(0, 0.3, n),
    }


def test_classifier_on_pandas() -> None:
    pd = pytest.importorskip("pandas")
    d = data()
    df = pd.DataFrame(d["columns"])
    df["color"] = df["color"].astype("category")
    clf = ExplainableBoostingClassifier(**FAST).fit(df, d["binary"])
    assert list(clf.classes_) == [0, 1]
    assert list(clf.feature_names_in_) == ["x", "color", "count"]
    assert clf.n_features_in_ == 3
    assert clf.ebm_.feature_types == ["continuous", "nominal", "continuous"]
    proba = clf.predict_proba(df)
    assert proba.shape == (600, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert clf.score(df, d["binary"]) > 0.7
    # Main effects, then pairs: 3 per feature, capped at the 3 pairs there are.
    assert clf.term_names_[:3] == ["x", "color", "count"]
    assert len(clf.term_names_) == 6


def test_multiclass_and_string_labels() -> None:
    d = data()
    clf = ExplainableBoostingClassifier(**FAST).fit(d["columns"], d["classes"])
    assert list(clf.classes_) == ["high", "low", "mid"]
    assert clf.predict_proba(d["columns"]).shape == (600, 3)
    assert set(clf.predict(d["columns"])) <= {"high", "low", "mid"}
    assert clf.score(d["columns"], d["classes"]) > 0.6


def test_regressor_on_numpy() -> None:
    d = data()
    X = np.column_stack([d["columns"]["x"], d["columns"]["count"]])
    reg = ExplainableBoostingRegressor(**FAST).fit(X, d["value"])
    assert list(reg.feature_names_in_) == ["feature_0000", "feature_0001"]
    assert isinstance(reg.intercept_, float)
    assert reg.predict(X).shape == (600,)
    assert reg.score(X, d["value"]) > 0.5
    assert reg.eval_terms(X).shape == (600, len(reg.term_names_))


def test_every_input_type_gives_the_same_model() -> None:
    pd = pytest.importorskip("pandas")
    d = data()
    columns = d["columns"]
    names = list(columns)

    def model(X: Any) -> dict[str, Any]:
        clf = ExplainableBoostingClassifier(feature_names=None, **FAST).fit(X, d["binary"])
        doc: dict[str, Any] = json.loads(clf.to_json())
        return doc

    reference = model(columns)
    assert model(pd.DataFrame(columns)) == reference
    rows = [list(r) for r in zip(*columns.values(), strict=True)]
    positional = ExplainableBoostingClassifier(feature_names=names, **FAST)
    assert json.loads(positional.fit(rows, d["binary"]).to_json()) == reference
    pa = pytest.importorskip("pyarrow")
    assert model(pa.table(columns)) == reference
    pl = pytest.importorskip("polars")
    assert model(pl.DataFrame(columns)) == reference


def test_same_seed_same_model_and_none_is_random() -> None:
    d = data()
    first = ExplainableBoostingRegressor(**FAST).fit(d["columns"], d["value"]).to_json()
    again = ExplainableBoostingRegressor(**FAST).fit(d["columns"], d["value"]).to_json()
    other = ExplainableBoostingRegressor(random_state=7, **FAST).fit(d["columns"], d["value"])
    assert first == again
    assert other.to_json() != first
    ExplainableBoostingRegressor(random_state=None, **FAST).fit(d["columns"], d["value"])


@pytest.mark.parametrize(
    ("interactions", "n_pairs"),
    [(0, 0), (1, 1), ("1x", 3), (0.5, 2), (2.0, 2)],
)
def test_interactions(interactions: Any, n_pairs: int) -> None:
    d = data()
    reg = ExplainableBoostingRegressor(interactions=interactions, **FAST)
    reg.fit(d["columns"], d["value"])
    assert len(reg.term_names_) == 3 + n_pairs
    assert all(" & " in name for name in reg.term_names_[3:])


def test_feature_types_and_weights() -> None:
    d = data()
    clf = ExplainableBoostingClassifier(
        feature_types=["continuous", "nominal", "nominal"], interactions=0, **FAST
    )
    clf.fit(d["columns"], d["binary"])
    assert clf.ebm_.feature_types == ["continuous", "nominal", "nominal"]
    weights = np.where(d["binary"] == 1, 5.0, 1.0)
    weighted = ExplainableBoostingClassifier(interactions=0, **FAST)
    weighted.fit(d["columns"], d["binary"], sample_weight=weights)
    plain = ExplainableBoostingClassifier(interactions=0, **FAST).fit(d["columns"], d["binary"])
    # Up-weighting class 1 raises its probabilities.
    assert weighted.predict_proba(d["columns"])[:, 1].mean() > (
        plain.predict_proba(d["columns"])[:, 1].mean()
    )


def test_save_and_load(tmp_path: Path) -> None:
    d = data()
    clf = ExplainableBoostingClassifier(**FAST).fit(d["columns"], d["classes"])
    path = tmp_path / "model.json"
    clf.save(path)
    loaded = Ebm.load(path)
    np.testing.assert_array_equal(
        loaded.predict_proba(d["columns"]), clf.predict_proba(d["columns"])
    )


def test_save_only_what_scoring_needs(tmp_path: Path) -> None:
    d = data()
    clf = ExplainableBoostingClassifier(**FAST).fit(d["columns"], d["classes"])
    clf.save(tmp_path / "full.json")
    clf.save(tmp_path / "small.json", keep_all_fields=False)
    small = (tmp_path / "small.json").read_text()
    assert small == clf.to_json(keep_all_fields=False) == clf.ebm_.to_json(keep_all_fields=False)
    assert 2 * len(small) < (tmp_path / "full.json").stat().st_size
    assert "bagged_scores" in clf.to_json()

    loaded = Ebm.load(tmp_path / "small.json", keep_all_fields=True)
    assert loaded.standard_deviations(0) is None
    np.testing.assert_array_equal(
        loaded.predict_proba(d["columns"]), clf.predict_proba(d["columns"])
    )


def test_errors() -> None:
    d = data()
    clf = ExplainableBoostingClassifier(**FAST)
    with pytest.raises(Exception, match="not fitted"):
        clf.predict(d["columns"])
    with pytest.raises(ValueError, match="single class"):
        clf.fit(d["columns"], np.zeros(600, dtype=int))
    with pytest.raises(ValueError, match="rows"):
        clf.fit(d["columns"], d["binary"][:10])
    with pytest.raises(ValueError, match="unknown feature type"):
        ExplainableBoostingClassifier(feature_types=["what", None, None]).fit(
            d["columns"], d["binary"]
        )
    pairs: Any = [(0, 1)]
    with pytest.raises(NotImplementedError):
        ExplainableBoostingClassifier(interactions=pairs).fit(d["columns"], d["binary"])
    with pytest.raises(ValueError, match="feature_names"):
        ExplainableBoostingClassifier(feature_names=["a", "b"]).fit(d["columns"], d["binary"])


def test_scikit_learn_compatibility() -> None:
    sklearn = pytest.importorskip("sklearn")
    from sklearn.base import clone, is_classifier, is_regressor
    from sklearn.model_selection import cross_val_score

    assert sklearn is not None
    clf = ExplainableBoostingClassifier(learning_rate=0.05, **FAST)
    copy = clone(clf)
    assert copy.get_params() == clf.get_params()
    assert is_classifier(clf)
    assert is_regressor(ExplainableBoostingRegressor())
    d = data()
    X = np.column_stack([d["columns"]["x"], d["columns"]["count"]])
    scores = cross_val_score(clf, X, d["binary"], cv=3)
    assert scores.shape == (3,)
    assert (scores > 0.6).all()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_as_accurate_as_interpret() -> None:
    pytest.importorskip("interpret")
    from interpret.glassbox import ExplainableBoostingClassifier as Reference
    from sklearn.datasets import load_breast_cancer
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)
    settings: dict[str, Any] = {"outer_bags": 4, "interactions": 0}
    ours = ExplainableBoostingClassifier(**settings).fit(X_train, y_train)
    reference = Reference(**settings).fit(X_train, y_train)
    auc = roc_auc_score(y_test, ours.predict_proba(X_test)[:, 1])
    reference_auc = roc_auc_score(y_test, reference.predict_proba(X_test)[:, 1])
    assert auc > reference_auc - 0.01, (auc, reference_auc)


def test_unseen_values_add_nothing_as_in_interpret() -> None:
    """The missing and unknown bins that no training row fell in score zero
    in the same places as interpret's, in main effects and pairs."""
    glassbox = pytest.importorskip("interpret.glassbox")
    pd = pytest.importorskip("pandas")
    d = data()
    df = pd.DataFrame(d["columns"])
    settings = {**FAST, "interactions": 3, "random_state": 1}
    ours = ExplainableBoostingClassifier(**settings).fit(df, d["binary"])
    reference = glassbox.ExplainableBoostingClassifier(n_jobs=1, **settings).fit(df, d["binary"])
    assert ours.term_features_ == [tuple(t) for t in reference.term_features_]

    def zero_edges(scores: Any) -> list[tuple[bool, bool]]:
        return [
            (not scores.take(0, axis).any(), not scores.take(-1, axis).any())
            for axis in range(scores.ndim)
        ]

    for t, expected in enumerate(reference.term_scores_):
        assert zero_edges(ours.term_scores(t)) == zero_edges(expected), ours.term_names_[t]

    # Only x had missing values: a missing count or a new color adds nothing.
    row = {"x": [5.0], "color": ["purple"], "count": [None]}
    contributions = ours.eval_terms(row)[0]
    assert contributions[0] != 0.0
    assert not contributions[1:].any()


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("min_hessian", [1e-4, 1.5])
def test_one_step_matches_interpret(task: str, min_hessian: float) -> None:
    """One boosting step of each main effect, then of a pair, gives interpret's
    trees and values. A pair's tree has one cut of each feature, so three leaves,
    or there is none when a leaf would be too small."""
    glassbox = pytest.importorskip("interpret.glassbox")
    # One step, without random cuts, on every row.
    settings: dict[str, Any] = {
        "outer_bags": 1,
        "validation_size": 0,
        "max_rounds": 1,
        "greedy_ratio": 0,
        "smoothing_rounds": 0,
        "interaction_smoothing_rounds": 0,
        "min_samples_leaf": 5,
        "min_hessian": min_hessian,
        "learning_rate": 0.5,
        "random_state": 0,
    }
    kind = "Regressor" if task == "regression" else "Classifier"
    ours_type = (
        ExplainableBoostingRegressor if kind == "Regressor" else ExplainableBoostingClassifier
    )
    trees = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        # Few rows per cell of a 4 x 3 grid: on many seeds, few trees are allowed.
        n = int(rng.integers(12, 60))
        X = np.column_stack([rng.integers(0, 4, n), rng.integers(0, 3, n)]).astype(float)
        y: Any = rng.normal(0, 1, n) + X[:, 0] * X[:, 1]
        if task != "regression":
            n_classes = 2 if task == "binary" else 3
            y = np.digitize(y, np.quantile(y, np.arange(1, n_classes) / n_classes))
        ours = ours_type(interactions=1, **settings).fit(X, y)
        reference = getattr(glassbox, f"ExplainableBoosting{kind}")(
            interactions=[(0, 1)], n_jobs=1, **settings
        ).fit(X, y)
        assert ours.term_features_[2] == (0, 1)
        # On x86, interpret sums in single precision (AVX): it's off by about 1e-7.
        for t, expected in enumerate(reference.term_scores_):
            message = f"seed {seed}, {ours.term_names_[t]}"
            np.testing.assert_allclose(ours.term_scores(t), expected, atol=1e-5, err_msg=message)
        trees += bool(np.abs(reference.term_scores_[2]).max() > 1e-5)
    assert 0 < trees < 20  # both cases: a tree, and none allowed


ONE_STEP: dict[str, Any] = {
    "outer_bags": 1,
    "validation_size": 0,
    "max_rounds": 1,
    "greedy_ratio": 0,
    "smoothing_rounds": 0,
    "interaction_smoothing_rounds": 0,
    "learning_rate": 0.5,
    "random_state": 0,
}


@pytest.mark.parametrize("max_delta_step", [0.05, 0.3])
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_max_delta_step_picks_interpret_cuts(task: str, max_delta_step: float) -> None:
    """The limit counts when cuts are compared, not only in the leaves' values."""
    glassbox = pytest.importorskip("interpret.glassbox")
    kind = "Regressor" if task == "regression" else "Classifier"
    ours_type = (
        ExplainableBoostingRegressor if kind == "Regressor" else ExplainableBoostingClassifier
    )
    settings = {**ONE_STEP, "max_delta_step": max_delta_step}
    for seed in range(8):
        rng = np.random.default_rng(seed)
        X = np.column_stack([rng.integers(0, 6, 300), rng.integers(0, 5, 300)]).astype(float)
        y: Any = (X[:, 0] - 2.5) * (X[:, 1] - 2) + rng.normal(0, 1, 300)
        if task != "regression":
            n_classes = 2 if task == "binary" else 3
            y = np.digitize(y, np.quantile(y, np.arange(1, n_classes) / n_classes))
        # Without weights, two cuts can have the same gain, and the pick among
        # them depends on rounding.
        weights = rng.uniform(0.5, 2, 300)
        ours = ours_type(interactions=1, **settings).fit(X, y, sample_weight=weights)
        reference = getattr(glassbox, f"ExplainableBoosting{kind}")(
            interactions=[(0, 1)], n_jobs=1, **settings
        ).fit(X, y, sample_weight=weights)
        for t, expected in enumerate(reference.term_scores_):
            message = f"seed {seed}, {ours.term_names_[t]}"
            np.testing.assert_allclose(ours.term_scores(t), expected, atol=1e-5, err_msg=message)


@pytest.mark.parametrize("min_cat_samples", [10, 30, 60])
def test_rare_categories_are_split_as_in_interpret(min_cat_samples: int) -> None:
    """The group of rare categories goes at whichever end of the others is best."""
    glassbox = pytest.importorskip("interpret.glassbox")
    settings = {**ONE_STEP, "max_rounds": 20, "min_cat_samples": min_cat_samples}
    for seed in range(8):
        rng = np.random.default_rng(seed)
        codes = rng.choice(12, 600, p=np.r_[np.full(4, 0.15), np.full(8, 0.05)])
        X = np.array([f"c{c:02}" for c in codes], dtype=object).reshape(-1, 1)
        y = rng.normal(0, 1, 12)[codes] + rng.normal(0, 0.3, 600)
        ours = ExplainableBoostingRegressor(interactions=0, **settings).fit(X, y)
        reference = glassbox.ExplainableBoostingRegressor(interactions=0, n_jobs=1, **settings)
        reference.fit(X, y)
        np.testing.assert_allclose(
            ours.term_scores(0), reference.term_scores_[0], atol=1e-5, err_msg=f"seed {seed}"
        )


def test_dates_as_text_are_learned_as_well_as_in_interpret() -> None:
    """Smoothing rounds cut categories in the order of their names: mixed, the
    error was twice interpret's."""
    glassbox = pytest.importorskip("interpret.glassbox")
    rng = np.random.default_rng(0)
    days = rng.integers(0, 300, 3000)
    dates = (np.datetime64("2024-01-01") + days).astype(str)
    X = dates.astype(object).reshape(-1, 1)
    y = np.sin(days / 40) + rng.normal(0, 0.3, 3000)
    settings: dict[str, Any] = {"outer_bags": 2, "interactions": 0}
    ours = ExplainableBoostingRegressor(**settings).fit(X[:1500], y[:1500])
    reference = glassbox.ExplainableBoostingRegressor(n_jobs=1, **settings)
    reference.fit(X[:1500], y[:1500])
    error, expected = (
        np.sqrt(np.mean((m.predict(X[1500:]) - y[1500:]) ** 2)) for m in (ours, reference)
    )
    assert error < 1.05 * expected


@pytest.mark.parametrize("ordered", [False, True])
def test_pandas_categoricals_keep_their_order(ordered: bool) -> None:
    """As in interpret: here the names, once sorted, mix the days up. Ordered
    ones are nominal too, where interpret makes them ordinal by default."""
    glassbox = pytest.importorskip("interpret.glassbox")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 300, 3000)
    names = pd.date_range("2024-01-01", periods=300).strftime("%d %b %Y")
    X = pd.DataFrame({"day": pd.Categorical.from_codes(codes, names, ordered=ordered)})
    y = np.sin(codes / 40) + rng.normal(0, 0.3, 3000)
    settings: dict[str, Any] = {"outer_bags": 2, "interactions": 0}
    ours = ExplainableBoostingRegressor(**settings).fit(X[:1500], y[:1500])
    reference = glassbox.ExplainableBoostingRegressor(
        n_jobs=1, feature_types=["nominal"], **settings
    )
    reference.fit(X[:1500], y[:1500])
    assert ours.ebm_.bins[0][0] == reference.bins_[0][0]
    error, expected = (
        np.sqrt(np.mean((m.predict(X[1500:]) - y[1500:]) ** 2)) for m in (ours, reference)
    )
    assert error < 1.05 * expected
    # Text has no order of its own: its names are sorted.
    text = ExplainableBoostingRegressor(**settings).fit(X[:1500].astype(str), y[:1500])
    assert list(text.ebm_.bins[0][0]) == sorted(set(X["day"][:1500]))


def test_categories_without_rows_learn_from_their_neighbors() -> None:
    """As in interpret: pandas declares days that no training row has."""
    glassbox = pytest.importorskip("interpret.glassbox")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    codes = np.r_[rng.choice(np.delete(np.arange(200), np.s_[::4]), 1000), np.arange(0, 200, 4)]
    names = pd.date_range("2024-01-01", periods=200).strftime("%d %b %Y")
    X = pd.DataFrame({"day": pd.Categorical.from_codes(codes, names)})
    truth = np.sin(codes / 30)
    y = truth + rng.normal(0, 0.3, len(codes))
    settings: dict[str, Any] = {"outer_bags": 2, "interactions": 0}
    ours = ExplainableBoostingRegressor(**settings).fit(X[:1000], y[:1000])
    reference = glassbox.ExplainableBoostingRegressor(n_jobs=1, **settings)
    reference.fit(X[:1000], y[:1000])
    assert ours.ebm_.bins[0][0] == reference.bins_[0][0]
    # Here only the days without a training row: 0.7 if they are unknown.
    error, expected = (
        np.sqrt(np.mean((m.predict(X[1000:]) - truth[1000:]) ** 2)) for m in (ours, reference)
    )
    assert expected < 0.2
    assert error < 0.2


def test_pairs_group_the_categories_without_rows() -> None:
    """A table filtered from a larger one keeps all its categories: in a pair,
    those without rows share the bin of the closest one that has some, or its
    table would take most of the training time."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 5, 600) * 5000 + 1000  # 1,000, 6,000, ... 21,000
    x = rng.normal(size=600)
    names = [f"user {i}" for i in range(25_000)]
    X = pd.DataFrame({"user": pd.Categorical.from_codes(codes, names), "x": x})
    y = np.where(codes % 10_000 == 1000, x, -x)
    m = ExplainableBoostingRegressor(outer_bags=2, interactions=1, max_rounds=200).fit(X, y)
    assert m.term_names_[2] == "user & x"
    assert m.term_scores("user").shape == (25_002,)
    assert m.term_scores("user & x").shape[0] == 7
    # 3,500 is as far from 1,000 as from 6,000: ties go to the first.
    asked = [0, 1000, 3500, 3501, 6000, 24_999, 21_000]
    rows = pd.DataFrame({"user": pd.Categorical.from_codes(asked, names), "x": 1.0})
    pair = m.eval_terms(rows)[:, 2]
    assert pair[0] == pair[1] == pair[2] != pair[3]
    assert pair[3] == pair[4] != pair[5]
    assert pair[5] == pair[6]
    # In interpret too.
    glassbox = pytest.importorskip("interpret.glassbox")
    reference = glassbox.ExplainableBoostingRegressor()
    reference._from_json(io.StringIO(m.to_json()))
    np.testing.assert_allclose(reference.predict(rows), m.predict(rows), rtol=1e-9)
    np.testing.assert_allclose(reference.eval_terms(rows), m.eval_terms(rows), atol=1e-12)


@pytest.mark.parametrize("n_classes", [0, 2, 3])
def test_interpret_merges_models_with_categories_without_rows(n_classes: int) -> None:
    """Its merge_ebms fails when categories share a bin, in a pair too."""
    glassbox = pytest.importorskip("interpret.glassbox")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    codes = rng.choice([1, 4, 5, 9], (800, 2))
    names = list("jihgfedcba")
    X = pd.DataFrame({c: pd.Categorical.from_codes(codes[:, i], names) for i, c in enumerate("pq")})
    X["x"] = rng.normal(size=800)
    y = X["x"].to_numpy() * (codes[:, 0] - 4) + (codes == 5).all(axis=1) * 5
    theirs = glassbox.ExplainableBoostingRegressor
    ours: Any = ExplainableBoostingRegressor
    if n_classes:
        theirs, ours = glassbox.ExplainableBoostingClassifier, ExplainableBoostingClassifier
        y = np.digitize(y, [0.0, 2.0][: n_classes - 1])
    models = []
    for rows in (slice(0, 500), slice(300, 800)):
        m = ours(outer_bags=2, interactions=3, max_rounds=200).fit(X[rows], y[rows])
        table = m.term_scores("p & q")
        assert table.shape[:2] == (12, 12)
        # Bins are the codes plus one; 6 is closest to 5, and 3 to 4.
        np.testing.assert_array_equal(table[7], table[6])
        np.testing.assert_array_equal(table[:, 4], table[:, 5])
        models.append(theirs())
        models[-1]._from_json(io.StringIO(m.to_json()))
    merged = glassbox.merge_ebms(models)
    text = io.StringIO()
    merged.to_json(text)
    predict = "predict_proba" if n_classes else "predict"
    np.testing.assert_allclose(
        getattr(Ebm.from_json(text.getvalue()), predict)(X), getattr(merged, predict)(X), rtol=1e-9
    )


def test_max_bins_counts_the_missing_and_unknown_bins() -> None:
    glassbox = pytest.importorskip("interpret.glassbox")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    y = X[:, 0] * X[:, 1]
    for max_bins, max_interaction_bins in [(3, 3), (8, 4), (64, 16)]:
        settings: dict[str, Any] = {
            "max_bins": max_bins,
            "max_interaction_bins": max_interaction_bins,
            "outer_bags": 1,
            "max_rounds": 2,
        }
        ours = ExplainableBoostingRegressor(interactions=1, **settings).fit(X, y)
        reference = glassbox.ExplainableBoostingRegressor(
            interactions=[(0, 1)], n_jobs=1, **settings
        ).fit(X, y)
        for t, expected in enumerate(reference.term_scores_):
            assert ours.term_scores(t).shape == expected.shape, (max_bins, t)


def test_lengths_that_differ_are_named() -> None:
    X = np.zeros((5, 1))
    reg = ExplainableBoostingRegressor()
    with pytest.raises(ValueError, match="the target has 4 rows, but the columns have 5"):
        reg.fit(X, np.zeros(4))
    with pytest.raises(ValueError, match="there are 3 sample weights for 5 rows"):
        reg.fit(X, np.zeros(5), sample_weight=np.ones(3))


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_loads_in_interpret(task: str, tmp_path: Path) -> None:
    """interpret loads our models (through a private function), predicts and
    explains the same, and finds in them what it computes itself."""
    glassbox = pytest.importorskip("interpret.glassbox")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 500
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.exponential(size=n),
            "c": rng.integers(0, 60, size=n) + 0.5,
            "color": rng.choice(["red", "green", "blue"], size=n),
        }
    )
    X.loc[::17, "b"] = np.nan
    weights = rng.uniform(0.5, 2.0, size=n)
    score = X["a"] + (X["color"] == "red") + X["a"] * X["b"].fillna(0)
    regression = task == "regression"
    y = {"binary": score > 0, "multiclass": score.round().clip(-1, 1), "regression": score}[task]
    y = np.asarray(y if regression else y.astype(int).astype(str))

    kind = "Regressor" if regression else "Classifier"
    theirs = getattr(glassbox, f"ExplainableBoosting{kind}")
    if not hasattr(theirs, "_from_json"):
        pytest.skip("interpret no longer has _from_json")
    settings: dict[str, Any] = {"outer_bags": 3, "max_rounds": 30, "interactions": 2}
    ours = (ExplainableBoostingRegressor if regression else ExplainableBoostingClassifier)(
        **settings
    ).fit(X, y, sample_weight=weights)
    path = tmp_path / "model.json"
    ours.save(path)
    loaded = theirs()._from_json(str(path))

    method = "predict" if regression else "predict_proba"
    np.testing.assert_allclose(
        getattr(loaded, method)(X), getattr(ours, method)(X), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(loaded.eval_terms(X), ours.eval_terms(X), rtol=1e-12, atol=1e-12)
    assert loaded.term_names_ == ours.term_names_
    everything = loaded.explain_global()  # without the pairs, for multiclass
    n_plots = 4 if task == "multiclass" else 6
    assert all(everything.data(i) is not None for i in range(n_plots))
    assert loaded.explain_local(X[:2], y[:2]).data(0) is not None

    trained = theirs(n_jobs=1, **settings).fit(X, y, sample_weight=weights)
    np.testing.assert_array_equal(loaded.feature_bounds_, trained.feature_bounds_)
    np.testing.assert_array_equal(loaded.unique_val_counts_, trained.unique_val_counts_)
    for got, want in zip(loaded.histogram_weights_, trained.histogram_weights_, strict=True):
        if got is not None:  # interpret's JSON has no histogram of nominal features
            np.testing.assert_allclose(got, want)
    assert loaded.best_iteration_.shape == trained.best_iteration_.shape == (2, 3)
    assert (loaded.best_iteration_ > 0).all()
    np.testing.assert_allclose(loaded.bag_weights_, trained.bag_weights_, rtol=0.1)
    if regression:
        assert (loaded.min_target_, loaded.max_target_) == (y.min(), y.max())


def test_odd_columns_load_in_interpret(tmp_path: Path) -> None:
    glassbox = pytest.importorskip("interpret.glassbox")
    theirs = glassbox.ExplainableBoostingRegressor
    if not hasattr(theirs, "_from_json"):
        pytest.skip("interpret no longer has _from_json")
    n = 100
    X = {
        "varied": np.arange(n, dtype=float),
        "constant": np.ones(n),
        "missing": np.full(n, np.nan),
        "infinite": np.where(np.arange(n) % 3 == 0, np.inf, np.arange(n)),
        "close": np.where(np.arange(n) % 2 == 0, 1.0, np.nextafter(1.0, 2.0)),
        "huge": np.linspace(-1.7e308, 1.7e308, n),
        "subnormal": np.arange(n) * 1e-310,
        "timestamp": 1.7e18 + np.arange(n) * 1000.0,
    }
    ours = ExplainableBoostingRegressor(outer_bags=2, max_rounds=20).fit(X, np.arange(n) % 7)
    path = tmp_path / "model.json"
    ours.save(path)
    # Saved again after loading, the model keeps what interpret needs.
    Ebm.load(path, keep_all_fields=True).save(path)
    loaded = theirs()._from_json(str(path))
    rows = np.column_stack(list(X.values()))
    np.testing.assert_allclose(loaded.predict(rows), ours.predict(X), rtol=1e-12)
    everything = loaded.explain_global()
    assert all(everything.data(i) is not None for i in range(len(loaded.term_names_)))


def test_more_inputs() -> None:
    d = data()
    X = np.column_stack([d["columns"]["count"], d["columns"]["count"] * 2])
    reg = ExplainableBoostingRegressor(feature_names=["a", "b"], **FAST).fit(X, d["value"])
    assert reg.ebm_.feature_names == ["a", "b"]
    assert reg.decision_function(X).shape == (600,)
    assert reg.term_features_[:2] == [(0,), (1,)]
    assert reg.term_scores("a").shape == reg.ebm_.term_scores(0).shape
    one = ExplainableBoostingRegressor(interactions=0, **FAST).fit(d["columns"]["x"], d["value"])
    assert one.n_features_in_ == 1
    rows = [
        [float(x), float(c)] for x, c in zip(d["columns"]["x"], d["columns"]["count"], strict=False)
    ]
    assert ExplainableBoostingRegressor(**FAST).fit(rows, d["value"]).n_features_in_ == 2
    lists = {"x": d["columns"]["x"].tolist(), "count": d["columns"]["count"].tolist()}
    assert ExplainableBoostingRegressor(**FAST).fit(lists, d["value"]).n_features_in_ == 2
    labels = np.where(d["binary"] == 1, b"yes", b"no")
    clf = ExplainableBoostingClassifier(**FAST).fit(d["columns"], labels)
    assert list(clf.classes_) == ["no", "yes"]
    flags = ExplainableBoostingClassifier(**FAST).fit(d["columns"], d["binary"] == 1)
    assert list(flags.classes_) == [False, True]
    floats = ExplainableBoostingClassifier(**FAST).fit(d["columns"], d["binary"] * 0.5)
    assert list(floats.classes_) == [0.0, 0.5]
    pa = pytest.importorskip("pyarrow")
    reader = pa.RecordBatchReader.from_batches(
        pa.table(d["columns"]).schema, pa.table(d["columns"]).to_batches(max_chunksize=100)
    )
    streamed = ExplainableBoostingClassifier(**FAST).fit(reader, d["binary"])
    assert streamed.n_features_in_ == 3


@pytest.mark.parametrize(
    ("make", "error", "match"),
    [
        (lambda d: ({"x": "text"}, d["binary"]), TypeError, "1-D array"),
        (lambda d: ("text", d["binary"]), TypeError, "text"),
        (lambda d: (np.zeros((600, 2, 2)), d["binary"]), ValueError, "2-D"),
        (lambda d: (d["columns"], d["binary"].reshape(-1, 2)), ValueError, "1-D"),
        (lambda d: (d["columns"], [None] * 600), TypeError, "class labels"),
    ],
)
def test_bad_classifier_input(make: Any, error: type[Exception], match: str) -> None:
    X, y = make(data())
    with pytest.raises(error, match=match):
        ExplainableBoostingClassifier(**FAST).fit(X, y)


@pytest.mark.parametrize(
    ("settings", "error", "match"),
    [
        ({"interactions": "3"}, ValueError, "end in 'x'"),
        ({"interactions": "-1x"}, ValueError, "negative"),
        ({"interactions": True}, TypeError, "number"),
        ({"interactions": -1}, ValueError, "negative"),
        ({"interactions": -0.5}, ValueError, "negative"),
        ({"interactions": 1.5}, ValueError, "int"),
        ({"feature_types": ["ordinal", None, None]}, ValueError, "ordinal"),
        ({"feature_types": [None]}, ValueError, "feature_types"),
        ({"feature_names": ["a", "a", "b"]}, ValueError, "feature_names"),
        ({"interactions": "nanx"}, ValueError, "interactions_per_feature"),
        ({"min_hessian": float("nan")}, ValueError, "min_hessian"),
        ({"reg_lambda": -5}, ValueError, "reg_lambda must be 0 or more, got -5"),
        ({"greedy_ratio": -1}, ValueError, "greedy_ratio"),
        ({"cat_smooth": float("nan")}, ValueError, "cat_smooth"),
        ({"gain_scale": float("nan")}, ValueError, "gain_scale"),
        ({"max_delta_step": float("nan")}, ValueError, "max_delta_step"),
        ({"early_stopping_tolerance": float("nan")}, ValueError, "early_stopping_tolerance"),
        ({"max_interaction_bins": 0}, ValueError, "max_interaction_bins"),
        ({"max_bins": 2}, ValueError, "max_bins must be at least 3"),
    ],
)
def test_bad_settings(settings: dict[str, Any], error: type[Exception], match: str) -> None:
    d = data()
    with pytest.raises(error, match=match):
        ExplainableBoostingRegressor(**settings, **FAST).fit(d["columns"], d["value"])


def test_huge_early_stopping_rounds_turn_it_off() -> None:
    d = data()

    def model(rounds: int) -> str:
        reg = ExplainableBoostingRegressor(early_stopping_rounds=rounds, **FAST)
        text: str = reg.fit(d["columns"], d["value"]).to_json()
        return text

    assert model(2**60) == model(0)


def test_bad_regressor_input() -> None:
    pd = pytest.importorskip("pandas")
    d = data()
    reg = ExplainableBoostingRegressor(**FAST)
    with pytest.raises(ValueError, match="1-D"):
        reg.fit(d["columns"], d["value"].reshape(-1, 2))
    with pytest.raises(ValueError, match="sample_weight"):
        reg.fit(d["columns"], d["value"], sample_weight=np.ones((600, 2)))
    with pytest.raises(ValueError, match="unique"):
        ExplainableBoostingRegressor(feature_names=["a", "a"]).fit(np.zeros((600, 2)), d["value"])
    with pytest.raises(ValueError, match="feature_names"):
        ExplainableBoostingRegressor(feature_names=["a", "b", "c"]).fit(
            pd.DataFrame(d["columns"]), d["value"]
        )
    pl = pytest.importorskip("polars")
    with pytest.raises(ValueError, match="feature_names"):
        ExplainableBoostingRegressor(feature_names=["a", "b", "c"]).fit(
            pl.DataFrame(d["columns"]), d["value"]
        )
    with pytest.raises(TypeError, match="collect"):
        reg.fit(pl.DataFrame(d["columns"]).lazy(), d["value"])


INTERRUPTED = """
import signal, sys, threading, time
import numpy as np
from ebm_rs import ExplainableBoostingClassifier

def interrupt():
    time.sleep(0.5)
    sent.append(time.perf_counter())
    signal.raise_signal(signal.SIGINT)

# Background jobs start with SIGINT ignored.
signal.signal(signal.SIGINT, signal.default_int_handler)
sent = []
X = np.random.default_rng(0).normal(size=(2000, 3))
if sys.argv[1] == "arrow":
    import pyarrow as pa
    X = pa.table({name: X[:, j] for j, name in enumerate("abc")})
y = np.arange(2000) % 2
# Would train for hours.
clf = ExplainableBoostingClassifier(max_rounds=10**9, early_stopping_rounds=0)
threading.Thread(target=interrupt).start()
try:
    clf.fit(X, y)
except KeyboardInterrupt:
    print(time.perf_counter() - sent[0])
assert not hasattr(clf, "ebm_")
clf.set_params(max_rounds=5).fit(X, y)  # nothing is left behind
"""


@pytest.mark.parametrize("data_kind", ["numpy", "arrow"])
def test_ctrl_c_stops_training(data_kind: str) -> None:
    child = subprocess.run(  # noqa: S603 - our own script
        [sys.executable, "-c", INTERRUPTED, data_kind],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    assert float(child.stdout) < 1.0


@pytest.mark.parametrize("data_kind", ["dict", "arrow"])
def test_callback_follows_training(data_kind: str) -> None:
    d = data(5000)
    X: Any = d["columns"]
    if data_kind == "arrow":
        X = pytest.importorskip("pyarrow").table(X)
    settings: dict[str, Any] = {"outer_bags": 4}
    reports: list[Progress] = []
    threads = set()

    def callback(progress: Progress) -> bool:
        reports.append(progress)
        threads.add(threading.get_ident())
        return True  # ignored

    clf = ExplainableBoostingClassifier(**settings)
    assert clf.fit(X, d["binary"], callback=callback) is clf
    assert threads == {threading.get_ident()}
    fractions = [p.fraction for p in reports]
    assert fractions == sorted(fractions)
    assert reports[-1] == Progress("finishing", 1.0, None, None, None)
    assert fractions.count(1.0) == 1
    stages = ["binning", "main_effects", "ranking_pairs", "pairs", "finishing"]
    order = [stages.index(p.stage) for p in reports]
    assert order == sorted(order)
    for p in reports:
        if p.bag is not None:
            assert p.bag in range(4)
            assert p.step is not None
            assert p.metric is not None
            assert 0 < p.metric < 1
    # Watching changes nothing to the model.
    plain = ExplainableBoostingClassifier(**settings).fit(X, d["binary"])
    np.testing.assert_array_equal(clf.predict_proba(X), plain.predict_proba(X))


def test_callback_can_stop_training() -> None:
    class Stop(Exception):
        pass

    def callback(progress: Progress) -> None:
        reports.append(progress)
        if progress.bag is not None:
            raise Stop

    reports: list[Progress] = []
    d = data()
    # Would train for hours.
    clf = ExplainableBoostingClassifier(max_rounds=10**9, early_stopping_rounds=0)
    with pytest.raises(Stop):
        clf.fit(d["columns"], d["binary"], callback=callback)
    assert not hasattr(clf, "ebm_")
    assert len([p for p in reports if p.bag is not None]) == 1
    assert reports[-1].fraction < 0.5
    # An error in the last call, once the model is trained, comes out too.
    clf = ExplainableBoostingClassifier(outer_bags=1, max_rounds=1, interactions=0)
    with pytest.raises(ZeroDivisionError):
        clf.fit(d["columns"], d["binary"], callback=lambda p: 1 / (1 - p.fraction))
    assert not hasattr(clf, "ebm_")


def test_bad_callbacks() -> None:
    d = data(50)
    clf = ExplainableBoostingClassifier(**FAST)
    bad: Any = "print"
    with pytest.raises(TypeError, match="callback must be callable, got str"):
        clf.fit(d["columns"], d["binary"], callback=bad)
    # Training that fails is not reported as done.
    reports: list[Progress] = []
    with pytest.raises(ValueError, match="learning_rate"):
        ExplainableBoostingClassifier(learning_rate=-1).fit(
            d["columns"], d["binary"], callback=reports.append
        )
    assert reports == []


def test_bad_binding_calls() -> None:
    from ebm_rs._ebm_rs import train

    x = np.arange(10.0)
    y = x * 2
    specs: list[Any] = [("numbers", x)]
    with pytest.raises(ValueError, match="unknown task"):
        train("ranking", ["x"], specs, [None], y, None, {})
    with pytest.raises(ValueError, match="unknown setting"):
        train("regression", ["x"], specs, [None], y, None, {"depth": 3})
    with pytest.raises(ValueError, match="names"):
        train("regression", ["x", "z"], specs, [None], y, None, {})
    with pytest.raises(ValueError, match="names"):
        train("regression", None, specs, [None], y, None, {})
    with pytest.raises(TypeError):
        train("regression", ["x"], specs, [None], [1, 2], None, {})
    with pytest.raises(ValueError, match="column kind"):
        train("regression", ["x"], [("what", x)], [None], y, None, {})
    with pytest.raises(ValueError, match="contiguous"):
        train("regression", ["x"], specs, [None], y, np.ones(20)[::2], {})


class _Constant:
    def __init__(self, value: Any) -> None:
        self.value = value

    def predict(self, X: Any) -> np.ndarray:
        return np.full(len(X), self.value)


def test_without_scikit_learn() -> None:
    from ebm_rs._estimators import (
        _FallbackBase,
        _FallbackClassifierMixin,
        _FallbackRegressorMixin,
    )

    class Classifier(_FallbackClassifierMixin, _FallbackBase):
        def __init__(self, value: Any = 1, name: str = "x") -> None:
            self.value = value
            self.name = name

        def predict(self, X: Any) -> np.ndarray:
            return _Constant(self.value).predict(X)

    class Regressor(_FallbackRegressorMixin, Classifier):
        pass

    clf = Classifier(value=0)
    assert clf.get_params() == {"name": "x", "value": 0}
    assert repr(clf) == "Classifier(value=0)"
    assert clf.set_params(name="y") is clf
    assert clf.name == "y"
    with pytest.raises(ValueError, match="invalid parameter"):
        clf.set_params(depth=3)
    assert clf.score([1, 2, 3, 4], [0, 0, 1, 0]) == 0.75
    assert clf._estimator_type == "classifier"
    reg = Regressor(value=2.0)
    assert reg.score([1, 2, 3], [1.0, 2.0, 3.0]) == pytest.approx(0.0)
    assert reg.score([1, 2], [2.0, 2.0]) == 0.0
    # A table of one column is read as one value per row, not broadcast.
    assert Classifier([0, 0, 1, 1]).score([1, 2, 3, 4], [[0], [0], [1], [0]]) == 0.75
    assert Regressor([1.0, 2.0, 3.0]).score([1, 2, 3], [[1.0], [2.0], [3.0]]) == 1.0
    for model in (clf, reg):
        with pytest.raises(ValueError, match="y has 1 rows, but X has 3"):
            model.score([1, 2, 3], [2.0])
    assert reg._estimator_type == "regressor"


def numeric_text(n: int = 500) -> tuple[list[str], np.ndarray]:
    """Numbers written as text, and a target that follows them."""
    rng = np.random.default_rng(0)
    z = np.round(rng.normal(0, 50, n), 2)
    return [f"{v:.2f}" for v in z], z / 50


@pytest.mark.parametrize("source", ["pandas", "object", "polars", "pyarrow", "dict", "rows"])
@pytest.mark.parametrize("decimals", [False, True])
def test_numbers_as_text_or_decimals_are_continuous(source: str, decimals: bool) -> None:
    """As in interpret: as categories, each would be too rare to learn from."""
    text, y = numeric_text()
    values: list[Any] = [decimal.Decimal(t) for t in text] if decimals else list(text)
    values[3] = None
    X: Any
    if source in ("pandas", "object"):
        pd = pytest.importorskip("pandas")
        X = pd.DataFrame({"z": pd.Series(values, dtype=object if source == "object" else None)})
    elif source == "polars":
        X = pytest.importorskip("polars").DataFrame({"z": values})
    elif source == "pyarrow":
        X = pytest.importorskip("pyarrow").table({"z": values})
    else:
        X = {"z": values} if source == "dict" else [[v] for v in values]
    reg = ExplainableBoostingRegressor(**FAST).fit(X, y)
    assert reg.ebm_.feature_types == ["continuous"]
    assert reg.score(X, y) > 0.95


def test_text_kinds_match_interpret() -> None:
    glassbox = pytest.importorskip("interpret.glassbox")
    pd = pytest.importorskip("pandas")
    columns: dict[str, Any] = {
        "digits": ["1", "2", "3", "10"],
        "spaces": [" 1", "2 ", "3", "4"],
        "exponents": ["1e3", "-2.5E-2", "inf", "0"],
        "missing": ["1", None, "3", "4"],
        "one word": ["1", "2", "3", "x"],
        "empty": ["1", "2", "3", ""],
        "words": ["a", "b", "c", "d"],
        "category": pd.Categorical(["1", "2", "3", "4"]),
        "numbers and text": pd.Series([1, 2.5, "3", 4], dtype=object),
        "numbers and words": pd.Series([1, 2.5, "x", 4], dtype=object),
    }
    df = pd.concat([pd.DataFrame(columns)] * 20, ignore_index=True)
    df["category"] = df["category"].astype("category")
    y = np.arange(len(df)) % 4 / 4.0
    small: dict[str, Any] = {"outer_bags": 1, "max_rounds": 5, "interactions": 0}
    theirs = glassbox.ExplainableBoostingRegressor(n_jobs=1, **small).fit(df, y)
    ours = ExplainableBoostingRegressor(**small).fit(df, y)
    assert dict(zip(df.columns, ours.ebm_.feature_types, strict=True)) == dict(
        zip(df.columns, theirs.feature_types_in_, strict=True)
    )


def test_a_target_in_one_column() -> None:
    d = data()
    X, y = d["columns"], d["binary"]
    want = ExplainableBoostingClassifier(**FAST).fit(X, y, np.ones(len(y))).decision_function(X)
    column = ExplainableBoostingClassifier(**FAST).fit(X, y.reshape(-1, 1), np.ones((len(y), 1)))
    np.testing.assert_array_equal(column.decision_function(X), want)
    value = d["value"]
    reg = ExplainableBoostingRegressor(**FAST).fit(X, value.reshape(-1, 1))
    np.testing.assert_array_equal(
        reg.predict(X), ExplainableBoostingRegressor(**FAST).fit(X, value).predict(X)
    )
    with pytest.raises(ValueError, match="y must be 1-D"):
        ExplainableBoostingClassifier(**FAST).fit(X, np.column_stack([y, y]))


def test_a_classifier_refuses_a_continuous_target() -> None:
    d = data()
    with pytest.raises(ValueError, match="continuous"):
        ExplainableBoostingClassifier(**FAST).fit(d["columns"], d["value"])
    # A few float labels are classes.
    y = np.where(d["binary"] == 1, 1.5, 0.5)
    assert list(ExplainableBoostingClassifier(**FAST).fit(d["columns"], y).classes_) == [0.5, 1.5]


def test_columns_without_names() -> None:
    """DataFrames whose columns are numbers, and models trained without names."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = X[:, 0] - X[:, 2]
    reg = ExplainableBoostingRegressor(**FAST).fit(X, y)
    want = reg.predict(X)
    numbered = ExplainableBoostingRegressor(**FAST).fit(pd.DataFrame(X), y)
    np.testing.assert_array_equal(numbered.predict(pd.DataFrame(X)), want)
    np.testing.assert_array_equal(numbered.predict({j: X[:, j] for j in (2, 0, 1)}), want)
    np.testing.assert_array_equal(numbered.predict(pd.DataFrame(X)[[2, 1, 0]]), want)
    named = pd.DataFrame(X, columns=["a", "b", "c"])
    np.testing.assert_array_equal(reg.predict(named), want)
    np.testing.assert_array_equal(reg.predict(pd.DataFrame(X)), want)
    with pytest.raises(ValueError, match="2 columns but the model has 3"):
        reg.predict(named[["a", "b"]])
    # A model with names keeps to them.
    with pytest.raises(KeyError, match="no column named 'a'"):
        ExplainableBoostingRegressor(**FAST).fit(named, y).predict(pd.DataFrame(X))
    pl = pytest.importorskip("polars")
    np.testing.assert_array_equal(reg.predict(pl.from_pandas(named)), want)
    np.testing.assert_array_equal(reg.predict(pl.from_pandas(named).to_arrow()), want)


@pytest.mark.parametrize(
    ("n_categories", "missing", "huge"),
    [(1024, False, False), (1024, True, True), (1025, False, True)],
)
def test_pairs_with_huge_tables_rank_last_as_in_interpret(
    n_categories: int, missing: bool, huge: bool
) -> None:
    glassbox = pytest.importorskip("interpret.glassbox")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 4 * n_categories
    i = np.arange(n) % n_categories
    j = rng.permutation(i)
    half = n_categories // 2
    y = np.where((i < half) == (j < half), 1.0, -1.0)
    a = np.array([f"a{v:05}" for v in i], dtype=object)
    if missing:
        a[0] = None
    X = pd.DataFrame({"a": a, "b": [f"b{v:05}" for v in j], "x": rng.normal(size=n)})
    settings: dict[str, Any] = {"outer_bags": 1, "max_rounds": 1, "interactions": 1}
    ours = ExplainableBoostingRegressor(**settings).fit(X, y).term_names_[-1]
    reference = glassbox.ExplainableBoostingRegressor(n_jobs=1, **settings).fit(X, y)
    assert (ours != "a & b") == huge
    assert (reference.term_names_[-1] != "a & b") == huge
