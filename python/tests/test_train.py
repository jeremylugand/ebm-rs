"""Training with ebm-rs (experimental): the scikit-learn estimators, every
input type giving the same model, settings, errors, and accuracy against
interpret."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ebm_rs import Ebm, ExplainableBoostingClassifier, ExplainableBoostingRegressor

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
