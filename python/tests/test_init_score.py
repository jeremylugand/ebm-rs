"""``init_score``: what scores start from, as an array or as another model.
Compared with interpret, given the same models, rows and initial scores."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import ebm_rs

glassbox = pytest.importorskip("interpret.glassbox")
linear = pytest.importorskip("sklearn.linear_model")

N = 700  # past one chunk of 512 rows


class Trained:
    """interpret's model of a kind of target, trained from another model's
    scores, and the same as an ``Ebm``."""

    def __init__(self, kind: str) -> None:
        rng = np.random.default_rng(0)
        self.X = pd.DataFrame(rng.normal(size=(N, 3)), columns=["a", "b", "c"])
        z = self.X["a"].to_numpy() + rng.normal(size=N)
        settings = {"outer_bags": 2, "max_rounds": 30, "interactions": 1, "n_jobs": 1}
        if kind in ("binary", "multiclass"):
            y = np.digitize(z, [0.0] if kind == "binary" else [-0.5, 0.5])
            self.base = linear.LogisticRegression()
            self.reference = glassbox.ExplainableBoostingClassifier(**settings)
        elif kind == "regression":
            y = z
            self.base = linear.LinearRegression()
            self.reference = glassbox.ExplainableBoostingRegressor(**settings)
        else:
            y = rng.poisson(np.exp(z / 3)).astype(float)
            self.base = linear.PoissonRegressor()
            self.reference = glassbox.ExplainableBoostingRegressor(
                objective="poisson_deviance", **settings
            )
        self.base.fit(self.X, y)
        self.y = y
        self.k = 3 if kind == "multiclass" else 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.reference.fit(self.X, y, init_score=self.base)
            self.model = ebm_rs.Ebm.from_interpret(self.reference)
        self.init = rng.normal(size=(N, self.k) if self.k > 1 else N) * 3
        self.ops = ["predict"]
        self.ops += (
            ["decision_function", "predict_proba"]
            if kind in ("binary", "multiclass")
            else ["_predict_score"]
        )

    def check(self, X: Any, init: Any, reference_init: Any = None, rows: Any = slice(None)) -> None:
        for op in self.ops:
            reference_init = init if reference_init is None else reference_init
            want = getattr(self.reference, op)(self.X[rows], reference_init)
            ours = getattr(self.model, op.replace("_predict_score", "decision_function"))
            for parallel in (True, False):
                got = ours(X, init, parallel=parallel)
                assert got.shape == want.shape
                np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12, err_msg=op)


@pytest.fixture(scope="module", params=["binary", "multiclass", "regression", "poisson"])
def trained(request: pytest.FixtureRequest) -> Trained:
    return Trained(request.param)


def test_every_table_takes_an_array(trained: Trained) -> None:
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    X = trained.X
    table = pa.Table.from_pandas(X)
    for x in [
        X,
        X.to_numpy(),
        np.ascontiguousarray(X.to_numpy()),
        X.to_numpy().tolist(),
        {name: X[name].to_numpy() for name in X},
        pl.from_pandas(X),
        table,
        pa.Table.from_batches(table.to_batches(max_chunksize=97)),
        table.to_batches()[0],
    ]:
        trained.check(x, trained.init)


def test_every_array_type(trained: Trained) -> None:
    init = trained.init
    shuffled = pd.RangeIndex(N)[::-1]  # labels don't matter
    frame = pd.DataFrame if trained.k > 1 else pd.Series
    for given in [
        init.tolist(),
        np.asfortranarray(init),
        np.repeat(init, 2, axis=0)[::2],
        frame(init, index=shuffled),
        np.ma.masked_array(init),
    ]:
        trained.check(trained.X, given, init)
    trained.check(trained.X, init.astype(np.float32))
    trained.check(trained.X, np.ones(init.shape, dtype=np.int64))
    if trained.k == 1:
        trained.check(trained.X, init[:, None])


def test_another_model(trained: Trained) -> None:
    """Such as the one the model was trained from."""
    trained.check(trained.X, trained.base)
    trained.check(trained.X, trained.reference)
    trained.check(trained.X, trained.model, trained.reference)


def test_one_row_and_none(trained: Trained) -> None:
    one = trained.X[:1]
    trained.check(one, trained.init[:1], rows=slice(0, 1))
    trained.check(one, trained.init[0], rows=slice(0, 1))  # a number, or one per class
    trained.check(one, trained.base, rows=slice(0, 1))
    empties: list[Any] = [[], np.empty((0, trained.k))]
    for empty in empties:
        assert len(trained.model.predict(trained.X[:0], empty)) == 0


def test_zeros_change_nothing_and_offsets_add_up(trained: Trained) -> None:
    m, X = trained.model, trained.X
    for op in ("decision_function", "predict"):
        score = getattr(m, op)
        np.testing.assert_array_equal(score(X, np.zeros_like(trained.init)), score(X))
        np.testing.assert_array_equal(score(X, init_score=None), score(X))
    want = m.decision_function(X) + trained.init
    np.testing.assert_array_equal(m.decision_function(X, trained.init), want)


def test_many_rows_give_the_same_on_every_core(trained: Trained) -> None:
    repeat = 100
    X = np.tile(trained.X.to_numpy(), (repeat, 1))
    init = np.concatenate([trained.init] * repeat)
    for op in ("decision_function", "predict", "predict_proba"):
        if op == "predict_proba" and trained.model.classes is None:
            continue
        score = getattr(trained.model, op)
        want = np.concatenate([score(trained.X, trained.init)] * repeat)
        for parallel in (True, False):
            np.testing.assert_array_equal(score(X, init, parallel=parallel), want)


def test_bad_initial_scores_are_refused(trained: Trained) -> None:
    m, X, init = trained.model, trained.X, trained.init
    holes = init.copy()
    holes[3] = np.nan
    infinite = init.copy()
    infinite[3] = np.inf
    masked = np.ma.masked_array(init, mask=np.zeros(init.shape, dtype=bool))
    masked[3] = np.ma.masked
    for bad in (holes, infinite, masked):
        with pytest.raises(ValueError, match="missing values or infinities"):
            m.predict(X, bad)
    pa = pytest.importorskip("pyarrow")
    for x in (X, X.to_numpy().tolist(), pa.Table.from_pandas(X)):
        with pytest.raises(ValueError, match=f"init_score has {N - 1} rows but X has {N}"):
            m.predict(x, init[1:])
    for shape in [(N, trained.k + 1), (N, 1, 2), (N * trained.k,) if trained.k > 1 else (N, 2)]:
        with pytest.raises(ValueError, match="init_score has shape"):
            m.predict(X, np.zeros(shape))


def test_models_of_another_kind_are_refused() -> None:
    binary, multiclass, regression = (Trained(k) for k in ("binary", "multiclass", "regression"))
    X = binary.X
    for model, other in [(binary, regression), (regression, binary)]:
        with pytest.raises(ValueError, match="a model of the same kind"):
            model.model.predict(X, other.base)
    with pytest.raises(ValueError, match=r"expected \(rows, 2\)"):
        binary.model.predict(X, multiclass.base)
    with pytest.raises(ValueError, match="init_score has shape"):
        multiclass.model.predict(X, binary.base)

    class Unknown:
        def predict(self, X: Any) -> Any:
            return X

    with pytest.raises(TypeError, match="pass its scores for X as an array"):
        binary.model.predict(X, Unknown())


def test_certain_predictions_are_infinite_scores() -> None:
    """A model may give probabilities of 0 and 1, as trees do."""
    tree = pytest.importorskip("sklearn.tree")
    for kind in ("binary", "multiclass"):
        t = Trained(kind)
        base = tree.DecisionTreeClassifier(random_state=0).fit(t.X, t.y)
        assert np.isinf(t.model.decision_function(t.X, base)).any()
        t.check(t.X, base)


def test_one_class() -> None:
    y = np.zeros(N, dtype=int)
    t = Trained("binary")
    clf = glassbox.ExplainableBoostingClassifier(outer_bags=2, n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ebm_rs.Ebm.from_interpret(clf.fit(t.X, y))
    for init in (np.ones(N), model):
        np.testing.assert_array_equal(model.predict_proba(t.X, init), model.predict_proba(t.X))
        np.testing.assert_array_equal(model.predict(t.X, init), y)


def test_estimators_take_it_too() -> None:
    t = Trained("binary")
    settings: dict[str, Any] = {"outer_bags": 2, "max_rounds": 30, "interactions": 0}
    clf = ebm_rs.ExplainableBoostingClassifier(**settings).fit(t.X, t.y)
    reg = ebm_rs.ExplainableBoostingRegressor(**settings).fit(t.X, t.X["a"])
    for init in (t.init, t.base, clf):
        for op in ("decision_function", "predict", "predict_proba"):
            want = getattr(clf.ebm_, op)(t.X, init)
            np.testing.assert_array_equal(getattr(clf, op)(t.X, init_score=init), want)
    want = reg.predict(t.X) + t.init
    np.testing.assert_array_equal(reg.predict(t.X, t.init), want)
    np.testing.assert_array_equal(reg.predict(t.X, reg), 2 * reg.predict(t.X))
