"""Rows binned once with ``bin_rows``, against the same rows scored directly."""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import ebm_rs

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
N = 3_000
KINDS = ["binary", "regression", "multiclass"]


def trained(kind: str, seed: int = 0) -> tuple[pd.DataFrame, ebm_rs.Ebm]:
    """Rows with missing values and categories, and a model of them."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "a": np.where(rng.random(N) < 0.1, np.nan, rng.normal(size=N)),
            "b": rng.normal(size=N),
            "c": rng.choice(["x", "y", "z"], N),
        }
    )
    z = X["a"].fillna(1) * X["b"] + (X["c"] == "x")
    settings: dict[str, Any] = {"outer_bags": 2, "max_rounds": 30, "interactions": 2}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "regression":
            return X, ebm_rs.ExplainableBoostingRegressor(**settings).fit(X, z).ebm_
        y = np.digitize(z, [0.5] if kind == "binary" else [0, 1])
        labels = np.array(["no", "yes", "maybe"])[y]
        return X, ebm_rs.ExplainableBoostingClassifier(**settings).fit(X, labels).ebm_


def check(model: ebm_rs.Ebm, binned: ebm_rs.Binned, X: Any, **options: Any) -> None:
    """Every method gives the same, to the bit, for ``binned`` and ``X``."""
    methods = ["decision_function", "predict", "explain"]
    if model.task == "classification":
        methods.append("predict_proba")
    for name in methods:
        got, want = (getattr(model, name)(x, **options) for x in (binned, X))
        assert got.dtype == want.dtype, name
        np.testing.assert_array_equal(got, want, err_msg=name, strict=True)
    explained = model.explain(X)
    for t, name in enumerate(model.term_names):
        for term in (t, name):
            for x in (binned, X):
                got = model.term_contributions(term, x, **options)
                np.testing.assert_array_equal(got, explained[:, t], strict=True)


@pytest.mark.parametrize("kind", KINDS)
def test_binned_rows_give_the_same(kind: str) -> None:
    X, model = trained(kind)
    pa = pytest.importorskip("pyarrow")
    table = pa.Table.from_pandas(X)
    rows = X.astype(object).to_numpy()
    for x in (
        X,
        table,
        pa.Table.from_batches(table.to_batches(max_chunksize=700)),
        table.to_batches()[0],
        X.to_dict("list"),
        rows,
        rows.tolist(),
        rows[:1].tolist(),
        X[:0],
        table[:0],
    ):
        for parallel in (True, False):
            binned = model.bin_rows(x, parallel=parallel)
            assert isinstance(binned, ebm_rs.Binned)
            check(model, binned, x, parallel=parallel)
    many = pd.concat([X] * 40, ignore_index=True)
    binned = model.bin_rows(many)
    assert len(binned) == binned.n_rows == len(many)
    assert repr(binned) == f"Binned(rows={len(many)}, nbytes={binned.nbytes})"
    assert binned.nbytes % len(many) == 0
    for parallel in (True, False):
        check(model, binned, many, parallel=parallel)
    batches = pa.Table.from_pandas(many).to_batches(max_chunksize=1_000)
    for parallel in (True, False):
        binned = model.bin_rows(pa.Table.from_batches(batches), parallel=parallel)
        check(model, binned, many)


@pytest.mark.parametrize("kind", KINDS)
def test_initial_scores(kind: str) -> None:
    X, model = trained(kind)
    binned = model.bin_rows(X)
    init = np.random.default_rng(1).normal(size=model.decision_function(X).shape)
    for x in (init, model):
        for name in ("decision_function", "predict"):
            method = getattr(model, name)
            np.testing.assert_array_equal(method(binned, x), method(X, x))
    with pytest.raises(ValueError, match="init_score has 2 rows but X has 3000"):
        model.predict(binned, init[:2])


def test_edits_apply_without_binning_again() -> None:
    X, model = trained("binary")
    binned = model.bin_rows(X)
    before = model.decision_function(binned)
    model.set_term_scores("a", model.term_scores("a") + 1)
    model.set_intercept(model.intercept - 3)
    check(model, binned, X)
    np.testing.assert_allclose(model.decision_function(binned), before - 2, atol=1e-12)


def test_other_cuts_are_refused() -> None:
    X, model = trained("regression")
    binned = model.bin_rows(X)
    other = trained("regression", seed=1)[1]
    calls: list[tuple[Callable[..., Any], tuple[Any, ...]]] = [
        (other.predict, (binned,)),
        (other.explain, (binned,)),
        (other.term_contributions, (0, binned)),
        (model.predict, (binned, other)),
    ]
    for method, args in calls:
        with pytest.raises(ValueError, match="different binning"):
            method(*args)
    # The same model, loaded again.
    check(ebm_rs.Ebm.from_json(model.to_json()), binned, X)


def test_what_needs_the_rows_themselves() -> None:
    linear = pytest.importorskip("sklearn.linear_model")
    X, model = trained("regression")
    binned = model.bin_rows(X)
    for call in (model.predict_with_uncertainty, model.bin_rows):
        with pytest.raises(TypeError, match="needs the rows themselves"):
            call(binned)
    base = linear.LinearRegression().fit(X[["b"]], X["b"])
    with pytest.raises(TypeError, match="LinearRegression, which can't read binned rows"):
        model.predict(binned, base)
    with pytest.raises(KeyError, match="no term named"):
        model.term_contributions("z", binned)


def test_bad_rows_are_refused_as_when_scoring() -> None:
    X, model = trained("regression")
    pa = pytest.importorskip("pyarrow")
    for x in (X[["a", "b"]], pa.Table.from_pandas(X[["a", "b"]]), X.to_numpy()[:, :2]):
        with pytest.raises((KeyError, ValueError)) as scored:
            model.predict(x)
        with pytest.raises(scored.type) as refused:
            model.bin_rows(x)
        assert str(refused.value) == str(scored.value)


def test_a_model_without_features() -> None:
    model = ebm_rs.Ebm.from_json(
        '{"version": "1.0", "ebm": {"outputs": [{"task": "regression", "link": "identity"}],'
        '"intercept": [2.0], "features": [], "terms": []}}'
    )
    binned = model.bin_rows({"x": [0, 0, 0]})
    assert (len(binned), binned.nbytes) == (3, 0)
    np.testing.assert_array_equal(model.predict(binned), [2, 2, 2])
    assert model.explain(binned).shape == (3, 0)


@pytest.mark.skipif(not Path("/proc/self/task").exists() and sys.platform != "darwin", reason="ps")
def test_one_thread_starts_no_other() -> None:
    """``parallel=False`` starts no thread, even for many rows."""
    code = f"""
import os, subprocess, sys
import numpy as np, ebm_rs
model = ebm_rs.Ebm.load({str(FIXTURES / "regression.model.json")!r})
X = {{name: np.zeros(300_000) for name in model.feature_names}}
def threads():
    if sys.platform == "darwin":
        out = subprocess.run(["ps", "-M", str(os.getpid())], capture_output=True, text=True)
        return len(out.stdout.splitlines()) - 1
    return len(os.listdir("/proc/self/task"))
before = threads()
binned = model.bin_rows(X, parallel=False)
model.predict(binned, parallel=False)
model.explain(binned, parallel=False)
model.term_contributions(0, binned, parallel=False)
alone = threads()
model.predict(binned)
print(before, alone, threads())
"""
    env = {**os.environ, "RAYON_NUM_THREADS": "3"}
    run = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    before, alone, after = map(int, run.stdout.split())
    assert alone == before
    assert after > before
