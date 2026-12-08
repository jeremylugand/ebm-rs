"""Reading, editing and writing models: interpret's attributes, edits that
change predictions as they should, and models written back in its format."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ebm_rs import Ebm

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
MODELS = ["binary", "multiclass", "regression", "poisson", "breast_cancer"]


def rows(model: Ebm, n: int = 200) -> list[list[Any]]:
    """Rows that land in every kind of bin: values from each binning's cuts
    or categories, plus missing and unknown values."""
    rng = np.random.default_rng(0)
    columns: list[list[Any]] = []
    for bins in model.bins:
        b = bins[0]
        if isinstance(b, dict):
            pool: list[Any] = [*b, None, "never seen"]
        else:
            pool = [*b.tolist(), *(b - 0.5).tolist(), None, 1e300, -1e300]
        columns.append([pool[i] for i in rng.integers(len(pool), size=n)])
    return [list(r) for r in zip(*columns, strict=True)]


def fitted(task: str) -> tuple[Any, Any]:
    """A small interpret model with a categorical feature, pairs and (for
    the "multilevel" case) a feature binned at two levels."""
    pytest.importorskip("interpret")
    from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor

    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.integers(0, 20, size=n).astype(float),
            "c": rng.choice(["x", "y", "z"], size=n),
            "d": rng.normal(size=n),
        }
    )
    signal = X["a"] + (X["c"] == "y") + X["b"] / 10 * X["d"]
    if task == "regression":
        y = signal + rng.normal(scale=0.1, size=n)
        ebm = ExplainableBoostingRegressor(max_rounds=30, outer_bags=2, random_state=0)
    elif task == "multiclass":
        y = np.digitize(signal, [-0.5, 0.5])
        ebm = ExplainableBoostingClassifier(
            max_rounds=30, outer_bags=2, random_state=0, interactions=[(0, 1)]
        )
    else:
        y = signal > 0.3
        ebm = ExplainableBoostingClassifier(
            max_rounds=30, outer_bags=2, random_state=0, interactions=2
        )
    return ebm.fit(X, y), X


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_attributes_match_interpret(task: str) -> None:
    ebm, _ = fitted(task)
    model = Ebm.from_interpret(ebm, keep_all_fields=True)

    assert model.term_features == [tuple(t) for t in ebm.term_features_]
    np.testing.assert_array_equal(model.intercept, np.atleast_1d(ebm.intercept_))
    assert len(model.bins) == len(ebm.bins_)
    for ours, theirs in zip(model.bins, ebm.bins_, strict=True):
        assert len(ours) == len(theirs)
        for a, b in zip(ours, theirs, strict=True):
            if isinstance(b, dict):
                assert a == b
            else:
                assert isinstance(a, np.ndarray)
                np.testing.assert_array_equal(a, b)
    for i in range(len(model.term_names)):
        # Pairs may use a coarser binning: the level indexes bins.
        for f, level in zip(model.term_features[i], model.term_binning_levels[i], strict=True):
            assert 0 <= level < len(model.bins[f])
        np.testing.assert_array_equal(model.term_scores(i), ebm.term_scores_[i])
        np.testing.assert_array_equal(model.standard_deviations(i), ebm.standard_deviations_[i])
        np.testing.assert_array_equal(model.bin_weights(i), ebm.bin_weights_[i])

    # Without keep_all_fields, scores are there but not the training statistics.
    light = Ebm.from_interpret(ebm)
    np.testing.assert_array_equal(light.term_scores(-1), ebm.term_scores_[-1])
    assert light.standard_deviations(0) is None
    assert light.bin_weights(0) is None


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_edits_change_predictions_like_interpret(task: str) -> None:
    ebm, X = fitted(task)
    model = Ebm.from_interpret(ebm, keep_all_fields=True)

    # Make the same edits to both: double one term, remove another, shift
    # the intercept.
    first, last = 0, len(model.term_names) - 1
    doubled = model.term_scores(first) * 2
    model.set_term_scores(first, doubled)
    model.set_term_scores(model.term_names[last], np.zeros_like(model.term_scores(last)))
    model.set_intercept(model.intercept + 0.25)
    ebm.term_scores_[first] = doubled.copy()
    ebm.term_scores_[last] = np.zeros_like(ebm.term_scores_[last])
    ebm.intercept_ = ebm.intercept_ + 0.25

    raw = ebm.predict(X) if task == "regression" else ebm.decision_function(X)
    np.testing.assert_allclose(model.decision_function(X), raw, rtol=1e-12)
    np.testing.assert_allclose(model.explain(X), ebm.eval_terms(X), rtol=1e-12)
    if task != "regression":
        np.testing.assert_allclose(model.predict_proba(X), ebm.predict_proba(X), rtol=1e-12)
    np.testing.assert_array_equal(model.predict(X), ebm.predict(X))

    # The edits are saved, consistently: edited terms have no spread across
    # bags any more, the others keep theirs, and bin weights don't change.
    again = Ebm.from_json(model.to_json(), keep_all_fields=True)
    np.testing.assert_array_equal(again.decision_function(X), model.decision_function(X))
    np.testing.assert_array_equal(again.intercept, model.intercept)
    std = again.standard_deviations(first)
    assert std is not None
    assert not std.any()
    np.testing.assert_array_equal(again.standard_deviations(1), ebm.standard_deviations_[1])
    np.testing.assert_array_equal(again.bin_weights(first), ebm.bin_weights_[first])


@pytest.mark.parametrize("name", MODELS)
def test_round_trip(name: str, tmp_path: Path) -> None:
    model = Ebm.load(FIXTURES / f"{name}.model.json")
    X = rows(model)
    path = tmp_path / "model.json"
    model.save(path)
    for again in (Ebm.load(path), Ebm.load(str(path)), Ebm.from_json(model.to_json())):
        np.testing.assert_array_equal(again.decision_function(X), model.decision_function(X))
        np.testing.assert_array_equal(again.explain(X), model.explain(X))
        assert again.term_names == model.term_names
    assert json.loads(path.read_text()) == json.loads(model.to_json())


@pytest.mark.parametrize("name", MODELS)
def test_term_scores_give_explanations(name: str) -> None:
    """Looking a row's bins up in term_scores gives explain's contributions."""
    model = Ebm.load(FIXTURES / f"{name}.model.json")
    X = rows(model, 50)
    contributions = model.explain(X)
    for i, features in enumerate(model.term_features):
        scores = model.term_scores(i)
        levels = model.term_binning_levels[i]
        for r, row in enumerate(X):
            index = tuple(
                bin_of(model.bins[f][level], row[f], scores.shape[axis])
                for axis, (f, level) in enumerate(zip(features, levels, strict=True))
            )
            np.testing.assert_allclose(contributions[r, i], scores[index], rtol=0, atol=0)


def bin_of(binning: np.ndarray | dict[str, int], value: Any, n_bins: int) -> int:
    if value is None:
        return 0
    if isinstance(binning, dict):
        return binning.get(str(value), n_bins - 1)
    return 1 + int(np.searchsorted(binning, value, side="right"))


def test_arrays_are_read_only_copies() -> None:
    model = Ebm.load(FIXTURES / "multiclass.model.json")
    scores = model.term_scores(0)
    assert scores.ndim == 2
    assert scores.shape[1] == len(model.intercept)
    with pytest.raises(ValueError, match="read-only"):
        scores[0, 0] = 1.0
    changed = scores.copy()
    changed[0, 0] += 1.0
    model.set_term_scores(0, changed)
    np.testing.assert_array_equal(model.term_scores(0), changed)
    assert scores[0, 0] == changed[0, 0] - 1.0  # earlier copies don't follow edits


def test_edit_inputs() -> None:
    model = Ebm.load(FIXTURES / "binary.model.json")
    X = rows(model, 20)
    before = model.decision_function(X)
    # Any layout, any number type; edits are by position, not by memory order.
    pair = next(i for i, f in enumerate(model.term_features) if len(f) == 2)
    scores = model.term_scores(pair)
    model.set_term_scores(pair, np.asfortranarray(scores))
    model.set_term_scores(pair, scores[::-1][::-1].tolist())
    np.testing.assert_array_equal(model.decision_function(X), before)
    model.set_term_scores(pair, np.zeros(scores.shape, dtype=np.int32))
    np.testing.assert_array_equal(model.explain(X)[:, pair], 0.0)
    np.testing.assert_allclose(
        model.decision_function(X),
        before - Ebm.load(FIXTURES / "binary.model.json").explain(X)[:, pair],
    )
    model.set_intercept(1.5)
    np.testing.assert_array_equal(model.intercept, [1.5])
    model.set_intercept([2.5])
    model.set_intercept(np.float32(3.0))
    np.testing.assert_array_equal(model.intercept, [3.0])


def test_edit_errors(tmp_path: Path) -> None:
    model = Ebm.load(FIXTURES / "multiclass.model.json")
    n = len(model.term_names)
    shape = model.term_scores(0).shape
    with pytest.raises(
        ValueError, match=rf"has scores of shape \({shape[0]}, {shape[1]}\), got shape \(3,\)"
    ):
        model.set_term_scores(0, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="got shape"):
        model.set_term_scores(0, np.zeros(shape[::-1]))
    with pytest.raises(
        IndexError, match=f"term index {n} is out of range for a model with {n} terms"
    ):
        model.term_scores(n)
    with pytest.raises(IndexError):
        model.set_term_scores(-n - 1, np.zeros(shape))
    with pytest.raises(KeyError, match="no term named 'nope'"):
        model.bin_weights("nope")
    with pytest.raises(TypeError, match="index or a name"):
        model.term_scores(1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="index or a name"):
        model.term_scores(True)
    with pytest.raises(ValueError, match="has 3 intercept values, got 1"):
        model.set_intercept(0.0)
    with pytest.raises(ValueError, match="must be 1-D"):
        model.set_intercept([[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="could not convert"):
        model.set_term_scores(0, np.full(shape, "x"))
    # Failed edits change nothing.
    np.testing.assert_array_equal(
        model.term_scores(0), Ebm.load(FIXTURES / "multiclass.model.json").term_scores(0)
    )

    with pytest.raises(FileNotFoundError):
        Ebm.load(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        model.save(tmp_path / "no" / "such" / "dir.json")


def test_duplicate_term_names() -> None:
    raw = json.loads((FIXTURES / "regression.model.json").read_text())
    raw["ebm"]["terms"].append(raw["ebm"]["terms"][0])
    model = Ebm.from_json(json.dumps(raw))
    name = model.term_names[0]
    with pytest.raises(ValueError, match="more than one term is named"):
        model.term_scores(name)
    np.testing.assert_array_equal(model.term_scores(0), model.term_scores(-1))


def test_edits_while_scoring_in_other_threads() -> None:
    """A batch sees the model either before or after an edit, never a mix."""
    model = Ebm.load(FIXTURES / "breast_cancer.model.json")
    X = np.asarray(rows(model, 20_000), dtype=float)
    term = 0
    original = model.term_scores(term)
    before = model.decision_function(X)
    model.set_term_scores(term, original + 1.0)
    after = model.decision_function(X)
    assert not np.array_equal(before, after)

    failures: list[str] = []
    stop = threading.Event()

    def score() -> None:
        while not stop.is_set():
            out = model.decision_function(X)
            if not (np.array_equal(out, before) or np.array_equal(out, after)):
                failures.append("a batch saw a half-edited term")

    threads = [threading.Thread(target=score) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        for _ in range(200):
            model.set_term_scores(term, original)
            model.set_term_scores(term, original + 1.0)
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert not failures
    np.testing.assert_array_equal(model.decision_function(X), after)
