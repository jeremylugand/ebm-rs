"""Fast inference for InterpretML Explainable Boosting Machines, and
training without interpret (experimental).

Train with `interpret`, then score with ebm-rs::

    from ebm_rs import Ebm

    model = Ebm.from_interpret(fitted_ebm)  # or Ebm.load("model.json")
    proba = model.predict_proba(df)         # numpy / pandas / polars / pyarrow
    p = model.predict_proba_one({"age": 42, "color": "blue"})

Results match interpret's to floating-point rounding.

Or train with ebm-rs, with scikit-learn's API and interpret's parameter
names and defaults (experimental)::

    from ebm_rs import ExplainableBoostingClassifier

    clf = ExplainableBoostingClassifier().fit(X, y)
    proba = clf.predict_proba(X_test)
    clf.ebm_                                # the trained model, as an Ebm

Models can also be inspected, edited and saved back in interpret's format::

    model = Ebm.load("model.json", keep_all_fields=True)
    scores = model.term_scores("age").copy()
    scores[1:3] = 0.0
    model.set_term_scores("age", scores)
    model.save("edited.json")  # same format as interpret's to_json
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sized
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from ._ebm_rs import Binned
from ._ebm_rs import Model as _Model
from ._ebm_rs import transpose_into as _transpose_into

__all__ = [
    "Binned",
    "Ebm",
    "ExplainableBoostingClassifier",
    "ExplainableBoostingRegressor",
    "Progress",
]
__version__ = "0.5.1"

_Op = Literal[
    "decision_function", "predict_proba", "predict", "explain", "predict_with_uncertainty", "bin"
]
# One column of a batch, as the compiled module expects it.
_Spec = (
    tuple[Literal["numbers"], NDArray[np.float64]]
    | tuple[Literal["integers"], NDArray[np.int64], NDArray[np.bool_] | None]
    | tuple[Literal["codes"], NDArray[np.int32], list[Any]]
    | tuple[Literal["values"], list[Any]]
    | tuple[Literal["missing"], int]
)


class Ebm:
    """An Explainable Boosting Machine loaded for inference.

    Batch methods accept:

    * a pandas DataFrame (columns matched by name; categorical, nullable and
      object columns supported),
    * a polars DataFrame, pyarrow Table / RecordBatch, or another table or
      record batch exporting the Arrow PyCapsule protocol (columns matched by name),
    * a 2-D numpy array or nested list (columns in the model's feature order),
    * a dict mapping feature names to 1-D arrays.

    Extra columns are ignored, and columns matched by name are only needed for
    the features some term reads. Batch scoring releases the GIL and, with
    ``parallel=True`` (the default), uses every core for large batches.
    """

    __slots__ = ("_classes", "_model")

    def __init__(self, model: _Model) -> None:
        self._model = model
        classes = model.classes
        if classes is None:
            self._classes = None
        else:
            mixed = any(type(label) is not type(classes[0]) for label in classes)
            self._classes = np.asarray(classes, dtype=object if mixed else None)

    # ---- loading ----------------------------------------------------------

    @classmethod
    def load(cls, path: str | os.PathLike[str], *, keep_all_fields: bool = False) -> Ebm:
        """Load a model saved with interpret's ``ebm.to_json(path)``.

        By default only what scoring needs is kept. With ``keep_all_fields``,
        everything else in the file (bagged scores, standard deviations, bin
        weights, histograms, ...) is kept too, so that :meth:`save` writes it
        back and :meth:`standard_deviations` and :meth:`bin_weights` return it.
        """
        return cls(_Model.from_json_path(os.fspath(path), keep_all_fields))

    @classmethod
    def from_json(cls, json_str: str, *, keep_all_fields: bool = False) -> Ebm:
        """Load a model from a JSON string in interpret's ``to_json`` format.
        See :meth:`load` for ``keep_all_fields``."""
        return cls(_Model.from_json_str(json_str, keep_all_fields))

    @classmethod
    def from_interpret(cls, ebm: Any, *, keep_all_fields: bool = False) -> Ebm:
        """Convert a fitted interpret ``ExplainableBoosting*`` model.
        See :meth:`load` for ``keep_all_fields``."""
        detail = "all" if keep_all_fields else "minimal"
        return cls.from_json(
            json.dumps(ebm.to_jsonable(detail=detail)), keep_all_fields=keep_all_fields
        )

    # ---- saving -----------------------------------------------------------

    def to_json(self, *, keep_all_fields: bool = True) -> str:
        """The model in interpret's JSON format, edits included.
        See :meth:`save` for ``keep_all_fields``."""
        return self._model.to_json_str(keep_all_fields)

    def save(self, path: str | os.PathLike[str], *, keep_all_fields: bool = True) -> None:
        """Write the model in interpret's JSON format, edits included.

        Everything the model holds is written. With ``keep_all_fields=False``,
        only what scoring needs is: a trained model's file is then several
        times smaller, with the same scores, but without the standard
        deviations, bin weights and bagged scores, and interpret can't load it.

        Edited terms are written consistently: every bag holds the edited
        scores and their standard deviations are zero.
        """
        self._model.save(os.fspath(path), keep_all_fields)

    # ---- copying and pickling ---------------------------------------------

    def __reduce__(self) -> tuple[Any, ...]:
        # Through the JSON, so that pickles hold nothing of the compiled
        # module. Edits and the fields kept by keep_all_fields are in it.
        return _unpickle, (type(self), self.to_json(), self._model.keep_all_fields)

    def __copy__(self) -> Ebm:
        return type(self)(self._model.copy())

    def __deepcopy__(self, memo: dict[int, Any]) -> Ebm:
        return self.__copy__()

    # ---- metadata ---------------------------------------------------------

    @property
    def feature_names(self) -> list[str]:
        return self._model.feature_names

    @property
    def feature_types(self) -> list[str]:
        """``"continuous"``, ``"nominal"`` or ``"ordinal"`` per feature."""
        return self._model.feature_types

    @property
    def term_names(self) -> list[str]:
        """Term names, e.g. ``"age"`` or ``"age & color"``."""
        return self._model.term_names

    @property
    def classes(self) -> np.ndarray | None:
        """Class labels for a classifier, ``None`` for a regressor."""
        return None if self._classes is None else self._classes.copy()

    @property
    def task(self) -> Literal["classification", "regression"]:
        return self._model.task  # type: ignore[return-value]

    @property
    def link(self) -> str:
        return self._model.link

    @property
    def intercept(self) -> np.ndarray:
        """The intercept: one value per score (one per class for multiclass)."""
        return np.asarray(self._model.intercept)

    # ---- reading and editing ----------------------------------------------

    @property
    def bins(self) -> list[list[np.ndarray | dict[str, int]]]:
        """Each feature's binnings, one per level, as interpret's ``bins_``:
        the cut points of a continuous feature, or a dict from category to
        bin index for a nominal or ordinal one. Bin 0 holds missing values
        and the last bin unknown ones."""
        return self._model.bins

    @property
    def term_features(self) -> list[tuple[int, ...]]:
        """The feature indexes of each term, as interpret's ``term_features_``."""
        return [tuple(t) for t in self._model.term_features]

    @property
    def term_binning_levels(self) -> list[tuple[int, ...]]:
        """The binning level (index into :attr:`bins`) each axis of each term uses."""
        return [tuple(t) for t in self._model.term_binning_levels]

    def term_scores(self, term: int | str) -> np.ndarray:
        """A term's score table, by index or name, shaped as interpret's
        ``term_scores_[term]``: one axis per feature (missing bin first,
        unknown bin last), plus a class axis for multiclass models.

        The array is a read-only copy: change a ``.copy()`` and pass it to
        :meth:`set_term_scores`.
        """
        return _read_only(self._model.term_scores(self._term_index(term)))

    def set_term_scores(self, term: int | str, scores: Any) -> None:
        """Replace a term's score table (by index or name) with an array of
        the same shape as :meth:`term_scores`. Zeros remove the term's effect.

        Edits are atomic: a batch scoring in another thread uses the model as
        it was when the batch started.
        """
        index = self._term_index(term)
        self._model.set_term_scores(index, np.asarray(scores, dtype=np.float64))

    def set_intercept(self, values: float | Any) -> None:
        """Replace the intercept: a number, or one value per class for multiclass."""
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim > 1:
            raise ValueError(f"the intercept must be 1-D, got shape {arr.shape}")
        self._model.set_intercept(arr.reshape(-1).tolist())

    def standard_deviations(self, term: int | str) -> np.ndarray | None:
        """A term's standard deviations across bags, shaped as
        :meth:`term_scores`, as interpret's ``standard_deviations_[term]``.
        ``None`` unless the model was loaded with ``keep_all_fields=True``
        (and the file has them). Zero after an edit."""
        arr = self._model.standard_deviations(self._term_index(term))
        return None if arr is None else _read_only(arr)

    def bin_weights(self, term: int | str) -> np.ndarray | None:
        """The total weight of the training samples in each bin of a term,
        as interpret's ``bin_weights_[term]`` (no class axis). ``None``
        unless the model was loaded with ``keep_all_fields=True`` (and the
        file has them). Edits don't change them."""
        arr = self._model.bin_weights(self._term_index(term))
        return None if arr is None else _read_only(arr)

    def _term_index(self, term: int | str) -> int:
        names = self.term_names
        if isinstance(term, str):
            matches = [i for i, name in enumerate(names) if name == term]
            if not matches:
                raise KeyError(f"the model has no term named {term!r}")
            if len(matches) > 1:
                raise ValueError(f"more than one term is named {term!r}; pass its index")
            return matches[0]
        if isinstance(term, (bool, np.bool_)) or not isinstance(term, (int, np.integer)):
            raise TypeError(f"term must be an index or a name, got {type(term).__name__}")
        n = len(names)
        index = int(term)
        if not -n <= index < n:
            raise IndexError(f"term index {index} is out of range for a model with {n} terms")
        return index + n if index < 0 else index

    def __repr__(self) -> str:
        return (
            f"Ebm(task={self.task!r}, features={len(self.feature_names)}, "
            f"terms={len(self.term_names)})"
        )

    # ---- batches ----------------------------------------------------------

    def bin_rows(self, X: Any, *, parallel: bool = True) -> Binned:
        """``X`` binned once, to score many times: give the result in place of
        ``X`` to any batch method but :meth:`predict_with_uncertainty`. The
        results are the same, without reading and binning ``X`` again: after
        editing the model's scores, for example.

        It takes one byte per row for each feature and binning level the terms
        read (two or four past 256 or 65,536 bins); ``nbytes`` gives the
        total. Only a model with the same cuts and categories can score it."""
        return cast(Binned, self._score("bin", X, parallel))

    def term_contributions(self, term: int | str, X: Any, *, parallel: bool = True) -> np.ndarray:
        """One term's contribution per row, by index or name: that term's
        part of :meth:`explain`, shape ``(n,)``, or ``(n, n_classes)`` for
        multiclass. Much faster than the others on rows from
        :meth:`bin_rows`."""
        index = self._term_index(term)
        binned = X if isinstance(X, Binned) else self.bin_rows(X, parallel=parallel)
        return self._model.term_contributions(index, binned, parallel)

    def decision_function(
        self, X: Any, init_score: Any = None, *, parallel: bool = True
    ) -> np.ndarray:
        """Raw additive scores: shape ``(n,)``, or ``(n, n_classes)`` for multiclass.

        ``init_score``, as in interpret, is what the scores start from: an
        array of the same shape, added to them, or a fitted model (an ``Ebm``
        or a scikit-learn estimator), whose predictions for ``X`` are turned
        into scores. Give the one the model was trained with, if any."""
        return self._score("decision_function", X, parallel, self._init(init_score, X))

    def predict_proba(self, X: Any, init_score: Any = None, *, parallel: bool = True) -> np.ndarray:
        """Class probabilities, shape ``(n, n_classes)``. See
        :meth:`decision_function` for ``init_score``."""
        return self._score("predict_proba", X, parallel, self._init(init_score, X))

    def predict(self, X: Any, init_score: Any = None, *, parallel: bool = True) -> np.ndarray:
        """Class labels for a classifier, or predicted values for a regressor.
        See :meth:`decision_function` for ``init_score``."""
        out = self._score("predict", X, parallel, self._init(init_score, X))
        return out if self._classes is None else self._classes[out]

    def explain(self, X: Any, *, parallel: bool = True) -> np.ndarray:
        """Each term's contribution per row: shape ``(n, n_terms)``, or
        ``(n, n_terms, n_classes)`` for multiclass. Same as interpret's
        ``eval_terms``."""
        return self._score("explain", X, parallel)

    def predict_with_uncertainty(
        self, X: Any, init_score: Any = None, *, parallel: bool = True
    ) -> np.ndarray:
        """Raw scores and their uncertainties, shape ``(n, 2)``, as interpret's
        method: the mean and the standard deviation of the scores of the bags
        the model averages, each trained on other rows. They are scores before
        the link function: log-odds for a binary classifier.

        Needs the scores of each bag: load the model with
        ``keep_all_fields=True``, from a file saved with ``detail="all"``.
        Models trained by ebm-rs have them. Edited terms add no uncertainty.
        Multiclass models are refused, as interpret can't do them either. See
        :meth:`decision_function` for ``init_score``."""
        init = self._init(init_score, X)
        return self._score("predict_with_uncertainty", X, parallel, init)

    # ---- single rows ------------------------------------------------------

    def decision_function_one(self, row: Mapping[str, Any] | Any) -> float | list[float]:
        """Raw score for one row: a dict keyed by feature name, or a sequence
        in feature order."""
        return self._model.decision_function_one(row)

    def predict_proba_one(self, row: Mapping[str, Any] | Any) -> list[float]:
        """Class probabilities for one row."""
        return self._model.predict_proba_one(row)

    def predict_one(self, row: Mapping[str, Any] | Any) -> Any:
        """Predicted class (or value, for a regressor) for one row."""
        return self._model.predict_one(row)

    def explain_one(self, row: Mapping[str, Any] | Any) -> dict[str, float | list[float]]:
        """Each term's contribution for one row, keyed by term name.

        Use ``explain([row])`` for positional rows if term names are ambiguous.
        """
        return self._model.explain_one(row)

    # ---- input dispatch ---------------------------------------------------

    def _init(self, init_score: Any, X: Any) -> NDArray[np.float64] | None:
        """``init_score`` as one row of scores after another. The number of
        rows is checked against ``X`` when scoring."""
        if init_score is None:
            return None
        return _init_scores(init_score, X, self.link, self._model.n_scores)

    def _score(
        self, op: _Op, X: Any, parallel: bool, init: NDArray[np.float64] | None = None
    ) -> np.ndarray:
        """``op`` for ``X``: an array, or a :class:`Binned` for ``"bin"``."""
        if isinstance(X, Binned):
            if op in ("bin", "predict_with_uncertainty"):
                raise TypeError("this method needs the rows themselves, not binned ones")
            return self._model.score_binned(op, X, parallel, init)
        X = _plain_array(X)
        pd = sys.modules.get("pandas")
        if pd is not None:
            if isinstance(X, pd.DataFrame):
                return self._model.score_columns(op, self._pandas_specs(X), parallel, len(X), init)
            if isinstance(X, pd.Series):
                raise ValueError(
                    "a pandas Series is unsupported as input; pass a DataFrame or rows"
                )
        if isinstance(X, np.ndarray):
            return self._model.score_columns(
                op, self._numpy_specs(X, parallel), parallel, len(X), init
            )
        if isinstance(X, Mapping):
            columns = self._mapping_specs(X)
            if any(columns):
                n_rows = max(_n_rows(spec) for spec in columns if spec)
                specs = [spec or ("missing", n_rows) for spec in columns]
                return self._model.score_columns(op, specs, parallel, init=init)
            # When no term reads a feature, the first column still gives the batch size.
            column = next(iter(X.values()), ())
            if isinstance(column, (str, bytes, bytearray)):
                raise TypeError("expected a 1-D array of values for a column")
            n_rows = len(column) if isinstance(column, Sized) else sum(1 for _ in column)
            specs = [("missing", n_rows) for _ in columns]
            return self._model.score_columns(op, specs, parallel, n_rows, init)
        if isinstance(X, (list, tuple)):
            # Value by value, as single rows: numpy would infer one type for all.
            try:
                return self._model.score_rows(op, X, parallel, init)
            except ValueError as e:
                if not str(e).startswith("expected a list of rows"):
                    raise
            return self._model.score_rows(op, self._rows_as_lists(X), parallel, init)
        if hasattr(X, "__arrow_c_stream__"):
            return self._model.score_arrow(op, _without_polars_nulls(X), parallel, init)
        if hasattr(X, "__arrow_c_array__"):  # a single record batch, from any Arrow library
            return self._model.score_arrow_batch(op, X, parallel, init)
        if type(X).__name__ == "LazyFrame":
            raise TypeError("call .collect() on the polars LazyFrame first")
        if isinstance(X, (str, bytes, bytearray)):
            raise TypeError("expected a batch of feature values, got text")
        if hasattr(X, "__array__"):  # array-likes with their own dtype
            return self._score(op, np.asarray(X), parallel, init)
        return self._score(op, list(X), parallel, init)

    def _rows_as_lists(self, X: list[Any] | tuple[Any, ...]) -> list[Any]:
        """Rows that aren't lists or tuples, read by position as interpret does:
        numpy and masked arrays (masked entries missing), pandas Series (their
        labels are ignored, as in interpret) and one-row DataFrames. A flat
        sequence of values is one row, or with a one-feature model one value
        per row, following interpret's rule for 1-D input."""
        n = len(self.feature_names)
        is_row = [_is_row(r) for r in X]
        if not any(is_row):
            if n == 1:
                return [[v] for v in X]
            if len(X) >= n:
                return [list(X)]  # a wrong length is reported when scoring
            raise ValueError(f"X is a single row of {len(X)} values but the model has {n} features")
        if not all(is_row):
            raise ValueError("X mixes rows and single values; expected a list of rows")
        return [_row_values(r) for r in X]

    def _numpy_specs(self, X: np.ndarray, parallel: bool) -> list[_Spec]:
        X = np.asarray(X)  # ndarray subclasses can change the shape of a column slice
        n = len(self.feature_names)
        if X.ndim == 1 and X.size:  # interpret's rule for 1-D input
            X = X.reshape(-1, 1) if n == 1 else X.reshape(1, -1)
        elif X.ndim == 1:
            X = X.reshape(0, n)
        if X.ndim != 2:
            raise ValueError(
                f"expected a 2-D array (rows x features), got {X.ndim}-D; "
                "use the *_one methods for a single row"
            )
        if X.shape[1] != n:
            raise ValueError(f"X has {X.shape[1]} columns but the model has {n} features")
        return _matrix_specs(X, parallel, self._model.used_features)

    def _mapping_specs(self, X: Mapping[str, Any]) -> list[_Spec | None]:
        """One spec per feature, or ``None`` for those no term reads."""
        specs: list[_Spec | None] = []
        keys: dict[str, Any] | None = None
        for name, used in zip(self.feature_names, self._model.used_features, strict=True):
            if not used:
                specs.append(None)
                continue
            if name in X:
                col = X[name]
            else:  # keys that aren't text go by their text, as when training
                keys = keys if keys is not None else {str(k): k for k in X}
                if name not in keys:
                    raise KeyError(f"input has no column named {name!r}")
                col = X[keys[name]]
            specs.append(_mapping_column_spec(name, col))
        return specs

    def _pandas_specs(self, df: Any) -> list[_Spec]:
        import pandas as pd

        specs: list[_Spec] = []
        kinds = dict(zip(self.feature_names, self.feature_types, strict=True))
        used = dict(zip(self.feature_names, self._model.used_features, strict=True))
        if not all(name in df.columns for name in self.feature_names if used[name]):
            # Names that aren't text (the numbers of pd.DataFrame(array)) go
            # by their text, as interpret reads them.
            names = [str(c) for c in df.columns]
            if _by_position(self.feature_names, names):
                if len(names) != len(self.feature_names):
                    raise ValueError(
                        f"X has {len(names)} columns but the model has "
                        f"{len(self.feature_names)} features"
                    )
                names = self.feature_names
            df = df.set_axis(names, axis=1)
        for name in self.feature_names:
            if not used[name]:
                specs.append(("missing", len(df)))
                continue
            if name not in df.columns:
                raise KeyError(f"input has no column named {name!r}")
            s = df[name]
            if isinstance(s, pd.DataFrame):
                raise ValueError(f"input has more than one column named {name!r}")
            specs.append(_pandas_column_spec(name, s, kinds[name] == "continuous"))
        return specs


def _init_scores(init_score: Any, X: Any, link: str, k: int) -> NDArray[np.float64]:
    """``init_score``, an array or a fitted model, as one row of ``k`` scores
    after another."""
    predictions = _model_predictions(init_score, X)
    if predictions is not None:
        # Certain predictions (a probability of 0 or 1) are infinite scores.
        scores = _link_scores(*predictions, link)
    else:
        scores = np.asarray(_plain_array(init_score), dtype=np.float64)
        if not np.isfinite(scores).all():
            raise ValueError("init_score cannot contain missing values or infinities")
    shape = scores.shape
    if k == 1:
        scores = np.atleast_1d(scores.squeeze())  # (n, 1) is (n,), as in interpret
    elif scores.ndim == 1 and scores.size in (0, k):  # no rows, or one
        scores = scores.reshape(-1, k)
    if scores.ndim != (1 if k == 1 else 2) or (k > 1 and scores.shape[1] != k):
        expected = "(rows,)" if k == 1 else f"(rows, {k})"
        raise ValueError(f"init_score has shape {shape}, expected {expected}")
    return _aligned(np.ascontiguousarray(scores)).reshape(-1)


def _model_predictions(model: Any, X: Any) -> tuple[bool, NDArray[np.float64]] | None:
    """Whether ``model`` is a classifier, and its probabilities or predicted
    values for ``X``. ``None`` if it isn't a model."""
    kind: str | None
    if isinstance(model, Ebm):
        kind = "classifier" if model.task == "classification" else "regressor"
    elif hasattr(model, "__sklearn_tags__"):
        kind = model.__sklearn_tags__().estimator_type
    else:
        kind = getattr(model, "_estimator_type", None)  # scikit-learn before 1.6
    if kind not in ("classifier", "regressor"):
        if callable(getattr(model, "predict", None)):
            raise TypeError(
                f"init_score is a {type(model).__name__}, neither an Ebm nor a scikit-learn "
                "classifier or regressor: pass its scores for X as an array"
            )
        return None
    if isinstance(X, Binned) and not isinstance(model, Ebm):
        raise TypeError(
            f"init_score is a {type(model).__name__}, which can't read binned rows: "
            "pass its scores as an array"
        )
    classifier = kind == "classifier"
    values = model.predict_proba(X) if classifier else model.predict(X)
    return classifier, np.asarray(values, dtype=np.float64)


def _link_scores(classifier: bool, values: NDArray[np.float64], link: str) -> NDArray[np.float64]:
    """A model's probabilities or predicted values as scores for ``link``, as
    interpret's ``link_func``."""
    if classifier != (link not in ("identity", "log")):
        raise ValueError(
            "init_score must be a model of the same kind: a classifier for a classifier, "
            "a regressor for a regressor"
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        if link == "identity":
            return values
        if link == "log":
            return np.log(values)
        if link == "monoclassification":  # certain whatever the scores
            return np.zeros(len(values))
        if link == "logit":
            if values.ndim != 2 or values.shape[1] != 2:
                raise ValueError(
                    f"init_score gives probabilities of shape {values.shape}, expected (rows, 2)"
                )
            p = values[:, 1] / values.sum(axis=1)
            scores: NDArray[np.float64] = np.log(p / (1.0 - p))
        else:
            scores = np.log(values / values.max(axis=-1, keepdims=True))
        return scores


def _unpickle(cls: type[Ebm], json_str: str, keep_all_fields: bool) -> Ebm:
    """What pickles of :class:`Ebm` call: renaming it would break them."""
    return cls.from_json(json_str, keep_all_fields=keep_all_fields)


def _by_position(features: list[str], columns: list[str]) -> bool:
    """Whether a table's columns are the model's features in order, whatever
    their names: when the model was trained without names (its own,
    ``feature_0000`` and so on, are made up) and none of them is a column."""
    return all(name == f"feature_{j:04}" for j, name in enumerate(features)) and not set(
        features
    ).intersection(columns)


def _pandas_column_spec(name: str, s: Any, continuous: bool) -> _Spec:
    """One pandas column as a spec; ``continuous`` says how the feature
    reads a categorical column."""
    import pandas as pd

    dtype = s.dtype
    if dtype.kind in "mM":
        raise TypeError(
            f"column {name!r}: unsupported pandas dtype {dtype} (interpret refuses it too)"
        )
    if isinstance(dtype, pd.CategoricalDtype):
        codes = _aligned(np.ascontiguousarray(s.cat.codes.to_numpy(), dtype=np.int32))
        categories = s.cat.categories
        if continuous:
            # interpret reads a categorical column on a continuous feature
            # through its categories' text (numpy's), so True is "True"
            # (unknown) and float32 0.1 is "0.1".
            categories = np.asarray(categories.to_numpy()).astype(np.str_)
        elif categories.dtype.kind in "mM" or isinstance(categories.dtype, pd.IntervalDtype):
            # interpret names these by numpy's text too: a timestamp is
            # "2024-01-01T00:00:00.000000", an interval of pd.cut "(0.5, 1.0]".
            categories = categories.to_numpy(np.str_)
        elif categories.dtype == object:
            # Among text, interpret names 2.0 "2.0" and True "True", where a
            # column or categories of numbers or bools only have "2" and "1".
            as_text = (float, bool, np.floating, np.bool_)
            return (
                "codes",
                codes,
                [str(c) if isinstance(c, as_text) else c for c in categories],
            )
        return ("codes", codes, categories.tolist())
    if dtype.kind in "iu":
        # Exact integers; nullable dtypes (Int64, UInt8, ...) carry a mask.
        missing = s.isna().to_numpy()
        if missing.any():
            if dtype.kind == "u" and not missing.all() and s.max() > _I64_MAX:
                return ("values", s.tolist())
            values = s.to_numpy(dtype=np.int64, na_value=0)
            return ("integers", _aligned(np.ascontiguousarray(values)), missing)
        return _integer_spec(s.to_numpy())
    if dtype.kind in "bf":
        arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
        return ("numbers", _aligned(np.ascontiguousarray(arr)))
    if pd.api.types.infer_dtype(s, skipna=True) in ("string", "empty"):
        # Text: factorize in pandas' C code, so each distinct value
        # crosses into Rust once instead of once per row.
        codes, uniques = pd.factorize(s, use_na_sentinel=True)
        codes = _aligned(np.ascontiguousarray(codes, dtype=np.int32))
        return ("codes", codes, list(uniques))
    # Numbers (maybe mixed with text): value by value. factorize merges
    # values that compare equal in Python but that interpret bins apart,
    # such as 10**16 and 1e16, or np.float32(0) and 1e-85.
    return ("values", s.tolist())


_I64_MAX = np.iinfo(np.int64).max


def _read_only(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


def _aligned(array: np.ndarray) -> np.ndarray:
    # NumPy's contiguous conversions may reuse unaligned buffers. Rust's
    # slice access requires both contiguity and alignment.
    return array if array.flags.aligned else array.copy(order="K")


def _integer_spec(arr: np.ndarray) -> _Spec:
    """An integer column, kept exact: binned by its digits on categorical features.
    uint64 values past the int64 range go as Python ints instead."""
    if arr.dtype.kind == "u" and arr.dtype.itemsize == 8 and arr.size and int(arr.max()) > _I64_MAX:
        return ("values", arr.tolist())
    return ("integers", _aligned(np.ascontiguousarray(arr, dtype=np.int64)), None)


def _is_row(r: Any) -> bool:
    if isinstance(r, (list, tuple, np.ndarray)):
        return True
    return type(r).__name__ in ("Series", "DataFrame") and hasattr(r, "to_numpy")


def _row_values(r: Any) -> Any:
    """One row's values in order; numpy scalars are kept as they are."""
    if isinstance(r, (list, tuple)):
        return r
    if isinstance(r, np.ma.MaskedArray):
        r = _plain_array(r)
    elif not isinstance(r, np.ndarray):
        r = r.to_numpy(object)  # pandas: by position, labels ignored
    if sum(d > 1 for d in r.shape) > 1:
        raise ValueError(f"a row must be 1-D, but has shape {r.shape}")
    return list(r.ravel())


def _plain_array(X: Any) -> Any:
    """scipy sparse matrices as dense arrays (implicit zeros are 0, as in
    interpret), and masked arrays with their masked entries as missing values."""
    if type(X).__module__.startswith("scipy.sparse") and hasattr(X, "toarray"):
        return X.toarray()
    if isinstance(X, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(X)
        if not mask.any():
            return X.data
        out = X.data.astype(object, copy=True)
        out[mask] = None
        return out
    return X


def _n_rows(spec: _Spec) -> int:
    return spec[1] if spec[0] == "missing" else len(spec[1])


def _matrix_specs(
    X: np.ndarray, parallel: bool = True, used: list[bool] | None = None
) -> list[_Spec]:
    """The columns of a 2-D array. Those that aren't ``used`` may be left out.
    ``parallel`` only affects speed."""
    columns = range(X.shape[1])
    if X.dtype.kind in "iu":
        return [_integer_spec(X[:, j]) for j in columns]
    if X.dtype.kind in "bf":
        # Column-major, so each column is a contiguous view: no copy per column.
        by_row = X.strides[1] == X.itemsize and not X.flags.f_contiguous
        if by_row and X.flags.aligned and X.dtype in (np.float64, np.float32):
            columns_first = np.zeros((X.shape[1], X.shape[0]))
            _transpose_into(X, columns_first, parallel)
            return [("numbers", column) for column in columns_first]
        Xf = _aligned(np.asfortranarray(X, dtype=np.float64))
        return [("numbers", Xf[:, j]) for j in columns]
    return [
        ("values", X[:, j].tolist()) if used is None or used[j] else ("missing", len(X))
        for j in columns
    ]


def _mapping_column_spec(name: str, col: Any) -> _Spec:
    """One column of a dict. Arrays keep their typed fast paths; anything else
    goes value by value, since numpy would infer one type for all of a list's
    values."""
    if isinstance(col, (str, bytes, bytearray)):
        raise TypeError(f"column {name!r}: expected a 1-D array of values")
    if isinstance(col, np.ndarray) or hasattr(col, "__array__"):
        return _array_spec(col)
    return ("values", list(col))


def _array_spec(values: Any) -> _Spec:
    arr = np.asarray(_plain_array(values))
    if arr.ndim != 1:
        raise ValueError("each column must be 1-D")
    if arr.dtype.kind in "iu":
        return _integer_spec(arr)
    if arr.dtype.kind in "bf":
        return ("numbers", _aligned(np.ascontiguousarray(arr, dtype=np.float64)))
    return ("values", arr.tolist())


def _without_polars_nulls(X: Any) -> Any:
    """A polars frame with its all-null (``Null``-typed) columns cast to Float64.

    polars exports Null columns with a buffer that the Arrow C interface reader
    rejects; as floats they are all NaN, which is missing, like the nulls."""
    if not type(X).__module__.startswith("polars") or not hasattr(X, "schema"):
        return X
    import polars as pl

    nulls = [name for name, dtype in X.schema.items() if dtype == pl.Null]
    return X.with_columns(pl.col(nulls).cast(pl.Float64)) if nulls else X


# The estimators use the helpers above.
from ._estimators import (  # noqa: E402
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
    Progress,
)
