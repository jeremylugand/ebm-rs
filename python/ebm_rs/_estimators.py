"""Training EBMs with ebm-rs (experimental): scikit-learn estimators with
interpret's parameter names and defaults."""

from __future__ import annotations

import inspect
import math
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from . import (
    Ebm,
    _aligned,
    _init_scores,
    _mapping_column_spec,
    _matrix_specs,
    _pandas_column_spec,
    _plain_array,
    _Spec,
    _without_polars_nulls,
)
from ._ebm_rs import train as _train

_Stage = Literal["binning", "main_effects", "ranking_pairs", "pairs", "finishing"]


@dataclass(frozen=True, slots=True)
class Progress:
    """How far training is, as given to the ``callback`` of ``fit``."""

    stage: _Stage
    """What training is doing: ``"binning"``, ``"main_effects"``,
    ``"ranking_pairs"``, ``"pairs"`` then ``"finishing"``. Without pairs, or
    when training is quick, some are never seen."""
    fraction: float
    """How much of the whole training is done, from 0 to 1. It never goes
    down, and is 1 once the model is ready only. An estimate: early stopping
    decides when training ends."""
    bag: int | None
    """The outer bag this report comes from, from 0 (bags are trained at the
    same time); ``None`` when binning and finishing."""
    step: int | None
    """Boosting steps that bag has done in this stage, each updating one term."""
    metric: float | None
    """The metric on the bag's validation rows after that step: RMSE, mean
    deviance (without its constant part for Tweedie, as in interpret) or mean
    log loss. ``None`` without validation rows."""


class _FallbackBase:
    """What scikit-learn's ``BaseEstimator`` provides that the estimators
    need, for when scikit-learn isn't installed: parameters read from
    ``__init__``'s signature."""

    @classmethod
    def _get_param_names(cls) -> list[str]:
        signature = inspect.signature(cls.__init__)
        return sorted(p for p in signature.parameters if p != "self")

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self._get_param_names()}

    def set_params(self, **params: Any) -> Any:
        valid = self._get_param_names()
        for name, value in params.items():
            if name not in valid:
                raise ValueError(f"invalid parameter {name!r} for {type(self).__name__}")
            setattr(self, name, value)
        return self

    def __repr__(self) -> str:
        defaults = inspect.signature(type(self).__init__).parameters
        changed = [
            f"{name}={value!r}"
            for name, value in self.get_params().items()
            if value is not defaults[name].default and value != defaults[name].default
        ]
        return f"{type(self).__name__}({', '.join(changed)})"


class _FallbackClassifierMixin:
    _estimator_type = "classifier"

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """Mean accuracy."""
        pred = np.asarray(self.predict(X))  # type: ignore[attr-defined]
        correct = pred == _like_predictions(np.asarray(y), pred)
        return float(np.average(correct, weights=sample_weight))


class _FallbackRegressorMixin:
    _estimator_type = "regressor"

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """Coefficient of determination (R²)."""
        pred = np.asarray(self.predict(X), dtype=np.float64)  # type: ignore[attr-defined]
        y = _like_predictions(np.asarray(y, dtype=np.float64), pred)
        residual = np.average((y - pred) ** 2, weights=sample_weight)
        mean = np.average(y, weights=sample_weight)
        total = np.average((y - mean) ** 2, weights=sample_weight)
        return float(1.0 - residual / total) if total > 0 else 0.0


if TYPE_CHECKING:
    _Base = _FallbackBase
    _ClassifierMixin = _FallbackClassifierMixin
    _RegressorMixin = _FallbackRegressorMixin
else:
    try:  # scikit-learn's bases when installed: full compatibility (clone, pipelines, ...)
        from sklearn.base import BaseEstimator as _Base
        from sklearn.base import ClassifierMixin as _ClassifierMixin
        from sklearn.base import RegressorMixin as _RegressorMixin
    except ImportError:  # pragma: no cover - exercised without scikit-learn
        _Base = _FallbackBase
        _ClassifierMixin = _FallbackClassifierMixin
        _RegressorMixin = _FallbackRegressorMixin


_U64 = (1 << 64) - 1


class _ExplainableBoosting(_Base):
    """What both estimators share: fitting, and scoring through the trained
    :class:`Ebm` (``ebm_``)."""

    _task: str
    # Set by the subclasses' __init__.
    feature_names: list[str] | None
    feature_types: list[str | None] | None
    interactions: int | float | str
    random_state: int | None
    objective: str | None

    # ---- fitting ----------------------------------------------------------

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        *,
        init_score: Any = None,
        callback: Callable[[Progress], object] | None = None,
    ) -> Any:
        """Train on ``X`` (pandas, polars, pyarrow, numpy, a dict of columns
        or a list of rows) and ``y``, with optional per-row weights.

        Columns are binned as interpret bins them: numbers are continuous,
        pandas categoricals nominal (their categories keep their order), and
        text nominal unless all of it spells numbers, unless
        ``feature_types`` says otherwise. The GIL is released while training,
        on every core.

        ``init_score``, as in interpret, is what the scores start from, before
        the link function: an array of one score per row (one per class for 3
        classes or more), such as the log of the exposure for a number of
        claims, or a fitted model to improve on (an ``Ebm`` or a scikit-learn
        estimator). The model doesn't include it: give it to :meth:`predict`
        too. ``score`` doesn't take it.

        ``callback`` is called with a :class:`Progress` about ten times a
        second, then once the model is ready, from the thread that called
        ``fit``. Training goes on meanwhile. An exception it raises stops
        training and comes out of ``fit``; what it returns is ignored.
        """
        if callback is not None and not callable(callback):
            raise TypeError(f"callback must be callable, got {type(callback).__name__}")
        names, data, kinds = self._columns(X)
        n_features = len(names) if names is not None else len(_arrow_names(data))
        target = self._target(y)
        weights = None
        if sample_weight is not None:
            weights = _one_dimension(np.asarray(sample_weight, dtype=np.float64), "sample_weight")
            weights = _aligned(np.ascontiguousarray(weights))
        init = None
        if init_score is not None:
            init = _init_scores(init_score, X, *self._link(target))
        params = self._settings(n_features)
        params["keep_category_order"] = _have_ordered_categories(X)
        tell = None if callback is None else lambda *report: callback(Progress(*report))
        model = _train(self._task, names, data, kinds, target, weights, params, tell, init)
        self.ebm_ = Ebm(model)
        self.feature_names_in_ = np.asarray(self.ebm_.feature_names, dtype=object)
        self.n_features_in_ = len(self.ebm_.feature_names)
        if self._task == "classification":
            self.classes_ = self.ebm_.classes
        return self

    def _settings(self, n_features: int) -> dict[str, Any]:
        """The trainer's settings, in the names of ``EbmTrainer``."""
        settings: dict[str, Any] = {
            name: getattr(self, name)
            for name in (
                "max_bins",
                "max_interaction_bins",
                "validation_size",
                "outer_bags",
                "learning_rate",
                "greedy_ratio",
                "smoothing_rounds",
                "interaction_smoothing_rounds",
                "max_rounds",
                "early_stopping_rounds",
                "early_stopping_tolerance",
                "min_samples_leaf",
                "min_hessian",
                "reg_lambda",
                "max_delta_step",
                "gain_scale",
                "min_cat_samples",
                "cat_smooth",
            )
        }
        settings["validation_size"] = float(settings["validation_size"])
        seed = self.random_state
        if seed is None:
            seed = int.from_bytes(os.urandom(8), "little")
        settings["random_state"] = int(seed) & _U64
        settings.update(_interactions(self.interactions, n_features))
        if self._task == "regression":
            settings["objective"] = self.objective or "rmse"
        elif self.objective and self.objective.strip().lower() != "log_loss":
            raise ValueError(f"unsupported objective {self.objective!r}: expected log_loss")
        return settings

    def _link(self, target: Any) -> tuple[str, int]:
        """The link function of the model to train, and its scores per row."""
        if self._task == "regression":
            squared_error = (self.objective or "rmse").strip().lower() == "rmse"
            return ("identity" if squared_error else "log"), 1
        n_classes = len(set(target))
        return ("mlogit", n_classes) if n_classes > 2 else ("logit", 1)

    def _columns(self, X: Any) -> tuple[list[str] | None, Any, list[str | None]]:
        """The feature names, the data (column specs, or an Arrow stream
        whose columns are all features when names is None) and each
        feature's type (None: from its column)."""
        X = _plain_array(X)
        pd = sys.modules.get("pandas")
        if pd is not None and isinstance(X, pd.DataFrame):
            names = self._names([str(c) for c in X.columns])
            types = self._types(len(names))
            specs: list[_Spec] = []
            for j, name in enumerate(names):
                s = X.iloc[:, j]
                if types[j] is None and isinstance(s.dtype, pd.CategoricalDtype):
                    types[j] = "nominal"  # as interpret reads pandas categoricals
                specs.append(_pandas_column_spec(name, s, types[j] == "continuous"))
            return names, specs, types
        if isinstance(X, Mapping):
            names = self._names([str(k) for k in X])
            columns = zip(names, X.values(), strict=True)
            specs = [_mapping_column_spec(name, col) for name, col in columns]
            return names, specs, self._types(len(names))
        if hasattr(X, "__arrow_c_stream__") and not isinstance(X, np.ndarray):
            X = _without_polars_nulls(X)
            found = _arrow_names(X)
            if self.feature_names is not None and list(self.feature_names) != found:
                raise ValueError(
                    "feature_names must match the columns of a table; "
                    "select or rename the columns instead"
                )
            return None, X, self._types(len(found)) if found else []
        if type(X).__name__ == "LazyFrame":
            raise TypeError("call .collect() on the polars LazyFrame first")
        if isinstance(X, (str, bytes, bytearray)):
            raise TypeError("expected a batch of feature values, got text")
        if isinstance(X, (list, tuple)):
            # Rows of mixed values keep each value's type.
            X = np.asarray(X, dtype=object) if X and not _all_numbers(X) else np.asarray(X)
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise ValueError(f"expected a 2-D array (rows x features), got {arr.ndim}-D")
        names = self._names([f"feature_{j:04d}" for j in range(arr.shape[1])], positional=True)
        return names, _matrix_specs(arr), self._types(len(names))

    def _names(self, found: list[str], *, positional: bool = False) -> list[str]:
        if self.feature_names is None:
            names = found
        else:
            names = [str(n) for n in self.feature_names]
            if len(names) != len(found):
                raise ValueError(
                    f"feature_names has {len(names)} names but X has {len(found)} columns"
                )
            if not positional and names != found:
                raise ValueError(
                    "feature_names must match the columns of a DataFrame or dict; "
                    "select or rename the columns instead"
                )
        if len(set(names)) != len(names):
            raise ValueError("feature names must be unique")
        return names

    def _types(self, n: int) -> list[str | None]:
        if self.feature_types is None:
            return [None] * n
        types = list(self.feature_types)
        if len(types) != n:
            raise ValueError(f"feature_types has {len(types)} entries but X has {n} columns")
        return [None if t in (None, "auto") else str(t) for t in types]

    def _target(self, y: Any) -> Any:
        if self._task == "regression":
            target = _one_dimension(np.asarray(y, dtype=np.float64), "y")
            return _aligned(np.ascontiguousarray(target))
        labels = _one_dimension(np.asarray(y), "y")
        if labels.dtype.kind == "S":
            labels = labels.astype(np.str_)
        if labels.dtype.kind == "f" and _is_continuous(labels):
            raise ValueError(
                "y has continuous values, not class labels: use "
                "ExplainableBoostingRegressor, or group the values into classes"
            )
        return labels.tolist()

    # ---- scoring ----------------------------------------------------------

    def decision_function(self, X: Any, init_score: Any = None) -> np.ndarray:
        """Raw additive scores: shape ``(n,)``, or ``(n, n_classes)`` for multiclass.
        See :meth:`Ebm.decision_function` for ``init_score``."""
        return self._ebm().decision_function(X, init_score)

    def predict(self, X: Any, init_score: Any = None) -> np.ndarray:
        """Class labels for a classifier, or predicted values for a regressor.
        See :meth:`Ebm.decision_function` for ``init_score``."""
        return self._ebm().predict(X, init_score)

    def predict_with_uncertainty(self, X: Any, init_score: Any = None) -> np.ndarray:
        """Raw scores and their standard deviations across bags, shape
        ``(n, 2)``. See :meth:`Ebm.predict_with_uncertainty`."""
        return self._ebm().predict_with_uncertainty(X, init_score)

    def eval_terms(self, X: Any) -> np.ndarray:
        """Each term's contribution per row, as interpret's ``eval_terms``."""
        return self._ebm().explain(X)

    # ---- the trained model ------------------------------------------------

    @property
    def term_names_(self) -> list[str]:
        return self._ebm().term_names

    @property
    def term_features_(self) -> list[tuple[int, ...]]:
        return self._ebm().term_features

    @property
    def intercept_(self) -> np.ndarray | float:
        intercept = self._ebm().intercept
        return float(intercept[0]) if self._task == "regression" else intercept

    def term_scores(self, term: int | str) -> np.ndarray:
        """A term's score table, as interpret's ``term_scores_[term]``."""
        return self._ebm().term_scores(term)

    def to_json(self, *, keep_all_fields: bool = True) -> str:
        """The trained model in interpret's JSON format.
        See :meth:`save` for ``keep_all_fields``."""
        return self._ebm().to_json(keep_all_fields=keep_all_fields)

    def save(self, path: str | os.PathLike[str], *, keep_all_fields: bool = True) -> None:
        """Write the trained model in interpret's JSON format (load it with
        :meth:`Ebm.load`). With ``keep_all_fields=False``, only what scoring
        needs is written: see :meth:`Ebm.save`."""
        self._ebm().save(path, keep_all_fields=keep_all_fields)

    def _ebm(self) -> Ebm:
        ebm: Ebm | None = getattr(self, "ebm_", None)
        if ebm is None:
            raise _not_fitted(self)
        return ebm


class ExplainableBoostingClassifier(_ClassifierMixin, _ExplainableBoosting):
    """An Explainable Boosting classifier trained by ebm-rs (experimental),
    with interpret's parameter names and defaults.

    Follows interpret's algorithm: quantile binning, outer bags, smoothing
    then greedy boosting with early stopping, then pairs picked by FAST.
    Models reach interpret's accuracy, not its exact numbers. After
    :meth:`fit`, ``ebm_`` is the trained :class:`Ebm`.

    ``interactions`` is a number of pairs, a multiple of the number of
    features such as ``"3x"``, or a fraction below 1 of it, as in interpret;
    0 trains main effects only. ``random_state=None`` picks a random seed.
    """

    _task = "classification"

    def __init__(
        self,
        feature_names: list[str] | None = None,
        feature_types: list[str | None] | None = None,
        max_bins: int = 1024,
        max_interaction_bins: int = 64,
        interactions: int | float | str = "3x",
        validation_size: float = 0.15,
        outer_bags: int = 14,
        learning_rate: float = 0.015,
        greedy_ratio: float = 10.0,
        smoothing_rounds: int = 75,
        interaction_smoothing_rounds: int = 75,
        max_rounds: int = 50000,
        early_stopping_rounds: int = 100,
        early_stopping_tolerance: float = 1e-5,
        min_samples_leaf: int = 4,
        min_hessian: float = 1e-4,
        reg_lambda: float = 0.0,
        max_delta_step: float = 0.0,
        gain_scale: float = 5.0,
        min_cat_samples: int = 10,
        cat_smooth: float = 10.0,
        random_state: int | None = 42,
        objective: str | None = "log_loss",
    ) -> None:
        self.feature_names = feature_names
        self.feature_types = feature_types
        self.max_bins = max_bins
        self.max_interaction_bins = max_interaction_bins
        self.interactions = interactions
        self.validation_size = validation_size
        self.outer_bags = outer_bags
        self.learning_rate = learning_rate
        self.greedy_ratio = greedy_ratio
        self.smoothing_rounds = smoothing_rounds
        self.interaction_smoothing_rounds = interaction_smoothing_rounds
        self.max_rounds = max_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.early_stopping_tolerance = early_stopping_tolerance
        self.min_samples_leaf = min_samples_leaf
        self.min_hessian = min_hessian
        self.reg_lambda = reg_lambda
        self.max_delta_step = max_delta_step
        self.gain_scale = gain_scale
        self.min_cat_samples = min_cat_samples
        self.cat_smooth = cat_smooth
        self.random_state = random_state
        self.objective = objective

    def predict_proba(self, X: Any, init_score: Any = None) -> np.ndarray:
        """Class probabilities, shape ``(n, n_classes)``.
        See :meth:`Ebm.decision_function` for ``init_score``."""
        return self._ebm().predict_proba(X, init_score)


class ExplainableBoostingRegressor(_RegressorMixin, _ExplainableBoosting):
    """An Explainable Boosting regressor trained by ebm-rs (experimental),
    with interpret's parameter names and defaults. See
    :class:`ExplainableBoostingClassifier`.

    ``objective`` is what it minimizes: ``"rmse"`` (squared error),
    ``"poisson_deviance"`` for counts and frequencies, ``"gamma_deviance"``
    for positive amounts, or ``"tweedie_deviance:variance_power=1.5"`` for
    amounts that are often zero, with a power between 1 and 2. All but the
    first have a log link: predictions are positive, and the features' effects
    multiply each other.
    """

    _task = "regression"

    def __init__(
        self,
        feature_names: list[str] | None = None,
        feature_types: list[str | None] | None = None,
        max_bins: int = 1024,
        max_interaction_bins: int = 64,
        interactions: int | float | str = "5x",
        validation_size: float = 0.15,
        outer_bags: int = 14,
        learning_rate: float = 0.04,
        greedy_ratio: float = 10.0,
        smoothing_rounds: int = 500,
        interaction_smoothing_rounds: int = 100,
        max_rounds: int = 50000,
        early_stopping_rounds: int = 100,
        early_stopping_tolerance: float = 1e-5,
        min_samples_leaf: int = 4,
        min_hessian: float = 0.0,
        reg_lambda: float = 0.0,
        max_delta_step: float = 0.0,
        gain_scale: float = 5.0,
        min_cat_samples: int = 10,
        cat_smooth: float = 10.0,
        random_state: int | None = 42,
        objective: str | None = "rmse",
    ) -> None:
        self.feature_names = feature_names
        self.feature_types = feature_types
        self.max_bins = max_bins
        self.max_interaction_bins = max_interaction_bins
        self.interactions = interactions
        self.validation_size = validation_size
        self.outer_bags = outer_bags
        self.learning_rate = learning_rate
        self.greedy_ratio = greedy_ratio
        self.smoothing_rounds = smoothing_rounds
        self.interaction_smoothing_rounds = interaction_smoothing_rounds
        self.max_rounds = max_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.early_stopping_tolerance = early_stopping_tolerance
        self.min_samples_leaf = min_samples_leaf
        self.min_hessian = min_hessian
        self.reg_lambda = reg_lambda
        self.max_delta_step = max_delta_step
        self.gain_scale = gain_scale
        self.min_cat_samples = min_cat_samples
        self.cat_smooth = cat_smooth
        self.random_state = random_state
        self.objective = objective


def _interactions(value: Any, n_features: int) -> dict[str, Any]:
    """interpret's ``interactions`` as a trainer setting: a count, ``"3x"``,
    or a fraction below 1 of the number of features."""
    if isinstance(value, str):
        text = value.strip()
        if not text.lower().endswith("x"):
            raise ValueError("a string for interactions must end in 'x', such as '3x'")
        multiple = float(text[:-1])
        if multiple < 0:
            raise ValueError("interactions cannot be negative")
        return {"interactions_per_feature": multiple}
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("interactions must be a number or a string such as '3x'")
    if isinstance(value, (int, np.integer)):
        if value < 0:
            raise ValueError("interactions cannot be negative")
        return {"interactions": int(value)}
    if isinstance(value, (float, np.floating)):
        if value < 0:
            raise ValueError("interactions cannot be negative")
        if value < 1:
            return {"interactions": math.ceil(n_features * value)}
        if float(value).is_integer():
            return {"interactions": int(value)}
        raise ValueError("interactions above 1 must be an int, not a float")
    raise NotImplementedError(
        "interactions as a list of feature pairs is not supported yet; pass a count or 'Nx'"
    )


def _one_dimension(array: np.ndarray, name: str) -> np.ndarray:
    """One value per row; a table of one column is accepted."""
    if array.ndim == 2 and array.shape[1] == 1:
        return array[:, 0]
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {array.shape}")
    return array


def _have_ordered_categories(X: Any) -> list[bool]:
    """Whether each column says in which order its categories go, as pandas
    categoricals do (``ordered`` or not), and as interpret reads them."""
    pd = sys.modules.get("pandas")
    if pd is None or not isinstance(X, pd.DataFrame):
        return []
    return [isinstance(dtype, pd.CategoricalDtype) for dtype in X.dtypes]


def _like_predictions(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """``y`` with one value per prediction, so that comparing the two doesn't
    broadcast one over the other."""
    y = _one_dimension(y, "y")
    if len(y) != len(pred):
        raise ValueError(f"y has {len(y)} rows, but X has {len(pred)}")
    return y


def _is_continuous(labels: np.ndarray) -> bool:
    """Whether float labels are measurements rather than classes: not whole
    numbers, and mostly different from row to row."""
    n_distinct = len(np.unique(labels))
    return (
        n_distinct > max(20, len(labels) // 2)
        and bool(np.isfinite(labels).all())
        and bool((labels != np.floor(labels)).any())
    )


def _all_numbers(rows: list[Any] | tuple[Any, ...]) -> bool:
    """Whether every value of a list of rows is a plain number (or None), so
    numpy can make one float array of them without changing any value."""
    for row in rows:
        values = row if isinstance(row, (list, tuple, np.ndarray)) else (row,)
        for v in values:
            if isinstance(v, (bool, str, bytes)) or not isinstance(
                v, (int, float, np.integer, np.floating)
            ):
                return False
    return True


def _arrow_names(X: Any) -> list[str]:
    for attr in ("column_names", "columns"):
        names = getattr(X, attr, None)
        if isinstance(names, (list, tuple)):
            return [str(n) for n in names]
    schema = getattr(X, "schema", None)
    names = getattr(schema, "names", None)
    return [str(n) for n in names] if names is not None else []


def _not_fitted(estimator: Any) -> Exception:
    try:
        from sklearn.exceptions import NotFittedError

        error: Exception = NotFittedError(
            f"this {type(estimator).__name__} is not fitted yet; call fit first"
        )
        return error
    except ImportError:  # pragma: no cover - exercised without scikit-learn
        return AttributeError(f"this {type(estimator).__name__} is not fitted yet; call fit first")
