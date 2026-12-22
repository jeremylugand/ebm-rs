"""Oracle coverage: which of interpret's input-handling code our comparisons reach.

With ``EBM_ORACLE_COVERAGE=<data file>`` set, coverage of interpret's ``utils``
and ``glassbox._ebm`` packages is recorded, but only while interpret is predicting (``eval_terms``,
``decision_function``, ``predict_proba``, ``predict``). Training cleans inputs
too, but on training data: counting it would mark a rule as compared when no
prediction ever went through it. ``scripts/oracle_coverage.py`` then reports
which branches of interpret's input rules no comparison exercises.
"""

from __future__ import annotations

import functools
import os
from typing import Any

# Left out rather than skipped: a release refuses skipped tests.
collect_ignore = ["test_processes.py"] if os.name == "nt" else []

_DATA_FILE = os.environ.get("EBM_ORACLE_COVERAGE")
_cov: Any = None
_depth = 0


def _recording(method: Any) -> Any:
    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        global _depth
        if _depth == 0:
            _cov.start()
        _depth += 1
        try:
            return method(*args, **kwargs)
        finally:
            _depth -= 1
            if _depth == 0:
                _cov.stop()

    return wrapper


def pytest_configure(config: Any) -> None:
    global _cov
    if not _DATA_FILE:
        return
    try:
        import coverage
        import interpret
        from interpret.glassbox import (
            ExplainableBoostingClassifier,
            ExplainableBoostingRegressor,
        )
    except ImportError:
        return
    root = os.path.dirname(interpret.__file__)
    _cov = coverage.Coverage(
        data_file=_DATA_FILE,
        branch=True,
        source=[os.path.join(root, "utils"), os.path.join(root, "glassbox", "_ebm")],
    )
    for cls in (ExplainableBoostingClassifier, ExplainableBoostingRegressor):
        for name in ("eval_terms", "decision_function", "predict_proba", "predict"):
            if hasattr(cls, name):
                setattr(cls, name, _recording(getattr(cls, name)))


def pytest_unconfigure(config: Any) -> None:
    if _cov is not None:
        _cov.save()
