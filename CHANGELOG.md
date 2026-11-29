# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- Python: a list of rows (or a dict of lists) mixing numbers and text was converted
  to strings by numpy before scoring, so values such as `10.0` (for a category `10`)
  or `True` landed in the wrong bin and the scores differed from `interpret`'s.
- A number on a categorical feature now matches the category `interpret` would
  spell it as, for infinities and numbers written in scientific notation too:
  `inf` matches `"inf"` and `1e16` matches `"1e+16"`. They went to the unknown bin.
- Python: scoring an object that only implements `__arrow_c_array__` (a single
  record batch from an Arrow library other than pyarrow) raised `TypeError`.

## [0.1.0] - 2026-11-28

First release.

- Load models exported with `interpret`'s `to_json()` (interpret ≥ 0.7), in Rust and
  Python.
- Binary and multiclass classification and regression, with the `logit`, `mlogit`,
  `identity` and `log` links, and interactions of any order.
- Single-row and batch scoring: `decision_function`, `predict_proba`, `predict` and
  per-term `explain`, matching `interpret` to floating-point rounding.
- Multi-core batch scoring with rayon (the `parallel` feature, on by default).
- Python bindings taking numpy, pandas, polars, pyarrow and any Arrow
  (`__arrow_c_stream__`) input, plus `Ebm.from_interpret` to convert a fitted model in
  memory.

[Unreleased]: https://github.com/jeremylugand/ebm-rs/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jeremylugand/ebm-rs/releases/tag/v0.1.0
