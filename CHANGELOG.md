# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.6.0] - 2026-12-23

Batch scoring uses every core for more inputs, with the same results, and takes
initial scores. Uncertainties are available. Training learns frequencies and costs
(Poisson, Gamma, Tweedie), with offsets. In Python, two errors for Arrow and polars
tables change type (see Changed).

### Added

- Training: `objective="poisson_deviance"`, `"gamma_deviance"` and
  `"tweedie_deviance:variance_power=1.5"` for regressors, as in `interpret`: counts,
  frequencies and costs, with a log link. In Rust, `EbmTrainer::objective` and
  `RegressionObjective`.
- Training: `fit` takes `init_score`, as in `interpret`: what each row's score starts
  from, such as the log of the exposure, or a fitted model to improve on. In Rust,
  `EbmTrainer::fit_from_scores`.
- `predict_with_uncertainty`, as in `interpret`: each row's raw score and its
  standard deviation across the model's bags, for regression and binary models that
  have the scores of each bag (loaded with `keep_all_fields`, or trained by
  ebm-rs). In Python, on `Ebm` and the estimators; in Rust, for a row or a batch
  (`predict_with_uncertainty_batch`, and `_par`).
- Python: bin rows once with `Ebm.bin_rows(X)`, then give the resulting `Binned` in
  place of `X` to score them as many times as needed, after editing the model for
  example. `Ebm.term_contributions(term, X)` gives one term's contributions.
- Rust: `Ebm::explain_binned`, every term's contribution to binned rows, and
  `Ebm::bin_arrow_batches` (feature `arrow`), which bins many record batches into
  one `Binned`, several at a time.
- Python: `decision_function`, `predict_proba` and `predict` take `init_score`, as
  in `interpret`: an array of scores to start from, or a fitted model (an `Ebm` or
  a scikit-learn estimator). A model trained with one needs it to predict. The
  estimators take it too.
- Rust: `Ebm::predict_proba_from_scores` and `Ebm::predict_from_scores` (and their
  `_par` versions) turn raw scores into probabilities and predictions: after adding
  an offset, or from the scores of binned rows.

### Changed

- Python: numpy arrays in C order, numpy's default, are read on every core and in
  an order that suits the cache: 1M rows of 30 features take 25 ms instead of
  116 ms (Apple M5, 10 cores), and 108 ms instead of 186 ms on one core. The same
  goes for float32 arrays (24 ms instead of 71 ms). Arrays in Fortran order, still
  the fastest (14 ms), are read in place as before.
- Python: Arrow tables made of many small batches are scored on every core, several
  batches at a time: the same rows in batches of 1,024 take 32 ms instead of 94 ms.
- Multiclass models use threads from fewer rows, since each class adds work: with
  100 classes and 10 terms, `predict_proba` of 2,000 rows takes 0.38 ms instead of
  1.0 ms. Scoring binned rows follows the same rule.
- **Breaking (Python):** Arrow and polars tables without a column the model reads
  raise `KeyError`, as pandas tables and dicts do, instead of `ValueError`. Rows
  given as a mapping other than a dict now say which feature is missing.
- **Breaking (Python):** Arrow and polars columns of a type that can't be read,
  such as dates, raise `TypeError`, as pandas columns do, instead of `ValueError`,
  for scoring and for training.

### Fixed

- Features that no term reads (after `remove_terms` in `interpret`, for example)
  are no longer required in inputs matched by name: pandas, Arrow and polars
  tables, dicts, and rows as dicts. Their values are no longer read either, so
  they can be of any type. In Rust, `with_arrow_columns` gives the new
  `Column::Missing` in their place, and `FeatureRef::is_used` tells which they are.
- Rust: a model refuses `Binned` rows (`Error::BinnedMismatch`) binned with other
  cuts or categories. With the same numbers of bins, it accepted them and gave
  wrong scores.
- Python: the keys of a row given as a dict go by their text, as those of a dict
  of columns do: `predict_one({0: 1.5})` finds the feature `"0"`.
- Rust: a model without features scores as many rows as an Arrow batch has, or as
  the `Column::Missing` it is given alone, instead of none.

## [0.5.1] - 2026-12-23

Training now learns categories in a meaningful order, such as dates, about as well
as `interpret`, and can be followed with a callback. Models trained with nominal
features change. Scoring changes only for pandas categoricals of timestamps, of
timedeltas or of mixed types, whose rows were taken for unknown categories.

### Added

- Follow training while it runs, for a progress bar: in Rust,
  `EbmTrainer::on_progress(|p| ...)` is called with a `Progress` (the stage, an
  estimate of the fraction done, and a bag's step and validation metric) about
  every 50 ms, from the training threads; in Python,
  `fit(X, y, callback=...)` calls it with an `ebm_rs.Progress` about every
  100 ms, from the thread that called `fit`, and an exception it raises stops
  training. The models are the same with or without it.

### Fixed

- Training learns categories whose names sort in a meaningful order, such as
  dates written as text, as well as `interpret`: the smoothing rounds cut them
  in the order of their names instead of a random one. With 400 days of 5 rows
  each, the error was twice `interpret`'s. Models with nominal features change;
  with hundreds of rare categories in no order, their error can be about 3%
  higher, as `interpret`'s is.
- Training keeps the order of a pandas categorical's categories, as `interpret`
  does, instead of sorting them by name. With days written as `14 Mar 2024`, the
  error was twice `interpret`'s. From Rust, ask for it with the new
  `EbmTrainer::keep_category_order`.
- Training gives a score to the categories a pandas categorical declares but no
  row has, as `interpret` does, instead of leaving them unknown: with a quarter
  of the days absent, the error was about 45% higher than `interpret`'s. The
  same goes for categories absent from the training rows of one bag only. In a
  pair, they get the scores of the closest category that has rows.
- Python: pandas categoricals of timestamps or timedeltas are named as in
  `interpret` (`2024-01-01T00:00:00.000000`), and so are the numbers and bools
  of those that mix them with text (`2.0`, `True`). Scoring one with a model
  trained by `interpret` took these rows for an unknown category, without an
  error. A model trained on such a column by ebm-rs 0.5.0 must be trained again.
- Python: the intervals of `pd.cut` and `pd.qcut` are accepted, for training and
  for scoring.
- Training with a high `min_hessian` is as accurate as with `interpret`: the
  smoothing rounds no longer follow it above 1e-4.
- Python, without scikit-learn installed: the estimators' `score` was wrong,
  without an error, when `y` was a table of one column. A `y` of one value is
  now refused, as any other wrong length.

## [0.5.0] - 2026-12-22

ebm-rs can now train EBMs, without `interpret`, from Python and from Rust. This is
experimental: the API, and the models a given seed gives, may change between
releases. Models can also be pickled, take much less memory to load and save, and
can be saved without what scoring doesn't need. Breaking changes affect only Rust
code using `Binned` (see Changed). Python code keeps working, except that a failed
`save` raises `OSError` instead of `ValueError`.

### Added

- Rust (experimental, feature `train`): train models without `interpret`,
  with `ebm::train::EbmTrainer::classifier()` or `::regressor()` then
  `fit(names, columns, target)`. Follows `interpret`'s algorithm and defaults
  (quantile binning, outer bags, smoothing then greedy boosting, early
  stopping, centered terms) for main effects and pairs of features (picked
  by FAST, 3 per feature for classifiers and 5 for regressors by default,
  boosted with 2D trees on a second, 64-bin level), with RMSE, binary and
  multiclass log loss. The result is an ordinary `Ebm`, with standard
  deviations, bagged scores and bin weights. Ordinal features and other
  objectives are not supported yet (see `docs/training.md`). Another thread
  can stop it with `EbmTrainer::cancel_flag`: `fit` then fails with the new
  `Error::Cancelled`.
- Python (experimental): train without `interpret` with
  `ebm_rs.ExplainableBoostingClassifier` / `ExplainableBoostingRegressor`:
  scikit-learn's `fit` / `predict` API (and its `clone`, pipelines and model
  selection when it is installed), `interpret`'s parameter names and
  defaults, any input prediction takes. `clf.ebm_` is the trained `Ebm`.
  Ctrl-C stops `fit` within about a second.
  Settings that make no sense (NaN, negative regularization, ...) raise a
  `ValueError` that names them, and so does a classifier's target of
  continuous values. As in `interpret`, a column of text or decimals that all
  spell numbers is continuous.
- Python: `Ebm` and the fitted estimators can be pickled (so also saved with
  `joblib` and sent to other processes) and copied with `copy.deepcopy`.
  Scores are bit-identical, and edits and the fields kept by
  `keep_all_fields` are included. `copy.copy(ebm)` now gives an independent
  model too: before, editing the copy also edited the original.
- Rust: `ebm::train::default_kind(column)`, the kind of feature training makes
  of a column when it isn't given.
- Rust: `ebm::arrow_columns(batch, names, f)` reads named columns of an
  Arrow record batch without a model (feature `arrow`).
- Rust: `Ebm::with_arrow_columns_par` and `ebm::arrow_columns_par` convert a
  large batch's columns on every core (features `arrow` and `parallel`): 5 to
  6 times faster on 64K rows of 50 columns, so reading Arrow batches one after
  another and binning them with `bin_columns_into` takes half the time.
  Python uses them, except with `parallel=False`.
- Rust: fill one `Binned` batch by batch, without gathering the raw columns
  first: `Ebm::new_binned(n_rows)` then `Ebm::bin_columns_into(&mut binned,
  first_row, columns)` for each batch, in any order. Rows that don't fit fail
  with the new `Error::BinnedRows`.
- Rust: `Binned::memory_size`, the bytes its bin indexes take.
- Save a model without the fields scoring doesn't need (bagged scores,
  standard deviations, ...), for a file several times smaller with the same
  scores: `WriteOptions` with `Ebm::to_path_with`, `to_writer_with` and
  `to_json_string_with` in Rust, `keep_all_fields=False` in Python's `save`
  and `to_json`.

### Changed

- Models hold the fields kept with `keep_all_fields` as plain arrays instead of
  parsed JSON, and are read and written as a stream. For a model of 354 MB:
  loading it with every field takes 220 MB of memory instead of 1.6 GB, loading
  it for scoring 60 MB instead of 510 MB, and saving it 1 MB instead of 580 MB.
  Files over 16 MB load slower for scoring (0.6 s instead of 0.35 s for this
  one); smaller ones are still read whole, and load up to 10% faster. Written
  files are the same.
- **Breaking (Rust):** `Binned` is no longer generic over its index type: each
  binning is stored in the smallest of `u8`, `u16` and `u32` that holds its
  bins, so interactions take one byte per row even when a main term needs
  two. `bin_columns` takes no type parameter and no longer fails with
  `BinIndexTooSmall`; `Binned::column` returns a `BinColumn` (`U8`, `U16` or
  `U32` slice) instead of `&[B]`.

### Fixed

- Python: a DataFrame whose column names aren't text, such as
  `pd.DataFrame(array)`, no longer fails with `input has no column named '0'`:
  names go by their text, as in `interpret`. A model trained without names (on
  a numpy array) reads the columns of a pandas, polars or Arrow table in order.
- Python: scoring a large batch in a process forked from one that had already
  scored a large batch (`multiprocessing`, gunicorn workers) no longer hangs.
- Saving a model (`Ebm::to_path`, and `save` in Python) replaces an existing
  file only once the new one is complete. Before, a save that failed, on a full
  disk for example, destroyed the model that was there.
- An I/O error while writing a model is `Error::Io` (`OSError` in Python)
  instead of `Error::Json` (`ValueError`).

### Documentation

- The known difference with `interpret` on bools in a categorical column is
  stated exactly: missing values, NaN included, don't count among the other
  values (next to text and a NaN, `interpret` still reads `False` as `"False"`,
  and ebm-rs as `"0"`), and it only concerns Python bools, not `np.bool_`.

## [0.4.0] - 2026-12-08

Models can now be inspected, edited and saved back in `interpret`'s format,
from Rust and from Python; binned data can be scored without binning again;
the crate reads Arrow record batches; and scoring is faster, notably on text
columns and for explanations. Breaking changes affect only Rust code using
`Explanation` or `decision_function_into` (see Changed). Python code keeps
working, except that `Ebm.load` raises `FileNotFoundError` for a missing file.

### Added

- Rust: read a model's features, binning and terms, as `interpret` exposes
  them in Python (`bins_`, `term_features_`, `term_scores_`, `intercept_`):
  `Ebm::feature`, `Ebm::features`, `Ebm::term`, `Ebm::terms`, `Ebm::n_terms`,
  with `FeatureRef`, `BinningRef` (bin layout, `bin`) and `TermRef` (features,
  binning levels, shape, scores).
- Rust: `BinningRef::bin_column` bins a whole column into `u8`, `u16` or `u32`
  indexes (trait `BinIndex`), exactly as scoring does, in parallel with the
  `parallel` feature.
- Rust: change a model in place with `Ebm::term_scores_mut` and
  `Ebm::intercept_mut` (table shapes stay fixed).
- Rust: write a model back to `interpret`'s JSON with `Ebm::to_json_string`,
  `Ebm::to_writer` and `Ebm::to_path`. Reloading gives bit-identical scores.
- Rust: `LoadOptions::keep_all_fields` (with `Ebm::from_json_str_with`,
  `from_reader_with`, `from_path_with`) keeps the fields scoring doesn't need
  (standard deviations, bagged scores, histograms, ...): `TermRef::
  standard_deviations` returns them, and written files keep them, so
  `interpret` can read them back. Off by default, so loading for scoring
  costs nothing more. When a term or the intercept was edited, its bags are
  written as the edited values and its standard deviations as zeros.
- Rust: `TermRef::bin_weights`, the training weight of each bin as
  `interpret` records it (`bin_weights_`), with `keep_all_fields`. It lets a
  model be shown with its exposure histogram and term importances without
  any data.
- `Error::BinIndexTooSmall`, for bins that don't fit the index type.
- Rust: bin a batch once with `Ebm::bin_columns` (into `Binned<u8>`, `<u16>` or
  `<u32>`), then score it as often as needed without binning again:
  `decision_function_binned` (and `_into`) for the scores,
  `term_contributions_binned` (and `_into`) for one term's contributions.
  Results are bit-identical to `decision_function_batch` and `explain_batch`,
  edits made with `term_scores_mut` are taken into account, and large batches
  use every core with the `parallel` feature. `Binned::column` returns the bins
  of one binning. On 1M rows of a 40-term model, scoring binned rows takes
  2.8 ms against 13 ms for `decision_function_batch_par`.
- `Error::BinnedMismatch`, for binned data scored by a model with a different
  binning, and `Error::NoSuchTerm`.
- Rust: feature `arrow` and `Ebm::with_arrow_columns`, which reads the
  feature columns of an Arrow `RecordBatch` (arrow-array 60), matched by name,
  and passes them to a closure, typically a batch method. It applies the
  conversions the Python package uses for polars and pyarrow tables (exact
  integers, decimals as `Decimal` text, dictionaries binned once per
  category, nulls as missing), which now live in the crate. New errors:
  `Error::MissingColumn`, `Error::DuplicateColumn`,
  `Error::UnsupportedColumn`.
- Python: read, edit and save models. `Ebm.bins`, `term_features`,
  `term_binning_levels`, `term_scores(term)`, `standard_deviations(term)` and
  `bin_weights(term)` give `interpret`'s `bins_`, `term_features_`,
  `term_scores_`, `standard_deviations_` and `bin_weights_` (terms by index or
  name; arrays are read-only copies). `set_term_scores(term, scores)` and
  `set_intercept(values)` change the model; a batch scoring in another thread
  keeps the model it started with. `to_json()` and `save(path)` write it back
  in `interpret`'s format. `load`, `from_json` and `from_interpret` take
  `keep_all_fields=True` to keep standard deviations, bin weights and the
  other fields scoring doesn't need.

### Changed

- **Breaking (Rust):** `Explanation` keeps its data private and stores the
  contributions in one flat, term-major vector instead of one `Vec` per term,
  so `explain` makes one allocation for the contributions instead of one per
  term. Read it with `intercept()`, `n_scores()`, `n_terms()`, `term(i)`,
  `terms()` (an iterator of per-term slices) and `contributions()` (the flat
  slice, laid out like one row of `explain_batch`). Replace
  `e.contributions[t]` with `e.term(t).unwrap()` and `&e.contributions` with
  `e.terms()`.
- **Breaking (Rust):** `decision_function_into` returns
  `Error::OutputLength` when the output buffer doesn't hold exactly
  `n_scores` values, like the batch `_into` methods, instead of panicking.
- Python: `Ebm.load` raises `FileNotFoundError` (or another `OSError`) when
  the file can't be read, instead of `ValueError`.
- Faster scoring (single thread, 100k rows, same results bit for bit):
  - Categories are looked up with foldhash instead of SipHash: text columns
    that aren't dictionary-encoded (Arrow `Utf8`, polars `String`) score up
    to 2.3× faster, and integers or floats on categorical features up to 5×.
    From Python, a polars frame of 20 text columns goes from 23.9 to 15.2 ms.
  - Multiclass batches have dedicated loops for mains and pairs: 3.6 → 2.2 ms
    with the gain above.
  - `explain_batch` uses the same dedicated loops: 1.6 to 1.9× faster
    (14.3 → 8.3 ms for a 40-term model).
  - A single row zeroes a buffer sized to the model instead of 2 KB: 80 → 63
    ns per row for a 5-feature model.
  - Loading with `keep_all_fields` no longer copies the file's extra fields:
    211 → 175 ms for a 120 MB model.

## [0.3.1] - 2026-12-07

### Security

- Require `serde_json` 1.0.157 or later, which fixes RUSTSEC-2026-0649
  (deserializing `RawValue` from a map skipped JSON validation) and
  RUSTSEC-2026-0650 (parsing a `Value` from untrusted input could overflow
  the stack). The crate uses both when loading a model file. The Python
  wheels embed `serde_json`, so Python users need this release to get the
  fixes.

## [0.3.0] - 2026-12-01

### Added

- Load and score InterpretML single-class classifiers and two-class models that
  use the `mlogit` link. Rust callers can match on `Link::Monoclassification`.
- Rust: `Link::name()` gives the link's name as written in the model JSON.
- A structure-aware fuzz target for the model loader (`model_json`), run in CI
  and weekly.

### Changed

- **Breaking (Rust):** `Link`, `Task`, `Prediction` and `ClassLabel` are now
  `#[non_exhaustive]`, so a `match` on them needs a wildcard arm (`_ => ...`).
  This lets future releases add a link, task or label type without breaking your
  code again. `Link` also has a new variant, `Monoclassification`.
- **Breaking:** model files with invalid score dimensions, class counts,
  duplicate feature names or ambiguous bins, which could load before, are now
  rejected (see Fixed).
- `predict_proba` on a regression model now says so and points to `predict`
  (the error was "this operation needs a classification model").
- Rust's `decision_function_batch_into` and `decision_function_batch_par_into`
  return `Error::OutputLength` for a wrongly sized buffer. Oversized batch
  outputs return `Error::OutputTooLarge`.
- Python: reject a standalone pandas `Series` as input, matching InterpretML.

### Fixed

- Python: masked NumPy entries score as missing in rows, batches and column
  mappings, even when the array has a custom fill value.
- Match InterpretML's reading of numeric text with underscores or Unicode digits,
  text with trailing NUL padding, and floating-point category names at rounding
  ties. Non-finite scores and extreme inverse-link inputs follow InterpretML.
- Preserve NumPy `longlong`/`ulonglong` values, big-endian unsigned integers and
  Arrow decimal values without rounding. Accept unaligned NumPy arrays.
- Reject malformed model JSON with invalid score dimensions, class counts,
  duplicate feature names or ambiguous bins with a model error.
- Python: preserve the row count of intercept-only batches and import Arrow
  record batches directly through the PyCapsule protocol.
- Python: preserve mixed class label types and report ambiguous term names in
  `explain_one`.

## [0.2.4] - 2026-11-30

### Fixed

Found by the new pairwise tests:

- Python: a pandas nullable `UInt64` column with only missing values (such as a
  one-row request with a missing value) raised `TypeError: boolean value of NA is
  ambiguous`.
- Python: a pandas `category` column on a continuous feature is read through its
  categories' text, as `interpret` does: a category `True` is unknown (it was 1),
  and a float32 category `0.1` is 0.1.

### Documentation

- A second known difference with `interpret`'s row-dependent reading: on a
  categorical feature it reads a bool as `"True"`/`"False"` when every other value
  in the column is text, bytes or an int (`"1"`/`"0"` otherwise); ebm-rs always
  reads `"1"`/`"0"`.

## [0.2.3] - 2026-11-29

### Changed

- Python: lists of rows, dicts of lists and other plain sequences are read value
  by value, exactly like single rows, instead of through `np.asarray`, which
  infers one type for a whole list (turning numbers into strings, or integers into
  rounded floats, depending on the other rows). This removes the class of bugs
  fixed in 0.2.0 to 0.2.2 rather than patching each case, and is faster: 37–75%
  for lists of rows, 26–63% for dicts of lists, 12–34% for numpy object arrays and
  pandas object columns (100k rows, Apple M5). Typed inputs are unchanged.
- Python: a nested list inside a list or dict column raises `TypeError` (was
  `ValueError`), still saying each column must be 1-D.
- Python: values that are neither numbers nor strings are read the way
  `interpret` reads them, depending on the feature: on a categorical feature, an
  object's text (`str(x)`); on a continuous one, `float(x)`, or else its text parsed
  as a number. So an object that isn't a number scores as unknown on a continuous
  feature (it raised `TypeError`), as in `interpret`.
- Python: 1-D input (a 1-D array or a flat list) is one row, or one value per row
  for a model with one feature, as in `interpret` (it raised `ValueError`).

### Fixed

Found by measuring which of `interpret`'s prediction-time input rules our
comparisons never exercised, then comparing each:

- Python: numpy masked arrays ignored their mask: masked entries were scored as
  their underlying values. They are now missing.
- Python: `Decimal` and `Fraction` values on a categorical feature were converted
  to floats (`Decimal("2.50")` matched the category `"2.5"`); they now match their
  text (`"2.50"`, `"1/2"`), as in `interpret`.
- Python: bytes (Python, numpy, and Arrow/polars binary columns), `datetime`,
  `date`, `pd.Timestamp`, `UUID`, numpy `datetime64`/`timedelta64` and other objects
  with their own `__str__` raised `TypeError`; they are read as in `interpret`.
  Integers too large for 128 bits match their digits on a categorical feature.
- Python: scipy sparse matrices, and lists whose rows are numpy arrays, masked
  arrays, pandas Series (by position, as in `interpret`) or one-row DataFrames,
  raised errors; they are now read as in `interpret`.
- Python: a polars DataFrame with an all-null column (polars dtype `Null`, such as
  a one-row request with a missing feature) raised `TypeError` from the Arrow C
  interface. Such columns now score as missing.

## [0.2.2] - 2026-11-29

### Fixed

- Python: a list of rows (or a dict of lists) mixing floats with integers between
  2^53 and 10^16 still lost those integers' exact value: numpy converts the list
  to float64, which rounds them (`2**53 + 1` became `2**53`). 0.2.1 only caught
  integers of 10^16 and more.
- Python: pandas object columns holding numbers are now scored value by value
  instead of through `pd.factorize`, which merges values that compare equal in
  Python but that `interpret` bins apart (`10**16` and `1e16`, or `np.float32(0)`
  and a float too small for float32). Columns of text still use `pd.factorize`.

## [0.2.1] - 2026-11-29

### Fixed

- Python: a list of rows (or a dict of lists) mixing floats with integers of 10^16
  and more was converted to floats by numpy, so those integers still missed their
  category. 0.2.0 only caught integers of 2^63 and more.

## [0.2.0] - 2026-11-29

### Added

- `Value::Integer` and `Column::Integers` (with an optional missing mask) pass
  integers exactly. On a categorical feature they match the category spelled as
  their digits, as `interpret` does for integer input.

### Changed

- **Breaking (Rust):** `Value`, `Column` and `Error` are `#[non_exhaustive]`, so
  matches on them need a wildcard arm; future additions won't break code again.
- **Breaking (Rust):** `Value::from` an integer type gives `Value::Integer` (was
  `Value::Number`). Results only differ for integers of 10^16 and more on
  categorical features, which now match like in `interpret`.
- Python: integers stay integers, in single values and in numpy, pandas (including
  nullable `Int64`/`UInt64`), dict, polars and Arrow columns, instead of becoming
  floats. Integer columns skip the conversion to a float64 copy.

### Fixed

- Integer category codes of 10^16 and more (such as long IDs) went to the unknown
  bin: as floats they are spelled differently (`1e+16`) than the digits `interpret`
  matches integers by.
- Python: numpy turned a list mixing small integers with integers of 2^63 and more
  into rounded floats.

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

[Unreleased]: https://github.com/jeremylugand/ebm-rs/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/jeremylugand/ebm-rs/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/jeremylugand/ebm-rs/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/jeremylugand/ebm-rs/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/jeremylugand/ebm-rs/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/jeremylugand/ebm-rs/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/jeremylugand/ebm-rs/compare/v0.2.4...v0.3.0
[0.2.4]: https://github.com/jeremylugand/ebm-rs/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/jeremylugand/ebm-rs/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/jeremylugand/ebm-rs/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/jeremylugand/ebm-rs/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/jeremylugand/ebm-rs/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/jeremylugand/ebm-rs/releases/tag/v0.1.0
