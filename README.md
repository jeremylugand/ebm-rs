# ebm-rs

[![CI](https://github.com/jeremylugand/ebm-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/jeremylugand/ebm-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/ebm.svg)](https://crates.io/crates/ebm)
[![docs.rs](https://img.shields.io/docsrs/ebm)](https://docs.rs/ebm)
[![PyPI](https://img.shields.io/pypi/v/ebm-rs.svg)](https://pypi.org/project/ebm-rs/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Fast, multi-core inference for **Explainable Boosting Machines** (EBMs) trained with
Microsoft's [InterpretML](https://github.com/interpretml/interpret), **for Python**.

Keep training with `interpret` as you do today, then predict with `ebm_rs`: same
results to floating-point rounding, with a Rust core and Python bindings.

- **Faster:** up to 43× on a single row and up to 10× on large batches using every
  core, given the same input as `interpret` (see [Performance](#performance)).
- **Same answers:** scores, probabilities, predictions and per-term explanations match
  `interpret`, checked to 1e-12 on reference models and edge cases.
- **Your data as is:** pandas, polars, pyarrow, numpy, dicts or single rows.
- **Light to deploy:** loads `interpret`'s own JSON export; needs only numpy at
  prediction time, not `interpret` or scikit-learn.

It's also a Rust crate, [`ebm`](#from-rust), for scoring EBMs in Rust services.

**New, experimental:** ebm-rs can also [train EBMs](#training-experimental), without
`interpret`.

## Quick start (Python)

```bash
pip install ebm-rs
```

There are two ways to get a model.

**From a JSON file.** Save the model where you train, load it where you predict.
`interpret` doesn't need to be installed where you predict.

```python
# Where you train
fitted_ebm.to_json("model.json", detail="minimal")
```

```python
# Where you predict
from ebm_rs import Ebm

model = Ebm.load("model.json")
model.predict_proba(df)  # pandas / polars / pyarrow / numpy
model.predict_proba_one({"age": 42, "color": "blue", "visits": 3})
model.explain(df)  # per-term contributions, like interpret's eval_terms
```

**From a fitted `interpret` model, in memory.** No file, when both run in the same
process:

```python
from ebm_rs import Ebm

model = Ebm.from_interpret(fitted_ebm)
model.predict_proba(df)
```

See the [Python guide](python/README.md) for every method, the supported input types
and building from source.

## Training (experimental)

ebm-rs can train EBMs too, following `interpret`'s algorithm, with its parameter names
and defaults and scikit-learn's API:

```python
from ebm_rs import ExplainableBoostingClassifier  # or ExplainableBoostingRegressor

clf = ExplainableBoostingClassifier().fit(X_train, y_train)
proba = clf.predict_proba(X_test)

clf.save("model.json")  # load it with Ebm.load, from Python or Rust
clf.save("small.json", keep_all_fields=False)  # only what predicting needs
clf.ebm_  # the trained model, as an Ebm
```

- **As accurate:** close to `interpret` on five public datasets (on adult, an AUC of
  0.9289 against 0.9288). The models are not identical to `interpret`'s: the two use
  different random numbers, among other details.
- **As fast or faster:** 1.2× to 3.2× faster on those datasets with the default settings.
- **Not complete:** regression (squared error, Poisson, Gamma and Tweedie, with offsets),
  binary and multiclass classification, with pairs of features. No monotone constraints,
  ordinal features or other objectives yet, and the API may still change.

See the [training guide](python/README.md#training-experimental) for the settings and
limits, [Training from Rust](#training-from-rust-experimental), and
[docs/training.md](docs/training.md) for the comparison with `interpret` and the roadmap.

## From Rust

```bash
cargo add ebm
```

Export the model from Python (interpret ≥ 0.7) with `ebm.to_json("model.json")`, then
load and score it in Rust:

```rust
use ebm::{Ebm, Prediction, Value};

let model = Ebm::from_path("model.json")?;

// One value per feature, in the model's feature order.
let row = [Value::Number(42.0), Value::Text("blue"), Value::Missing];

let scores = model.decision_function(&row)?; // raw additive score(s)
let proba  = model.predict_proba(&row)?;     // classifiers only
let label  = model.predict(&row)?;           // class label, or value for regression
let why    = model.explain(&row)?;           // contribution of each term
for (term, c) in model.term_names().zip(why.terms()) {
    println!("{term}: {c:?}");
}
```

For many rows, pass one `Column` per feature, like the columns of a DataFrame:

```rust
use ebm::Column;

let age    = [42.0, f64::NAN, 37.5];            // NaN = missing
let color  = [Some("blue"), None, Some("red")]; // None = missing
let visits = [1.0, 3.0, 0.0];
let columns = [Column::Numbers(&age), Column::Texts(&color), Column::Numbers(&visits)];

let proba  = model.predict_proba_batch(&columns)?; // n_rows × n_classes, row-major
let scores = model.decision_function_batch(&columns)?;
let preds  = model.predict_batch(&columns)?;
```

`Column::Integers` takes integer data (with an optional missing mask) and keeps it
exact; `Column::Values(&[Value])` takes mixed input, and is binned exactly like a
single row.
Use `decision_function_batch_into` to write into a buffer you reuse.

### Multiple cores

- **Batches:** the `_par` methods (`predict_proba_batch_par`,
  `decision_function_batch_par`, `predict_batch_par`, `decision_function_batch_par_into`)
  spread a batch over all cores with [rayon](https://crates.io/crates/rayon). They give
  exactly the same results as the single-threaded methods. Batches too small to gain
  stay on the calling thread. To limit the threads, set `RAYON_NUM_THREADS`, or call
  them inside your own `rayon::ThreadPool::install`.
- **Single rows on many threads:** a loaded `Ebm` is never modified after loading, so it
  is `Send + Sync`. Share it in an `Arc<Ebm>` and score from any number of threads at
  once, with no locking.

The `parallel` feature, on by default, provides the `_par` methods. Turn it off with
`default-features = false` to drop the rayon dependency.

### Bin once, score many times

To score the same rows again and again (while editing a model's scores, for example),
bin them once with `bin_columns`, then score the binned rows. Each binning is stored in
the smallest integer type that holds its bins (`u8` up to 256 bins, as interactions
usually have, then `u16` or `u32`). Results are bit-identical to the batch methods.

```rust
let binned = model.bin_columns(&columns)?;
let scores = model.decision_function_binned(&binned)?;   // n_rows × n_scores
let age = model.term_contributions_binned(0, &binned)?;  // one term, n_rows × n_scores
let terms = model.explain_binned(&binned)?;              // n_rows × n_terms × n_scores

model.term_scores_mut(0).unwrap()[3] = 0.25;             // edit, then rescore
let scores = model.decision_function_binned(&binned)?;   // no binning again
```

A model with other cuts or categories refuses the binned rows
(`Error::BinnedMismatch`), since its bins stand for other values.

Arrow record batches are binned together with `model.bin_arrow_batches(&batches)` (feature
`arrow`), on every core even when they are small. Rows that arrive in batches fill one
`Binned` without first gathering the raw columns:

```rust
let mut binned = model.new_binned(n_rows)?;
let mut first_row = 0;
for batch in &batches {
    model.bin_columns_into(&mut binned, first_row, batch)?;
    first_row += batch[0].len();
}
```

On 1M rows of a 40-term model (Apple M5, 10 cores), binning takes 12 ms, then scoring
the binned rows 2.8 ms and one term's contributions 0.14 ms, against 13 ms for
`decision_function_batch_par`. These methods use every core for large batches when the
`parallel` feature is on.

### Offsets

To add a score known for each row (`init_score` in `interpret`), change the scores, then
turn them into probabilities or predictions:

```rust
let mut scores = model.decision_function_batch(&columns)?;
for (score, offset) in scores.iter_mut().zip(&offsets) {
    *score += offset;
}
let proba = model.predict_proba_from_scores(&scores)?; // or predict_from_scores
```

The same methods give probabilities from the scores of binned rows. Their `_par` versions
use every core.

### Uncertainty

`predict_with_uncertainty` gives a row's raw score and how much it varies between the
model's bags (their standard deviation), as in `interpret`, and
`predict_with_uncertainty_batch` (or `_batch_par`) that of many rows. The scores of each
bag must be loaded, from a file saved with `detail="all"`:

```rust
let model = Ebm::from_path_with("model.json", &LoadOptions::new().keep_all_fields(true))?;
let [score, deviation] = model.predict_with_uncertainty(&row)?;
```

### Arrow

With the `arrow` feature, read the feature columns from an Arrow `RecordBatch` (from
arrow-rs, Polars, DataFusion, Parquet files, ...), matched by name, then pass them to any
batch method:

```toml
ebm = { version = "0.5", features = ["arrow"] }
```

```rust
let proba = model.with_arrow_columns_par(&record_batch, |columns| {
    model.predict_proba_batch_par(columns)
})?;
```

`with_arrow_columns` does the same on the calling thread.

Numbers, booleans, integers of any width (kept exact), text, decimals and dictionary
columns are supported, with nulls as missing values: the same conversions the Python
package applies to polars and pyarrow tables. The batch must come from the
`arrow-array` version this crate depends on (60).

### Training from Rust (experimental)

The `train` feature trains a model from the same `Column`s:

```toml
ebm = { version = "0.5", features = ["train"] }
```

```rust
use ebm::train::{EbmTrainer, Target};

// One label per row; `Target::Values` for a regressor.
let model = EbmTrainer::classifier()
    .interactions(0) // main effects only
    .fit(&["age", "color", "visits"], &columns, Target::Classes(&labels))?;
let proba = model.predict_proba_batch(&columns)?;
```

For counts, frequencies and costs, a regressor takes another objective than squared error
(`EbmTrainer::objective`), and `fit_from_scores` takes an offset for each row, such as the
log of the exposure.

Bags are trained in parallel with the `parallel` feature. To stop a training from another
thread, give the trainer a flag with `cancel_flag`. To show how far it is, in a terminal or
a window, give it a function with `on_progress`:

```rust
let trainer = EbmTrainer::classifier()
    .on_progress(|p| eprint!("\r{:3.0}% {:<13}", 100.0 * p.fraction, p.stage));
```

## How it works

A trained EBM is a set of lookup tables:

```
score(x)   = intercept + Σ_terms table_t[bin(x_f1), bin(x_f2), …]
prediction = inverse_link(score)
```

There are no trees to walk. Each feature is binned, the score for each term is looked
up, and the scores are summed. Because every term adds its own score, each prediction
comes with an exact explanation.

## Supported

| | |
|---|---|
| Tasks | single-class, binary and multiclass classification, regression |
| Links | `monoclassification`, `logit`, `mlogit`, `identity`, `log` (e.g. Poisson / Tweedie / Gamma) |
| Features | continuous, nominal, ordinal; missing values; unseen categories |
| Terms | single features and interactions of any order, with their own binning |

Binning follows `interpret` exactly:

- A value equal to a cut point goes to the upper bin.
- `Missing` and NaN go to the missing bin.
- Categories the model never saw, and text in a continuous feature that doesn't parse
  as a number, go to the unknown bin.
- For a categorical feature, a number is looked up by the text `interpret` turns it
  into: a float as Python writes it, without a trailing `.0` (`2.0` → `"2"`,
  `1e16` → `"1e+16"`), and an integer by its exact digits (`10000000000000000`).
  Integer inputs (Python and numpy ints, integer columns in pandas, polars and Arrow,
  `Value::Integer` and `Column::Integers` in Rust) stay integers, so ID-like codes of
  10^16 and more find their category.

Other links (`probit`, `cloglog`, …) are rejected with `Error::UnsupportedLink` when the
model loads. Integer class labels in JSON must fit in a signed 64-bit integer.
The inverse links use the same overflow and underflow thresholds as InterpretML's
float64 exponential.

## Performance

Against `interpret` 0.7.8 on an Apple M5 with 10 cores, both called from Python with the
same input:

- **Up to 43× faster** on a single row.
- **Up to 6× faster** on batches, on one core.
- **Up to 10× faster** on large batches, using every core where `interpret` uses one.

Rewriting the service in Rust gains more: up to 1,100× on a single row (the input then
differs, so it's not like for like).

The details, per model and input type, and the method are in
[BENCHMARKS.md](BENCHMARKS.md).

## Tests

`tests/fixtures/` holds models trained with `interpret` 0.7.8, together with
`interpret`'s outputs on sample rows and on edge-case rows: values exactly on cut points
and one ULP either side, ±inf, NaN, strings that aren't numbers, and unseen categories.
`cargo test` and `pytest python/tests` check the raw scores, per-term contributions,
probabilities and predictions against them, to a tolerance of 1e-12. The Python tests
feed the same rows through every supported input type.

To regenerate the fixtures, for example after upgrading `interpret`:

```bash
uv venv && uv pip install -r scripts/requirements.txt
.venv/bin/python scripts/make_fixtures.py
```

## Contributing

Bug reports, models that score differently from `interpret`, and pull requests are
welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), and report security issues as
described in [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE).

ebm-rs is an independent project, not affiliated with or endorsed by Microsoft or the
InterpretML project. EBMs and the `interpret` package are theirs; this project reads
the models `interpret` exports, and reimplements its training algorithm.
