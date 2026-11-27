# ebm-rs

[![CI](https://github.com/jeremylugand/ebm-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/jeremylugand/ebm-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/ebm.svg)](https://crates.io/crates/ebm)
[![docs.rs](https://img.shields.io/docsrs/ebm)](https://docs.rs/ebm)
[![PyPI](https://img.shields.io/pypi/v/ebm-rs.svg)](https://pypi.org/project/ebm-rs/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A Rust inference engine for **Explainable Boosting Machines** (EBMs) trained with
Microsoft's [InterpretML](https://github.com/interpretml/interpret).

You train in Python, export with `interpret`'s own `to_json()`, and load and score in
Rust. The outputs match `interpret`'s to floating-point rounding; the tests check this
on several reference models.

## How it works

A trained EBM is a set of lookup tables:

```
score(x)   = intercept + Σ_terms table_t[bin(x_f1), bin(x_f2), …]
prediction = inverse_link(score)
```

There are no trees to walk. Each feature is binned, the score for each term is looked
up, and the scores are summed. Because every term adds its own score, each prediction
comes with an exact explanation.

## Install

```bash
cargo add ebm
```

```bash
pip install ebm-rs
```

## Usage

Export from Python (interpret ≥ 0.7):

```python
ebm = ExplainableBoostingClassifier().fit(X, y)
ebm.to_json("model.json")  # detail="minimal" gives a smaller file
```

Load and score in Rust:

```rust
use ebm::{Ebm, Prediction, Value};

let model = Ebm::from_path("model.json")?;

// One value per feature, in the model's feature order.
let row = [Value::Number(42.0), Value::Text("blue"), Value::Missing];

let scores = model.decision_function(&row)?; // raw additive score(s)
let proba  = model.predict_proba(&row)?;     // classifiers only
let label  = model.predict(&row)?;           // class label, or value for regression
let why    = model.explain(&row)?;           // contribution of each term
for (term, c) in model.term_names().zip(&why.contributions) {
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

`Column::Values(&[Value])` takes mixed input, and is binned exactly like a single row.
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

## Supported

| | |
|---|---|
| Tasks | binary and multiclass classification, regression |
| Links | `logit`, `mlogit`, `identity`, `log` (e.g. Poisson / Tweedie / Gamma) |
| Features | continuous, nominal, ordinal; missing values; unseen categories |
| Terms | single features and interactions of any order, with their own binning |

Binning follows `interpret` exactly:

- A value equal to a cut point goes to the upper bin.
- `Missing` and NaN go to the missing bin.
- Categories the model never saw, and text in a continuous feature that doesn't parse
  as a number, go to the unknown bin.
- For a categorical feature, a number is looked up by its shortest string form
  (`2.0` → `"2"`), the same way `interpret` stores numeric categories.

Other links (`probit`, `cloglog`, …) are rejected with `Error::UnsupportedLink` when the
model loads.

## Python

Python bindings live in [`python/`](python/README.md). They take numpy, pandas,
polars and pyarrow inputs. There are two ways to get a model.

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
```

**From a fitted `interpret` model, in memory.** No file, when both run in the same
process:

```python
from ebm_rs import Ebm

model = Ebm.from_interpret(fitted_ebm)
model.predict_proba(df)
```

From Python, one row takes 0.5–1.5 µs (195–290× faster than `interpret`), and
100,000-row batches are 2.7–10.5× faster on all cores.

## Performance

Compared with `interpret` 0.7.8 on an Apple M5:

| | one core | all 10 cores |
|---|---|---|
| **One row** | 130–310 ns per row, **350–840× faster** | 17–44M rows/s across threads, **640–1,040× faster** |
| **Batches (1k–100k rows)** | **2.2–6.9× faster** | 100k rows in 0.7–1.7 ms, **2.2–3.1× faster** |

On all cores, `interpret` runs as one process per core, timed in the best case for it.
See [BENCHMARKS.md](BENCHMARKS.md) for the method and scaling charts.

## Tests

`tests/fixtures/` holds models trained with `interpret` 0.7.8, together with
`interpret`'s outputs on sample rows and on edge-case rows: values exactly on cut points
and one ULP either side, ±inf, NaN, strings that aren't numbers, and unseen categories.
`cargo test` checks the raw scores, per-term contributions, probabilities and
predictions against them, to a tolerance of 1e-12.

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
InterpretML project. EBMs and the `interpret` package are theirs; this crate only reads
the models `interpret` exports.
