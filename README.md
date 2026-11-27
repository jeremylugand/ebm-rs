# ebm-rs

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

## Performance

Single thread, Apple M5, compared with `interpret` 0.7.8:

- **One row:** 130–300 ns, 360–870× faster.
- **Batches:** 2.2–6.9× faster, from 1,000 to 100,000 rows.

See [BENCHMARKS.md](BENCHMARKS.md) for details.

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
