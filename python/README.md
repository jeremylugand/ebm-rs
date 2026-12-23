# ebm-rs for Python

Fast inference for [InterpretML](https://github.com/interpretml/interpret) Explainable
Boosting Machines, written in Rust. Train with `interpret` (or, experimentally, with
ebm-rs itself), then score with `ebm_rs`.
Results match `interpret`'s to floating-point rounding.

```bash
pip install ebm-rs
```

## Getting a model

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
```

**From a fitted `interpret` model, in memory.** No file, when both run in the same
process:

```python
from ebm_rs import Ebm

model = Ebm.from_interpret(fitted_ebm)
```

`Ebm.from_json(text)` loads the same JSON from a string, for example one read from a
database or object store. `detail="minimal"` gives the smallest file; `to_json()`'s other
detail levels load too.

**Trained by ebm-rs.** Experimental, and `interpret` isn't needed at all: see
[Training](#training-experimental).

## Predicting

```python
# Batches: pandas, polars, pyarrow, numpy, or a dict of columns
proba = model.predict_proba(df)  # (n, n_classes)
labels = model.predict(df)
scores = model.decision_function(df)
terms = model.explain(df)  # per-term contributions, like interpret's eval_terms

# One row: a dict keyed by feature name, or a list in feature order
model.predict_proba_one({"age": 42, "color": "blue", "visits": 3})
model.explain_one([42, "blue", 3])  # {"age": ..., "color": ..., "age & color": ...}
```

A model trained with `init_score` in `interpret` (an offset per row, or another model to
improve on) needs it to predict too. `decision_function`, `predict_proba` and `predict`
take it as `interpret` does, as do the estimators below:

```python
model.predict_proba(df, init_score=offsets)  # one score per row, or per row and class
model.predict_proba(df, init_score=base_model)  # an Ebm or a scikit-learn estimator
```

An array is added to the scores, before the link function. A model's predictions for `df`
are first turned into scores. `explain` and the `*_one` methods don't take it.

`predict_with_uncertainty` gives each row's raw score and how much it varies between the
bags the model averages, as in `interpret`: two columns, the mean and the standard
deviation, before the link function (log-odds for a binary classifier).

```python
fitted_ebm.to_json("model.json", detail="all")  # with the scores of each bag

model = Ebm.load("model.json", keep_all_fields=True)  # or from_interpret(...)
score, deviation = model.predict_with_uncertainty(df).T
```

It needs a regression or binary model: `interpret` has no uncertainties for multiclass
ones either.

### Bin once, score many times

To score the same rows again and again (while editing a model's scores, for example),
bin them once with `bin_rows`, then give the result in place of `df`:

```python
binned = model.bin_rows(df)
scores = model.decision_function(binned)  # or predict_proba, predict, explain
age = model.term_contributions("age", binned)  # one term only

model.set_term_scores("age", new_scores)  # edit, then rescore
scores = model.decision_function(binned)  # df isn't read or binned again
```

Results are the same as with `df`. `binned.nbytes` is the memory it takes: one byte per
row for each feature the terms read, at each resolution, up to 256 bins. A model with other
cuts or categories refuses it, and `predict_with_uncertainty` needs `df` itself.

## Inspecting and editing a model

The model's binning and score tables are available as in `interpret`, and can be
changed and saved back in `interpret`'s JSON format:

```python
model = Ebm.load("model.json", keep_all_fields=True)

model.bins  # interpret's bins_: cuts, or {category: bin} per feature
model.term_features  # [(0,), (1,), (0, 1), ...]
model.term_scores("age")  # interpret's term_scores_[i], by index or name
model.bin_weights("age")  # training weight per bin (needs keep_all_fields)

scores = model.term_scores("age").copy()  # arrays are read-only copies
scores[-1] = 0.0  # e.g. neutralize unknown values
model.set_term_scores("age", scores)
model.set_intercept(model.intercept + 0.1)
model.save("edited.json")  # or model.to_json()
```

Bin 0 of each axis holds missing values and the last bin unknown ones. Scores keep
their shape when edited. An edit applies at once to later calls; a batch already
scoring in another thread finishes with the model it started with.

`keep_all_fields=True` keeps what scoring doesn't need (bagged scores, standard
deviations, bin weights, histograms), so that a saved model keeps them too. The
edited terms are then saved with every bag set to the new scores and standard
deviations of zero. Without it, `standard_deviations` and `bin_weights` return `None`.
`model.save(path, keep_all_fields=False)` leaves these fields out of the file.

Models, and the estimators below, can be pickled (so `joblib` and `multiprocessing` work)
and copied with `copy.deepcopy`: scores stay identical to the bit, and edits and kept
fields are included. Editing a copy leaves the original unchanged.

## Training (experimental)

`ExplainableBoostingClassifier` and `ExplainableBoostingRegressor` train EBMs without
`interpret`. They follow its algorithm, parameter names and defaults, with scikit-learn's
API.

```python
from ebm_rs import Ebm, ExplainableBoostingClassifier

clf = ExplainableBoostingClassifier().fit(X_train, y_train)

clf.predict(X_test)
clf.predict_proba(X_test)
clf.score(X_test, y_test)  # accuracy, or R² for a regressor
clf.eval_terms(X_test)  # per-term contributions
clf.term_names_  # main effects, then pairs: ["age", ..., "age & color"]

clf.ebm_  # the trained model, as an Ebm: to score single rows, inspect or edit
clf.save("model.json")
model = Ebm.load("model.json")  # wherever you predict, or from Rust
```

The file holds everything `interpret` keeps of a model, including the scores of each of
the 14 bags. To only predict, `clf.save("model.json", keep_all_fields=False)` writes a
file several times smaller, with the same predictions (`interpret` can't load it).

`X` can be anything [prediction takes](#inputs), and training uses every core (set
`RAYON_NUM_THREADS` to use fewer). Ctrl-C stops it within about a second. With scikit-learn installed, the estimators work with
`clone`, pipelines and `cross_val_score`; it isn't required.

The settings you are most likely to change:

| Setting | Default | |
|---|---|---|
| `interactions` | `"3x"` (classifier), `"5x"` (regressor) | Pairs of features to add: a count, or a multiple of the number of features. `0` trains main effects only, much faster |
| `outer_bags` | `14` | Models averaged into the final one. Fewer is faster, and a little less accurate |
| `feature_types` | from the data | Per feature, `"continuous"` or `"nominal"`, or `None` to decide from the column: numbers are continuous, as is text when all of it spells numbers (`"12.50"`); other text and categoricals are nominal. The categories of a pandas categorical keep their order, which helps when it means something (days, sizes); those without rows score like their neighbors |
| `learning_rate`, `max_rounds`, `early_stopping_rounds` | as `interpret` | How long and how finely to boost. `early_stopping_rounds=0`, or any number from `max_rounds` up, turns early stopping off |
| `random_state` | `42` | The same seed gives the same model; `None` picks one at random |

Rows can be weighted with `fit(X, y, sample_weight=w)`.

### Frequencies, costs and offsets

A regressor minimizes the squared error, unless given another `objective`, by the name
`interpret` gives it:

| `objective` | For | `y` |
|---|---|---|
| `"rmse"` | Anything, the default | Any number |
| `"poisson_deviance"` | Counts and frequencies: number of claims | 0 or more |
| `"gamma_deviance"` | Positive amounts: cost of a claim | Above 0 |
| `"tweedie_deviance:variance_power=1.5"` | Amounts that are often zero: cost of a year of claims. The power goes from 1 (like Poisson) to 2 (like Gamma), both excluded | 0 or more |

All but the first have a log link: predictions are positive, and the features' effects
multiply each other. The exponential of a term's score is its multiplier.

When rows don't cover the same time, give the log of the exposure as an offset, with
`init_score`:

```python
import numpy as np
from ebm_rs import ExplainableBoostingRegressor

frequency = ExplainableBoostingRegressor(objective="poisson_deviance")
frequency.fit(X_train, n_claims, init_score=np.log(years))

frequency.predict(X_test)  # claims per year
frequency.predict(X_test, np.log(years_test))  # claims over the time of each row
```

The offset isn't in the model: `predict` needs it again to include it. Classifiers take
`init_score` too, and it can be another fitted model to improve on, as
[when predicting](#predicting).

### Following a training

To follow a long training, give `fit` a `callback`:

```python
def show(p):  # an ebm_rs.Progress
    print(f"\r{p.fraction:4.0%} {p.stage:<13}", end="", flush=True)


clf.fit(X_train, y_train, callback=show)
```

It is called about ten times a second, from the thread that called `fit`, while training
goes on, then with a `fraction` of 1 once the model is ready. The fraction is an estimate:
early stopping decides when training ends. `p.bag`, `p.step` and `p.metric` tell how one of
the bags is doing on its validation rows. To stop training, raise an exception: it comes out
of `fit`. (`interpret`'s `callback` is different: a setting of the estimator, called at every
step with other arguments, that stops training by returning `True`.)

What to know before using it:

- **Same accuracy, not the same model.** Scores come close to `interpret`'s but are not
  identical, unlike predictions from a model `interpret` trained. Compare the two on your
  own data first:
  [docs/training.md](https://github.com/jeremylugand/ebm-rs/blob/main/docs/training.md)
  has accuracy and times on five public datasets.
- **Not supported yet:** ordinal features, monotone constraints, `inner_bags`, `exclude`,
  choosing the pairs (a list for `interactions`), and objectives other than
  [those above](#frequencies-costs-and-offsets) and log loss.
- **No plots of its own:** for `interpret`'s, load the saved model there (below).
- **Experimental:** the API, and the models a given seed gives, may change between
  releases.

To see a model in `interpret`'s plots, load its JSON there:

```python
from interpret import show
from interpret.glassbox import ExplainableBoostingClassifier as InterpretClassifier

ebm = InterpretClassifier()._from_json("model.json")
show(ebm.explain_global())
```

`_from_json` is private to `interpret`, which calls it untested: it works with 0.7.8, and
may stop working in another version. For files `interpret` wrote itself, it only loads
those saved with `detail="all"`.

## Inputs

| input | columns matched | notes |
|---|---|---|
| pandas `DataFrame` | by name | numeric, nullable (`Int64`, `Float64`), `category`, `string` and object columns |
| polars `DataFrame` | by name | including `Categorical` and `Enum`; call `.collect()` on a `LazyFrame` first |
| pyarrow `Table` / `RecordBatch`, DuckDB results, tables and record batches exposing the Arrow PyCapsule protocol | by name | read without importing PyArrow |
| numpy 2-D array or list of rows | by position, in `model.feature_names` order | typed arrays are fastest; lists and object arrays are read value by value, like single rows |
| `dict` of 1-D arrays | by name | |

Column names that aren't text go by their text, as do the keys of a row's dict: the columns of `pd.DataFrame(array)` are
`"0"`, `"1"`, ... A model trained without names (on a numpy array) reads the columns of a
table in order, if it has as many columns as the model has features.

Extra columns are ignored. A feature that no term reads (after `remove_terms` in `interpret`,
for example) needs no column in inputs matched by name, nor a key in a row's dict, and its
values are never read. Without a column that a term reads, scoring raises `KeyError`,
and with one of a type that can't be read, such as dates, `TypeError`.
Missing values can be `None`, `NaN`, `pd.NA` or nulls.
For a model without terms, the first column in a mapping provides the row count.

Integers stay exact (Python and numpy ints, and integer columns of every input type),
so on a categorical feature an ID-like code such as `12345678901234567` finds its
category the way it does in `interpret`, even past the range where floats are exact.

### Known differences with interpret

ebm-rs reads each value the same way whatever the other rows hold. `interpret`
doesn't quite: in a continuous column of a numpy object array that also contains
text, it converts every value to text first, so `True` becomes `"True"` (unknown
bin, instead of 1) and `np.float32(0.1)` becomes `"0.1"` (instead of its exact
value). ebm-rs reads them as 1 and as the exact value. Likewise on a categorical
feature, `interpret` reads a Python bool as the category `"1"`/`"0"`, except when every
other value in the column is text, bytes or an int (missing values, NaN included,
don't count), where it reads `"True"`/`"False"`; ebm-rs always reads `"1"`/`"0"`, except in a pandas
categorical, read as `interpret` does.
Lists, tuples, dicts and sets are refused as values for any feature a term reads; `interpret` refuses them on categorical
features and scores them as unknown on continuous ones.

## Speed

Batch methods release the GIL. With `parallel=True` (the default) they use every core
for batches large enough to gain; pass `parallel=False` to stay on one thread.
Processes forked from one that already scored or trained (`multiprocessing`, gunicorn
workers) start threads of their own.
Keep input buffers and their views read-only for the duration of a scoring call
when sharing the input across threads.

Against `interpret` 0.7.8 on an Apple M5 with 10 cores, given the same input: up to 43×
faster on a single row, up to 6× on batches on one core, and up to 10× on large batches
using every core. Details are in `BENCHMARKS.md` in the repository.

For single rows, prefer the `*_one` methods (0.4–0.9 µs with a dict or a list) over a
1-row DataFrame, where pandas overhead dominates.

## Building from source

Building needs a Rust toolchain and [maturin](https://www.maturin.rs). From the
repository root:

```bash
pip install maturin
```

```bash
maturin develop --release -m python/Cargo.toml
```

```bash
pip install --group python/pyproject.toml:test && pytest python/tests
```

## Code quality and security checks

CI runs these on every push. Run them from the repository root:

```bash
pip install --group python/pyproject.toml:dev  # needs pip 25.1+
```

```bash
ruff check . && ruff format --check .
```

```bash
cd python && mypy
```

```bash
cargo audit
```

```bash
pip-audit ./python && pip-audit
```

- **pip-audit** checks the package's runtime dependencies (`./python`), then everything
  installed in your environment, including the `dev` group.
- **mypy** runs in strict mode on the package, with relaxed settings for the tests.
- **cargo audit** fails on any known vulnerability in a Rust dependency. "Unmaintained"
  notices are only reported: `chrono` and `chrono-tz`, which arrive through Arrow, are
  currently flagged as unmaintained, with no vulnerability and no replacement
  available.
- The `Security audit` workflow also runs weekly, to catch new advisories against
  dependencies that haven't changed.

The package needs Python 3.10 or newer. One wheel per platform covers every Python
version from 3.10 up.

## License

MIT. ebm-rs is an independent project, not affiliated with or endorsed by Microsoft or
the InterpretML project.
