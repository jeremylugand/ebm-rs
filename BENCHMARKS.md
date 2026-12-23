# Benchmarks

This compares inference in `interpret` 0.7.8 with this project, using the same models
and the same rows, in two settings:

- **[From Python](#from-python-the-same-input-to-both):** the Python bindings against
  `interpret`, both called from Python and both given the *same Python object*. This is
  the like-for-like comparison.
- **[From Rust](#from-rust-moving-a-service-from-python-to-rust):** the Rust crate,
  called from Rust on native columns, against `interpret` called from Python on a pandas
  DataFrame. The inputs differ, so this isn't like for like: it's what rewriting a
  Python service in Rust can gain.

- **Machine:** Apple M5 with 10 cores: 4 performance cores and 6 efficiency cores.
- **Models:** `binary` and `multiclass` have 5 mixed-type features with interactions
  (9 and 8 terms). `breast_cancer` has 30 continuous features (about 500 cuts each) and
  40 terms.
- **Rows:** inputs cycle through 150 ordinary rows from the fixtures.
- **Timing:** median of 7 runs of at least 300 ms each, or 3 runs of 1 s for the
  multi-process `interpret` runs.

## From Python: the same input to both

The Python bindings (`import ebm_rs`) against `interpret`, both called from Python.
Every comparison hands the same object to both libraries, checked to give the same
probabilities before it's timed, so every ebm-rs time includes crossing from Python into
Rust and reading the input. Both call `predict_proba`. "All cores" means
`parallel=True`, the default. `interpret` has no such option and stays on one core.

**One row**, ebm-rs on one core:

| model | pandas | list of rows | dict of lists | numpy |
|---|---:|---:|---:|---:|
| binary | 108 → 71.3 µs (1.5×) | 54.0 → 1.6 µs (**34×**) | 54.5 → 2.9 µs (**19×**) | 53.2 → 2.7 µs (**19×**) |
| multiclass | 109 → 72.4 µs (1.5×) | 57.3 → 1.7 µs (**34×**) | 58.5 → 3.0 µs (**20×**) | 56.7 → 2.9 µs (**20×**) |
| breast_cancer | 317 → 195 µs (1.6×) | 174 → 4.0 µs (**43×**) | 183 → 10.9 µs (**17×**) | 110 → 10.1 µs (**11×**) |

Each cell is `interpret` → ebm-rs. numpy is an object array for the mixed-type models
and a float64 array for `breast_cancer`.

**1,000 rows:** ebm-rs vs `interpret`. One core and all cores give the same times: the
batch is below the size where ebm-rs hands work to other threads.

| model | pandas | list of rows | dict of lists | numpy |
|---|---:|---:|---:|---:|
| binary | 1.5× | **6.6×** | **5.4×** | **5.1×** |
| multiclass | 2.0× | **6.5×** | **5.4×** | **5.2×** |
| breast_cancer | 2.2× | **4.5×** | **3.7×** | **4.3×** |

**100,000 rows:** time per call, speedup over `interpret`, and the cores each call keeps
busy (CPU time over wall time).

| model | input | interpret | ebm-rs, 1 core | ebm-rs, all cores | cores busy: interpret / ebm-rs |
|---|---|---:|---:|---:|---:|
| binary | pandas | 4.97 ms | 2.42 ms (2.1×) | 1.70 ms (**2.9×**) | 1.0 / 2.6 |
| binary | list of rows | 45.3 ms | 8.48 ms (5.3×) | 7.36 ms (**6.2×**) | 1.0 / 1.6 |
| binary | dict of lists | 37.6 ms | 8.06 ms (4.7×) | 6.99 ms (**5.4×**) | 1.0 / 1.6 |
| binary | numpy object | 34.1 ms | 8.41 ms (4.1×) | 7.38 ms (**4.6×**) | 1.0 / 1.6 |
| multiclass | pandas | 12.8 ms | 3.93 ms (3.3×) | 2.05 ms (**6.2×**) | 1.0 / 3.3 |
| multiclass | list of rows | 54.1 ms | 9.89 ms (5.5×) | 7.71 ms (**7.0×**) | 1.0 / 1.9 |
| multiclass | dict of lists | 45.4 ms | 9.47 ms (4.8×) | 7.18 ms (**6.3×**) | 1.0 / 1.9 |
| multiclass | numpy object | 42.2 ms | 9.78 ms (4.3×) | 7.64 ms (**5.5×**) | 1.0 / 1.9 |
| breast_cancer | pandas | 16.4 ms | 7.94 ms (2.1×) | 1.86 ms (**8.8×**) | 1.0 / 8.5 |
| breast_cancer | list of rows | 148 ms | 38.4 ms (3.9×) | 32.5 ms (**4.6×**) | 1.0 / 1.4 |
| breast_cancer | dict of lists | 92.6 ms | 37.6 ms (2.5×) | 33.7 ms (**2.8×**) | 1.0 / 1.4 |
| breast_cancer | numpy float64 | 16.5 ms | 7.73 ms (2.1×) | 1.59 ms (**10.4×**) | 1.0 / 9.5 |
| breast_cancer | numpy float64, C order | 21.5 ms | 10.2 ms (2.1×) | 3.01 ms (**7.1×**) | 1.0 / 7.0 |

- **Typed columns use the whole machine.** A column-major float64 numpy array (Fortran
  order, as `df.to_numpy()` gives here) or a pandas frame of numeric columns keeps 8.5–9.5 of the 10 cores busy, 8.8–10.4× faster than
  `interpret`, which stays on one.
- **C order costs a copy.** numpy's default order is row-major, so the columns are first
  copied one after another, on every core: 7.1× faster than `interpret`. Pass
  `np.asfortranarray(X)` if you score the same array several times.
- **Python objects limit the cores.** Lists, dicts, object arrays and text columns are
  read value by value through Python, under the GIL, so on one core; only the scoring
  that follows runs in parallel. ebm-rs then keeps 1.4–3.3 cores busy.
- **Single rows:** with the same 1-row DataFrame, ebm-rs is only 1.5–1.6× faster,
  because pandas overhead dominates. Given the same 1-row list, it's 34–43× faster.

### ebm-rs only: inputs `interpret` doesn't take

These have no `interpret` counterpart, so they aren't comparisons. They show what
changing the input type gains once you use ebm-rs.

| model | `predict_proba_one(list)` | `predict_proba_one(dict)` | polars, 1,000 rows | polars, 100,000 rows, 1 core / all cores |
|---|---:|---:|---:|---:|
| binary | 401 ns | 406 ns | 32.6 µs | 2.52 / 1.16 ms (4.3 cores busy) |
| multiclass | 415 ns | 415 ns | 47.0 µs | 3.98 / 1.53 ms (4.9 cores busy) |
| breast_cancer | 863 ns | 937 ns | 117 µs | 7.91 / 1.75 ms (9.2 cores busy) |

- **`*_one` methods** skip the batch machinery: 0.4–0.9 µs per row, of which the Rust
  scoring is 0.09–0.31 µs. The rest is Python's call overhead and reading the row.
- **polars, pyarrow and numpy** (in Fortran order) reach the Rust code without copying
  their data. pandas
  text columns are first turned into integer codes plus their distinct values
  (`pd.factorize`), so each distinct value crosses into Rust once, not once per row.

**Reproduce:** run `.venv/bin/python scripts/bench_bindings.py` after building the
bindings into the venv in release mode.

## From Rust: moving a service from Python to Rust

The Rust crate called from Rust, against `interpret` called from Python. ebm-rs gets one
typed `Column` per feature for batches and `&[Value]` for single rows, already in
memory. `interpret` gets a pandas DataFrame with the training dtypes, unless the table
says numpy, and its time includes reading it. **The inputs differ, so this isn't a
like-for-like comparison:** it's what a service gains by moving from Python and
`interpret` to Rust. Neither side counts building its input from a request (JSON, a
database...); a real Rust service also has to parse its requests, so read these as the
most it can gain.

### One core

`interpret`'s `predict_proba` is single-threaded: its CPU time equals its wall time.
ebm-rs uses `predict_proba` for single rows and `predict_proba_batch` for batches. The
"row loop" column calls `predict_proba` once per row instead, for comparison.

| model | mode | rows | interpret input | interpret | ebm-rs | ebm-rs row loop | ebm-rs vs interpret |
|---|---|---:|---|---:|---:|---:|---:|
| binary | single | 1 | DataFrame | 104 µs | 94.6 ns | – | **1,103× faster** |
| binary | single | 1 | numpy | 53.2 µs | 94.6 ns | – | **563× faster** |
| binary | batch | 1,000 | DataFrame | 154 µs | 18.9 µs | 80.5 µs | **8.2× faster** |
| binary | batch | 100,000 | DataFrame | 4.91 ms | 1.91 ms | 7.95 ms | **2.6× faster** |
| multiclass | single | 1 | DataFrame | 107 µs | 108 ns | – | **983× faster** |
| multiclass | single | 1 | numpy | 57.1 µs | 108 ns | – | **526× faster** |
| multiclass | batch | 1,000 | DataFrame | 235 µs | 33.1 µs | 88.2 µs | **7.1× faster** |
| multiclass | batch | 100,000 | DataFrame | 12.9 ms | 3.22 ms | 8.80 ms | **4.0× faster** |
| breast_cancer | single | 1 | DataFrame | 304 µs | 314 ns | – | **967× faster** |
| breast_cancer | single | 1 | numpy | 110 µs | 314 ns | – | **350× faster** |
| breast_cancer | batch | 1,000 | DataFrame | 573 µs | 77.7 µs | 291 µs | **7.4× faster** |
| breast_cancer | batch | 100,000 | DataFrame | 16.3 ms | 7.71 ms | 29.6 ms | **2.1× faster** |

### All 10 cores

How each side uses multiple cores:

- **ebm-rs batches:** `predict_proba_batch_par` spreads one batch over a rayon pool of
  10 threads. The time is for one complete call, including handing work to the threads
  and waiting for all of them.
- **ebm-rs single rows:** 10 threads call `predict_proba` at the same time on one
  shared model.
- **interpret:** Python threads can't run `interpret`'s Python code in parallel, because
  of the GIL. So it runs one worker process per core, the usual way to scale Python
  inference (gunicorn workers, joblib). Each process gets its model and its rows before
  timing starts, and only steady-state scoring is timed. There's no data transfer,
  process startup or result collection, so these figures are a best case for
  `interpret`.

| model | workload | interpret, 10 processes | ebm-rs, 10 threads | ebm-rs vs interpret |
|---|---|---:|---:|---:|
| binary | 100,000-row batch | 1.12 ms | 0.42 ms | **2.7× faster** |
| multiclass | 100,000-row batch | 2.57 ms | 0.69 ms | **3.7× faster** |
| breast_cancer | 100,000-row batch | 4.00 ms | 1.59 ms | **2.5× faster** |
| binary | single-row calls | 44.7k rows/s | 44.0M rows/s | **985× faster** |
| multiclass | single-row calls | 38.7k rows/s | 54.2M rows/s | **1,399× faster** |
| breast_cancer | single-row calls | 13.0k rows/s | 16.2M rows/s | **1,247× faster** |

### Scaling with cores

![Throughput vs threads](docs/scaling.svg)

**100,000-row batch:** time per batch, and speedup over 1 thread/process in brackets.

| model | impl | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---|---:|---:|---:|---:|---:|---:|
| binary | ebm-rs | 1.88 ms | 0.98 ms (1.9×) | 0.59 ms (3.2×) | 0.51 ms (3.7×) | 0.45 ms (4.2×) | 0.42 ms (4.5×) |
| binary | interpret | 4.93 ms | 2.60 ms (1.9×) | 1.58 ms (3.1×) | 1.36 ms (3.6×) | 1.18 ms (4.2×) | 1.12 ms (4.4×) |
| multiclass | ebm-rs | 3.24 ms | 1.72 ms (1.9×) | 1.00 ms (3.2×) | 0.87 ms (3.7×) | 0.76 ms (4.3×) | 0.69 ms (4.7×) |
| multiclass | interpret | 12.7 ms | 6.67 ms (1.9×) | 4.03 ms (3.2×) | 3.33 ms (3.8×) | 2.84 ms (4.5×) | 2.57 ms (4.9×) |
| breast_cancer | ebm-rs | 7.80 ms | 4.13 ms (1.9×) | 2.38 ms (3.3×) | 2.05 ms (3.8×) | 1.77 ms (4.4×) | 1.59 ms (4.9×) |
| breast_cancer | interpret | 16.6 ms | 8.73 ms (1.9×) | 5.43 ms (3.1×) | 4.72 ms (3.5×) | 4.42 ms (3.8×) | 4.00 ms (4.1×) |

**Single-row calls:** combined rows per second, and speedup over 1 thread/process in
brackets.

| model | impl | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---|---:|---:|---:|---:|---:|---:|
| binary | ebm-rs | 10.5M | 18.7M (1.8×) | 32.6M (3.1×) | 35.0M (3.3×) | 37.4M (3.6×) | 44.0M (4.2×) |
| binary | interpret | 9.3k | 17.7k (1.9×) | 30.2k (3.2×) | 35.8k (3.8×) | 41.3k (4.4×) | 44.7k (4.8×) |
| multiclass | ebm-rs | 9.3M | 17.2M (1.9×) | 30.3M (3.3×) | 38.7M (4.2×) | 46.8M (5.1×) | 54.2M (5.9×) |
| multiclass | interpret | 9.0k | 16.6k (1.8×) | 27.7k (3.1×) | 33.3k (3.7×) | 36.4k (4.1×) | 38.7k (4.3×) |
| breast_cancer | ebm-rs | 3.1M | 5.7M (1.9×) | 9.9M (3.2×) | 12.5M (4.1×) | 14.8M (4.8×) | 16.2M (5.3×) |
| breast_cancer | interpret | 3.0k | 5.6k (1.8×) | 9.2k (3.0×) | 10.6k (3.5×) | 12.3k (4.0×) | 13.0k (4.3×) |

#### Reading the scaling results

- **Both scale the same way: close to linear up to 4, then flatter.** This M5 has 4
  performance cores. Threads 5–10 run on efficiency cores, which are much slower, so 10
  threads give about 4.1–5.9×, not 10×. On a machine whose cores are all the same
  (most x86 servers), scaling should stay closer to linear.
- **ebm-rs batches scale as well as `interpret`'s processes** (1.9× on 2 for both,
  4.5–4.9× vs 4.1–4.9× on 10), although an ebm-rs batch is one 0.4–8 ms call that
  waits for its slowest thread, while the `interpret` processes run for a full second
  each without waiting for each other.
- **Small batches stay on one thread.** The `_par` methods only use other threads when
  the batch is big enough: at least 50,000 units, where a unit is one row times one
  column binned or one term added (multiclass models count more, as each class adds
  work). Below that, handing out the work costs more than it
  saves. For example, 1,000 rows of `binary` take 18.9 µs with
  `predict_proba_batch_par`, as on one thread: they stay on the calling thread.
- **For a production service scoring one row per request,** share one `Arc<Ebm>`
  across your server's threads. A single core handles 3–10M rows/s, so the model is
  unlikely to be the bottleneck.

## What makes it fast

1. **Columns in, chunks out.** Batches are processed 512 rows at a time. Each column is
   binned once into a reused `u32` buffer, then each term adds its scores across the
   chunk, with tight loops for one- and two-feature terms (for binary, multiclass and
   regression models, and for `explain`). Nothing is allocated per row.
   The same chunks are the unit of work for the `_par` methods, and each thread reuses
   its own buffers.
2. **Grid-indexed bin search.** Each continuous feature has a uniform grid over its cut
   range, with 8 buckets per cut, that jumps straight to the few cuts near a value.
   Results are still exact: the bucket function is monotonic, so only the cuts in the
   value's own bucket need comparing. This brought binning on `breast_cancer` from 16 ms
   to under 5 ms per 100k rows. A branchless binary search was tried too; it was slower
   than the standard library's `partition_point`.
3. **No per-call overhead.** Single rows are binned into a stack buffer sized to the
   model. Numbers in a categorical column are looked up by bit pattern instead of being
   formatted to a string.
4. **Fast category lookups.** Categories are found in hash maps that use foldhash
   instead of the standard library's SipHash, which made text columns 2.3× and
   numeric categories 5× faster to bin. SipHash's protection against collision attacks
   isn't needed: the maps are built from the model file, and scored data only looks
   keys up.

## Reproduce

Run each of these separately, on an otherwise idle machine:

```bash
cargo run --release --example bench > target/bench_rust.jsonl
```

```bash
.venv/bin/python scripts/bench_bindings.py > target/bench_bindings.jsonl
```

```bash
.venv/bin/python scripts/bench.py > target/bench_python.jsonl
```

```bash
.venv/bin/python scripts/bench_parallel.py > target/bench_python_parallel.jsonl
```

```bash
.venv/bin/python scripts/plot_scaling.py target/bench_rust.jsonl target/bench_python_parallel.jsonl
```

The Python scripts retrain the reference models with the same seeds and assert that
their outputs equal the fixtures, so both sides use the same models. The plot script
needs `matplotlib`.
