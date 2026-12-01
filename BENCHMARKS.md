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
| binary | 102 → 74.7 µs (1.4×) | 52.7 → 1.6 µs (**33×**) | 53.8 → 2.9 µs (**19×**) | 52.3 → 2.8 µs (**19×**) |
| multiclass | 108 → 70.6 µs (1.5×) | 56.9 → 1.7 µs (**34×**) | 57.8 → 3.0 µs (**20×**) | 56.0 → 2.8 µs (**20×**) |
| breast_cancer | 315 → 192 µs (1.6×) | 176 → 3.9 µs (**45×**) | 183 → 10.9 µs (**17×**) | 111 → 10.6 µs (**10×**) |

Each cell is `interpret` → ebm-rs. numpy is an object array for the mixed-type models
and a float64 array for `breast_cancer`.

**1,000 rows:** ebm-rs vs `interpret`. One core and all cores give the same times: the
batch is below the size where ebm-rs hands work to other threads.

| model | pandas | list of rows | dict of lists | numpy |
|---|---:|---:|---:|---:|
| binary | 1.4× | **6.1×** | **4.8×** | **4.6×** |
| multiclass | 1.9× | **5.6×** | **4.7×** | **4.5×** |
| breast_cancer | 2.2× | **4.6×** | **3.8×** | **4.4×** |

**100,000 rows:** time per call, speedup over `interpret`, and the cores each call keeps
busy (CPU time over wall time).

| model | input | interpret | ebm-rs, 1 core | ebm-rs, all cores | cores busy: interpret / ebm-rs |
|---|---|---:|---:|---:|---:|
| binary | pandas | 4.86 ms | 2.94 ms (1.7×) | 1.76 ms (**2.8×**) | 1.0 / 3.1 |
| binary | list of rows | 44.6 ms | 9.17 ms (4.9×) | 7.14 ms (**6.2×**) | 1.0 / 1.9 |
| binary | dict of lists | 36.7 ms | 8.86 ms (4.1×) | 6.71 ms (**5.5×**) | 1.0 / 1.9 |
| binary | numpy object | 33.3 ms | 9.21 ms (3.6×) | 7.05 ms (**4.7×**) | 1.0 / 1.9 |
| multiclass | pandas | 13.0 ms | 4.84 ms (2.7×) | 2.12 ms (**6.1×**) | 1.0 / 3.8 |
| multiclass | list of rows | 53.5 ms | 10.9 ms (4.9×) | 7.26 ms (**7.4×**) | 1.0 / 2.2 |
| multiclass | dict of lists | 45.3 ms | 10.6 ms (4.3×) | 6.93 ms (**6.5×**) | 1.0 / 2.3 |
| multiclass | numpy object | 41.5 ms | 11.1 ms (3.8×) | 7.37 ms (**5.6×**) | 1.0 / 2.2 |
| breast_cancer | pandas | 16.4 ms | 7.97 ms (2.1×) | 1.74 ms (**9.4×**) | 1.0 / 8.8 |
| breast_cancer | list of rows | 138 ms | 38.0 ms (3.6×) | 33.6 ms (**4.1×**) | 1.0 / 1.4 |
| breast_cancer | dict of lists | 89.3 ms | 36.5 ms (2.4×) | 32.1 ms (**2.8×**) | 1.0 / 1.4 |
| breast_cancer | numpy float64 | 16.4 ms | 7.82 ms (2.1×) | 1.58 ms (**10.4×**) | 1.0 / 9.5 |

- **Typed columns use the whole machine.** A float64 numpy array or a pandas frame of
  numeric columns keeps 8.8–9.5 of the 10 cores busy, 9.4–10.4× faster than
  `interpret`, which stays on one.
- **Python objects limit the cores.** Lists, dicts, object arrays and text columns are
  read value by value through Python, under the GIL, so on one core; only the scoring
  that follows runs in parallel. ebm-rs then keeps 1.4–3.8 cores busy.
- **Single rows:** with the same 1-row DataFrame, ebm-rs is only 1.4–1.6× faster,
  because pandas overhead dominates. Given the same 1-row list, it's 33–45× faster.

### ebm-rs only: inputs `interpret` doesn't take

These have no `interpret` counterpart, so they aren't comparisons. They show what
changing the input type gains once you use ebm-rs.

| model | `predict_proba_one(list)` | `predict_proba_one(dict)` | polars, 1,000 rows | polars, 100,000 rows, 1 core / all cores |
|---|---:|---:|---:|---:|
| binary | 424 ns | 428 ns | 43.1 µs | 3.64 / 1.39 ms (5.1 cores busy) |
| multiclass | 434 ns | 438 ns | 61.8 µs | 5.46 / 1.75 ms (5.9 cores busy) |
| breast_cancer | 874 ns | 966 ns | 117 µs | 7.96 / 1.71 ms (8.6 cores busy) |

- **`*_one` methods** skip the batch machinery: 0.4–1 µs per row, of which the Rust
  scoring is 0.13–0.31 µs. The rest is Python's call overhead and reading the row.
- **polars, pyarrow and numpy** reach the Rust code without copying their data. pandas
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
| binary | single | 1 | DataFrame | 78.6 µs | 129 ns | – | **608× faster** |
| binary | single | 1 | numpy | 52.9 µs | 129 ns | – | **410× faster** |
| binary | batch | 1,000 | DataFrame | 161 µs | 28.6 µs | 110 µs | **5.6× faster** |
| binary | batch | 100,000 | DataFrame | 8.82 ms | 2.83 ms | 11.1 ms | **3.1× faster** |
| multiclass | single | 1 | DataFrame | 81.9 µs | 137 ns | – | **600× faster** |
| multiclass | single | 1 | numpy | 56.7 µs | 137 ns | – | **415× faster** |
| multiclass | batch | 1,000 | DataFrame | 246 µs | 44.0 µs | 115 µs | **5.6× faster** |
| multiclass | batch | 100,000 | DataFrame | 17.1 ms | 4.46 ms | 11.4 ms | **3.8× faster** |
| breast_cancer | single | 1 | DataFrame | 263 µs | 313 ns | – | **838× faster** |
| breast_cancer | single | 1 | numpy | 109 µs | 313 ns | – | **347× faster** |
| breast_cancer | batch | 1,000 | DataFrame | 537 µs | 77.6 µs | 294 µs | **6.9× faster** |
| breast_cancer | batch | 100,000 | DataFrame | 16.7 ms | 7.72 ms | 29.2 ms | **2.2× faster** |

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
| binary | 100,000-row batch | 1.65 ms | 0.66 ms | **2.5× faster** |
| multiclass | 100,000-row batch | 3.03 ms | 0.97 ms | **3.1× faster** |
| breast_cancer | 100,000-row batch | 3.75 ms | 1.69 ms | **2.2× faster** |
| binary | single-row calls | 63.2k rows/s | 40.6M rows/s | **642× faster** |
| multiclass | single-row calls | 55.6k rows/s | 43.6M rows/s | **784× faster** |
| breast_cancer | single-row calls | 16.0k rows/s | 16.6M rows/s | **1,037× faster** |

### Scaling with cores

![Throughput vs threads](docs/scaling.svg)

**100,000-row batch:** time per batch, and speedup over 1 thread/process in brackets.

| model | impl | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---|---:|---:|---:|---:|---:|---:|
| binary | ebm-rs | 2.84 ms | 1.63 ms (1.7×) | 0.94 ms (3.0×) | 0.81 ms (3.5×) | 0.72 ms (3.9×) | 0.66 ms (4.3×) |
| binary | interpret | 8.91 ms | 4.52 ms (2.0×) | 2.63 ms (3.4×) | 2.18 ms (4.1×) | 1.85 ms (4.8×) | 1.65 ms (5.4×) |
| multiclass | ebm-rs | 4.40 ms | 2.55 ms (1.7×) | 1.45 ms (3.0×) | 1.24 ms (3.5×) | 1.08 ms (4.1×) | 0.97 ms (4.5×) |
| multiclass | interpret | 17.7 ms | 8.46 ms (2.1×) | 4.99 ms (3.5×) | 4.01 ms (4.4×) | 3.41 ms (5.2×) | 3.03 ms (5.8×) |
| breast_cancer | ebm-rs | 7.58 ms | 4.15 ms (1.8×) | 2.41 ms (3.1×) | 2.11 ms (3.6×) | 1.84 ms (4.1×) | 1.69 ms (4.5×) |
| breast_cancer | interpret | 16.7 ms | 8.47 ms (2.0×) | 5.18 ms (3.2×) | 4.55 ms (3.7×) | 4.11 ms (4.1×) | 3.75 ms (4.5×) |

**Single-row calls:** combined rows per second, and speedup over 1 thread/process in
brackets.

| model | impl | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---|---:|---:|---:|---:|---:|---:|
| binary | ebm-rs | 7.7M | 14.5M (1.9×) | 25.4M (3.3×) | 30.1M (3.9×) | 36.1M (4.7×) | 40.6M (5.3×) |
| binary | interpret | 12.4k | 23.9k (1.9×) | 40.4k (3.3×) | 48.8k (3.9×) | 55.9k (4.5×) | 63.2k (5.1×) |
| multiclass | ebm-rs | 7.3M | 14.2M (1.9×) | 24.6M (3.4×) | 31.3M (4.3×) | 37.7M (5.1×) | 43.6M (5.9×) |
| multiclass | interpret | 11.6k | 21.2k (1.8×) | 37.3k (3.2×) | 43.2k (3.7×) | 49.0k (4.2×) | 55.6k (4.8×) |
| breast_cancer | ebm-rs | 3.2M | 6.0M (1.9×) | 10.2M (3.2×) | 12.6M (3.9×) | 14.7M (4.6×) | 16.6M (5.2×) |
| breast_cancer | interpret | 3.6k | 6.4k (1.8×) | 10.8k (3.0×) | 12.5k (3.5×) | 13.9k (3.9×) | 16.0k (4.5×) |

#### Reading the scaling results

- **Both scale the same way: close to linear up to 4, then flatter.** This M5 has 4
  performance cores. Threads 5–10 run on efficiency cores, which are much slower, so 10
  threads give about 4.5–5.9×, not 10×. On a machine whose cores are all the same
  (most x86 servers), scaling should stay closer to linear.
- **ebm-rs batches scale a little below `interpret`'s processes at 2–8 workers (1.7×
  vs 2.0× at 2).** This comes from how the two are measured, not from the code. An
  ebm-rs batch is one 1–8 ms call that waits for its slowest thread, so an unlucky
  placement on an efficiency core shows up in the median. The `interpret` processes run
  for a full second each without waiting for each other. Taking the best of 30 runs
  instead of the median, ebm-rs reaches 1.98× on 2 threads and 3.4–3.5× on 4, at both
  100k and 1M rows.
- **Small batches stay on one thread.** The `_par` methods only use other threads when
  the batch is big enough: at least 50,000 units, where a unit is one row times one
  column binned or one term added. Below that, handing out the work costs more than it
  saves. For example, 1,000 rows of `binary` ran in 41 µs on 10 threads, against
  28 µs on one.
- **For a production service scoring one row per request,** share one `Arc<Ebm>`
  across your server's threads. A single core handles 3–8M rows/s, so the model is
  unlikely to be the bottleneck.

## What makes it fast

1. **Columns in, chunks out.** Batches are processed 512 rows at a time. Each column is
   binned once into a reused `u32` buffer, then each term adds its scores across the
   chunk, with tight loops for one- and two-feature terms. Nothing is allocated per row.
   The same chunks are the unit of work for the `_par` methods, and each thread reuses
   its own buffers.
2. **Grid-indexed bin search.** Each continuous feature has a uniform grid over its cut
   range, with 8 buckets per cut, that jumps straight to the few cuts near a value.
   Results are still exact: the bucket function is monotonic, so only the cuts in the
   value's own bucket need comparing. This brought binning on `breast_cancer` from 16 ms
   to under 5 ms per 100k rows. A branchless binary search was tried too; it was slower
   than the standard library's `partition_point`.
3. **No per-call overhead.** Single rows are binned into a stack buffer. Numbers in a
   categorical column are looked up by bit pattern instead of being formatted to a
   string.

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
