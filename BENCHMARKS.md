# Benchmarks

This compares inference in `interpret` 0.7.8 with this crate, on one core and on all
cores, using the same models and the same input rows.

- **Machine:** Apple M5 with 10 cores: 4 performance cores and 6 efficiency cores.
- **Models:** `binary` and `multiclass` have 5 mixed-type features with interactions
  (9 and 8 terms). `breast_cancer` has 30 continuous features (about 500 cuts each) and
  40 terms.
- **Inputs:** rows cycle through 150 ordinary rows from the fixtures. `interpret` gets
  a pandas DataFrame with the training dtypes, unless the table says numpy. ebm-rs gets
  one typed `Column` per feature for batches, and `&[Value]` for single rows.
- **Timing:** median of 7 runs of at least 300 ms each, or 3 runs of 1 s for the
  multi-process `interpret` runs.

## One core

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

## All 10 cores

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

## Scaling with cores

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

### Reading the scaling results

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

## From Python

This section times the Python bindings (`import ebm_rs`) against `interpret`, both
called from Python, so every ebm-rs figure includes the cost of crossing from Python
into Rust and converting the input. `interpret` gets a pandas DataFrame with the
training dtypes. ebm-rs gets the input type in its row. "all cores" means
`parallel=True`, the default.

| model | rows | call | time | vs interpret |
|---|---:|---|---:|---:|
| binary | 1 | interpret, 1-row DataFrame | 105 µs | – |
| binary | 1 | `predict_proba_one(dict)` | 539 ns | **195×** |
| binary | 1 | `predict_proba_one(list)` | 457 ns | **229×** |
| binary | 1 | `predict_proba(1-row DataFrame)` | 67.1 µs | 1.6× |
| breast_cancer | 1 | interpret, 1-row DataFrame | 311 µs | – |
| breast_cancer | 1 | `predict_proba_one(dict)` | 1.5 µs | **202×** |
| breast_cancer | 1 | `predict_proba_one(list)` | 1.1 µs | **290×** |
| binary | 1,000 | interpret | 155 µs | – |
| binary | 1,000 | pandas | 103 µs | 1.5× |
| binary | 1,000 | polars | 39.7 µs | **3.9×** |
| binary | 100,000 | interpret | 4.97 ms | – |
| binary | 100,000 | pandas, 1 core / all cores | 2.94 / 1.84 ms | 1.7× / **2.7×** |
| binary | 100,000 | polars, 1 core / all cores | 3.71 / 1.64 ms | 1.3× / **3.0×** |
| multiclass | 1,000 | interpret | 239 µs | – |
| multiclass | 1,000 | pandas | 122 µs | 2.0× |
| multiclass | 1,000 | polars | 58.3 µs | **4.1×** |
| multiclass | 100,000 | interpret | 13.3 ms | – |
| multiclass | 100,000 | pandas, 1 core / all cores | 4.78 / 2.13 ms | 2.8× / **6.2×** |
| multiclass | 100,000 | polars, 1 core / all cores | 5.60 / 2.01 ms | 2.4× / **6.6×** |
| breast_cancer | 1,000 | interpret | 579 µs | – |
| breast_cancer | 1,000 | pandas / polars / numpy | 237 / 97 / 86 µs | 2.5× / **6.0×** / **6.8×** |
| breast_cancer | 100,000 | interpret | 16.9 ms | – |
| breast_cancer | 100,000 | pandas, 1 core / all cores | 7.84 / 1.86 ms | 2.2× / **9.1×** |
| breast_cancer | 100,000 | polars, 1 core / all cores | 7.78 / 1.75 ms | 2.2× / **9.6×** |
| breast_cancer | 100,000 | numpy, 1 core / all cores | 7.60 / 1.61 ms | 2.2× / **10.5×** |

At 1,000 rows, 1-core and all-core times are the same: the batch is below the size
where ebm-rs hands work to other threads.

- **Single rows:** a `predict_proba_one` call costs 0.5–1.5 µs, of which the Rust
  scoring is 0.13–0.31 µs. The rest is Python's call overhead and converting the row.
  Passing a 1-row DataFrame to `predict_proba` instead is slow, because pandas overhead
  dominates. Use the `*_one` methods.
- **polars, pyarrow and numpy** reach the Rust code without copying their data, so they
  stay close to the native Rust speed. pandas text columns are first turned into
  integer codes plus their distinct values (`pd.factorize`), so each distinct value
  crosses into Rust once, not once per row. Converting each value instead was slower
  than `interpret` (8.7 ms at 100k rows).
- **Reproduce:** run `.venv/bin/python scripts/bench_bindings.py` after building the
  bindings into the venv.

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
