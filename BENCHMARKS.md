# Benchmarks

This compares `predict_proba` in `interpret` 0.7.8 with this crate on the same models
and the same input rows.

- **Machine:** Apple M5, single thread on both sides. `interpret`'s CPU time equals its
  wall time during a 100k-row batch, so it isn't using more cores.
- **Method:** each measurement repeats the call for at least 300 ms, seven times, and
  reports the median time per call. Rows cycle through 150 ordinary rows from the
  fixtures.
- **Models:** `binary` and `multiclass` have 5 mixed-type features with interactions
  (9 and 8 terms). `breast_cancer` has 30 continuous features (about 500 cuts each) and
  40 terms.
- **ebm-rs calls:** `predict_proba` for single rows, and `predict_proba_batch` with one
  typed `Column` per feature for batches. The "row loop" column calls `predict_proba`
  once per row instead, for comparison.

| model | mode | rows | interpret input | interpret | ebm-rs | ebm-rs row loop | ebm-rs vs interpret |
|---|---|---:|---|---:|---:|---:|---:|
| binary | single | 1 | DataFrame | 78.6 µs | 134 ns | – | **585× faster** |
| binary | single | 1 | numpy | 52.9 µs | 134 ns | – | **394× faster** |
| binary | batch | 1,000 | DataFrame | 161 µs | 28.6 µs | 112 µs | **5.6× faster** |
| binary | batch | 100,000 | DataFrame | 8.82 ms | 2.86 ms | 11.2 ms | **3.1× faster** |
| multiclass | single | 1 | DataFrame | 81.9 µs | 135 ns | – | **609× faster** |
| multiclass | single | 1 | numpy | 56.7 µs | 135 ns | – | **421× faster** |
| multiclass | batch | 1,000 | DataFrame | 246 µs | 45.3 µs | 113 µs | **5.4× faster** |
| multiclass | batch | 100,000 | DataFrame | 17.1 ms | 4.49 ms | 11.3 ms | **3.8× faster** |
| breast_cancer | single | 1 | DataFrame | 263 µs | 302 ns | – | **870× faster** |
| breast_cancer | single | 1 | numpy | 109 µs | 302 ns | – | **361× faster** |
| breast_cancer | batch | 1,000 | DataFrame | 537 µs | 77.4 µs | 286 µs | **6.9× faster** |
| breast_cancer | batch | 100,000 | DataFrame | 16.7 ms | 7.74 ms | 28.8 ms | **2.2× faster** |

## Reading the results

- **One row at a time** (a request handler in production): ebm-rs is 360–870× faster.
  Most of `interpret`'s 50–260 µs goes on fixed per-call costs: input validation,
  pandas/numpy conversion, and calls into native code. Scoring one row is 130–300 ns of
  actual work, and it doesn't allocate except for the returned `Vec`.
- **Batches:** ebm-rs is 2.2–6.9× faster. The gap is biggest at 1,000 rows, where
  `interpret`'s fixed costs still matter, and smallest on wide all-continuous models,
  where both spend most of their time finding each value's bin.

## What makes the batch path fast

1. **Columns in, chunks out.** Rows are processed 512 at a time. Each column is binned
   once into a reused `u32` buffer, then each term adds its scores across the chunk,
   with tight loops for one- and two-feature terms. Nothing is allocated per row.
2. **Grid-indexed bin search.** Before this, about 90% of the batch time on
   `breast_cancer` went on binary searches over ~500 cuts. Each continuous feature now
   has a uniform grid over its cut range, with 8 buckets per cut, that jumps straight to
   the few cuts near a value. Results are still exact: the bucket function is monotonic,
   so only the cuts in the value's own bucket need comparing. A unit test checks this
   against a plain binary search, including at cut points and their neighbouring floats.
   This brought binning on `breast_cancer` from 16 ms to under 5 ms per 100k rows.
   - A branchless binary search was also tried. It was slower than the standard
     library's `partition_point`, so it was dropped.
3. **Numeric categories by bits.** Numbers in a categorical column are looked up by
   their bit pattern instead of being formatted to a string each time.

## Reproduce

```bash
cargo run --release --example bench
```

```bash
.venv/bin/python scripts/bench.py
```

`scripts/bench.py` retrains the reference models with the same seeds and asserts that
its outputs equal the fixtures, so both sides use the same models.
