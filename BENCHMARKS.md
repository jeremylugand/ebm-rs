# Benchmarks

This compares `predict_proba` in `interpret` 0.7.8 with this crate on the same models
and the same input rows.

- **Machine:** Apple M5, single thread on both sides. `interpret`'s CPU time equals its
  wall time during a 100k-row batch, so it isn't using more cores.
- **Method:** each measurement repeats the call for at least 300 ms, seven times, and
  reports the median time per call. Rows cycle through 150 ordinary rows from the
  fixtures.
- **Models:** `binary` and `multiclass` have 5 mixed-type features with interactions
  (9 and 8 terms). `breast_cancer` has 30 continuous features and 40 terms.

| model | mode | rows | interpret input | interpret | ebm-rs | ebm-rs vs interpret |
|---|---|---:|---|---:|---:|---:|
| binary | single | 1 | DataFrame | 78.7 µs | 202 ns | **390× faster** |
| binary | single | 1 | numpy | 53.2 µs | 202 ns | **263× faster** |
| binary | batch | 1,000 | DataFrame | 162 µs | 183 µs | 1.1× slower |
| binary | batch | 100,000 | DataFrame | 8.88 ms | 18.7 ms | 2.1× slower |
| multiclass | single | 1 | DataFrame | 85.7 µs | 216 ns | **397× faster** |
| multiclass | single | 1 | numpy | 57.6 µs | 216 ns | **267× faster** |
| multiclass | batch | 1,000 | DataFrame | 243 µs | 198 µs | 1.2× faster |
| multiclass | batch | 100,000 | DataFrame | 17.0 ms | 19.9 ms | 1.2× slower |
| breast_cancer | single | 1 | DataFrame | 268 µs | 764 ns | **351× faster** |
| breast_cancer | single | 1 | numpy | 110 µs | 764 ns | **145× faster** |
| breast_cancer | batch | 1,000 | DataFrame | 537 µs | 752 µs | 1.4× slower |
| breast_cancer | batch | 100,000 | DataFrame | 16.6 ms | 74.4 ms | 4.5× slower |

## Reading the results

- **One row at a time** (a request handler in production): ebm-rs is 150–400× faster.
  Most of `interpret`'s 50–270 µs goes on fixed per-call costs: input validation,
  pandas/numpy conversion, and calls into native code. Scoring one row is only a few
  hundred nanoseconds of actual work.
- **Large batches:** `interpret` is faster today. It bins each column in one vectorized
  native call and looks scores up with numpy fancy indexing, so its per-row cost falls
  to about 90–170 ns. The batch loop here just calls `predict_proba` once per row, and
  each call makes one small heap allocation per feature for its bin indexes, plus one
  for the scores and one for the output. The gap is widest on `breast_cancer`, which
  has the most features, which fits allocation being the main cost.

## Reproduce

```bash
cargo run --release --example bench
```

```bash
.venv/bin/python scripts/bench.py
```

`scripts/bench.py` retrains the reference models with the same seeds and asserts that
its outputs equal the fixtures, so both sides use the same models.
