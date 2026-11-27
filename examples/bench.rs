//! Inference benchmark: one row at a time (latency) and batches (throughput).
//!
//!     cargo run --release --example bench
//!
//! Uses the same models and rows as scripts/bench.py, so the numbers can be
//! compared directly. Prints one JSON object per measurement.

use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use ebm::{Column, Ebm, Value};
use serde_json::Value as Json;

const MODELS: &[&str] = &["binary", "multiclass", "breast_cancer"];
/// Ordinary rows at the start of each cases file (the rest are edge cases).
const N_SAMPLE_ROWS: usize = 150;
const BATCH_SIZES: &[usize] = &[1_000, 100_000];
const REPEATS: usize = 7;
const MIN_TIME: Duration = Duration::from_millis(300);

fn to_value(v: &Json) -> Value<'_> {
    match v {
        Json::Null => Value::Missing,
        Json::Number(n) => Value::Number(n.as_f64().unwrap()),
        Json::String(s) => Value::Text(s),
        other => panic!("unexpected input value {other}"),
    }
}

/// Median over `REPEATS` runs of the time per call of `f`, where each run
/// calls `f` until at least `MIN_TIME` has passed.
fn time_per_call(mut f: impl FnMut()) -> f64 {
    let mut samples = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let start = Instant::now();
        let mut calls = 0u64;
        while start.elapsed() < MIN_TIME {
            f();
            calls += 1;
        }
        samples.push(start.elapsed().as_secs_f64() / calls as f64);
    }
    samples.sort_by(f64::total_cmp);
    samples[REPEATS / 2]
}

fn main() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for &name in MODELS {
        let model = Ebm::from_path(dir.join(format!("{name}.model.json"))).unwrap();
        let text = std::fs::read_to_string(dir.join(format!("{name}.cases.json"))).unwrap();
        let cases: Json = serde_json::from_str(&text).unwrap();
        let rows: Vec<Vec<Value>> = cases["rows"].as_array().unwrap()[..N_SAMPLE_ROWS]
            .iter()
            .map(|r| r.as_array().unwrap().iter().map(to_value).collect())
            .collect();

        // Single row: what a request handler does per prediction.
        let mut i = 0;
        let secs = time_per_call(|| {
            black_box(
                model
                    .predict_proba(black_box(&rows[i % rows.len()]))
                    .unwrap(),
            );
            i += 1;
        });
        report(name, "single", 1, secs);

        for &n in BATCH_SIZES {
            // Batch API: one typed column per feature, like a DataFrame.
            let owned = typed_columns(&rows, n);
            let columns: Vec<Column> = owned.iter().map(TypedColumn::as_column).collect();
            let secs = time_per_call(|| {
                black_box(model.predict_proba_batch(black_box(&columns)).unwrap());
            });
            report(name, "batch", n, secs);

            // For comparison: calling the single-row API in a loop.
            let batch: Vec<&[Value]> = (0..n).map(|i| rows[i % rows.len()].as_slice()).collect();
            let secs = time_per_call(|| {
                let out: Vec<Vec<f64>> = batch
                    .iter()
                    .map(|row| model.predict_proba(row).unwrap())
                    .collect();
                black_box(out);
            });
            report(name, "row_loop", n, secs);
        }
    }
}

enum TypedColumn<'a> {
    Numbers(Vec<f64>),
    Texts(Vec<Option<&'a str>>),
}

impl TypedColumn<'_> {
    fn as_column(&self) -> Column<'_> {
        match self {
            TypedColumn::Numbers(v) => Column::Numbers(v),
            TypedColumn::Texts(v) => Column::Texts(v),
        }
    }
}

/// `n` rows (cycling through `rows`) as one typed column per feature.
fn typed_columns<'a>(rows: &[Vec<Value<'a>>], n: usize) -> Vec<TypedColumn<'a>> {
    (0..rows[0].len())
        .map(|c| {
            let vals = (0..n).map(|i| rows[i % rows.len()][c]);
            if rows.iter().any(|r| matches!(r[c], Value::Text(_))) {
                TypedColumn::Texts(
                    vals.map(|v| match v {
                        Value::Text(s) => Some(s),
                        _ => None,
                    })
                    .collect(),
                )
            } else {
                TypedColumn::Numbers(
                    vals.map(|v| match v {
                        Value::Number(x) => x,
                        _ => f64::NAN,
                    })
                    .collect(),
                )
            }
        })
        .collect()
}

fn report(model: &str, mode: &str, rows: usize, secs_per_call: f64) {
    println!(
        "{}",
        serde_json::json!({
            "impl": "rust",
            "model": model,
            "mode": mode,
            "rows": rows,
            "seconds_per_call": secs_per_call,
        })
    );
}
