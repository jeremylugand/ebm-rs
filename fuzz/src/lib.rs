//! Helpers shared by the fuzz targets.

use ebm::{Column, Ebm, Value};
use serde_json::{Value as Json, json};

/// A float as interpret writes it in JSON: a number, or `"nan"`/`"+inf"`/`"-inf"`.
pub fn json_float(x: f64) -> Json {
    if x.is_nan() {
        json!("nan")
    } else if x == f64::INFINITY {
        json!("+inf")
    } else if x == f64::NEG_INFINITY {
        json!("-inf")
    } else {
        json!(x)
    }
}

/// A model file around `outputs`, `intercept`, `features` and `terms`.
pub fn model_json(output: Json, intercept: &[f64], features: Vec<Json>, terms: Vec<Json>) -> String {
    json!({
        "version": "1.0",
        "ebm": {
            "outputs": [output],
            "intercept": intercept.iter().map(|&x| json_float(x)).collect::<Vec<_>>(),
            "features": features,
            "terms": terms,
        }
    })
    .to_string()
}

pub fn regression() -> Json {
    json!({"task": "regression", "link": "identity"})
}

/// Equal, treating NaN as equal to NaN (and -0.0 as equal to 0.0).
pub fn same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

pub fn assert_same(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(same(*g, *w), "{what}: entry {i} is {g}, expected {w}");
    }
}

/// Scores every row one at a time: the reference the batch paths must match.
pub fn row_by_row(m: &Ebm, rows: &[Vec<Value<'_>>]) -> Vec<f64> {
    rows.iter()
        .flat_map(|r| m.decision_function(r).expect("row has the right length"))
        .collect()
}

/// Columns of `Values` from rows.
pub fn value_columns<'a>(rows: &[Vec<Value<'a>>], n_features: usize) -> Vec<Vec<Value<'a>>> {
    (0..n_features)
        .map(|j| rows.iter().map(|r| r[j]).collect())
        .collect()
}

/// Scores `columns` sequentially and in parallel, checks the two agree
/// bit for bit, and returns the result.
pub fn batch(m: &Ebm, columns: &[Column<'_>]) -> Vec<f64> {
    let seq = m.decision_function_batch(columns).expect("valid batch");
    let par = m.decision_function_batch_par(columns).expect("valid batch");
    assert_same(&par, &seq, "parallel vs sequential");
    seq
}
