//! Helpers shared by the fuzz targets.

use ebm::{Column, Ebm, Task, Value};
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
pub fn model_json(
    output: Json,
    intercept: &[f64],
    features: Vec<Json>,
    terms: Vec<Json>,
) -> String {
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

/// Checks a model that loaded: it scores every kind of value, row by row and
/// in a batch, without panicking and with consistent outputs.
pub fn check_loaded_model(m: &Ebm) {
    let n = m.n_features();
    let k = m.n_scores();
    let n_terms = m.term_names().count();
    let rows: Vec<Vec<Value<'_>>> = [
        Value::Missing,
        Value::Number(0.0),
        Value::Number(-0.0),
        Value::Number(f64::NAN),
        Value::Number(f64::INFINITY),
        Value::Number(-1e300),
        Value::from(i64::MAX),
        Value::Text(""),
        Value::Text("a"),
        Value::Text("1"),
        Value::Text("never seen"),
    ]
    .iter()
    .map(|&v| vec![v; n])
    .collect();

    let want = row_by_row(m, &rows);
    assert_eq!(want.len(), rows.len() * k);
    for row in &rows {
        let score = m.decision_function(row).unwrap();
        let e = m.explain(row).unwrap();
        assert_eq!(e.intercept().len(), k);
        assert_eq!(e.n_terms(), n_terms);
        for (c, s) in score.iter().enumerate() {
            let sum = e.intercept()[c] + e.terms().map(|t| t[c]).sum::<f64>();
            // The two add up in different orders, so the rounding error grows
            // with the values added, even when they cancel out.
            let added = e.intercept()[c].abs() + e.terms().map(|t| t[c].abs()).sum::<f64>();
            if added.is_finite() {
                assert!(
                    (sum - s).abs() <= 1e-9 * (1.0 + added),
                    "explanation sums to {sum}, score is {s}"
                );
            }
        }
        // Predictions may refuse scores the link can't map (an error, never a
        // panic); when they succeed they must be consistent.
        let _ = m.predict(row);
        match m.task() {
            Task::Classification { classes } => {
                let Ok(p) = m.predict_proba(row) else {
                    continue;
                };
                assert!(!p.is_empty());
                if classes.len() >= 2 {
                    assert_eq!(p.len(), classes.len());
                }
                if p.iter().all(|x| x.is_finite()) {
                    let total: f64 = p.iter().sum();
                    assert!((total - 1.0).abs() < 1e-9, "probabilities sum to {total}");
                }
            }
            Task::Regression => assert!(m.predict_proba(row).is_err()),
            other => panic!("unexpected task {other:?}"),
        }
    }

    if n > 0 {
        let columns = value_columns(&rows, n);
        let cols: Vec<Column<'_>> = columns.iter().map(|c| Column::Values(c)).collect();
        assert_same(&batch(m, &cols), &want, "batch vs rows");
        assert_eq!(
            m.explain_batch(&cols).unwrap().len(),
            rows.len() * n_terms * k
        );
    }
}
