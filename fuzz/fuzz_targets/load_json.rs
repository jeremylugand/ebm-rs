//! Any input to the loader either fails with an error or gives a model that
//! scores rows of every kind without panicking, with consistent outputs.

#![no_main]

use ebm::{Column, Ebm, Link, Task, Value};
use ebm_fuzz::{assert_same, row_by_row};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let Ok(m) = Ebm::from_json_str(text) else {
        return;
    };
    let n = m.n_features();
    let k = m.n_scores();
    let rows: Vec<Vec<Value<'_>>> = [
        Value::Missing,
        Value::Number(0.0),
        Value::Number(f64::NAN),
        Value::Number(f64::INFINITY),
        Value::Number(-1e300),
        Value::Text(""),
        Value::Text("1.5"),
        Value::Text("never seen"),
    ]
    .iter()
    .map(|&v| vec![v; n])
    .collect();

    let want = row_by_row(&m, &rows);
    assert_eq!(want.len(), rows.len() * k);
    for row in &rows {
        let e = m.explain(row).unwrap();
        assert_eq!(e.intercept.len(), k);
        assert_eq!(e.contributions.len(), m.term_names().count());
        let _ = m.predict(row).unwrap();
        match m.task() {
            Task::Classification { classes } => {
                let p = m.predict_proba(row);
                if m.link() == Link::Monoclassification {
                    let score = m.decision_function(row).unwrap()[0];
                    if score != f64::NEG_INFINITY && !score.is_nan() {
                        assert!(p.is_err());
                        continue;
                    }
                }
                assert_eq!(p.unwrap().len(), classes.len());
            }
            Task::Regression => assert!(m.predict_proba(row).is_err()),
            other => panic!("unexpected task {other:?}"),
        }
    }

    let columns: Vec<Vec<Value<'_>>> = (0..n).map(|j| rows.iter().map(|r| r[j]).collect()).collect();
    let cols: Vec<Column<'_>> = columns.iter().map(|c| Column::Values(c)).collect();
    if n > 0 {
        assert_same(&m.decision_function_batch(&cols).unwrap(), &want, "batch vs rows");
        let width = m.term_names().count() * k;
        assert_eq!(m.explain_batch(&cols).unwrap().len(), rows.len() * width);
    }
});
