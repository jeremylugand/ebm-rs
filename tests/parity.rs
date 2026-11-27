//! Checks that this crate reproduces interpret's outputs exactly (up to
//! floating-point rounding) on the fixtures made by scripts/make_fixtures.py.

use std::path::PathBuf;

use ebm::{ClassLabel, Ebm, Prediction, Task, Value};
use serde_json::Value as Json;

const TOL: f64 = 1e-12;

struct Cases {
    rows: Vec<Vec<Json>>,
    raw: Json,
}

fn fixture(name: &str) -> (Ebm, Cases) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let model = Ebm::from_path(dir.join(format!("{name}.model.json")))
        .unwrap_or_else(|e| panic!("loading {name}: {e}"));
    let text = std::fs::read_to_string(dir.join(format!("{name}.cases.json"))).unwrap();
    let raw: Json = serde_json::from_str(&text).unwrap();
    let rows = raw["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().clone())
        .collect();
    (model, Cases { rows, raw })
}

fn to_value(v: &Json) -> Value<'_> {
    match v {
        Json::Null => Value::Missing,
        Json::Number(n) => Value::Number(n.as_f64().unwrap()),
        Json::String(s) => Value::Text(s),
        Json::Object(o) => match o["float"].as_str().unwrap() {
            "+inf" => Value::Number(f64::INFINITY),
            "-inf" => Value::Number(f64::NEG_INFINITY),
            other => panic!("unknown special float {other}"),
        },
        other => panic!("unexpected input value {other}"),
    }
}

/// A fixture entry that is either a scalar or a list, as a Vec.
fn floats(v: &Json) -> Vec<f64> {
    match v {
        Json::Array(a) => a.iter().map(|x| x.as_f64().unwrap()).collect(),
        x => vec![x.as_f64().unwrap()],
    }
}

fn assert_close(got: &[f64], want: &[f64], what: &str, row: usize, input: &[Json]) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: length mismatch on row {row}"
    );
    for (g, w) in got.iter().zip(want) {
        let ok = (g - w).abs() <= TOL * (1.0 + w.abs());
        assert!(
            ok,
            "{what} differs on row {row}: got {got:?}, want {want:?}\ninput: {input:?}"
        );
    }
}

fn label_matches(label: &ClassLabel, want: &Json) -> bool {
    match (label, want) {
        (ClassLabel::Int(i), Json::Number(n)) => n.as_i64() == Some(*i),
        (ClassLabel::Float(x), Json::Number(n)) => n.as_f64() == Some(*x),
        (ClassLabel::Str(s), Json::String(w)) => s == w,
        (ClassLabel::Bool(b), Json::Bool(w)) => b == w,
        _ => false,
    }
}

fn check(name: &str) {
    let (model, cases) = fixture(name);
    let columns: Vec<&str> = cases.raw["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    assert_eq!(model.feature_names().collect::<Vec<_>>(), columns);

    let scores = cases.raw["decision_function"].as_array().unwrap();
    let contributions = cases.raw["contributions"].as_array().unwrap();
    let predictions = cases.raw["predict"].as_array().unwrap();
    let proba = cases.raw.get("predict_proba").and_then(Json::as_array);

    assert!(!cases.rows.is_empty());
    for (i, input) in cases.rows.iter().enumerate() {
        let row: Vec<Value> = input.iter().map(to_value).collect();

        let got = model.decision_function(&row).unwrap();
        assert_close(&got, &floats(&scores[i]), "decision_function", i, input);

        let explanation = model.explain(&row).unwrap();
        let want_terms = contributions[i].as_array().unwrap();
        assert_eq!(explanation.contributions.len(), want_terms.len());
        for (t, want) in want_terms.iter().enumerate() {
            let what = format!("contribution of term {t}");
            assert_close(
                &explanation.contributions[t],
                &floats(want),
                &what,
                i,
                input,
            );
        }

        if let Some(proba) = proba {
            let got = model.predict_proba(&row).unwrap();
            assert_close(&got, &floats(&proba[i]), "predict_proba", i, input);
        }

        match model.predict(&row).unwrap() {
            Prediction::Class(label) => assert!(
                label_matches(label, &predictions[i]),
                "predict differs on row {i}: got {label}, want {}",
                predictions[i]
            ),
            Prediction::Value(v) => {
                assert_close(&[v], &floats(&predictions[i]), "predict", i, input)
            }
        }
    }
}

#[test]
fn binary_classification() {
    check("binary");
}

#[test]
fn multiclass_classification() {
    check("multiclass");
}

#[test]
fn regression() {
    check("regression");
}

#[test]
fn poisson_regression_log_link() {
    check("poisson");
}

#[test]
fn breast_cancer() {
    check("breast_cancer");
}

#[test]
fn model_metadata() {
    let (model, _) = fixture("multiclass");
    assert_eq!(model.n_scores(), 3);
    match model.task() {
        Task::Classification { classes } => assert_eq!(classes.len(), 3),
        t => panic!("unexpected task {t:?}"),
    }
    assert!(
        model.term_names().any(|t| t.contains(" & ")),
        "expected interaction terms"
    );
}

#[test]
fn rejects_wrong_row_length() {
    let (model, _) = fixture("binary");
    let err = model.decision_function(&[Value::Missing]).unwrap_err();
    assert!(matches!(
        err,
        ebm::Error::RowLength {
            expected: 5,
            got: 1
        }
    ));
}

#[test]
fn nan_number_is_missing() {
    let (model, cases) = fixture("binary");
    let mut row: Vec<Value> = cases.rows[0].iter().map(to_value).collect();
    row[0] = Value::Number(f64::NAN);
    let a = model.decision_function(&row).unwrap();
    row[0] = Value::Missing;
    let b = model.decision_function(&row).unwrap();
    assert_eq!(a, b);
}

#[test]
fn predict_proba_needs_a_classifier() {
    let (model, cases) = fixture("regression");
    let row: Vec<Value> = cases.rows[0].iter().map(to_value).collect();
    assert!(matches!(
        model.predict_proba(&row),
        Err(ebm::Error::NotClassifier)
    ));
}
