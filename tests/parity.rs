//! Checks that this crate reproduces interpret's outputs exactly (up to
//! floating-point rounding) on the fixtures made by scripts/make_fixtures.py.

use std::path::PathBuf;

use ebm::{ClassLabel, Column, Ebm, Prediction, Task, Value};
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
            other => panic!("unexpected prediction {other:?}"),
        }
    }
}

/// Rows per batch: more than two 512-row chunks, so chunk edges get tested.
const BATCH_ROWS: usize = 1100;

/// The fixture's columns for `BATCH_ROWS` rows (cycling through the cases),
/// as typed columns where possible (`typed`) or as mixed `Values`.
enum Owned<'a> {
    Numbers(Vec<f64>),
    Texts(Vec<Option<&'a str>>),
    Values(Vec<Value<'a>>),
    Codes(Vec<i32>, Vec<Value<'a>>),
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    /// Every column as mixed `Values`.
    Mixed,
    /// `Numbers` / `Texts` where the column allows it.
    Typed,
    /// Every column dictionary-encoded, with missing as code -1.
    Codes,
}

/// Dictionary-encode a column: distinct values in first-seen order.
fn encode<'a>(values: &[&'a Json]) -> Owned<'a> {
    let mut categories: Vec<&Json> = Vec::new();
    let codes = values
        .iter()
        .map(|&v| {
            if v.is_null() {
                return -1;
            }
            let i = categories.iter().position(|&c| c == v).unwrap_or_else(|| {
                categories.push(v);
                categories.len() - 1
            });
            i as i32
        })
        .collect();
    Owned::Codes(codes, categories.into_iter().map(to_value).collect())
}

fn batch_columns(cases: &Cases, mode: Mode) -> Vec<Owned<'_>> {
    let typed = matches!(mode, Mode::Typed);
    let n_cols = cases.rows[0].len();
    (0..n_cols)
        .map(|c| {
            let values: Vec<&Json> = (0..BATCH_ROWS)
                .map(|i| &cases.rows[i % cases.rows.len()][c])
                .collect();
            let numeric = values
                .iter()
                .all(|v| v.is_null() || v.is_number() || v.is_object());
            let textual = values.iter().all(|v| v.is_null() || v.is_string());
            if matches!(mode, Mode::Codes) {
                encode(&values)
            } else if typed && numeric {
                let xs = values
                    .iter()
                    .map(|v| match to_value(v) {
                        Value::Number(x) => x,
                        _ => f64::NAN,
                    })
                    .collect();
                Owned::Numbers(xs)
            } else if typed && textual {
                Owned::Texts(values.iter().map(|v| v.as_str()).collect())
            } else {
                Owned::Values(values.iter().map(|v| to_value(v)).collect())
            }
        })
        .collect()
}

fn check_batch(name: &str, mode: Mode) {
    let (model, cases) = fixture(name);
    let owned = batch_columns(&cases, mode);
    let columns: Vec<Column> = owned
        .iter()
        .map(|c| match c {
            Owned::Numbers(v) => Column::Numbers(v),
            Owned::Texts(v) => Column::Texts(v),
            Owned::Values(v) => Column::Values(v),
            Owned::Codes(codes, categories) => Column::Codes { codes, categories },
        })
        .collect();

    let k = model.n_scores();
    let n_terms = model.term_names().count();
    let explained = model.explain_batch(&columns).unwrap();
    assert_eq!(explained.len(), BATCH_ROWS * n_terms * k);
    let scores = model.decision_function_batch(&columns).unwrap();
    let predictions = model.predict_batch(&columns).unwrap();
    assert_eq!(scores.len(), BATCH_ROWS * k);
    assert_eq!(predictions.len(), BATCH_ROWS);
    let proba = match model.task() {
        Task::Classification { classes } => {
            let p = model.predict_proba_batch(&columns).unwrap();
            assert_eq!(p.len(), BATCH_ROWS * classes.len());
            Some(p)
        }
        Task::Regression => None,
        other => panic!("unexpected task {other:?}"),
    };

    // The multi-core methods must give bit-identical results.
    #[cfg(feature = "parallel")]
    {
        assert_eq!(model.decision_function_batch_par(&columns).unwrap(), scores);
        assert_eq!(model.predict_batch_par(&columns).unwrap(), predictions);
        assert_eq!(model.explain_batch_par(&columns).unwrap(), explained);
        if let Some(p) = &proba {
            assert_eq!(&model.predict_proba_batch_par(&columns).unwrap(), p);
        }
        let mut buf = vec![f64::NAN; scores.len()];
        model
            .decision_function_batch_par_into(&columns, &mut buf)
            .unwrap();
        assert_eq!(buf, scores);
    }

    for i in 0..BATCH_ROWS {
        let src = i % cases.rows.len();
        let input = &cases.rows[src];
        let want = floats(&cases.raw["decision_function"][src]);
        assert_close(
            &scores[i * k..(i + 1) * k],
            &want,
            "batch decision_function",
            i,
            input,
        );
        if let Some(p) = &proba {
            let want = floats(&cases.raw["predict_proba"][src]);
            let w = want.len();
            assert_close(
                &p[i * w..(i + 1) * w],
                &want,
                "batch predict_proba",
                i,
                input,
            );
        }
        let row: Vec<Value> = input.iter().map(to_value).collect();
        assert_eq!(
            predictions[i],
            model.predict(&row).unwrap(),
            "batch predict, row {i}"
        );
        let want_terms = cases.raw["contributions"][src].as_array().unwrap();
        for (t, want) in want_terms.iter().enumerate() {
            let at = (i * n_terms + t) * k;
            let what = format!("batch contribution of term {t}");
            assert_close(&explained[at..at + k], &floats(want), &what, i, input);
        }
    }
}

#[test]
fn batch_matches_interpret() {
    for name in [
        "binary",
        "multiclass",
        "regression",
        "poisson",
        "breast_cancer",
    ] {
        for mode in [Mode::Mixed, Mode::Typed, Mode::Codes] {
            check_batch(name, mode);
        }
    }
}

/// A loaded model can be shared across threads (e.g. in an `Arc`).
#[test]
fn model_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Ebm>();
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_batch_on_a_large_input() {
    // Many chunks, uneven last chunk, several threads.
    let (model, cases) = fixture("breast_cancer");
    let rows: Vec<Vec<Value>> = cases.rows[..150]
        .iter()
        .map(|r| r.iter().map(to_value).collect())
        .collect();
    let n = 50_123;
    let cols: Vec<Vec<f64>> = (0..rows[0].len())
        .map(|c| {
            (0..n)
                .map(|i| match rows[i % rows.len()][c] {
                    Value::Number(x) => x,
                    _ => f64::NAN,
                })
                .collect()
        })
        .collect();
    let columns: Vec<Column> = cols.iter().map(|c| Column::Numbers(c)).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let par = pool.install(|| model.predict_proba_batch_par(&columns).unwrap());
    assert_eq!(par, model.predict_proba_batch(&columns).unwrap());
}

#[test]
fn batch_rejects_mismatched_columns() {
    let (model, _) = fixture("binary");
    let a = [1.0, 2.0];
    let b = [1.0];
    let cols = [
        Column::Numbers(&a),
        Column::Numbers(&b),
        Column::Numbers(&a),
        Column::Numbers(&a),
        Column::Numbers(&a),
    ];
    assert!(matches!(
        model.decision_function_batch(&cols),
        Err(ebm::Error::ColumnLength {
            column: 1,
            expected: 2,
            got: 1
        })
    ));
    assert!(matches!(
        model.decision_function_batch(&cols[..2]),
        Err(ebm::Error::RowLength {
            expected: 5,
            got: 2
        })
    ));
}

#[test]
fn codes_out_of_range_go_to_unknown_bin() {
    // A code past the end of the categories behaves like an unseen category.
    let (model, cases) = fixture("binary");
    let row: Vec<Value> = cases.rows[0].iter().map(to_value).collect();
    let mut with_unseen = row.clone();
    with_unseen[1] = Value::Text("__never_seen__");
    let want = model.decision_function(&with_unseen).unwrap();

    let singles: Vec<[Value; 1]> = row.iter().map(|&v| [v]).collect();
    let mut columns: Vec<Column> = singles.iter().map(|v| Column::Values(v)).collect();
    let categories = [Value::Text("red")];
    columns[1] = Column::Codes {
        codes: &[5],
        categories: &categories,
    };
    assert_eq!(model.decision_function_batch(&columns).unwrap(), want);
}

#[test]
fn batch_of_zero_rows() {
    let (model, _) = fixture("multiclass");
    let empty: [f64; 0] = [];
    let cols = vec![Column::Numbers(&empty); 5];
    assert!(model.predict_proba_batch(&cols).unwrap().is_empty());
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
