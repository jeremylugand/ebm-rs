//! Scores with their standard deviation across bags.

mod common;

use ebm::{Column, Ebm, Error, LoadOptions, Value};
use serde_json::{Value as Json, json};

/// A number and a category, a term each and their pair, and two bags.
fn full() -> Json {
    json!({"version": "1.0", "ebm": {
        "outputs": [{"task": "regression", "link": "identity"}],
        "intercept": [1.0],
        "bagged_intercept": [0.5, 1.5],
        "features": [
            {"name": "x", "type": "continuous", "cuts": [[0.0]]},
            {"name": "c", "type": "nominal", "categories": [["a"]]}
        ],
        "terms": [
            {"term_features": ["x"], "scores": [0, 1, 2, 0],
             "bagged_scores": [[0, 0, 4, 0], [0, 2, 0, 0]]},
            {"term_features": ["c"], "scores": [0, 3, 0],
             "bagged_scores": [[0, 3, 0], [0, 3, 0]]},
            {"term_features": ["x", "c"],
             "scores": [[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 0, 0]],
             "bagged_scores": [[[0, 0, 0], [0, 1, 0], [0, 3, 0], [0, 0, 0]],
                               [[0, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 0]]]}
        ]
    }})
}

fn load(j: &Json) -> Ebm {
    let options = LoadOptions::new().keep_all_fields(true);
    Ebm::from_json_str_with(&j.to_string(), &options).unwrap()
}

const LOW: [Value<'_>; 2] = [Value::Number(-1.0), Value::Text("a")];
const HIGH: [Value<'_>; 2] = [Value::Number(1.0), Value::Text("a")];
const MISSING: [Value<'_>; 2] = [Value::Missing, Value::Missing];

#[test]
fn means_and_deviations_across_bags() {
    let m = load(&full());
    // Bags: 0.5 + 0 + 3 + 1 and 1.5 + 2 + 3 + 1, and so on.
    assert_eq!(m.predict_with_uncertainty(&LOW).unwrap(), [6.0, 1.5]);
    assert_eq!(m.predict_with_uncertainty(&HIGH).unwrap(), [8.0, 2.5]);
    assert_eq!(m.predict_with_uncertainty(&MISSING).unwrap(), [1.0, 0.5]);
    for row in [&LOW, &HIGH, &MISSING] {
        let [mean, _] = m.predict_with_uncertainty(row).unwrap();
        assert_eq!(m.decision_function(row).unwrap(), [mean]);
    }
    assert!(matches!(
        m.predict_with_uncertainty(&LOW[..1]),
        Err(Error::RowLength { .. })
    ));
}

#[test]
fn batches_match_rows() {
    let m = load(&full());
    for n in [0, 1, 511, 513, 20_000] {
        let x: Vec<f64> = (0..n).map(|i| [-1.0, 1.0, f64::NAN][i % 3]).collect();
        let c: Vec<_> = (0..n).map(|i| [Some("a"), None][i % 2]).collect();
        let columns = [Column::Numbers(&x), Column::Texts(&c)];
        let got = m.predict_with_uncertainty_batch(&columns).unwrap();
        let want: Vec<f64> = (0..n)
            .flat_map(|i| {
                m.predict_with_uncertainty(&[x[i].into(), c[i].into()])
                    .unwrap()
            })
            .collect();
        assert_eq!(got, want, "{n} rows");
        #[cfg(feature = "parallel")]
        assert_eq!(
            m.predict_with_uncertainty_batch_par(&columns).unwrap(),
            want
        );
    }
    assert!(matches!(
        m.predict_with_uncertainty_batch(&[Column::Numbers(&[0.0])]),
        Err(Error::RowLength { .. })
    ));
}

/// As once the edited model is saved and loaded.
#[test]
fn edits_apply_to_every_bag() {
    let mut m = load(&full());
    m.term_scores_mut(0).unwrap()[2] = 10.0;
    assert_eq!(m.predict_with_uncertainty(&HIGH).unwrap(), [16.0, 0.5]);
    m.intercept_mut()[0] = 2.0;
    assert_eq!(m.predict_with_uncertainty(&HIGH).unwrap(), [17.0, 1.0]);
    let saved = load(&serde_json::from_str(&m.to_json_string().unwrap()).unwrap());
    for row in [&LOW, &HIGH, &MISSING] {
        assert_eq!(
            m.predict_with_uncertainty(row).unwrap(),
            saved.predict_with_uncertainty(row).unwrap()
        );
    }
}

#[test]
fn models_without_the_scores_of_each_bag_are_refused() {
    let refused = |m: &Ebm| {
        assert!(matches!(
            m.predict_with_uncertainty(&LOW),
            Err(Error::NoBaggedScores)
        ));
    };
    refused(&Ebm::from_json_str(&full().to_string()).unwrap());
    let change = |f: fn(&mut Json)| {
        let mut j = full();
        f(&mut j["ebm"]);
        load(&j)
    };
    refused(&change(|e| {
        e.as_object_mut().unwrap().remove("bagged_intercept");
    }));
    refused(&change(|e| e["bagged_intercept"] = json!([])));
    refused(&change(|e| e["bagged_intercept"] = json!(null)));
    refused(&change(|e| {
        e["terms"][1]
            .as_object_mut()
            .unwrap()
            .remove("bagged_scores");
    }));
    // Tables of another number of bags, or of another shape.
    refused(&change(|e| e["bagged_intercept"] = json!([1, 2, 3])));
    refused(&change(|e| {
        e["terms"][1]["bagged_scores"] = json!([[0, 3], [0, 3]])
    }));
}

#[test]
fn multiclass_models_are_refused() {
    let options = LoadOptions::new().keep_all_fields(true);
    let text = std::fs::read_to_string(common::fixture_path("multiclass.model.json")).unwrap();
    let m = Ebm::from_json_str_with(&text, &options).unwrap();
    let row = vec![Value::Missing; m.n_features()];
    assert!(matches!(
        m.predict_with_uncertainty(&row),
        Err(Error::SeveralScores(3))
    ));
}
