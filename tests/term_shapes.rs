//! Batch scoring and explanations agree with single rows for every kind of
//! term: mains, pairs and triples (which take separate loops), with one score
//! per bin or one per class, and pairs on a coarser binning level.

use ebm::{Column, Ebm, Value};
use serde_json::{Value as Json, json};

/// A score table of `shape`, nested as in interpret's JSON, with values that
/// differ from cell to cell.
fn table(shape: &[usize], seed: &mut f64) -> Json {
    match shape {
        [] => unreachable!(),
        [n] => Json::Array(
            (0..*n)
                .map(|_| {
                    *seed += 1.0;
                    json!((*seed * 0.37).sin())
                })
                .collect(),
        ),
        [n, rest @ ..] => Json::Array((0..*n).map(|_| table(rest, seed)).collect()),
    }
}

/// `x` continuous with two levels (6 bins for mains, 4 for interactions),
/// `y` continuous (5 bins), `c` nominal (5 bins). Terms: x, c, x & c,
/// x & y & c. `k` scores per bin: 1, or 3 classes.
fn model(k: usize) -> Ebm {
    let mut seed = 0.0;
    let class = |shape: &[usize]| {
        let mut s = shape.to_vec();
        if k > 1 {
            s.push(k);
        }
        s
    };
    let terms: Vec<Json> = [
        (vec!["x"], vec![6]),
        (vec!["c"], vec![5]),
        (vec!["x", "c"], vec![4, 5]),
        (vec!["x", "y", "c"], vec![4, 5, 5]),
    ]
    .into_iter()
    .map(|(features, shape)| {
        json!({"term_features": features, "scores": table(&class(&shape), &mut seed)})
    })
    .collect();
    let output = if k == 1 {
        json!({"task": "regression", "link": "identity"})
    } else {
        json!({"task": "classification", "classes": ["a", "b", "c"], "link": "mlogit"})
    };
    let j = json!({"version": "1.0", "ebm": {
        "outputs": [output],
        "intercept": vec![0.25; k],
        "features": [
            {"name": "x", "type": "continuous", "cuts": [[0.0, 1.0, 2.0], [1.0]]},
            {"name": "y", "type": "continuous", "cuts": [[-1.0, 1.0]]},
            {"name": "c", "type": "nominal", "categories": [["a", "b", "c"]]}
        ],
        "terms": terms
    }});
    Ebm::from_json_str(&j.to_string()).unwrap()
}

#[test]
fn batches_match_single_rows_for_every_term_shape() {
    // More rows than one chunk, and not a multiple of it.
    let n = 1_337;
    let xs = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, f64::NAN];
    let ys = [-2.0, -1.0, 0.0, 1.0, 5.0, f64::NAN, 0.5];
    let cs = [Some("a"), Some("b"), Some("c"), Some("zz"), None];
    let x: Vec<f64> = (0..n).map(|i| xs[i % xs.len()]).collect();
    let y: Vec<f64> = (0..n).map(|i| ys[(i * 3) % ys.len()]).collect();
    let c: Vec<Option<&str>> = (0..n).map(|i| cs[(i * 7) % cs.len()]).collect();
    let columns = [Column::Numbers(&x), Column::Numbers(&y), Column::Texts(&c)];

    for k in [1, 3] {
        let m = model(k);
        assert_eq!(m.term(2).unwrap().shape()[..2], [4, 5]);
        let scores = m.decision_function_batch(&columns).unwrap();
        let explained = m.explain_batch(&columns).unwrap();
        let width = m.n_terms() * k;
        for i in 0..n {
            let row = [
                Value::Number(x[i]),
                Value::Number(y[i]),
                c[i].map_or(Value::Missing, Value::Text),
            ];
            let expected = m.decision_function(&row).unwrap();
            assert_eq!(scores[i * k..(i + 1) * k], expected[..], "k={k} row {i}");
            let e = m.explain(&row).unwrap();
            assert_eq!(
                explained[i * width..(i + 1) * width],
                e.contributions()[..],
                "k={k} row {i}"
            );
        }
        #[cfg(feature = "parallel")]
        {
            assert_eq!(m.decision_function_batch_par(&columns).unwrap(), scores);
            assert_eq!(m.explain_batch_par(&columns).unwrap(), explained);
        }
    }
}
