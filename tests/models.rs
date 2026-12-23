//! Behaviour on small hand-written models: binning paths, special floats,
//! class label types, metadata and the errors raised for malformed JSON.
//!
//! Scores are chosen so that a row's score spells out which bins it fell in.

use ebm::{ClassLabel, Column, Ebm, Error, FeatureKind, Link, Prediction, Value};
use serde_json::{Value as Json, json};

/// A regression model with two features and one term each:
/// - `x`, continuous, cuts 1 and 2: bins missing, (<1), [1, 2), (>=2), unknown;
///   the term scores bin `i` as `i`.
/// - `c`, nominal, categories `a`, `b`/`c` (one shared bin) and `10`: bins
///   missing, a, b|c, 10, unknown; the term scores bin `i` as `10 * i`.
///
/// So a row's score is `bin(x) + 10 * bin(c)`.
fn base() -> Json {
    json!({
        "version": "1.0",
        "ebm": {
            "outputs": [{"task": "regression", "link": "identity", "link_param": "nan"}],
            "intercept": [0.0],
            "features": [
                {"name": "x", "type": "continuous", "cuts": [[1.0, 2.0]]},
                {"name": "c", "type": "nominal", "categories": [["a", ["b", "c"], "10"]]}
            ],
            "terms": [
                {"term_features": ["x"], "scores": [0.0, 1.0, 2.0, 3.0, 4.0]},
                {"term_features": ["c"], "scores": [0.0, 10.0, 20.0, 30.0, 40.0]}
            ]
        }
    })
}

fn load(model: &Json) -> Ebm {
    Ebm::from_json_str(&model.to_string()).unwrap()
}

fn score(m: &Ebm, row: &[Value<'_>]) -> f64 {
    m.decision_function(row).unwrap()[0]
}

#[test]
fn categories_listed_together_share_a_bin() {
    let m = load(&base());
    assert_eq!(score(&m, &[Value::Missing, Value::Text("a")]), 10.0);
    assert_eq!(score(&m, &[Value::Missing, Value::Text("b")]), 20.0);
    assert_eq!(score(&m, &[Value::Missing, Value::Text("c")]), 20.0);
    assert_eq!(score(&m, &[Value::Missing, Value::Text("10")]), 30.0);
    assert_eq!(score(&m, &[Value::Missing, Value::Text("zzz")]), 40.0);
}

#[test]
fn numbers_column_on_a_categorical_feature() {
    let m = load(&base());
    let x = [f64::NAN; 4];
    let c = [10.0, f64::NAN, 99.0, 10.5];
    let got = m
        .decision_function_batch(&[Column::Numbers(&x), Column::Numbers(&c)])
        .unwrap();
    // 10 -> "10", NaN -> missing, numbers that are not a category -> unknown.
    assert_eq!(got, [30.0, 0.0, 40.0, 40.0]);
    // Same bins as the single-row API.
    for (i, &v) in c.iter().enumerate() {
        assert_eq!(score(&m, &[Value::Missing, Value::Number(v)]), got[i]);
    }
}

#[test]
fn texts_column_on_a_continuous_feature() {
    let m = load(&base());
    let x = [Some("1.5"), None, Some("abc"), Some("2"), Some(" 0.5 ")];
    let c = [None; 5];
    let got = m
        .decision_function_batch(&[Column::Texts(&x), Column::Texts(&c)])
        .unwrap();
    // Parsed as numbers; missing -> missing bin; unparseable -> unknown bin.
    assert_eq!(got, [2.0, 0.0, 4.0, 3.0, 1.0]);
}

#[test]
fn batch_into_a_caller_buffer() {
    let m = load(&base());
    let x = [0.5, 1.5, 2.5];
    let c = [Some("a"), Some("b"), None];
    let mut out = [f64::NAN; 3];
    m.decision_function_batch_into(&[Column::Numbers(&x), Column::Texts(&c)], &mut out)
        .unwrap();
    assert_eq!(out, [11.0, 22.0, 3.0]);
}

#[test]
fn column_and_value_conversions() {
    let numbers: &[f64] = &[];
    let texts: &[Option<&str>] = &[Some("a")];
    let values: &[Value<'_>] = &[Value::Missing, Value::Number(1.0)];
    assert!(Column::from(numbers).is_empty());
    assert_eq!(Column::from(texts).len(), 1);
    assert!(!Column::from(values).is_empty());

    assert_eq!(Value::from(1.5), Value::Number(1.5));
    assert_eq!(Value::from(-2_i64), Value::Integer(-2));
    assert_eq!(Value::from(u64::MAX), Value::Integer(u64::MAX.into()));
    assert_eq!(Value::from("a"), Value::Text("a"));
    assert_eq!(Value::from(None::<f64>), Value::Missing);
    assert_eq!(Value::from(Some("b")), Value::Text("b"));
}

#[test]
fn metadata_getters() {
    let m = load(&base());
    assert_eq!(m.link(), Link::Identity);
    assert_eq!(m.intercept(), [0.0]);
    assert_eq!(m.n_features(), 2);
    assert_eq!(m.n_scores(), 1);
    assert_eq!(m.feature_kind(0), Some(FeatureKind::Continuous));
    assert_eq!(m.feature_kind(1), Some(FeatureKind::Nominal));
    assert_eq!(m.feature_kind(2), None);
    assert_eq!(m.feature_index("c"), Some(1));
    assert_eq!(m.feature_index("nope"), None);
    assert_eq!(m.term_names().collect::<Vec<_>>(), ["x", "c"]);
}

#[test]
fn special_floats_written_as_text() {
    let mut j = base();
    j["ebm"]["intercept"] = json!(["+inf"]);
    j["ebm"]["terms"][0]["scores"] = json!(["nan", "inf", "-inf", 3, "+inf"]);
    let m = load(&j);
    assert_eq!(m.intercept(), [f64::INFINITY]);
    // +inf intercept plus a finite score stays +inf.
    assert_eq!(
        score(&m, &[Value::Number(2.5), Value::Missing]),
        f64::INFINITY
    );
    // A NaN score gives NaN, and so does +inf intercept plus a -inf score.
    assert!(score(&m, &[Value::Missing, Value::Missing]).is_nan());
    assert!(score(&m, &[Value::Number(1.5), Value::Missing]).is_nan());

    // Integer intercepts, positive and negative, are read as floats.
    for (raw, want) in [(json!([3]), 3.0), (json!([-3]), -3.0)] {
        let mut j = base();
        j["ebm"]["intercept"] = raw;
        assert_eq!(load(&j).intercept(), [want]);
    }
}

#[test]
fn bool_and_float_class_labels() {
    let classifier = |classes: Json, intercept: f64| {
        let mut j = base();
        j["ebm"]["outputs"] =
            json!([{"task": "classification", "classes": classes, "link": "logit"}]);
        j["ebm"]["intercept"] = json!([intercept]);
        j["ebm"]["terms"] = json!([]);
        load(&j)
    };
    let row = [Value::Missing, Value::Missing];

    let m = classifier(json!([false, true]), 5.0);
    let p = m.predict(&row).unwrap();
    assert_eq!(p, Prediction::Class(&ClassLabel::Bool(true)));

    let m = classifier(json!([0.5, 2.5]), -5.0);
    let p = m.predict(&row).unwrap();
    assert_eq!(p, Prediction::Class(&ClassLabel::Float(0.5)));

    let labels = [
        ClassLabel::Bool(false),
        ClassLabel::Int(-3),
        ClassLabel::Float(2.5),
        ClassLabel::Str("cat".into()),
    ];
    let shown: Vec<String> = labels.iter().map(ToString::to_string).collect();
    assert_eq!(shown, ["false", "-3", "2.5", "cat"]);
}

#[test]
fn model_with_no_terms() {
    let mut j = base();
    j["ebm"]["intercept"] = json!([1.25]);
    j["ebm"]["terms"] = json!([]);
    let m = load(&j);
    let x = [1.0, 2.0];
    let c = [Some("a"), None];
    let cols = [Column::Numbers(&x), Column::Texts(&c)];
    assert_eq!(m.decision_function_batch(&cols).unwrap(), [1.25, 1.25]);
    assert!(m.explain_batch(&cols).unwrap().is_empty());
    let e = m.explain(&[Value::Missing, Value::Missing]).unwrap();
    assert_eq!(e.intercept(), [1.25]);
    assert_eq!(e.n_terms(), 0);
    assert!(e.contributions().is_empty());
    assert!(e.term(0).is_none());
}

#[test]
fn repeated_category_is_allowed_within_one_bin() {
    let mut j = base();
    j["ebm"]["features"][1]["categories"] = json!([["a", ["b", "b", "c"], "10"]]);
    let m = load(&j);
    assert_eq!(score(&m, &[Value::Missing, Value::Text("b")]), 20.0);
}

#[test]
fn batch_predict_proba_needs_a_classifier() {
    let m = load(&base());
    let x = [1.0];
    let c = [Some("a")];
    let err = m
        .predict_proba_batch(&[Column::Numbers(&x), Column::Texts(&c)])
        .unwrap_err();
    assert!(matches!(err, Error::NotClassifier));
    assert!(err.to_string().contains("regression model: use predict"));
}

/// Rows of models with more bin slots than the stack buffer holds are binned
/// into a heap buffer instead; the results must not change.
#[test]
fn model_with_many_features() {
    let n = 300;
    let features: Vec<Json> = (0..n)
        .map(|i| json!({"name": format!("f{i}"), "type": "continuous", "cuts": [[0.0]]}))
        .collect();
    // bins: missing, (<0), (>=0), unknown
    let terms: Vec<Json> = (0..n)
        .map(|i| json!({"term_features": [format!("f{i}")], "scores": [0.0, 1.0, 2.0, 3.0]}))
        .collect();
    let mut j = base();
    j["ebm"]["features"] = json!(features);
    j["ebm"]["terms"] = json!(terms);
    let m = load(&j);

    let mut row = vec![Value::Number(1.0); n];
    row[0] = Value::Missing;
    row[1] = Value::Number(-1.0);
    row[2] = Value::Text("abc");
    // 297 features in bin 2, plus bins 0, 1 and 3 for the first three.
    assert_eq!(score(&m, &row), 297.0 * 2.0 + 4.0);
    let e = m.explain(&row).unwrap();
    assert_eq!(e.contributions()[..3], [0.0, 1.0, 3.0]);
    assert_eq!(e.term(2), Some(&[3.0][..]));
}

#[test]
fn malformed_models_are_rejected() {
    type Edit = fn(&mut Json);
    let cases: &[(&str, Edit)] = &[
        ("unsupported JSON version '2.0'", |j| {
            j["version"] = json!("2.0")
        }),
        ("expected 1 output, found 2", |j| {
            let o = j["ebm"]["outputs"][0].clone();
            j["ebm"]["outputs"] = json!([o.clone(), o]);
        }),
        ("unsupported link function 'probit'", |j| {
            j["ebm"]["outputs"][0]["link"] = json!("probit")
        }),
        ("classification model has no classes", |j| {
            j["ebm"]["outputs"][0]["task"] = json!("classification")
        }),
        ("logit requires exactly 2 classes, found 0", |j| {
            j["ebm"]["outputs"] =
                json!([{"task": "classification", "classes": [], "link": "logit"}]);
        }),
        ("logit requires exactly 2 classes, found 1", |j| {
            j["ebm"]["outputs"] =
                json!([{"task": "classification", "classes": [0], "link": "logit"}]);
        }),
        ("integer class label is outside the int64 range", |j| {
            j["ebm"]["outputs"] =
                json!([{"task": "classification", "classes": [0, u64::MAX], "link": "logit"}]);
        }),
        ("3 classes but 1 intercept values", |j| {
            j["ebm"]["outputs"] =
                json!([{"task": "classification", "classes": [0, 1, 2], "link": "mlogit"}]);
        }),
        ("2 classes but 1 intercept values", |j| {
            j["ebm"]["outputs"] =
                json!([{"task": "classification", "classes": [0, 1], "link": "mlogit"}]);
        }),
        ("link 'mlogit' is not valid for a 1-class model", |j| {
            j["ebm"]["outputs"] =
                json!([{"task": "classification", "classes": [0], "link": "mlogit"}]);
        }),
        (
            "link 'monoclassification' is not valid for a 2-class model",
            |j| {
                j["ebm"]["outputs"] = json!([{"task": "classification", "classes": [0, 1], "link": "monoclassification"}]);
            },
        ),
        ("invalid regression model", |j| {
            j["ebm"]["outputs"][0]["link"] = json!("logit")
        }),
        ("unsupported task 'ranking'", |j| {
            j["ebm"]["outputs"][0]["task"] = json!("ranking")
        }),
        ("feature 'x': unsupported type 'text'", |j| {
            j["ebm"]["features"][0]["type"] = json!("text")
        }),
        ("feature 'x' has no cuts", |j| {
            j["ebm"]["features"][0] = json!({"name": "x", "type": "continuous"})
        }),
        ("feature 'x': cuts are not increasing", |j| {
            j["ebm"]["features"][0]["cuts"] = json!([[2.0, 1.0]])
        }),
        ("feature 'x': cuts are not increasing", |j| {
            j["ebm"]["features"][0]["cuts"] = json!([["nan"]]);
        }),
        ("duplicate feature name 'x'", |j| {
            j["ebm"]["features"][1]["name"] = json!("x");
        }),
        ("feature 'c': category 'a' is in multiple bins", |j| {
            j["ebm"]["features"][1]["categories"] = json!([["a", ["a", "b"]]]);
        }),
        ("feature 'c' has no categories", |j| {
            j["ebm"]["features"][1] = json!({"name": "c", "type": "ordinal"})
        }),
        ("feature 'x' has no binning levels", |j| {
            j["ebm"]["features"][0]["cuts"] = json!([])
        }),
        ("term with no features", |j| {
            j["ebm"]["terms"][0]["term_features"] = json!([])
        }),
        ("term 'nope' uses unknown feature 'nope'", |j| {
            j["ebm"]["terms"][0]["term_features"] = json!(["nope"])
        }),
        ("term 'x': expected 5 entries along an axis, found 2", |j| {
            j["ebm"]["terms"][0]["scores"] = json!([0.0, 1.0])
        }),
        ("term 'x': scores are nested too shallowly", |j| {
            j["ebm"]["terms"][0]["scores"] = json!(1.0)
        }),
        ("term 'x': expected a score, found true", |j| {
            j["ebm"]["terms"][0]["scores"] = json!([true, 1, 2, 3, 4])
        }),
        ("unexpected float string 'abc'", |j| {
            j["ebm"]["intercept"] = json!(["abc"])
        }),
        ("a number or one of \"nan\", \"+inf\", \"-inf\"", |j| {
            j["ebm"]["intercept"] = json!([true])
        }),
    ];
    for (want, edit) in cases {
        let mut j = base();
        edit(&mut j);
        let err = Ebm::from_json_str(&j.to_string()).unwrap_err().to_string();
        assert!(
            err.contains(want),
            "expected an error containing {want:?}, got {err:?}"
        );
    }
}

#[test]
fn huge_malformed_score_dimensions_return_errors() {
    let max_axes = (0..)
        .take_while(|&n| 5usize.checked_pow(n).is_some())
        .last()
        .unwrap();
    for axes in [max_axes as usize, max_axes as usize + 1] {
        let mut j = base();
        j["ebm"]["terms"][0]["term_features"] = json!(vec!["x"; axes]);
        j["ebm"]["terms"][0]["scores"] = json!([]);
        assert!(matches!(
            Ebm::from_json_str(&j.to_string()),
            Err(Error::Format(_))
        ));
    }
}

#[test]
fn wrong_output_length_returns_an_error_before_writing() {
    let m = load(&base());
    let columns = [
        Column::Numbers(&[0.0, 1.0]),
        Column::Texts(&[Some("a"), None]),
    ];
    let mut out = [-1.0];
    let err = m
        .decision_function_batch_into(&columns, &mut out)
        .unwrap_err();
    assert!(matches!(
        err,
        Error::OutputLength {
            expected: 2,
            got: 1
        }
    ));
    assert_eq!(out, [-1.0]);
    #[cfg(feature = "parallel")]
    {
        assert!(matches!(
            m.decision_function_batch_par_into(&columns, &mut out),
            Err(Error::OutputLength {
                expected: 2,
                got: 1
            })
        ));
        assert_eq!(out, [-1.0]);
    }

    // A single row too: an error, not a panic, and `out` is left as it was.
    let row = [Value::Number(0.0), Value::Text("a")];
    for len in [0, 2] {
        let mut out = vec![-1.0; len];
        assert!(matches!(
            m.decision_function_into(&row, &mut out),
            Err(Error::OutputLength { expected: 1, got }) if got == len
        ));
        assert!(out.iter().all(|&x| x == -1.0));
    }
    let mut out = [-1.0];
    m.decision_function_into(&row, &mut out).unwrap();
    assert_eq!(out, [score(&m, &row)]);
}

#[test]
fn continuous_text_accepts_decimal_digits_and_separators() {
    let m = load(&base());
    for (text, want) in [
        ("1_0", 3.0),
        ("１_０e-١", 2.0),
        ("𝟙_𝟘", 3.0),
        ("1__0", 4.0),
        ("1_e0", 4.0),
        ("1_", 4.0),
        ("1 \0", 2.0),
        ("1\0 ", 4.0),
    ] {
        assert_eq!(
            score(&m, &[Value::Text(text), Value::Missing]),
            want,
            "{text}"
        );
    }
}

#[test]
fn text_categories_accept_numpy_padding_in_all_scoring_paths() {
    let m = load(&base());
    let categories = [Value::Text("a\0"), Value::Text("a\0 ")];
    assert_eq!(score(&m, &[Value::Missing, categories[0]]), 10.0);
    let x = Column::Numbers(&[f64::NAN, f64::NAN]);
    assert_eq!(
        m.decision_function_batch(&[x, Column::Texts(&[Some("a\0"), Some("a\0 ")])])
            .unwrap(),
        [10.0, 40.0]
    );
    assert_eq!(
        m.decision_function_batch(&[
            x,
            Column::Codes {
                codes: &[0, 1],
                categories: &categories
            }
        ])
        .unwrap(),
        [10.0, 40.0]
    );
}

#[test]
fn fractional_category_formatting_breaks_ties_to_even() {
    let mut j = base();
    j["ebm"]["features"][1]["categories"] = json!([[
        "1000000000000000.2",
        "1000000000000000.3",
        "1000000000000000.8"
    ]]);
    let m = load(&j);
    assert_eq!(
        score(
            &m,
            &[
                Value::Missing,
                Value::Number(1_000_000_000_000_000.0 + 0.25)
            ]
        ),
        10.0
    );
    assert_eq!(
        score(
            &m,
            &[
                Value::Missing,
                Value::Number(1_000_000_000_000_000.0 + 0.75)
            ]
        ),
        30.0
    );
}

#[test]
fn unreadable_input() {
    let err = Ebm::from_json_str("{").unwrap_err();
    assert!(matches!(err, Error::Json(_)), "{err}");
    let err = Ebm::from_path("does/not/exist.json").unwrap_err();
    assert!(matches!(err, Error::Io(_)), "{err}");
    assert!(err.to_string().starts_with("failed to read model file"));
}

/// Ties go to the first class, as `np.argmax` does in interpret.
#[test]
fn ties_pick_the_first_class() {
    let classifier = |classes: Json, link: &str, intercept: Json| {
        let mut j = base();
        j["ebm"]["outputs"] = json!([{"task": "classification", "classes": classes, "link": link}]);
        j["ebm"]["intercept"] = intercept;
        j["ebm"]["terms"] = json!([]);
        load(&j)
    };
    let row = [Value::Missing, Value::Missing];

    let m = classifier(json!(["no", "yes"]), "logit", json!([0.0]));
    assert_eq!(
        m.predict(&row).unwrap(),
        Prediction::Class(&ClassLabel::Str("no".into()))
    );
    assert_eq!(m.predict_proba(&row).unwrap(), [0.5, 0.5]);

    let m = classifier(json!(["a", "b", "c"]), "mlogit", json!([1.0, 1.0, 0.0]));
    assert_eq!(
        m.predict(&row).unwrap(),
        Prediction::Class(&ClassLabel::Str("a".into()))
    );
    let m = classifier(json!(["a", "b", "c"]), "mlogit", json!([0.0, 2.0, 2.0]));
    assert_eq!(
        m.predict(&row).unwrap(),
        Prediction::Class(&ClassLabel::Str("b".into()))
    );
}

/// Huge scores give probabilities of exactly 0 and 1, never NaN.
#[test]
fn extreme_scores_give_finite_probabilities() {
    let classifier = |classes: Json, link: &str, intercept: Json| {
        let mut j = base();
        j["ebm"]["outputs"] = json!([{"task": "classification", "classes": classes, "link": link}]);
        j["ebm"]["intercept"] = intercept;
        j["ebm"]["terms"] = json!([]);
        load(&j)
    };
    let row = [Value::Missing, Value::Missing];
    for (score, want) in [
        (1000.0, [0.0, 1.0]),
        (-1000.0, [1.0, 0.0]),
        (40.0, [0.0, 1.0]),
    ] {
        let m = classifier(json!([0, 1]), "logit", json!([score]));
        let p = m.predict_proba(&row).unwrap();
        assert!(
            (p[0] - want[0]).abs() < 1e-15 && (p[1] - want[1]).abs() < 1e-15,
            "{score}: {p:?}"
        );
    }

    let m = classifier(json!([0, 1, 2]), "mlogit", json!([1000.0, 999.0, -1000.0]));
    let p = m.predict_proba(&row).unwrap();
    let e = (-1.0f64).exp();
    let want = [1.0 / (1.0 + e), e / (1.0 + e), 0.0];
    for (g, w) in p.iter().zip(want) {
        assert!((g - w).abs() < 1e-15, "{p:?}");
    }
}

#[test]
fn monoclassification_validates_scores_in_rows_and_batches() {
    let mut j = base();
    j["ebm"]["outputs"] = json!([
        {"task": "classification", "classes": ["only"], "link": "monoclassification"}
    ]);
    j["ebm"]["terms"] = json!([]);
    let row = [Value::Missing, Value::Missing];
    let columns = [Column::Numbers(&[f64::NAN; 2]), Column::Texts(&[None; 2])];
    j["ebm"]["intercept"] = json!(["-inf"]);
    let m = load(&j);
    assert_eq!(m.link(), Link::Monoclassification);
    assert_eq!(
        m.predict(&row).unwrap(),
        Prediction::Class(&ClassLabel::Str("only".into()))
    );
    assert_eq!(m.predict_proba(&row).unwrap(), [1.0]);
    assert_eq!(m.predict_proba_batch(&columns).unwrap(), [1.0, 1.0]);
    let scores = m.decision_function_batch(&columns).unwrap();
    assert_eq!(m.predict_proba_from_scores(&scores).unwrap(), [1.0, 1.0]);
    assert!(matches!(
        m.predict_proba_from_scores(&[f64::NEG_INFINITY, 0.0]),
        Err(Error::Format(_))
    ));

    j["ebm"]["intercept"] = json!(["nan"]);
    let m = load(&j);
    assert!(matches!(m.predict_proba(&row).unwrap().as_slice(), [p] if p.is_nan()));
    let probabilities = m.predict_proba_batch(&columns).unwrap();
    assert_eq!(probabilities.len(), 2);
    assert!(probabilities.iter().all(|p| p.is_nan()));

    for score in [json!(0.0), json!("+inf")] {
        j["ebm"]["intercept"] = json!([score]);
        let m = load(&j);
        assert!(matches!(m.predict_proba(&row), Err(Error::Format(_))));
        assert!(matches!(
            m.predict_proba_batch(&columns),
            Err(Error::Format(_))
        ));
    }
}

#[test]
fn two_class_mlogit_loads_and_returns_two_probabilities() {
    let mut j = base();
    j["ebm"]["outputs"] = json!([
        {"task": "classification", "classes": ["left", "right"], "link": "mlogit"}
    ]);
    j["ebm"]["intercept"] = json!([0.0, 0.0]);
    j["ebm"]["terms"] = json!([]);
    let m = load(&j);
    let row = [Value::Missing, Value::Missing];
    assert_eq!(m.predict_proba(&row).unwrap(), [0.5, 0.5]);
}

#[test]
fn multiclass_nonfinite_scores_match_interpretml() {
    let mut j = base();
    j["ebm"]["outputs"] = json!([
        {"task": "classification", "classes": [0, 1, 2], "link": "mlogit"}
    ]);
    j["ebm"]["terms"] = json!([]);
    let row = [Value::Missing, Value::Missing];
    let columns = [Column::Numbers(&[f64::NAN]), Column::Texts(&[None])];
    for (scores, want, label) in [
        (json!(["+inf", 2.0, "-inf"]), [1.0, 0.0, 0.0], 0),
        (json!([0.0, "+inf", "+inf"]), [0.0, 0.5, 0.5], 1),
        (json!(["-inf", "-inf", "-inf"]), [1.0 / 3.0; 3], 0),
        (json!([0.0, "nan", 1.0]), [f64::NAN; 3], 1),
        (json!(["+inf", "nan", "nan"]), [f64::NAN; 3], 1),
    ] {
        j["ebm"]["intercept"] = scores;
        let m = load(&j);
        assert_eq!(
            m.predict(&row).unwrap(),
            Prediction::Class(&ClassLabel::Int(label))
        );
        for probabilities in [
            m.predict_proba(&row).unwrap(),
            m.predict_proba_batch(&columns).unwrap(),
        ] {
            assert_eq!(probabilities.len(), want.len());
            for (p, expected) in probabilities.into_iter().zip(want) {
                assert!(if expected.is_nan() {
                    p.is_nan()
                } else {
                    p == expected
                });
            }
        }
    }
}

/// Numbers match numeric categories spelled the way interpret writes them.
#[test]
fn numbers_match_categories_as_interpret_spells_them() {
    let mut j = base();
    j["ebm"]["features"][1]["categories"] =
        json!([["inf", "1e+16", "2", "1.50", "10000000000000000", "-0"]]);
    j["ebm"]["terms"][1]["scores"] = json!([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]);
    let m = load(&j);
    let c = |x: f64| score(&m, &[Value::Missing, Value::Number(x)]);
    assert_eq!(c(f64::INFINITY), 10.0);
    assert_eq!(c(1e16), 20.0);
    assert_eq!(c(2.0), 30.0);
    // "1.50", "10000000000000000" and "-0" are not how interpret spells any number.
    assert_eq!(c(1.5), 70.0);
    assert_eq!(c(-0.0), 70.0);
    assert_eq!(c(f64::NEG_INFINITY), 70.0);
    assert_eq!(c(f64::NAN), 0.0);
}

/// Integers match categories by their exact digits, so codes of 10^16 and more
/// (spelled differently as floats) still find their category.
#[test]
fn integers_match_categories_by_their_digits() {
    let big = "10000000000000001";
    let huge = "18446744073709551615"; // u64::MAX
    let mut j = base();
    j["ebm"]["features"][1]["categories"] = json!([["7", big, huge, "-5", "1e+16"]]);
    j["ebm"]["terms"][1]["scores"] = json!([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
    let m = load(&j);
    let c = |v: Value<'_>| score(&m, &[Value::Missing, v]);
    assert_eq!(c(Value::Integer(7)), 10.0);
    assert_eq!(c(Value::Integer(10_000_000_000_000_001)), 20.0);
    assert_eq!(c(Value::from(u64::MAX)), 30.0);
    assert_eq!(c(Value::Integer(-5)), 40.0);
    // 10^16 as an integer is "10000000000000000", not the float spelling "1e+16".
    assert_eq!(c(Value::Integer(10_000_000_000_000_000)), 60.0);
    assert_eq!(c(Value::Number(1e16)), 50.0);
    // As a float, 10000000000000001 rounds to 1e16, spelled "1e+16".
    assert_eq!(c(Value::Number(10_000_000_000_000_001_f64)), 50.0);
    assert_eq!(c(Value::Integer(i128::MAX)), 60.0);

    // The same through every batch path.
    let ints: [i64; 5] = [7, 10_000_000_000_000_001, -5, 10_000_000_000_000_000, 0];
    let mask = [false, false, false, false, true];
    let x = [f64::NAN; 5];
    let want = [10.0, 20.0, 40.0, 60.0, 0.0];
    let ints_col = Column::Integers {
        values: &ints,
        missing: Some(&mask),
    };
    assert_eq!(
        m.decision_function_batch(&[Column::Numbers(&x), ints_col])
            .unwrap(),
        want
    );
    #[cfg(feature = "parallel")]
    assert_eq!(
        m.decision_function_batch_par(&[Column::Numbers(&x), ints_col])
            .unwrap(),
        want
    );
    let values: Vec<Value<'_>> = ints
        .iter()
        .zip(mask)
        .map(|(&n, m)| if m { Value::Missing } else { Value::from(n) })
        .collect();
    assert_eq!(
        m.decision_function_batch(&[Column::Numbers(&x), Column::Values(&values)])
            .unwrap(),
        want
    );
    let codes = [0, 1, 2, 3, -1];
    let categories = &values[..4];
    let codes_col = Column::Codes {
        codes: &codes,
        categories,
    };
    assert_eq!(
        m.decision_function_batch(&[Column::Numbers(&x), codes_col])
            .unwrap(),
        want
    );
}

#[test]
fn integers_on_a_continuous_feature() {
    let m = load(&base());
    let x: [i64; 5] = [0, 1, 2, 3, i64::MIN];
    let c = [None; 5];
    // bins: (<1), [1, 2), (>=2), (>=2), (<1)
    let want = [1.0, 2.0, 3.0, 3.0, 1.0];
    let got = m
        .decision_function_batch(&[Column::from(&x[..]), Column::Texts(&c)])
        .unwrap();
    assert_eq!(got, want);
    for (i, &n) in x.iter().enumerate() {
        assert_eq!(score(&m, &[Value::from(n), Value::Missing]), want[i]);
    }
    let missing = [true, false, false, false, false];
    let col = Column::Integers {
        values: &x,
        missing: Some(&missing),
    };
    let got = m
        .decision_function_batch(&[col, Column::Texts(&c)])
        .unwrap();
    assert_eq!(got, [0.0, 2.0, 3.0, 3.0, 1.0]);
}

/// Missing flags line up with their rows past the first chunk of a batch.
#[test]
fn integer_missing_flags_across_chunks() {
    let m = load(&base());
    let n = 2000;
    let x: Vec<i64> = (0..n).map(|i| (i % 4) as i64).collect();
    let c: Vec<i64> = (0..n).map(|i| if i % 3 == 0 { 10 } else { 5 }).collect();
    let missing_x: Vec<bool> = (0..n).map(|i| i % 7 == 0).collect();
    let missing_c: Vec<bool> = (0..n).map(|i| i % 5 == 0).collect();
    let want: Vec<f64> = (0..n)
        .map(|i| {
            let bx = if missing_x[i] { 0 } else { [1, 2, 3, 3][i % 4] };
            let bc = if missing_c[i] {
                0
            } else if i % 3 == 0 {
                3
            } else {
                4
            };
            (bx + 10 * bc) as f64
        })
        .collect();
    let cols = [
        Column::Integers {
            values: &x,
            missing: Some(&missing_x),
        },
        Column::Integers {
            values: &c,
            missing: Some(&missing_c),
        },
    ];
    assert_eq!(m.decision_function_batch(&cols).unwrap(), want);
    #[cfg(feature = "parallel")]
    assert_eq!(m.decision_function_batch_par(&cols).unwrap(), want);
}

#[test]
fn integer_mask_of_the_wrong_length() {
    let m = load(&base());
    let x = [1_i64, 2];
    let c = [None, None];
    let col = Column::Integers {
        values: &x,
        missing: Some(&[false]),
    };
    let err = m
        .decision_function_batch(&[col, Column::Texts(&c)])
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::MaskLength {
                column: 0,
                values: 2,
                mask: 1
            }
        ),
        "{err}"
    );
    assert_eq!(
        err.to_string(),
        "column 0 has 2 values but a missing mask of length 1"
    );
}

#[test]
fn missing_columns_are_rows_of_missing_values() {
    let mut j = base();
    let m = load(&j);
    assert!(m.features().all(|f| f.is_used()));
    let x = [0.5, 2.5];
    let columns = [Column::Numbers(&x), Column::Missing(2)];
    assert_eq!(m.decision_function_batch(&columns).unwrap(), [1.0, 3.0]);
    let binned = m.bin_columns(&columns).unwrap();
    assert_eq!(m.decision_function_binned(&binned).unwrap(), [1.0, 3.0]);
    assert!(matches!(
        m.decision_function_batch(&[Column::Numbers(&x), Column::Missing(3)]),
        Err(Error::ColumnLength { column: 1, .. })
    ));

    // Without its term, `c` changes nothing.
    j["ebm"]["terms"].as_array_mut().unwrap().pop();
    let m = load(&j);
    let used: Vec<bool> = m.features().map(|f| f.is_used()).collect();
    assert_eq!(used, [true, false]);
    assert!(!m.feature(1).unwrap().is_used());
    let c = [Some("a"), Some("b")];
    assert_eq!(
        m.decision_function_batch(&columns).unwrap(),
        m.decision_function_batch(&[Column::Numbers(&x), Column::Texts(&c)])
            .unwrap()
    );
}

/// Without features, `Column::Missing` gives the number of rows.
#[test]
fn models_without_features_score_rows() {
    let model = |outputs: &str, intercept: &str| {
        Ebm::from_json_str(&format!(
            r#"{{"version": "1.0", "ebm": {{"outputs": [{outputs}], "intercept": {intercept},
                "features": [], "terms": []}}}}"#
        ))
        .unwrap()
    };
    let m = model(r#"{"task": "regression", "link": "identity"}"#, "[2.0]");
    let n = 100_000;
    let rows = [Column::Missing(n)];
    assert_eq!(m.decision_function_batch(&rows).unwrap(), vec![2.0; n]);
    #[cfg(feature = "parallel")]
    assert_eq!(m.decision_function_batch_par(&rows).unwrap(), vec![2.0; n]);
    assert_eq!(
        m.predict_batch(&rows).unwrap(),
        vec![Prediction::Value(2.0); n]
    );
    assert_eq!(m.explain_batch(&rows).unwrap(), Vec::<f64>::new());
    let binned = m.bin_columns(&rows).unwrap();
    assert_eq!(binned.n_rows(), n);
    assert_eq!(m.decision_function_binned(&binned).unwrap(), vec![2.0; n]);

    // No columns are still no rows, and nothing else is taken.
    assert_eq!(m.decision_function_batch(&[]).unwrap(), Vec::<f64>::new());
    for bad in [
        &[Column::Numbers(&[1.0])][..],
        &[Column::Missing(1), Column::Missing(1)],
    ] {
        assert!(matches!(
            m.decision_function_batch(bad),
            Err(Error::RowLength { expected: 0, .. })
        ));
    }

    let m = model(
        r#"{"task": "classification", "link": "logit", "classes": ["no", "yes"]}"#,
        "[0.0]",
    );
    assert_eq!(m.predict_proba_batch(&rows[..]).unwrap(), vec![0.5; 2 * n]);
}
