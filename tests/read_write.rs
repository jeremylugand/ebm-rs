//! Read access to features, binning and terms, in-place edits, and writing
//! models back to JSON.

use std::path::PathBuf;

use ebm::{BinLayout, BinningRef, Column, Ebm, Error, LoadOptions, Value, WriteOptions};
use serde_json::{Value as Json, json};

const FIXTURES: [&str; 5] = [
    "binary",
    "breast_cancer",
    "multiclass",
    "poisson",
    "regression",
];

fn fixture_text(name: &str) -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    std::fs::read_to_string(dir.join(format!("{name}.model.json"))).unwrap()
}

fn fixture_rows(name: &str) -> Vec<Vec<Json>> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let text = std::fs::read_to_string(dir.join(format!("{name}.cases.json"))).unwrap();
    let raw: Json = serde_json::from_str(&text).unwrap();
    raw["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().clone())
        .collect()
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

fn bits(xs: &[f64]) -> Vec<u64> {
    xs.iter().map(|x| x.to_bits()).collect()
}

/// Same structure and bit-identical tables, intercept and cuts.
fn assert_same_model(a: &Ebm, b: &Ebm) {
    assert_eq!(a.task(), b.task());
    assert_eq!(a.link(), b.link());
    assert_eq!(bits(a.intercept()), bits(b.intercept()));
    assert_eq!(a.n_features(), b.n_features());
    for (fa, fb) in a.features().zip(b.features()) {
        assert_eq!(
            (fa.name(), fa.kind(), fa.n_levels()),
            (fb.name(), fb.kind(), fb.n_levels())
        );
        for level in 0..fa.n_levels() {
            let (la, lb) = (fa.binning(level).unwrap(), fb.binning(level).unwrap());
            match (la.layout(), lb.layout()) {
                (BinLayout::Continuous { cuts: ca }, BinLayout::Continuous { cuts: cb }) => {
                    assert_eq!(bits(ca), bits(cb))
                }
                (ca, cb) => assert_eq!(ca, cb),
            }
        }
    }
    assert_eq!(a.n_terms(), b.n_terms());
    for (ta, tb) in a.terms().zip(b.terms()) {
        assert_eq!(ta.name(), tb.name());
        assert_eq!(ta.features(), tb.features());
        assert_eq!(ta.shape(), tb.shape());
        assert_eq!(bits(ta.scores()), bits(tb.scores()), "term {}", ta.name());
    }
}

#[test]
fn every_fixture_round_trips_bit_for_bit() {
    for name in FIXTURES {
        for options in [LoadOptions::new(), LoadOptions::new().keep_all_fields(true)] {
            let model = Ebm::from_json_str_with(&fixture_text(name), &options).unwrap();
            let written = model.to_json_string().unwrap();
            let back = Ebm::from_json_str_with(&written, &options).unwrap();
            assert_same_model(&model, &back);
            for input in fixture_rows(name) {
                let row: Vec<Value> = input.iter().map(to_value).collect();
                let (a, b) = (
                    model.decision_function(&row).unwrap(),
                    back.decision_function(&row).unwrap(),
                );
                assert_eq!(bits(&a), bits(&b), "{name}: {input:?}");
            }
            // Writing is stable: a second round trip gives the same text.
            assert_eq!(back.to_json_string().unwrap(), written, "{name}");
        }
    }
}

#[test]
fn keeping_all_fields_preserves_unread_ones() {
    for name in FIXTURES {
        let text = fixture_text(name);
        let original: Json = serde_json::from_str(&text).unwrap();
        let model =
            Ebm::from_json_str_with(&text, &LoadOptions::new().keep_all_fields(true)).unwrap();
        let written: Json = serde_json::from_str(&model.to_json_string().unwrap()).unwrap();
        // Same keys at every level the model writes.
        let keys = |v: &Json| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&written), keys(&original), "{name}");
        assert_eq!(keys(&written["ebm"]), keys(&original["ebm"]), "{name}");
        assert_eq!(
            written["ebm"]["outputs"], original["ebm"]["outputs"],
            "{name}"
        );
        for key in ["features", "terms"] {
            for (w, o) in written["ebm"][key]
                .as_array()
                .unwrap()
                .iter()
                .zip(original["ebm"][key].as_array().unwrap())
            {
                assert_eq!(keys(w), keys(o), "{name} {key}");
            }
        }
    }
}

/// Two features, one main-effect term each and one pair term, with the
/// fields scoring doesn't need.
fn full_model() -> Json {
    json!({
        "version": "1.0",
        "ebm": {
            "outputs": [{"task": "regression", "link": "log", "link_param": "nan"}],
            "intercept": [-2.5],
            "bagged_intercept": [-2.4, -2.6],
            "implementation": "python",
            "features": [
                {"name": "x", "type": "continuous", "cuts": [[1.0, 2.0], [1.5]], "min": 0.0, "max": 3.0},
                {"name": "c", "type": "nominal", "categories": [["a", ["b", "c"], "10"]],
                 "histogram_weights": [1, 2, 3, 4, 0]}
            ],
            "terms": [
                {"term_features": ["x"], "scores": [0.0, 0.1, 0.2, 0.3, 0.0],
                 "standard_deviations": [0.0, 0.01, 0.02, 0.03, 0.0],
                 "bagged_scores": [[0.0, 0.1, 0.2, 0.3, 0.0], [0.0, 0.1, 0.2, 0.3, 0.0]],
                 "bin_weights": [1, 2, 3, 4, 0]},
                {"term_features": ["c"], "scores": [0.0, -0.5, 0.5, 1.0, 0.0],
                 "standard_deviations": [0.0, 0.1, 0.1, 0.1, 0.0]},
                {"term_features": ["x", "c"],
                 "scores": [[0, 0, 0, 0, 0], [0, 1, 2, 3, 0], [0, 4, 5, 6, 0], [0, 0, 0, 0, 0]]}
            ]
        }
    })
}

#[test]
fn features_binning_and_terms_are_readable() {
    let m = Ebm::from_json_str(&full_model().to_string()).unwrap();
    let x = m.feature(0).unwrap();
    assert_eq!((x.index(), x.name(), x.n_levels()), (0, "x", 2));
    let main = x.binning(0).unwrap();
    assert_eq!(main.layout(), BinLayout::Continuous { cuts: &[1.0, 2.0] });
    assert_eq!((main.n_bins(), main.unknown_bin()), (5, 4));
    assert_eq!(main.bin(Value::Missing), BinningRef::MISSING_BIN);
    assert_eq!(main.bin(Value::Number(2.0)), 3);
    assert_eq!(main.bin(Value::Text("abc")), 4);
    assert_eq!(
        x.binning(1).unwrap().layout(),
        BinLayout::Continuous { cuts: &[1.5] }
    );
    assert!(x.binning(2).is_none());

    let c = m.feature(1).unwrap();
    assert_eq!((c.index(), c.name()), (1, "c"));
    assert!(m.features().enumerate().all(|(i, f)| f.index() == i));
    assert_eq!(
        c.binning(0).unwrap().layout(),
        BinLayout::Categorical {
            categories: vec![vec!["a"], vec!["b", "c"], vec!["10"]]
        }
    );
    assert!(m.feature(2).is_none());
    assert_eq!(m.features().len(), 2);

    assert_eq!(m.n_terms(), 3);
    let pair = m.term(2).unwrap();
    assert_eq!(pair.name(), "x & c");
    assert_eq!(pair.features(), [0, 1]);
    // A pair term reads x's second, coarser binning level.
    assert_eq!(pair.binning_levels(), [1, 0]);
    assert_eq!(pair.shape(), [4, 5]);
    assert_eq!(pair.scores()[5 + 2], 2.0);
    // Standard deviations are only read when asked for.
    assert!(m.term(0).unwrap().standard_deviations().is_none());
    assert!(m.term(3).is_none());
}

#[test]
fn multiclass_terms_have_a_class_axis() {
    let m = Ebm::from_json_str(&fixture_text("multiclass")).unwrap();
    let t = m.term(0).unwrap();
    let bins = m
        .feature(t.features()[0])
        .unwrap()
        .binning(0)
        .unwrap()
        .n_bins();
    assert_eq!(t.shape(), [bins, m.n_scores()]);
    assert_eq!(t.scores().len(), bins * m.n_scores());
}

#[test]
fn standard_deviations_with_keep_all_fields() {
    let options = LoadOptions::new().keep_all_fields(true);
    let m = Ebm::from_json_str_with(&full_model().to_string(), &options).unwrap();
    assert_eq!(
        m.term(0).unwrap().standard_deviations(),
        Some(&[0.0, 0.01, 0.02, 0.03, 0.0][..])
    );
    assert!(m.term(2).unwrap().standard_deviations().is_none());
}

#[test]
fn edits_are_written_and_stale_fields_dropped() {
    let options = LoadOptions::new().keep_all_fields(true);
    let mut m = Ebm::from_json_str_with(&full_model().to_string(), &options).unwrap();
    let row = [Value::Number(1.2), Value::Text("b")];
    let before = m.decision_function(&row).unwrap()[0];

    m.term_scores_mut(0).unwrap()[2] += 1.0; // bin of 1.2
    m.intercept_mut()[0] -= 0.25;
    assert!(m.term_scores_mut(9).is_none());
    let after = m.decision_function(&row).unwrap()[0];
    assert!((after - (before + 0.75)).abs() < 1e-12);

    let written: Json = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
    let ebm = &written["ebm"];
    assert_eq!(ebm["intercept"], json!([-2.75]));
    // Stale bags are rewritten to match the edit, keeping their number.
    assert_eq!(ebm["bagged_intercept"], json!([-2.75, -2.75]));
    assert_eq!(ebm["implementation"], json!("python"));
    let edited = &ebm["terms"][0];
    let new_scores = json!([0.0, 0.1, 1.2, 0.3, 0.0]);
    assert_eq!(edited["scores"], new_scores);
    assert_eq!(edited["bagged_scores"], json!([new_scores, new_scores]));
    assert_eq!(
        edited["standard_deviations"],
        json!([0.0, 0.0, 0.0, 0.0, 0.0])
    );
    assert_eq!(edited["bin_weights"], json!([1, 2, 3, 4, 0]));
    // Untouched terms keep everything.
    assert_eq!(
        ebm["terms"][1]["standard_deviations"],
        json!([0.0, 0.1, 0.1, 0.1, 0.0])
    );
    // A field the file didn't have isn't invented.
    assert!(ebm["terms"][1].get("bagged_scores").is_none());
    assert_eq!(
        ebm["features"][1]["histogram_weights"],
        json!([1, 2, 3, 4, 0])
    );
    assert_eq!(ebm["outputs"][0]["link_param"], json!("nan"));

    let back = Ebm::from_json_str(&written.to_string()).unwrap();
    assert_eq!(
        back.decision_function(&row).unwrap()[0].to_bits(),
        after.to_bits()
    );
}

#[test]
fn default_load_writes_only_what_scoring_needs() {
    let m = Ebm::from_json_str(&full_model().to_string()).unwrap();
    let written: Json = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
    assert!(written["ebm"].get("bagged_intercept").is_none());
    assert!(
        written["ebm"]["terms"][0]
            .get("standard_deviations")
            .is_none()
    );
    assert_eq!(
        written["ebm"]["features"][1]["categories"],
        json!([["a", ["b", "c"], "10"]])
    );
}

#[test]
fn special_floats_are_written_as_interpret_does() {
    let mut j = full_model();
    j["ebm"]["terms"][0]["scores"] = json!(["nan", "+inf", "-inf", -0.0, 1e-300]);
    let m = Ebm::from_json_str(&j.to_string()).unwrap();
    let written: Json = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
    assert_eq!(
        written["ebm"]["terms"][0]["scores"],
        json!(["nan", "+inf", "-inf", -0.0, 1e-300])
    );
}

#[test]
fn file_round_trip() {
    let m = Ebm::from_json_str(&fixture_text("binary")).unwrap();
    let path = std::env::temp_dir().join(format!("ebm-rs-write-{}.json", std::process::id()));
    m.to_path(&path).unwrap();
    let back = Ebm::from_path(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_same_model(&m, &back);
}

#[test]
fn bin_column_matches_single_values() {
    // Several chunks on the calling thread, then enough rows for the
    // parallel path; neither a multiple of the chunk size.
    for n in [1_300, 70_001] {
        check_bin_column(n);
    }
}

fn check_bin_column(n: usize) {
    let m = Ebm::from_json_str(&full_model().to_string()).unwrap();
    let x = m.feature(0).unwrap().binning(0).unwrap();
    let c = m.feature(1).unwrap().binning(0).unwrap();

    let xs: Vec<f64> = (0..n)
        .map(|i| {
            if i % 7 == 0 {
                f64::NAN
            } else {
                (i % 40) as f64 / 10.0
            }
        })
        .collect();
    let labels = [Some("a"), Some("b"), Some("c"), Some("10"), Some("z"), None];
    let texts: Vec<Option<&str>> = (0..n).map(|i| labels[i % labels.len()]).collect();
    let ints: Vec<i64> = (0..n as i64).map(|i| i % 12).collect();
    let missing: Vec<bool> = (0..n).map(|i| i % 5 == 0).collect();
    let codes: Vec<i32> = (0..n as i32).map(|i| i % 6 - 1).collect();
    let cats = [
        Value::Text("a"),
        Value::Text("c"),
        Value::Integer(10),
        Value::Text("q"),
        Value::Number(10.0),
    ];

    let mut u8s = vec![0u8; n];
    let mut u16s = vec![0u16; n];
    let mut u32s = vec![0u32; n];

    x.bin_column(Column::Numbers(&xs), &mut u8s).unwrap();
    assert!(
        u8s.iter()
            .zip(&xs)
            .all(|(&b, &v)| b as usize == x.bin(Value::Number(v)))
    );

    c.bin_column(Column::Texts(&texts), &mut u16s).unwrap();
    assert!(
        u16s.iter()
            .zip(&texts)
            .all(|(&b, &v)| b as usize == c.bin(v.into()))
    );

    let col = Column::Integers {
        values: &ints,
        missing: Some(&missing),
    };
    c.bin_column(col, &mut u32s).unwrap();
    for i in 0..n {
        let v = if missing[i] {
            Value::Missing
        } else {
            Value::Integer(ints[i].into())
        };
        assert_eq!(u32s[i] as usize, c.bin(v), "row {i}");
    }

    c.bin_column(
        Column::Codes {
            codes: &codes,
            categories: &cats,
        },
        &mut u8s,
    )
    .unwrap();
    for i in 0..n {
        let want = if codes[i] < 0 {
            0
        } else {
            c.bin(cats[codes[i] as usize])
        };
        assert_eq!(u8s[i] as usize, want, "row {i}");
    }
}

#[test]
fn bin_column_checks_its_inputs() {
    let mut j = full_model();
    let many: Vec<f64> = (0..300).map(f64::from).collect();
    j["ebm"]["features"][0]["cuts"] = json!([many, [1.5]]);
    j["ebm"]["terms"][0]["scores"] = json!(vec![0.0; 303]);
    j["ebm"]["terms"][0]
        .as_object_mut()
        .unwrap()
        .remove("standard_deviations");
    j["ebm"]["terms"][0]
        .as_object_mut()
        .unwrap()
        .remove("bagged_scores");
    j["ebm"]["terms"][0]
        .as_object_mut()
        .unwrap()
        .remove("bin_weights");
    let m = Ebm::from_json_str(&j.to_string()).unwrap();
    let x = m.feature(0).unwrap().binning(0).unwrap();
    let xs = [1.0, 2.0];

    let mut small = [0u8; 2];
    assert!(matches!(
        x.bin_column(Column::Numbers(&xs), &mut small),
        Err(Error::BinIndexTooSmall {
            n_bins: 303,
            max_bins: 256
        })
    ));
    let mut wide = [0u16; 2];
    x.bin_column(Column::Numbers(&xs), &mut wide).unwrap();
    // Cuts 0, 1, 2, ...: 1.0 is past two cuts, so in bin 3.
    assert_eq!(wide, [3, 4]);

    let mut short = [0u16; 1];
    assert!(matches!(
        x.bin_column(Column::Numbers(&xs), &mut short),
        Err(Error::OutputLength { .. })
    ));
    let col = Column::Integers {
        values: &[1, 2],
        missing: Some(&[false]),
    };
    assert!(matches!(
        x.bin_column(col, &mut wide),
        Err(Error::MaskLength { .. })
    ));
}

#[test]
fn u8_bins_fit_exactly_256_bins() {
    // `cuts` cut points make `cuts + 3` bins: missing, the intervals, unknown.
    for (cuts, fits) in [(253u32, true), (254, false)] {
        let mut j = full_model();
        let cut_points: Vec<f64> = (0..cuts).map(f64::from).collect();
        j["ebm"]["features"][0]["cuts"] = json!([cut_points]);
        j["ebm"]["terms"][0] =
            json!({"term_features": ["x"], "scores": vec![0.0; cuts as usize + 3]});
        j["ebm"]["terms"].as_array_mut().unwrap().truncate(2);
        let m = Ebm::from_json_str(&j.to_string()).unwrap();
        let x = m.feature(0).unwrap().binning(0).unwrap();

        let mut out = [0u8; 2];
        let result = x.bin_column(Column::Texts(&[Some("unknown"), None]), &mut out);
        if fits {
            result.unwrap();
            assert_eq!(out, [255, 0]);
        } else {
            assert!(matches!(
                result,
                Err(Error::BinIndexTooSmall {
                    n_bins: 257,
                    max_bins: 256
                })
            ));
        }
    }
}

#[test]
fn loaders_with_options_read_files_and_readers() {
    let options = LoadOptions::new().keep_all_fields(true);
    let text = full_model().to_string();
    let path = std::env::temp_dir().join(format!("ebm-rs-load-with-{}.json", std::process::id()));
    std::fs::write(&path, &text).unwrap();
    let from_path = Ebm::from_path_with(&path, &options).unwrap();
    std::fs::remove_file(&path).unwrap();
    let from_reader = Ebm::from_reader_with(text.as_bytes(), &options).unwrap();
    for m in [&from_path, &from_reader] {
        assert!(m.term(0).unwrap().standard_deviations().is_some());
        assert_eq!(
            m.to_json_string().unwrap(),
            from_path.to_json_string().unwrap()
        );
    }
}

#[test]
fn edits_without_bags_add_no_bags() {
    // A file with neither bags nor standard deviations, and no link_param.
    let mut j = full_model();
    j["ebm"]["outputs"][0] = json!({"task": "regression", "link": "identity"});
    let ebm = j["ebm"].as_object_mut().unwrap();
    ebm.remove("bagged_intercept");
    for term in ebm["terms"].as_array_mut().unwrap() {
        let term = term.as_object_mut().unwrap();
        term.remove("bagged_scores");
        term.remove("standard_deviations");
    }
    let options = LoadOptions::new().keep_all_fields(true);
    let mut m = Ebm::from_json_str_with(&j.to_string(), &options).unwrap();
    m.term_scores_mut(0).unwrap()[1] = 2.0;
    m.intercept_mut()[0] = 1.0;

    let written: Json = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
    let ebm = &written["ebm"];
    assert!(ebm["outputs"][0].get("link_param").is_none());
    assert!(ebm.get("bagged_intercept").is_none());
    assert!(ebm["terms"][0].get("bagged_scores").is_none());
    assert!(ebm["terms"][0].get("standard_deviations").is_none());
    assert_eq!(ebm["terms"][0]["scores"], json!([0.0, 2.0, 0.2, 0.3, 0.0]));
    assert_eq!(ebm["intercept"], json!([1.0]));
}

#[test]
fn edited_multiclass_intercept_rewrites_every_bag() {
    let options = LoadOptions::new().keep_all_fields(true);
    let mut m = Ebm::from_json_str_with(&fixture_text("multiclass"), &options).unwrap();
    let n_scores = m.intercept_mut().len();
    assert!(n_scores > 1);
    m.intercept_mut().fill(0.5);
    let written: Json = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
    let bags = written["ebm"]["bagged_intercept"].as_array().unwrap();
    assert!(!bags.is_empty());
    for bag in bags {
        assert_eq!(bag, &json!(vec![0.5; n_scores]));
    }
}

#[test]
fn class_labels_keep_their_type() {
    for classes in [
        json!([false, true]),
        json!([0.5, 1.5]),
        json!([0, 1]),
        json!(["no", "yes"]),
    ] {
        let mut j = full_model();
        j["ebm"]["outputs"][0] =
            json!({"task": "classification", "classes": classes, "link": "logit"});
        let m = Ebm::from_json_str(&j.to_string()).unwrap();
        let written: Json = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
        assert_eq!(written["ebm"]["outputs"][0]["classes"], classes);
    }
}

#[test]
fn bin_weights_with_keep_all_fields() {
    let options = LoadOptions::new().keep_all_fields(true);
    let mut m = Ebm::from_json_str_with(&full_model().to_string(), &options).unwrap();
    let weights = [1.0, 2.0, 3.0, 4.0, 0.0];
    assert_eq!(m.term(0).unwrap().bin_weights(), Some(&weights[..]));
    assert!(m.term(1).unwrap().bin_weights().is_none());
    // Training weights don't depend on the scores: edits keep them.
    m.term_scores_mut(0).unwrap()[1] = 9.0;
    assert_eq!(m.term(0).unwrap().bin_weights(), Some(&weights[..]));

    // Not kept by default, ignored when malformed.
    let default = Ebm::from_json_str(&full_model().to_string()).unwrap();
    assert!(default.term(0).unwrap().bin_weights().is_none());
    let mut j = full_model();
    j["ebm"]["terms"][0]["bin_weights"] = json!([1, 2, 3]);
    let m = Ebm::from_json_str_with(&j.to_string(), &options).unwrap();
    assert!(m.term(0).unwrap().bin_weights().is_none());
}

#[test]
fn multiclass_bin_weights_have_no_class_axis() {
    let options = LoadOptions::new().keep_all_fields(true);
    let text = fixture_text("multiclass");
    let m = Ebm::from_json_str(&text).unwrap();
    let shape = m.term(0).unwrap().shape().to_vec();
    assert!(m.n_scores() > 1 && shape.len() == 2);
    let weights: Vec<f64> = (0..shape[0]).map(|i| i as f64).collect();
    let mut j: Json = serde_json::from_str(&text).unwrap();
    j["ebm"]["terms"][0]["bin_weights"] = json!(weights);
    let m = Ebm::from_json_str_with(&j.to_string(), &options).unwrap();
    assert_eq!(m.term(0).unwrap().bin_weights(), Some(weights.as_slice()));
    // Written back unchanged.
    let written: Json = serde_json::from_str(&m.to_json_string().unwrap()).unwrap();
    assert_eq!(written["ebm"]["terms"][0]["bin_weights"], json!(weights));
}

/// A new, empty directory for one test.
fn test_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ebm-rs-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn writing_replaces_a_file_and_leaves_nothing_else() {
    let dir = test_dir("replace");
    let path = dir.join("model.json");
    std::fs::write(&path, "x".repeat(10_000_000)).unwrap();
    let m = Ebm::from_json_str(&fixture_text("binary")).unwrap();
    m.to_path(&path).unwrap();
    assert_same_model(&m, &Ebm::from_path(&path).unwrap());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    // A path that can't be written is an I/O error.
    let missing = dir.join("missing").join("model.json");
    assert!(matches!(m.to_path(missing), Err(Error::Io(_))));
    assert!(matches!(m.to_path(&dir), Err(Error::Io(_))));
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
#[test]
fn writing_keeps_links_and_permissions() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let dir = test_dir("links");
    let (path, link) = (dir.join("model.json"), dir.join("link.json"));
    std::fs::write(&path, "old").unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    symlink("model.json", &link).unwrap();
    let m = Ebm::from_json_str(&fixture_text("binary")).unwrap();
    m.to_path(&link).unwrap();
    assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
    assert_same_model(&m, &Ebm::from_path(&path).unwrap());
    let mode = std::fs::metadata(&path).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o640);
    // A read-only file stays as it is.
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o440)).unwrap();
    let writable = std::fs::File::options().write(true).open(&path).is_ok(); // as root
    assert_eq!(m.to_path(&path).is_ok(), writable);
    // A folder where files can't be created: written over directly.
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o550)).unwrap();
    let written = m.to_path(&path);
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o750)).unwrap();
    written.unwrap();
    assert_same_model(&m, &Ebm::from_path(&path).unwrap());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    // Not a regular file: written to directly.
    m.to_path("/dev/null").unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_failing_writer_is_an_io_error() {
    struct Full;
    impl std::io::Write for Full {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::StorageFull.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let m = Ebm::from_json_str(&fixture_text("multiclass")).unwrap();
    let err = m.to_writer(Full).unwrap_err();
    assert!(matches!(&err, Error::Io(e) if e.kind() == std::io::ErrorKind::StorageFull));
}

#[test]
fn a_model_can_be_written_without_the_fields_scoring_ignores() {
    let load_all = LoadOptions::new().keep_all_fields(true);
    let only_scoring = WriteOptions::new().keep_all_fields(false);
    for name in FIXTURES {
        let text = fixture_text(name);
        let mut full = Ebm::from_json_str_with(&text, &load_all).unwrap();
        let mut lean = Ebm::from_json_str(&text).unwrap();
        // As if the other fields had never been read, edits included.
        for _ in 0..2 {
            let written = full.to_json_string_with(&only_scoring).unwrap();
            assert_eq!(written, lean.to_json_string().unwrap(), "{name}");
            assert!(!written.contains("bagged"), "{name}");
            let mut bytes = Vec::new();
            full.to_writer_with(&mut bytes, &only_scoring).unwrap();
            assert_eq!(bytes, written.as_bytes());
            for model in [&mut full, &mut lean] {
                model.term_scores_mut(0).unwrap()[1] += 1.0;
                model.intercept_mut()[0] += 1.0;
            }
        }
    }

    let model = Ebm::from_json_str_with(&full_model().to_string(), &load_all).unwrap();
    let path = std::env::temp_dir().join(format!("ebm-rs-lean-{}.json", std::process::id()));
    model.to_path_with(&path, &only_scoring).unwrap();
    let written = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(written, model.to_json_string_with(&only_scoring).unwrap());
    // By default, everything is written.
    let default = model.to_json_string_with(&WriteOptions::default()).unwrap();
    assert_eq!(default, model.to_json_string().unwrap());
    assert!(default.contains("bagged_scores"));
}

/// Large input is parsed as it is read: same models, same errors.
#[test]
fn large_input_loads_like_small_input() {
    let options = LoadOptions::new().keep_all_fields(true);
    let small = fixture_text("multiclass");
    let padding = "x".repeat(17 << 20);
    let large = small.replacen('{', &format!("{{\"padding\": \"{padding}\", "), 1);

    let expected = Ebm::from_json_str(&small).unwrap();
    let model = Ebm::from_reader(large.as_bytes()).unwrap();
    assert_same_model(&model, &expected);
    let model = Ebm::from_reader_with(large.as_bytes(), &options).unwrap();
    let expected = Ebm::from_json_str_with(&large, &options).unwrap();
    assert!(model.to_json_string().unwrap() == expected.to_json_string().unwrap());

    let truncated = &large.as_bytes()[..large.len() - 5];
    let trailing = format!("{large} 1");
    for text in [truncated, trailing.as_bytes()] {
        let error = Ebm::from_reader(text).unwrap_err();
        assert!(matches!(error, Error::Json(_)), "{error}");
    }

    struct Fails;
    impl std::io::Read for Fails {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("unplugged"))
        }
    }
    for start in [&b"{"[..], truncated] {
        let error = Ebm::from_reader(std::io::Read::chain(start, Fails)).unwrap_err();
        assert!(matches!(&error, Error::Io(_)), "{error}");
        assert!(error.to_string().contains("unplugged"), "{error}");
    }
    let mut invalid = b"\"\xff".to_vec();
    assert!(matches!(Ebm::from_reader(&invalid[..]), Err(Error::Io(_))));
    invalid.resize(17 << 20, b' ');
    assert!(Ebm::from_reader(&invalid[..]).is_err());
}
