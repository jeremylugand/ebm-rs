//! Scoring from binned data gives exactly what the batch methods give on
//! the original columns, and refuses data binned by a different model.

use std::path::PathBuf;

use ebm::{Binned, Column, Ebm, Error, Value};
use serde_json::{Value as Json, json};

const FIXTURES: &[&str] = &[
    "binary",
    "breast_cancer",
    "multiclass",
    "poisson",
    "regression",
];

fn fixture(name: &str) -> (Ebm, Vec<Vec<Json>>) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let model = Ebm::from_path(dir.join(format!("{name}.model.json"))).unwrap();
    let text = std::fs::read_to_string(dir.join(format!("{name}.cases.json"))).unwrap();
    let raw: Json = serde_json::from_str(&text).unwrap();
    let rows = raw["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().clone())
        .collect();
    (model, rows)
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

/// The fixture's rows repeated up to `n` rows, as one `Values` column per feature.
fn value_columns(rows: &[Vec<Json>], n: usize) -> Vec<Vec<Value<'_>>> {
    let n_features = rows[0].len();
    (0..n_features)
        .map(|j| (0..n).map(|i| to_value(&rows[i % rows.len()][j])).collect())
        .collect()
}

fn bits(xs: &[f64]) -> Vec<u64> {
    xs.iter().map(|x| x.to_bits()).collect()
}

/// Binned scores and contributions equal the batch methods' bit for bit.
fn check_against_batch<B: ebm::BinIndex>(m: &Ebm, columns: &[Column<'_>]) {
    let binned: Binned<B> = m.bin_columns(columns).unwrap();
    let n = columns[0].len();
    assert_eq!(binned.n_rows(), n);

    let want = m.decision_function_batch(columns).unwrap();
    assert_eq!(
        bits(&m.decision_function_binned(&binned).unwrap()),
        bits(&want)
    );
    let mut into = vec![f64::NAN; want.len()];
    m.decision_function_binned_into(&binned, &mut into).unwrap();
    assert_eq!(bits(&into), bits(&want));

    let k = m.n_scores();
    let n_terms = m.n_terms();
    let explained = m.explain_batch(columns).unwrap();
    for t in 0..n_terms {
        let got = m.term_contributions_binned(t, &binned).unwrap();
        let want: Vec<f64> = (0..n)
            .flat_map(|r| {
                let at = (r * n_terms + t) * k;
                explained[at..at + k].to_vec()
            })
            .collect();
        assert_eq!(bits(&got), bits(&want), "term {t}");
    }
}

#[test]
fn binned_scores_match_the_batch_methods() {
    for name in FIXTURES {
        let (m, rows) = fixture(name);
        // A few rows, then enough for several chunks and the parallel path.
        for n in [rows.len(), 70_001] {
            let values = value_columns(&rows, n);
            let columns: Vec<Column> = values.iter().map(|v| Column::Values(v)).collect();
            check_against_batch::<u16>(&m, &columns);
            check_against_batch::<u32>(&m, &columns);
        }
    }
}

#[test]
fn binned_columns_match_bin_column() {
    let (m, rows) = fixture("breast_cancer");
    let values = value_columns(&rows, rows.len());
    let columns: Vec<Column> = values.iter().map(|v| Column::Values(v)).collect();
    let binned: Binned<u16> = m.bin_columns(&columns).unwrap();
    let term = m.term(0).unwrap();
    let (feature, level) = (term.features()[0], term.binning_levels()[0]);
    let mut want = vec![0u16; rows.len()];
    m.feature(feature)
        .unwrap()
        .binning(level)
        .unwrap()
        .bin_column(columns[feature], &mut want)
        .unwrap();
    assert_eq!(binned.column(feature, level), Some(&want[..]));
    assert!(binned.column(m.n_features(), 0).is_none());
}

/// Two features, a main term on `x` and a pair term `x & c`. The pair reads
/// `x`'s second, coarser binning level and `c`'s only level.
fn small_model() -> Json {
    json!({
        "version": "1.0",
        "ebm": {
            "outputs": [{"task": "regression", "link": "identity"}],
            "intercept": [0.5],
            "features": [
                {"name": "x", "type": "continuous", "cuts": [[1.0, 2.0], [1.5]]},
                {"name": "c", "type": "nominal", "categories": [["a", "b"]]}
            ],
            "terms": [
                {"term_features": ["x"], "scores": [0.0, 1.0, 2.0, 3.0, 4.0]},
                {"term_features": ["x", "c"],
                 "scores": [[0, 0, 0, 0], [0, 10, 20, 0], [0, 30, 40, 0], [0, 0, 0, 0]]}
            ]
        }
    })
}

fn load(j: &Json) -> Ebm {
    Ebm::from_json_str(&j.to_string()).unwrap()
}

#[test]
fn several_chunks_on_the_calling_thread() {
    // More rows than one chunk, too few to use threads with two terms.
    let m = load(&small_model());
    let n = 5_000;
    let x: Vec<f64> = (0..n).map(|i| (i % 7) as f64 / 2.0).collect();
    let labels = [Some("a"), Some("b"), None, Some("z")];
    let c: Vec<Option<&str>> = (0..n).map(|i| labels[i % 4]).collect();
    check_against_batch::<u8>(&m, &[Column::Numbers(&x), Column::Texts(&c)]);
}

#[test]
fn edited_scores_are_used_without_binning_again() {
    let mut m = load(&small_model());
    let x = [0.5, 1.2, 2.5, f64::NAN];
    let c = [Some("a"), Some("b"), None, Some("z")];
    let columns = [Column::Numbers(&x), Column::Texts(&c)];
    let binned: Binned<u8> = m.bin_columns(&columns).unwrap();

    m.term_scores_mut(0).unwrap()[1] = 100.0;
    m.intercept_mut()[0] = -1.0;
    assert_eq!(
        bits(&m.decision_function_binned(&binned).unwrap()),
        bits(&m.decision_function_batch(&columns).unwrap())
    );
    assert_eq!(
        m.term_contributions_binned(0, &binned).unwrap(),
        [100.0, 2.0, 3.0, 0.0]
    );
    // The pair reads x's second level: bins 1, 1, 2, 0 (missing).
    assert_eq!(
        m.term_contributions_binned(1, &binned).unwrap(),
        [10.0, 20.0, 0.0, 0.0]
    );
}

#[test]
fn binned_data_is_refused_by_a_model_with_another_binning() {
    let m = load(&small_model());
    let x = [0.5];
    let c = [Some("a")];
    let columns = [Column::Numbers(&x), Column::Texts(&c)];
    let binned: Binned<u8> = m.bin_columns(&columns).unwrap();

    // One more cut on x's first level: more bins, so the bins don't fit.
    let mut other = small_model();
    other["ebm"]["features"][0]["cuts"][0] = json!([1.0, 2.0, 3.0]);
    other["ebm"]["terms"][0]["scores"] = json!([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let other = load(&other);
    let mut out = [0.0];
    assert!(matches!(
        other.decision_function_binned(&binned),
        Err(Error::BinnedMismatch)
    ));
    assert!(matches!(
        other.decision_function_binned_into(&binned, &mut out),
        Err(Error::BinnedMismatch)
    ));
    assert!(matches!(
        other.term_contributions_binned(0, &binned),
        Err(Error::BinnedMismatch)
    ));

    // Same bins, but a term on c's first level, which wasn't binned.
    let mut reads_c = small_model();
    reads_c["ebm"]["terms"][0] = json!({"term_features": ["c"], "scores": [0.0, 1.0, 2.0, 3.0]});
    assert!(matches!(
        load(&reads_c).decision_function_binned(&binned),
        Err(Error::BinnedMismatch)
    ));
}

#[test]
fn binned_methods_check_their_arguments() {
    let m = load(&small_model());
    let x = [0.5, 1.5];
    let c = [Some("a"), None];
    let columns = [Column::Numbers(&x), Column::Texts(&c)];
    let binned: Binned<u8> = m.bin_columns(&columns).unwrap();

    let mut short = [0.0];
    assert!(matches!(
        m.decision_function_binned_into(&binned, &mut short),
        Err(Error::OutputLength {
            expected: 2,
            got: 1
        })
    ));
    assert!(matches!(
        m.term_contributions_binned_into(0, &binned, &mut short),
        Err(Error::OutputLength {
            expected: 2,
            got: 1
        })
    ));
    assert!(matches!(
        m.term_contributions_binned(2, &binned),
        Err(Error::NoSuchTerm {
            index: 2,
            n_terms: 2
        })
    ));
    assert!(matches!(
        m.bin_columns::<u8>(&columns[..1]),
        Err(Error::RowLength { .. })
    ));

    // 253 cuts make 256 bins, which fit u8 exactly; 254 make 257.
    let with_cuts = |n: u32| {
        let mut j = small_model();
        let cuts: Vec<f64> = (0..n).map(f64::from).collect();
        j["ebm"]["features"][0]["cuts"][0] = json!(cuts);
        j["ebm"]["terms"][0]["scores"] = json!(vec![0.0; n as usize + 3]);
        load(&j)
    };
    let fits: Binned<u8> = with_cuts(253).bin_columns(&columns).unwrap();
    assert_eq!(fits.n_rows(), 2);
    let wide = with_cuts(254);
    assert!(matches!(
        wide.bin_columns::<u8>(&columns),
        Err(Error::BinIndexTooSmall {
            n_bins: 257,
            max_bins: 256
        })
    ));
    let binned: Binned<u16> = wide.bin_columns(&columns).unwrap();
    assert_eq!(binned.n_rows(), 2);

    // An empty batch scores to nothing.
    let empty: Binned<u8> = m
        .bin_columns(&[Column::Numbers(&[]), Column::Texts(&[])])
        .unwrap();
    assert!(m.decision_function_binned(&empty).unwrap().is_empty());
    assert!(m.term_contributions_binned(1, &empty).unwrap().is_empty());
}
