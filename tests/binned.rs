//! Scoring from binned data gives exactly what the batch methods give on
//! the original columns, and refuses data binned by a different model.

mod common;

use common::{Cases, bits, fixture, to_value};
use ebm::{BinColumn, Binned, Column, Ebm, Error, Value};
use serde_json::{Value as Json, json};

const FIXTURES: &[&str] = &[
    "binary",
    "breast_cancer",
    "multiclass",
    "poisson",
    "regression",
];

/// The fixture's rows repeated up to `n` rows, as one `Values` column per feature.
fn value_columns(rows: &[Vec<Json>], n: usize) -> Vec<Vec<Value<'_>>> {
    let n_features = rows[0].len();
    (0..n_features)
        .map(|j| (0..n).map(|i| to_value(&rows[i % rows.len()][j])).collect())
        .collect()
}

/// Binned scores and contributions equal the batch methods' bit for bit.
fn check_against_batch(m: &Ebm, columns: &[Column<'_>]) {
    let binned = m.bin_columns(columns).unwrap();
    check_binned(m, columns, &binned);
}

fn check_binned(m: &Ebm, columns: &[Column<'_>], binned: &Binned) {
    let n = columns[0].len();
    assert_eq!(binned.n_rows(), n);

    let want = m.decision_function_batch(columns).unwrap();
    assert_eq!(
        bits(&m.decision_function_binned(binned).unwrap()),
        bits(&want)
    );
    let mut into = vec![f64::NAN; want.len()];
    m.decision_function_binned_into(binned, &mut into).unwrap();
    assert_eq!(bits(&into), bits(&want));

    let k = m.n_scores();
    let n_terms = m.n_terms();
    let explained = m.explain_batch(columns).unwrap();
    for t in 0..n_terms {
        let got = m.term_contributions_binned(t, binned).unwrap();
        let want: Vec<f64> = (0..n)
            .flat_map(|r| {
                let at = (r * n_terms + t) * k;
                explained[at..at + k].to_vec()
            })
            .collect();
        assert_eq!(bits(&got), bits(&want), "term {t}");
        let one_thread = m.term_contributions_binned_with(t, binned, false).unwrap();
        assert_eq!(bits(&one_thread), bits(&want), "term {t}");
    }
    let one_thread = m.decision_function_binned_with(binned, false).unwrap();
    assert_eq!(bits(&one_thread), bits(&want));
    for got in [
        m.explain_binned(binned).unwrap(),
        m.explain_binned_with(binned, false).unwrap(),
    ] {
        assert_eq!(bits(&got), bits(&explained));
    }
}

#[test]
fn binned_scores_match_the_batch_methods() {
    for name in FIXTURES {
        let (m, Cases { rows, .. }) = fixture(name);
        // A few rows, then enough for several chunks and the parallel path.
        for n in [rows.len(), 70_001] {
            let values = value_columns(&rows, n);
            let columns: Vec<Column> = values.iter().map(|v| Column::Values(v)).collect();
            check_against_batch(&m, &columns);
        }
    }
}

#[test]
fn binned_columns_match_bin_column() {
    let (m, Cases { rows, .. }) = fixture("breast_cancer");
    let values = value_columns(&rows, rows.len());
    let columns: Vec<Column> = values.iter().map(|v| Column::Values(v)).collect();
    let binned = m.bin_columns(&columns).unwrap();
    let term = m.term(0).unwrap();
    let (feature, level) = (term.features()[0], term.binning_levels()[0]);
    let mut want = vec![0u32; rows.len()];
    m.feature(feature)
        .unwrap()
        .binning(level)
        .unwrap()
        .bin_column(columns[feature], &mut want)
        .unwrap();
    // More than 256 bins: u16.
    let got = binned.column(feature, level).unwrap();
    assert!(matches!(got, BinColumn::U16(_)));
    assert_eq!(got.len(), rows.len());
    assert!(!got.is_empty());
    let got: Vec<u32> = (0..rows.len())
        .map(|r| got.get(r).unwrap() as u32)
        .collect();
    assert_eq!(got, want);
    assert_eq!(binned.column(feature, level).unwrap().get(rows.len()), None);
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
    check_against_batch(&m, &[Column::Numbers(&x), Column::Texts(&c)]);
}

#[test]
fn edited_scores_are_used_without_binning_again() {
    let mut m = load(&small_model());
    let x = [0.5, 1.2, 2.5, f64::NAN];
    let c = [Some("a"), Some("b"), None, Some("z")];
    let columns = [Column::Numbers(&x), Column::Texts(&c)];
    let binned = m.bin_columns(&columns).unwrap();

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
    let binned = m.bin_columns(&columns).unwrap();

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

/// The same numbers of bins, for other values.
#[test]
fn binned_data_is_refused_by_a_model_with_other_cuts_or_categories() {
    let m = load(&small_model());
    let x = [0.5, 1.7];
    let c = [Some("a"), Some("b")];
    let columns = [Column::Numbers(&x), Column::Texts(&c)];
    let mut binned = m.bin_columns(&columns).unwrap();
    let refused = |feature: usize, key: &str, bins: Json| {
        let mut other = small_model();
        other["ebm"]["features"][feature][key] = bins.clone();
        let other = load(&other);
        let mut filled = binned.clone();
        for result in [
            other.decision_function_binned(&binned).map(drop),
            other.term_contributions_binned(1, &binned).map(drop),
            other.explain_binned(&binned).map(drop),
            other.bin_columns_into(&mut filled, 0, &columns),
        ] {
            assert!(matches!(result, Err(Error::BinnedMismatch)), "{bins}");
        }
    };
    refused(0, "cuts", json!([[1.0, 2.5], [1.5]]));
    refused(0, "cuts", json!([[1.0, 2.0], [1.6]]));
    refused(1, "categories", json!([["a", "z"]]));
    refused(1, "categories", json!([["b", "a"]]));
    refused(1, "categories", json!([["a", ["b", "z"]]]));

    // The same model, loaded again.
    let again = load(&small_model());
    again.bin_columns_into(&mut binned, 0, &columns).unwrap();
    assert_eq!(
        again.decision_function_binned(&binned).unwrap(),
        m.decision_function_batch(&columns).unwrap()
    );
}

/// Differences that change no value's bin.
#[test]
fn binned_data_is_shared_by_models_that_bin_alike() {
    let model = |cut: f64, bin: [&str; 2], unread: f64, name: &str| {
        load(&json!({"version": "1.0", "ebm": {
            "outputs": [{"task": "regression", "link": "identity"}],
            "intercept": [0.0],
            "features": [
                {"name": name, "type": "continuous", "cuts": [[cut], [unread]]},
                {"name": "c", "type": "nominal", "categories": [[bin, "d"]]}
            ],
            "terms": [
                {"term_features": [name], "scores": [0, 1, 2, 0]},
                {"term_features": ["c"], "scores": [0, 10, 20, 0]}
            ]
        }}))
    };
    let m = model(0.0, ["a", "b"], 1.0, "x");
    let x = [-1.0, -0.0, 0.0];
    let c = [Some("a"), Some("b"), Some("d")];
    let columns = [Column::Numbers(&x), Column::Texts(&c)];
    let binned = m.bin_columns(&columns).unwrap();
    for other in [
        model(-0.0, ["a", "b"], 1.0, "x"),
        model(0.0, ["b", "a"], 1.0, "x"),
        model(0.0, ["a", "b"], 5.0, "x"), // cuts no term reads
        model(0.0, ["a", "b"], 1.0, "y"),
    ] {
        let scores = other.decision_function_binned(&binned).unwrap();
        assert_eq!(scores, [11.0, 12.0, 22.0]);
        assert_eq!(scores, other.decision_function_batch(&columns).unwrap());
    }
}

#[test]
fn binned_methods_check_their_arguments() {
    let m = load(&small_model());
    let x = [0.5, 1.5];
    let c = [Some("a"), None];
    let columns = [Column::Numbers(&x), Column::Texts(&c)];
    let binned = m.bin_columns(&columns).unwrap();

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
        m.bin_columns(&columns[..1]),
        Err(Error::RowLength { .. })
    ));

    // An empty batch scores to nothing.
    let empty = m
        .bin_columns(&[Column::Numbers(&[]), Column::Texts(&[])])
        .unwrap();
    assert_eq!(empty.memory_size(), 0);
    assert!(empty.column(0, 0).unwrap().is_empty());
    assert!(m.decision_function_binned(&empty).unwrap().is_empty());
    assert!(m.term_contributions_binned(1, &empty).unwrap().is_empty());
    assert!(m.explain_binned(&empty).unwrap().is_empty());
}

/// `small_model` with `n` cuts on x's first level, so `n + 3` bins.
fn with_cuts(n: u32) -> Ebm {
    let mut j = small_model();
    let cuts: Vec<f64> = (0..n).map(f64::from).collect();
    j["ebm"]["features"][0]["cuts"][0] = json!(cuts);
    let scores: Vec<f64> = (0..n + 3).map(|i| f64::from(i).sin()).collect();
    j["ebm"]["terms"][0]["scores"] = json!(scores);
    load(&j)
}

#[test]
fn each_column_takes_the_smallest_type_for_its_bins() {
    let x: Vec<f64> = (0..300).map(|i| f64::from(i) - 10.5).collect();
    let labels = [Some("a"), Some("b"), None, Some("z")];
    let c: Vec<Option<&str>> = (0..300).map(|i| labels[i % 4]).collect();
    let columns = [Column::Numbers(&x), Column::Texts(&c)];

    // 253 cuts make 256 bins, which fit u8 exactly; 254 make 257.
    let fits = with_cuts(253).bin_columns(&columns).unwrap();
    assert!(matches!(fits.column(0, 0), Some(BinColumn::U8(_))));
    let wide = with_cuts(254);
    let binned = wide.bin_columns(&columns).unwrap();
    let Some(BinColumn::U16(bins)) = binned.column(0, 0) else {
        panic!("x's first level has 257 bins");
    };
    assert_eq!(bins[299], 255);
    // The pair's columns keep u8: x's second level and c.
    assert!(matches!(binned.column(0, 1), Some(BinColumn::U8(_))));
    assert!(matches!(binned.column(1, 0), Some(BinColumn::U8(_))));
    assert_eq!(binned.memory_size(), 300 * (2 + 1 + 1));
    check_binned(&wide, &columns, &binned);

    // 65_536 bins fit u16, 65_537 need u32.
    for (cuts, is_u32) in [(65_533, false), (65_534, true)] {
        let m = with_cuts(cuts);
        let x: Vec<f64> = (0..300).map(|i| f64::from(i) * 300.0).collect();
        let columns = [Column::Numbers(&x), Column::Texts(&c)];
        let binned = m.bin_columns(&columns).unwrap();
        let column = binned.column(0, 0).unwrap();
        assert_eq!(matches!(column, BinColumn::U32(_)), is_u32, "{cuts} cuts");
        assert!(matches!(column, BinColumn::U16(_) | BinColumn::U32(_)));
        let width = if is_u32 { 4 } else { 2 };
        assert_eq!(binned.memory_size(), 300 * (width + 1 + 1));
        check_binned(&m, &columns, &binned);
    }
}

/// The fixture's rows up to `n`, split in batches of the given sizes.
fn batches<'a>(values: &'a [Vec<Value<'a>>], sizes: &[usize]) -> Vec<(usize, Vec<Column<'a>>)> {
    let mut first = 0;
    sizes
        .iter()
        .map(|&size| {
            let batch = values
                .iter()
                .map(|v| Column::Values(&v[first..first + size]))
                .collect();
            first += size;
            (first - size, batch)
        })
        .collect()
}

#[test]
fn batches_binned_in_any_order_match_one_batch() {
    for name in FIXTURES {
        let (m, Cases { rows, .. }) = fixture(name);
        // Small batches, then batches large enough for threads.
        for sizes in [&[3, 0, 1, 7, 50][..], &[60_000, 1, 25_000]] {
            let n: usize = sizes.iter().sum();
            let values = value_columns(&rows, n);
            let columns: Vec<Column> = values.iter().map(|v| Column::Values(v)).collect();
            let mut binned = m.new_binned(n).unwrap();
            assert_eq!(binned.n_rows(), n);
            for (first_row, batch) in batches(&values, sizes).iter().rev() {
                m.bin_columns_into(&mut binned, *first_row, batch).unwrap();
            }
            check_binned(&m, &columns, &binned);
        }
    }
}

#[test]
fn rows_not_binned_yet_are_missing() {
    let m = load(&small_model());
    let x = [0.5, 1.2];
    let c = [Some("a"), Some("b")];
    let mut binned = m.new_binned(4).unwrap();
    m.bin_columns_into(&mut binned, 1, &[Column::Numbers(&x), Column::Texts(&c)])
        .unwrap();
    let missing = [f64::NAN];
    let none = [None];
    let all = m
        .decision_function_batch(&[
            Column::Numbers(&[f64::NAN, 0.5, 1.2, f64::NAN]),
            Column::Texts(&[None, Some("a"), Some("b"), None]),
        ])
        .unwrap();
    assert_eq!(
        bits(&m.decision_function_binned(&binned).unwrap()),
        bits(&all)
    );
    // Binning the same rows again overwrites them.
    m.bin_columns_into(
        &mut binned,
        1,
        &[Column::Numbers(&missing), Column::Texts(&none)],
    )
    .unwrap();
    assert_eq!(binned.column(0, 0).unwrap().get(1), Some(0));
    assert_eq!(binned.column(0, 0).unwrap().get(2), Some(2));
}

#[test]
fn bin_columns_into_refuses_rows_that_dont_fit() {
    let m = load(&small_model());
    let x = [0.5, 1.2];
    let c = [Some("a"), Some("b")];
    let columns = [Column::Numbers(&x), Column::Texts(&c)];
    let mut binned = m.new_binned(3).unwrap();
    m.bin_columns_into(&mut binned, 1, &columns).unwrap();
    let before = binned.clone();
    let scores = m.decision_function_binned(&binned).unwrap();

    for first_row in [2, 3, usize::MAX] {
        assert!(
            matches!(
                m.bin_columns_into(&mut binned, first_row, &columns),
                Err(Error::BinnedRows { first_row: f, rows: 2, n_rows: 3 }) if f == first_row
            ),
            "first row {first_row}"
        );
    }
    let err = m.bin_columns_into(&mut binned, 2, &columns).unwrap_err();
    assert_eq!(
        err.to_string(),
        "2 rows from row 2 don't fit in binned data of 3 rows"
    );
    // An empty batch fits anywhere up to the end.
    m.bin_columns_into(&mut binned, 3, &[Column::Numbers(&[]), Column::Texts(&[])])
        .unwrap();
    assert!(matches!(
        m.bin_columns_into(&mut binned, 0, &columns[..1]),
        Err(Error::RowLength { .. })
    ));
    let x3 = [0.5, 1.2, 2.5];
    assert!(matches!(
        m.bin_columns_into(&mut binned, 0, &[Column::Numbers(&x3), Column::Texts(&c)]),
        Err(Error::ColumnLength { .. })
    ));

    // Data from a model with other bins is refused too.
    let mut other = with_cuts(5).new_binned(3).unwrap();
    assert!(matches!(
        m.bin_columns_into(&mut other, 0, &columns),
        Err(Error::BinnedMismatch)
    ));

    assert_eq!(
        bits(&m.decision_function_binned(&binned).unwrap()),
        bits(&scores)
    );
    for (f, l) in [(0, 0), (0, 1), (1, 0)] {
        assert_eq!(binned.column(f, l), before.column(f, l));
    }
}

#[test]
fn binnings_no_term_reads_are_not_stored() {
    // Without the pair, nothing reads x's second level or c.
    let mut j = small_model();
    j["ebm"]["terms"].as_array_mut().unwrap().pop();
    let m = load(&j);
    let x = [0.5, 1.2, 2.5];
    let c = [Some("a"), None, Some("b")];
    let columns = [Column::Numbers(&x), Column::Texts(&c)];
    let binned = m.bin_columns(&columns).unwrap();
    assert!(binned.column(0, 0).is_some());
    assert!(binned.column(0, 1).is_none());
    assert!(binned.column(1, 0).is_none());
    assert_eq!(binned.memory_size(), 3);
    check_binned(&m, &columns, &binned);
    assert!(m.new_binned(10).unwrap().column(1, 0).is_none());
}
