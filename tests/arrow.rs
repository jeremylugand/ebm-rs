//! Reading feature columns from Arrow record batches (feature `arrow`).
#![cfg(feature = "arrow")]

use std::sync::Arc;

use arrow_array::builder::{BinaryBuilder, StringDictionaryBuilder};
use arrow_array::types::{Decimal256Type, Int8Type};
use arrow_array::{
    ArrayRef, ArrowPrimitiveType, BinaryViewArray, BooleanArray, Date32Array, Decimal32Array,
    Decimal64Array, Decimal128Array, Decimal256Array, DictionaryArray, Float64Array, Int8Array,
    Int32Array, Int64Array, LargeBinaryArray, LargeStringArray, NullArray, RecordBatch,
    StringArray, StringViewArray, UInt64Array,
};
use ebm::{Ebm, Error, Value};
use serde_json::json;

/// `x` continuous with cuts 1 and 2 (bins: missing, <1, [1, 2), >=2,
/// unknown), and `c` nominal with categories a, b|c, 10 (bins: missing, a,
/// b|c, 10, unknown). A row scores `bin(x) + 10 * bin(c)`.
fn model() -> Ebm {
    let j = json!({
        "version": "1.0",
        "ebm": {
            "outputs": [{"task": "regression", "link": "identity"}],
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
    });
    Ebm::from_json_str(&j.to_string()).unwrap()
}

fn batch(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
    RecordBatch::try_from_iter(columns).unwrap()
}

fn scores(m: &Ebm, b: &RecordBatch) -> ebm::Result<Vec<f64>> {
    let one = m.with_arrow_columns(b, |columns| m.decision_function_batch(columns));
    #[cfg(feature = "parallel")]
    {
        let many = m.with_arrow_columns_par(b, |columns| m.decision_function_batch(columns));
        match (&one, &many) {
            (Ok(one), Ok(many)) => assert_eq!(one, many),
            (Err(one), Err(many)) => assert_eq!(one.to_string(), many.to_string()),
            _ => panic!("{one:?} on one thread, {many:?} on several"),
        }
    }
    one
}

fn row_scores(m: &Ebm, rows: &[[Value<'_>; 2]]) -> Vec<f64> {
    rows.iter()
        .map(|r| m.decision_function(r).unwrap()[0])
        .collect()
}

#[test]
fn columns_are_matched_by_name_and_extra_columns_ignored() {
    let m = model();
    let b = batch(vec![
        (
            "extra",
            Arc::new(Int32Array::from(vec![7, 8, 9])) as ArrayRef,
        ),
        (
            "c",
            Arc::new(StringArray::from(vec![Some("b"), None, Some("zz")])),
        ),
        (
            "x",
            Arc::new(Float64Array::from(vec![Some(0.5), Some(2.0), None])),
        ),
    ]);
    // x: <1, >=2, missing; c: b|c, missing, unknown.
    assert_eq!(scores(&m, &b).unwrap(), [21.0, 3.0, 40.0]);
    #[cfg(feature = "parallel")]
    {
        let par = m
            .with_arrow_columns_par(&b, |columns| m.decision_function_batch_par(columns))
            .unwrap();
        assert_eq!(par, [21.0, 3.0, 40.0]);
    }
}

#[test]
fn every_supported_type_bins_like_the_matching_values() {
    let m = model();
    let mut dict = StringDictionaryBuilder::<Int8Type>::new();
    dict.append_value("a");
    dict.append_null();
    dict.append_value("10");
    let mut binary = BinaryBuilder::new();
    binary.append_value(b"c");
    binary.append_null();
    binary.append_value(b"q");
    let cases: Vec<(ArrayRef, ArrayRef, [[Value; 2]; 3])> = vec![
        (
            Arc::new(Int32Array::from(vec![Some(0), None, Some(1)])),
            Arc::new(dict.finish()),
            [
                [Value::Number(0.0), Value::Text("a")],
                [Value::Missing, Value::Missing],
                [Value::Number(1.0), Value::Text("10")],
            ],
        ),
        (
            Arc::new(BooleanArray::from(vec![Some(true), Some(false), None])),
            Arc::new(binary.finish()),
            [
                [Value::Number(1.0), Value::Text("c")],
                [Value::Number(0.0), Value::Missing],
                [Value::Missing, Value::Text("q")],
            ],
        ),
        (
            Arc::new(Int64Array::from(vec![Some(5), Some(-1), None])),
            // Integers stay exact: u64::MAX can't be an i64, but bins as itself.
            Arc::new(UInt64Array::from(vec![Some(10), Some(u64::MAX), None])),
            [
                [Value::Integer(5), Value::Integer(10)],
                [Value::Integer(-1), Value::Integer(u64::MAX.into())],
                [Value::Missing, Value::Missing],
            ],
        ),
        (
            Arc::new(NullArray::new(3)),
            // Decimal 10.0 with scale 1 is "10.0", not the category "10".
            Arc::new(
                Decimal128Array::from(vec![Some(100), Some(10), None])
                    .with_precision_and_scale(5, 1)
                    .unwrap(),
            ),
            [
                [Value::Missing, Value::Text("10.0")],
                [Value::Missing, Value::Text("1.0")],
                [Value::Missing, Value::Missing],
            ],
        ),
        (
            Arc::new(Float64Array::from(vec![1.5, 3.0, f64::NAN])),
            Arc::new(LargeStringArray::from(vec![Some("a"), Some("c"), None])),
            [
                [Value::Number(1.5), Value::Text("a")],
                [Value::Number(3.0), Value::Text("c")],
                [Value::Missing, Value::Missing],
            ],
        ),
        (
            Arc::new(Float64Array::from(vec![0.0, 1.0, 2.0])),
            Arc::new(StringViewArray::from(vec![Some("b"), None, Some("10")])),
            [
                [Value::Number(0.0), Value::Text("b")],
                [Value::Number(1.0), Value::Missing],
                [Value::Number(2.0), Value::Text("10")],
            ],
        ),
    ];
    for (i, (x, c, rows)) in cases.into_iter().enumerate() {
        let b = batch(vec![("x", x), ("c", c)]);
        assert_eq!(scores(&m, &b).unwrap(), row_scores(&m, &rows), "case {i}");
    }

    // A dictionary of integers is binned by their exact digits.
    let keys = Int8Array::from(vec![0, 1, 0]);
    let values = Arc::new(Int64Array::from(vec![10, 3]));
    let c = DictionaryArray::<Int8Type>::try_new(keys, values).unwrap();
    let b = batch(vec![
        ("x", Arc::new(Float64Array::from(vec![0.0; 3])) as ArrayRef),
        ("c", Arc::new(c)),
    ]);
    assert_eq!(scores(&m, &b).unwrap(), [31.0, 41.0, 31.0]);
}

#[test]
fn malformed_batches_are_refused() {
    let m = model();
    let x: ArrayRef = Arc::new(Float64Array::from(vec![1.0]));
    let c: ArrayRef = Arc::new(StringArray::from(vec!["a"]));

    let missing = batch(vec![("x", x.clone())]);
    assert!(matches!(scores(&m, &missing), Err(Error::MissingColumn(name)) if name == "c"));
    assert_eq!(
        scores(&m, &missing).unwrap_err().to_string(),
        "input has no column named 'c'"
    );

    let duplicate = batch(vec![("x", x.clone()), ("c", c.clone()), ("x", x.clone())]);
    assert!(matches!(scores(&m, &duplicate), Err(Error::DuplicateColumn(name)) if name == "x"));

    let date: ArrayRef = Arc::new(Date32Array::from(vec![1]));
    let unsupported = batch(vec![("x", date.clone()), ("c", c.clone())]);
    let err = scores(&m, &unsupported).unwrap_err();
    assert!(matches!(&err, Error::UnsupportedColumn { name, .. } if name == "x"));
    assert_eq!(err.to_string(), "column 'x': unsupported type Date32");

    let mut binary = BinaryBuilder::new();
    binary.append_value("é".as_bytes());
    let non_ascii = batch(vec![("x", x.clone()), ("c", Arc::new(binary.finish()))]);
    assert_eq!(
        scores(&m, &non_ascii).unwrap_err().to_string(),
        "column 'c': binary values must be ASCII text"
    );

    let keys = Int8Array::from(vec![0]);
    let dates = DictionaryArray::<Int8Type>::try_new(keys, date).unwrap();
    let dict_of_dates = batch(vec![("x", x), ("c", Arc::new(dates))]);
    assert_eq!(
        scores(&m, &dict_of_dates).unwrap_err().to_string(),
        "column 'c': unsupported dictionary values of type Date32"
    );

    // The closure's own errors come back as they are.
    let ok = batch(vec![
        ("x", Arc::new(Float64Array::from(vec![1.0])) as ArrayRef),
        ("c", c),
    ]);
    let mut short = [];
    assert!(matches!(
        m.with_arrow_columns(&ok, |columns| m
            .decision_function_batch_into(columns, &mut short)),
        Err(Error::OutputLength { .. })
    ));
}

/// `x` as in `model`, and `c` nominal with one category per text: a row
/// scores `10 * (index of its text + 1)`, or 0 when missing.
fn texts_model(texts: &[&str]) -> Ebm {
    let scores: Vec<f64> = (0..texts.len() + 2).map(|i| 10.0 * i as f64).collect();
    let j = json!({
        "version": "1.0",
        "ebm": {
            "outputs": [{"task": "regression", "link": "identity"}],
            "intercept": [0.0],
            "features": [
                {"name": "x", "type": "continuous", "cuts": [[1.0, 2.0]]},
                {"name": "c", "type": "nominal", "categories": [texts]}
            ],
            "terms": [{"term_features": ["c"], "scores": scores}]
        }
    });
    Ebm::from_json_str(&j.to_string()).unwrap()
}

/// `c` binned from `column` scores as `texts`, one per row (`None` missing).
fn check_texts(column: ArrayRef, texts: &[Option<&str>]) {
    let mut known: Vec<&str> = texts.iter().flatten().copied().collect();
    known.sort_unstable();
    known.dedup();
    let m = texts_model(&known);
    let n = texts.len();
    let b = batch(vec![
        ("x", Arc::new(Float64Array::from(vec![0.0; n])) as ArrayRef),
        ("c", column),
    ]);
    let want: Vec<f64> = texts
        .iter()
        .map(|t| {
            t.map_or(0.0, |t| {
                10.0 * (known.iter().position(|&k| k == t).unwrap() + 1) as f64
            })
        })
        .collect();
    assert_eq!(scores(&m, &b).unwrap(), want, "{texts:?}");
}

#[test]
fn decimals_bin_as_the_text_python_shows() {
    // Scale 0 to 6: fixed point. Beyond, Python's rule: scientific notation
    // when the exponent is below -6, or when the scale is negative.
    let cases: &[(i8, i128, &str)] = &[
        (2, 250, "2.50"),
        (2, -5, "-0.05"),
        (7, 123, "0.0000123"),
        (9, 1_234, "0.000001234"),
        (7, 1, "1E-7"),
        (8, -12, "-1.2E-7"),
        (-2, 12, "1.2E+3"),
        (-1, -5, "-5E+1"),
        (-3, 0, "0E+3"),
    ];
    for &(scale, value, text) in cases {
        let decimals: Vec<ArrayRef> = vec![
            Arc::new(
                Decimal32Array::from(vec![Some(value as i32), None])
                    .with_precision_and_scale(9, scale)
                    .unwrap(),
            ),
            Arc::new(
                Decimal64Array::from(vec![Some(value as i64), None])
                    .with_precision_and_scale(18, scale)
                    .unwrap(),
            ),
            Arc::new(
                Decimal128Array::from(vec![Some(value), None])
                    .with_precision_and_scale(38, scale)
                    .unwrap(),
            ),
            Arc::new(
                Decimal256Array::from(vec![
                    Some(<Decimal256Type as ArrowPrimitiveType>::Native::from_i128(
                        value,
                    )),
                    None,
                ])
                .with_precision_and_scale(76, scale)
                .unwrap(),
            ),
        ];
        for column in decimals {
            check_texts(column, &[Some(text), None]);
        }
    }

    // In a dictionary too: "10.0", not the category "10".
    let keys = Int8Array::from(vec![Some(0), None, Some(1), Some(0)]);
    let values = Decimal128Array::from(vec![100, 25])
        .with_precision_and_scale(5, 1)
        .unwrap();
    let dict = DictionaryArray::<Int8Type>::try_new(keys, Arc::new(values)).unwrap();
    check_texts(
        Arc::new(dict),
        &[Some("10.0"), None, Some("2.5"), Some("10.0")],
    );
}

#[test]
fn every_binary_and_integer_layout_bins_like_text() {
    let bytes = [Some(&b"b"[..]), None, Some(b"10")];
    let texts = [Some("b"), None, Some("10")];
    check_texts(Arc::new(LargeBinaryArray::from(bytes.to_vec())), &texts);
    check_texts(Arc::new(BinaryViewArray::from(bytes.to_vec())), &texts);
    // Integers are categories by their digits: 10 is "10", not "10.0".
    check_texts(
        Arc::new(Int32Array::from(vec![Some(3), None, Some(10)])),
        &[Some("3"), None, Some("10")],
    );
    // Exactly, even past 2^53, where a float would round to ...988.
    check_texts(
        Arc::new(Int64Array::from(vec![Some((1 << 54) + 3), None])),
        &[Some("18014398509481987"), None],
    );
}

#[test]
fn dictionaries_of_numbers_and_booleans_bin_like_their_values() {
    let m = model();
    let keys = || Int8Array::from(vec![Some(1), None, Some(0), Some(1)]);
    let floats = DictionaryArray::<Int8Type>::try_new(
        keys(),
        Arc::new(Float64Array::from(vec![Some(0.5), Some(2.5)])),
    )
    .unwrap();
    let booleans = DictionaryArray::<Int8Type>::try_new(
        keys(),
        Arc::new(BooleanArray::from(vec![false, true])),
    )
    .unwrap();
    let c: ArrayRef = Arc::new(StringArray::from(vec!["a"; 4]));
    for (x, values) in [(floats, [2.5, 0.5]), (booleans, [1.0, 0.0])] {
        let b = batch(vec![("x", Arc::new(x) as ArrayRef), ("c", c.clone())]);
        let rows = [
            [Value::Number(values[0]), Value::Text("a")],
            [Value::Missing, Value::Text("a")],
            [Value::Number(values[1]), Value::Text("a")],
            [Value::Number(values[0]), Value::Text("a")],
        ];
        assert_eq!(scores(&m, &b).unwrap(), row_scores(&m, &rows));
    }
}

/// Enough rows for the columns to be converted on threads.
const LARGE: usize = 60_000;

#[test]
fn large_batches_bin_like_single_rows() {
    let m = model();
    let xs = [Some(0.5), Some(1.0), None, Some(2.5), Some(f64::NAN)];
    let cs = [Some("a"), Some("c"), None, Some("10"), Some("zz")];
    let x: Vec<Option<f64>> = (0..LARGE).map(|i| xs[i % xs.len()]).collect();
    let c: Vec<Option<&str>> = (0..LARGE).map(|i| cs[(i * 3) % cs.len()]).collect();
    let rows: Vec<[Value<'_>; 2]> = x
        .iter()
        .zip(&c)
        .map(|(x, c)| {
            [
                x.map_or(Value::Missing, Value::Number),
                c.map_or(Value::Missing, Value::Text),
            ]
        })
        .collect();
    let want = row_scores(&m, &rows);
    let dict: DictionaryArray<Int8Type> = c.iter().copied().collect();
    for c in [
        Arc::new(StringArray::from(c.clone())) as ArrayRef,
        Arc::new(dict),
    ] {
        let b = batch(vec![
            ("c", c),
            ("x", Arc::new(Float64Array::from(x.clone())) as ArrayRef),
        ]);
        assert_eq!(scores(&m, &b).unwrap(), want);
    }
}

#[test]
fn the_first_unsupported_column_is_named_in_large_batches() {
    let m = model();
    let date: ArrayRef = Arc::new(Date32Array::from(vec![1; LARGE]));
    // Columns in the batch in the other order: the error follows the
    // features' order, not the batch's.
    let b = batch(vec![("c", date.clone()), ("x", date)]);
    for _ in 0..20 {
        let err = scores(&m, &b).unwrap_err();
        assert!(matches!(&err, Error::UnsupportedColumn { name, .. } if name == "x"));
    }
}

/// Bin `batches` on one thread and on several, and check that both give the
/// scores of the batches, one after another.
fn check_binned(m: &Ebm, batches: &[RecordBatch]) {
    let want: Vec<f64> = batches.iter().flat_map(|b| scores(m, b).unwrap()).collect();
    for binned in [
        m.bin_arrow_batches(batches).unwrap(),
        m.bin_arrow_batches_with(batches, false).unwrap(),
    ] {
        assert_eq!(binned.n_rows(), want.len());
        assert_eq!(m.decision_function_binned(&binned).unwrap(), want);
    }
}

#[test]
fn batches_are_binned_one_after_another() {
    let m = model();
    let xs = [Some(0.5), Some(1.0), None, Some(2.5), Some(f64::NAN)];
    let cs = [Some("a"), Some("c"), None, Some("10"), Some("zz")];
    let rows = |n: usize| {
        let x: Float64Array = (0..n).map(|i| xs[i % 5]).collect();
        let c: StringArray = (0..n).map(|i| cs[(i / 5) % 5]).collect();
        batch(vec![("x", Arc::new(x)), ("c", Arc::new(c))])
    };
    let one = rows(LARGE);
    let sliced = |size: usize| -> Vec<RecordBatch> {
        (0..LARGE)
            .step_by(size)
            .map(|start| one.slice(start, size.min(LARGE - start)))
            .collect()
    };
    check_binned(&m, &sliced(LARGE));
    check_binned(&m, &sliced(LARGE / 2));
    check_binned(&m, &sliced(997));
    check_binned(&m, &[rows(3), rows(0), rows(7)]);
    check_binned(&m, &[rows(0)]);
    check_binned(&m, &[]);
}

#[test]
fn binning_reports_the_first_batch_it_cant_read() {
    let m = model();
    let column = |values: ArrayRef| batch(vec![("x", values.clone()), ("c", values)]);
    let good = column(Arc::new(Float64Array::from(vec![1.0; LARGE])));
    let dates = column(Arc::new(Date32Array::from(vec![1; LARGE])));
    let no_c = batch(vec![("x", Arc::new(Float64Array::from(vec![1.0])))]);
    for parallel in [true, false] {
        let batches = [good.clone(), no_c.clone(), dates.clone()];
        let err = m.bin_arrow_batches_with(&batches, parallel).unwrap_err();
        assert!(matches!(&err, Error::MissingColumn(name) if name == "c"));
        let batches = [good.clone(), dates.clone(), no_c.clone()];
        let err = m.bin_arrow_batches_with(&batches, parallel).unwrap_err();
        assert!(matches!(&err, Error::UnsupportedColumn { name, .. } if name == "x"));
    }
}

#[test]
fn features_no_term_reads_need_no_column() {
    let mut j: serde_json::Value =
        serde_json::from_str(&model().to_json_string().unwrap()).unwrap();
    j["ebm"]["terms"].as_array_mut().unwrap().pop();
    let m = Ebm::from_json_str(&j.to_string()).unwrap();
    let x = || Arc::new(Float64Array::from(vec![0.5, 2.5])) as ArrayRef;
    let dates = || Arc::new(Date32Array::from(vec![1, 2])) as ArrayRef;
    let duplicated = RecordBatch::try_from_iter(vec![("c", dates()), ("x", x()), ("c", dates())]);
    for b in [
        batch(vec![("x", x())]),
        batch(vec![("x", x()), ("c", dates())]),
        duplicated.unwrap(),
    ] {
        assert_eq!(scores(&m, &b).unwrap(), [1.0, 3.0]);
        check_binned(&m, &[b.clone(), b]);
    }
    // The one it reads still does.
    let err = scores(&m, &batch(vec![("c", dates())])).unwrap_err();
    assert!(matches!(&err, Error::MissingColumn(name) if name == "x"));
}

#[test]
fn models_without_features_score_every_row() {
    let m = Ebm::from_json_str(
        r#"{"version": "1.0", "ebm": {"outputs": [{"task": "regression", "link": "identity"}],
            "intercept": [2.0], "features": [], "terms": []}}"#,
    )
    .unwrap();
    let batch = RecordBatch::try_from_iter([(
        "other",
        Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0])) as ArrayRef,
    )])
    .unwrap();
    let scores = m.with_arrow_columns(&batch, |c| m.decision_function_batch(c));
    assert_eq!(scores.unwrap(), [2.0; 3]);
    let binned = m.bin_arrow_batches(&[batch.clone(), batch]).unwrap();
    assert_eq!(binned.n_rows(), 6);
}
