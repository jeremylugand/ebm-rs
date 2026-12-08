//! Reading feature columns from Arrow record batches (feature `arrow`).
#![cfg(feature = "arrow")]

use std::sync::Arc;

use arrow_array::builder::{BinaryBuilder, StringDictionaryBuilder};
use arrow_array::types::Int8Type;
use arrow_array::{
    ArrayRef, BooleanArray, Date32Array, Decimal128Array, DictionaryArray, Float64Array, Int8Array,
    Int32Array, Int64Array, LargeStringArray, NullArray, RecordBatch, StringArray, StringViewArray,
    UInt64Array,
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
    m.with_arrow_columns(b, |columns| m.decision_function_batch(columns))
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
            .with_arrow_columns(&b, |columns| m.decision_function_batch_par(columns))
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
