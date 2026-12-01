//! Binning matches a plain reference implementation, on every input path.
//!
//! One continuous feature with arbitrary cut points and one nominal feature
//! with arbitrary categories. Each term scores bin `i` as `i`, so a row's
//! score is `bin(x)` (continuous) plus `1000 * bin(c)` (categorical).

#![no_main]

use arbitrary::Arbitrary;
use ebm::{Column, Ebm, Value};
use ebm_fuzz::{assert_same, batch, json_float, model_json, regression, row_by_row};
use libfuzzer_sys::fuzz_target;
use serde_json::json;

#[derive(Debug, Arbitrary)]
struct Input {
    cuts: Vec<f64>,
    categories: Vec<String>,
    xs: Vec<f64>,
    texts: Vec<String>,
    codes: Vec<i32>,
    integers: Vec<(i64, bool)>,
    /// Integers to add as categories, spelled as their digits.
    integer_categories: Vec<i64>,
}

/// interpret's rule: missing (NaN) is bin 0, and a value equal to a cut
/// belongs to the upper bin.
fn continuous_bin(cuts: &[f64], x: f64) -> usize {
    if x.is_nan() { 0 } else { cuts.iter().filter(|&&c| c <= x).count() + 1 }
}

/// Python's `str(x)`, built digit by digit from the shortest round-trip
/// digits, then with a trailing ".0" removed (interpret's category spelling).
fn python_str(x: f64) -> String {
    if x.is_infinite() {
        return (if x > 0.0 { "inf" } else { "-inf" }).into();
    }
    let x = x + 0.0;
    // Search for the fewest decimal places that round-trip. Fixed precision
    // uses ties-to-even, unlike Rust's shortest formatter on decimal ties.
    let magnitude = x.abs();
    let sci = (0..=16)
        .map(|places| format!("{magnitude:.places$e}"))
        .find(|s| s.parse::<f64>().unwrap() == magnitude)
        .unwrap();
    let (m, e) = sci.split_once('e').unwrap();
    let digits: String = m.chars().filter(|c| *c != '.').collect();
    let e: i32 = e.parse().unwrap();
    let sign = if x < 0.0 { "-" } else { "" };
    let body = if !(-4..16).contains(&e) {
        let rest = &digits[1..];
        let frac = if rest.is_empty() { String::new() } else { format!(".{rest}") };
        format!("{}{frac}e{}{:02}", &digits[..1], if e < 0 { '-' } else { '+' }, e.abs())
    } else if e < 0 {
        format!("0.{}{digits}", "0".repeat((-e - 1) as usize))
    } else {
        let int_len = e as usize + 1;
        let padded = format!("{digits:0<int_len$}");
        let (int, frac) = padded.split_at(int_len);
        if frac.is_empty() { int.to_string() } else { format!("{int}.{frac}") }
    };
    format!("{sign}{body}")
}

fn numeric_category_bin(cats: &[String], x: f64) -> usize {
    if x.is_nan() {
        return 0;
    }
    let s = python_str(x);
    cats.iter().position(|c| *c == s).map_or(cats.len() + 1, |i| i + 1)
}

fn text_category_bin(cats: &[String], s: &str) -> usize {
    cats.iter().position(|c| c == s)
        .or_else(|| cats.iter().position(|c| c == s.trim_end_matches('\0')))
        .map_or(cats.len() + 1, |i| i + 1)
}

fuzz_target!(|input: Input| {
    let mut cuts: Vec<f64> = input.cuts.into_iter().filter(|c| !c.is_nan()).take(3000).collect();
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| a == b); // also merges -0.0 with 0.0
    let mut cats: Vec<String> = Vec::new();
    let spelled = input.integer_categories.iter().take(50).map(i64::to_string);
    for c in input.categories.into_iter().take(300).chain(spelled) {
        if !cats.contains(&c) {
            cats.push(c);
        }
    }

    let x_bins = cuts.len() + 3;
    let c_bins = cats.len() + 2;
    let text = model_json(
        regression(),
        &[0.0],
        vec![
            json!({"name": "x", "type": "continuous",
                   "cuts": [cuts.iter().map(|&c| json_float(c)).collect::<Vec<_>>()]}),
            json!({"name": "c", "type": "nominal", "categories": [cats]}),
        ],
        vec![
            json!({"term_features": ["x"], "scores": (0..x_bins).map(|i| i as f64).collect::<Vec<_>>()}),
            json!({"term_features": ["c"], "scores": (0..c_bins).map(|i| 1000.0 * i as f64).collect::<Vec<_>>()}),
        ],
    );
    let m = Ebm::from_json_str(&text).expect("a well-formed model loads");
    let x_unknown = (x_bins - 1) as f64;

    // Numbers on both features.
    let xs: Vec<f64> = input.xs.into_iter().take(500).collect();
    let want: Vec<f64> = xs
        .iter()
        .map(|&x| continuous_bin(&cuts, x) as f64 + 1000.0 * numeric_category_bin(&cats, x) as f64)
        .collect();
    let rows: Vec<Vec<Value<'_>>> = xs.iter().map(|&x| vec![Value::Number(x); 2]).collect();
    assert_same(&row_by_row(&m, &rows), &want, "numbers, row by row");
    assert_same(&batch(&m, &[Column::Numbers(&xs), Column::Numbers(&xs)]), &want, "numbers, batch");

    // Numbers written as text, with and without padding, parse to the same bin.
    let printed: Vec<String> = xs.iter().map(|x| format!(" {x:?} ")).collect();
    let as_text: Vec<Option<&str>> = printed.iter().map(|s| Some(s.as_str())).collect();
    let missing = vec![None; xs.len()];
    let want_x: Vec<f64> = xs.iter().map(|&x| continuous_bin(&cuts, x) as f64).collect();
    assert_same(&batch(&m, &[Column::Texts(&as_text), Column::Texts(&missing)]), &want_x, "printed numbers");

    // Arbitrary text: a category by exact match, and a number if it parses.
    let texts: Vec<String> = input.texts.into_iter().take(500).collect();
    let rows: Vec<Vec<Value<'_>>> = texts.iter().map(|s| vec![Value::Text(s); 2]).collect();
    let got = row_by_row(&m, &rows);
    let categorical: Vec<f64> = texts.iter().map(|s| 1000.0 * text_category_bin(&cats, s) as f64).collect();
    for ((s, &got), &categorical) in texts.iter().zip(&got).zip(&categorical) {
        // Rust's ordinary parser is an independent reference on this subset.
        // The unit tests cover Python's digit separators and Unicode digits.
        let text = s.trim_end_matches('\0').trim();
        if text.is_ascii() && !text.contains('_') {
            let want = text.parse::<f64>().map_or(x_unknown, |x| continuous_bin(&cuts, x) as f64);
            assert_eq!(got, want + categorical);
        }
    }
    let opt: Vec<Option<&str>> = texts.iter().map(|s| Some(s.as_str())).collect();
    let missing = vec![None; texts.len()];
    assert_same(&batch(&m, &[Column::Texts(&missing), Column::Texts(&opt)]), &categorical, "text categories");
    assert_same(&batch(&m, &[Column::Texts(&opt), Column::Texts(&opt)]), &got, "texts, batch");

    // Integers: exact digits on the categorical feature, nearest float on the
    // continuous one; through single rows and Integers columns with missing flags.
    let pairs: Vec<(i64, bool)> = input.integers.into_iter().take(500).collect();
    let ints: Vec<i64> = pairs.iter().map(|p| p.0).collect();
    let missing: Vec<bool> = pairs.iter().map(|p| p.1).collect();
    let want: Vec<f64> = pairs
        .iter()
        .map(|&(n, m)| {
            if m {
                return 0.0;
            }
            let c = cats.iter().position(|c| *c == n.to_string()).map_or(cats.len() + 1, |i| i + 1);
            continuous_bin(&cuts, n as f64) as f64 + 1000.0 * c as f64
        })
        .collect();
    let rows: Vec<Vec<Value<'_>>> = pairs
        .iter()
        .map(|&(n, m)| vec![if m { Value::Missing } else { Value::from(n) }; 2])
        .collect();
    assert_same(&row_by_row(&m, &rows), &want, "integers, row by row");
    let col = Column::Integers { values: &ints, missing: Some(&missing) };
    assert_same(&batch(&m, &[col, col]), &want, "integers, batch");

    // Dictionary codes over the categories (negative = missing, too large = unknown).
    let categories: Vec<Value<'_>> = cats.iter().map(|s| Value::Text(s)).collect();
    let codes: Vec<i32> = input.codes.into_iter().take(500).collect();
    let want: Vec<f64> = codes
        .iter()
        .map(|&code| {
            let bin = match usize::try_from(code) {
                Err(_) => 0,
                Ok(i) if i < cats.len() => i + 1,
                Ok(_) => cats.len() + 1,
            };
            1000.0 * bin as f64
        })
        .collect();
    let nan = vec![f64::NAN; codes.len()];
    let cols = [Column::Numbers(&nan), Column::Codes { codes: &codes, categories: &categories }];
    assert_same(&batch(&m, &cols), &want, "codes");
});
