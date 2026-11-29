//! On arbitrary models (feature types, binning levels, interactions up to
//! three features, binary, multiclass or regression) and arbitrary rows,
//! every scoring path agrees with scoring one row at a time:
//! batches of `Values`, `Numbers`, `Texts` and `Codes`, sequential and
//! parallel. Explanations add up to the score, and probabilities to 1.

#![no_main]

use arbitrary::Arbitrary;
use ebm::{Column, Ebm, Task, Value};
use ebm_fuzz::{assert_same, batch, json_float, model_json, row_by_row, value_columns};
use libfuzzer_sys::fuzz_target;
use serde_json::{Value as Json, json};

#[derive(Debug, Arbitrary)]
enum FeatureSpec {
    /// Cut points per binning level (1 or 2 levels).
    Continuous(Vec<f64>, Option<Vec<f64>>),
    Nominal(Vec<String>),
    Ordinal(Vec<String>),
}

#[derive(Debug, Arbitrary)]
enum Output {
    Regression,
    LogRegression,
    Binary,
    Multiclass,
}

#[derive(Debug, Clone, Copy, Arbitrary)]
enum Cell {
    Missing,
    Number(f64),
    Integer(i64),
    /// An index into the feature's categories (possibly past the end).
    Category(u8),
    Text(u8),
}

#[derive(Debug, Arbitrary)]
struct Input {
    output: Output,
    features: Vec<FeatureSpec>,
    /// Feature indices per term (taken modulo the feature count).
    terms: Vec<Vec<u8>>,
    /// Source of score values, cycled through.
    scores: Vec<i16>,
    rows: Vec<Vec<Cell>>,
}

const TEXTS: [&str; 9] = ["", " ", "1.5", " -2 ", "inf", "-inf", "1e+16", "1e-05", "not a number"];

fn cuts(raw: &[f64]) -> Vec<Json> {
    let mut c: Vec<f64> = raw.iter().copied().filter(|x| !x.is_nan()).take(64).collect();
    c.sort_by(f64::total_cmp);
    c.dedup_by(|a, b| a == b);
    c.into_iter().map(json_float).collect()
}

fn categories(raw: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for c in raw.iter().take(16) {
        if !out.contains(c) {
            out.push(c.clone());
        }
    }
    out
}

/// Nested JSON scores of the given shape, drawn from `src`.
fn nested(shape: &[usize], src: &mut impl Iterator<Item = f64>) -> Json {
    match shape.split_first() {
        None => json_float(src.next().unwrap()),
        Some((&n, rest)) => Json::Array((0..n).map(|_| nested(rest, src)).collect()),
    }
}

fuzz_target!(|input: Input| {
    let n_features = input.features.len().clamp(1, 6);
    let mut names = Vec::new();
    let mut features = Vec::new();
    let mut bins_per_level: Vec<Vec<usize>> = Vec::new();
    let mut cats_of: Vec<Vec<String>> = Vec::new();
    for (i, spec) in input.features.iter().take(n_features).enumerate() {
        let name = format!("f{i}");
        let (feature, bins, cats) = match spec {
            FeatureSpec::Continuous(a, b) => {
                let mut levels = vec![cuts(a)];
                if let Some(b) = b {
                    levels.push(cuts(b));
                }
                let bins = levels.iter().map(|l| l.len() + 3).collect();
                (json!({"name": name, "type": "continuous", "cuts": levels}), bins, vec![])
            }
            FeatureSpec::Nominal(c) | FeatureSpec::Ordinal(c) => {
                let kind = if matches!(spec, FeatureSpec::Nominal(_)) { "nominal" } else { "ordinal" };
                let c = categories(c);
                let bins = vec![c.len() + 2];
                (json!({"name": name, "type": kind, "categories": [c]}), bins, c)
            }
        };
        names.push(name);
        features.push(feature);
        bins_per_level.push(bins);
        cats_of.push(cats);
    }
    if features.is_empty() {
        names.push("f0".into());
        features.push(json!({"name": "f0", "type": "continuous", "cuts": [[0.0]]}));
        bins_per_level.push(vec![4]);
        cats_of.push(vec![]);
    }
    let n_features = features.len();

    let (output, k) = match input.output {
        Output::Regression => (json!({"task": "regression", "link": "identity"}), 1),
        Output::LogRegression => (json!({"task": "regression", "link": "log"}), 1),
        Output::Binary => (json!({"task": "classification", "classes": [0, 1], "link": "logit"}), 1),
        Output::Multiclass => (
            json!({"task": "classification", "classes": ["a", "b", "c"], "link": "mlogit"}),
            3,
        ),
    };

    // Small, mostly finite scores so sums stay comparable.
    let pool: Vec<f64> = if input.scores.is_empty() {
        vec![0.5]
    } else {
        input.scores.iter().map(|&s| s as f64 / 64.0).collect()
    };
    let mut src = pool.iter().copied().cycle();
    let mut terms = Vec::new();
    for t in input.terms.iter().take(8) {
        let mut fs: Vec<usize> = Vec::new();
        for &f in t.iter().take(3) {
            let f = f as usize % n_features;
            if !fs.contains(&f) {
                fs.push(f);
            }
        }
        if fs.is_empty() {
            continue;
        }
        let mut shape: Vec<usize> = fs
            .iter()
            .map(|&f| {
                let levels = &bins_per_level[f];
                levels[levels.len().min(fs.len()) - 1]
            })
            .collect();
        if k > 1 {
            shape.push(k);
        }
        let term_features: Vec<&str> = fs.iter().map(|&f| names[f].as_str()).collect();
        terms.push(json!({"term_features": term_features, "scores": nested(&shape, &mut src)}));
    }
    let intercept: Vec<f64> = (0..k).map(|i| i as f64 * 0.25 - 0.1).collect();
    let text = model_json(output, &intercept, features, terms);
    let m = Ebm::from_json_str(&text).expect("a well-formed model loads");

    let rows: Vec<Vec<Value<'_>>> = input
        .rows
        .iter()
        .take(300)
        .map(|r| {
            (0..n_features)
                .map(|j| match r.get(j).copied().unwrap_or(Cell::Missing) {
                    Cell::Missing => Value::Missing,
                    Cell::Number(x) => Value::Number(x),
                    Cell::Integer(n) => Value::from(n),
                    Cell::Category(i) => cats_of[j]
                        .get(i as usize)
                        .map_or(Value::Text("never seen"), |s| Value::Text(s)),
                    Cell::Text(i) => Value::Text(TEXTS[i as usize % TEXTS.len()]),
                })
                .collect()
        })
        .collect();
    let want = row_by_row(&m, &rows);

    // Batch of Values.
    let columns = value_columns(&rows, n_features);
    let cols: Vec<Column<'_>> = columns.iter().map(|c| Column::Values(c)).collect();
    assert_same(&batch(&m, &cols), &want, "values batch");

    // The same data through the typed column paths.
    let numbers: Vec<Vec<f64>> = columns
        .iter()
        .map(|c| c.iter().map(|v| if let Value::Number(x) = v { *x } else { f64::NAN }).collect())
        .collect();
    let texts: Vec<Vec<Option<&str>>> = columns
        .iter()
        .map(|c| c.iter().map(|v| if let Value::Text(s) = v { Some(*s) } else { None }).collect())
        .collect();
    let mut dicts: Vec<(Vec<i32>, Vec<Value<'_>>)> = Vec::new();
    for c in &columns {
        let mut uniq: Vec<Value<'_>> = Vec::new();
        let codes = c
            .iter()
            .map(|v| {
                if matches!(v, Value::Missing) {
                    return -1;
                }
                let i = uniq.iter().position(|u| u == v || matches!((u, v), (Value::Number(a), Value::Number(b)) if a.is_nan() && b.is_nan()));
                i.unwrap_or_else(|| {
                    uniq.push(*v);
                    uniq.len() - 1
                }) as i32
            })
            .collect();
        dicts.push((codes, uniq));
    }
    let integers: Vec<(Vec<i64>, Vec<bool>)> = columns
        .iter()
        .map(|c| {
            c.iter()
                .map(|v| match v {
                    Value::Integer(n) => (i64::try_from(*n).unwrap(), false),
                    _ => (0, true),
                })
                .unzip()
        })
        .collect();
    let typed: Vec<Column<'_>> = (0..n_features)
        .map(|j| {
            let col = &columns[j];
            if col.iter().all(|v| matches!(v, Value::Integer(_) | Value::Missing)) {
                Column::Integers { values: &integers[j].0, missing: Some(&integers[j].1) }
            } else if col.iter().all(|v| matches!(v, Value::Number(_) | Value::Missing)) {
                Column::Numbers(&numbers[j])
            } else if col.iter().all(|v| matches!(v, Value::Text(_) | Value::Missing)) {
                Column::Texts(&texts[j])
            } else {
                Column::Codes { codes: &dicts[j].0, categories: &dicts[j].1 }
            }
        })
        .collect();
    assert_same(&batch(&m, &typed), &want, "typed batch");
    let codes: Vec<Column<'_>> = dicts
        .iter()
        .map(|(codes, categories)| Column::Codes { codes, categories })
        .collect();
    assert_same(&batch(&m, &codes), &want, "codes batch");

    // Explanations add up to the score; probabilities to 1.
    let n_terms = m.term_names().count();
    let explained = m.explain_batch(&cols).unwrap();
    assert_eq!(explained.len(), rows.len() * n_terms * k);
    for (r, row) in rows.iter().enumerate() {
        let e = m.explain(row).unwrap();
        let flat: Vec<f64> = e.contributions.iter().flatten().copied().collect();
        assert_same(&explained[r * n_terms * k..(r + 1) * n_terms * k], &flat, "explain batch");
        for s in 0..k {
            let total = e.intercept[s] + e.contributions.iter().map(|c| c[s]).sum::<f64>();
            let score = want[r * k + s];
            assert!((total - score).abs() <= 1e-9 * (1.0 + score.abs()), "explain sums to {total}, score {score}");
        }
        if let Task::Classification { .. } = m.task() {
            let p = m.predict_proba(row).unwrap();
            let sum: f64 = p.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9 && p.iter().all(|x| (0.0..=1.0).contains(x)), "probabilities {p:?}");
        }
    }
    if let Task::Classification { .. } = m.task() {
        let p = m.predict_proba_batch(&cols).unwrap();
        let p_par = m.predict_proba_batch_par(&cols).unwrap();
        assert_same(&p_par, &p, "predict_proba parallel");
    }
});
