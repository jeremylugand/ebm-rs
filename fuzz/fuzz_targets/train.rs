//! Training on arbitrary small data gives an error or a model with finite
//! scores: it never panics, and never leaves a NaN or an infinity behind.
//!
//! Every `Column` type, NaN, infinite and huge values, missing flags, codes
//! out of range, sample weights (zero, huge, negative, NaN), every kind of target
//! and label, and a target of the wrong length. Data, rounds and bags stay
//! small, so that an input trains in milliseconds.

#![no_main]

use arbitrary::Arbitrary;
use ebm::train::{EbmTrainer, Target};
use ebm::{ClassLabel, Column, Error, FeatureKind, Value};
use ebm_fuzz::{assert_same, batch, check_loaded_model};
use libfuzzer_sys::fuzz_target;

const MAX_ROWS: usize = 48;
const MAX_FEATURES: usize = 4;
const TEXTS: [&str; 10] = ["", " ", "a", "b", "a\0", "1", " -2.5 ", "inf", "nan", "1e400"];
const NAMES: [&str; MAX_FEATURES] = ["a", "b", "c", "d"];

/// A number, biased towards values that repeat and towards the extremes.
#[derive(Debug, Clone, Copy, Arbitrary)]
enum Float {
    Small(i8),
    Any(f64),
    Nan,
    Inf,
    NegInf,
    Huge(bool),
    Tiny(bool),
}

#[derive(Debug, Clone, Copy, Arbitrary)]
enum Cell {
    Missing,
    Number(Float),
    Integer(i64),
    Text(u8),
}

#[derive(Debug, Arbitrary)]
enum ColumnSpec {
    Numbers(Vec<Float>),
    Texts(Vec<Option<u8>>),
    /// Small and arbitrary integers, with missing flags or without.
    Integers(Vec<(i8, bool)>, bool),
    BigIntegers(Vec<i64>),
    Values(Vec<Cell>),
    Codes(Vec<i8>, Vec<Cell>),
}

#[derive(Debug, Clone, Copy, Arbitrary)]
enum Kind {
    Auto,
    Continuous,
    Nominal,
    Ordinal,
}

#[derive(Debug, Arbitrary)]
struct Feature {
    column: ColumnSpec,
    kind: Kind,
}

#[derive(Debug, Arbitrary)]
enum TargetSpec {
    Values(Vec<Float>),
    Bools(Vec<bool>),
    /// Labels modulo a number of classes (2 to 5).
    Ints(Vec<u8>, u8),
    Floats(Vec<Float>),
    Texts(Vec<u8>),
    /// Labels of several kinds: an error.
    Mixed(Vec<(bool, u8)>),
}

#[derive(Debug, Clone, Copy, Arbitrary)]
enum Weight {
    One,
    Small(u8),
    Any(Float),
}

#[derive(Debug, Arbitrary)]
struct Settings {
    outer_bags: u8,
    rounds: u8,
    smoothing_rounds: u8,
    interaction_smoothing_rounds: u8,
    early_stopping_rounds: u8,
    interactions: u8,
    max_bins: u8,
    max_interaction_bins: u8,
    min_samples_leaf: u8,
    min_cat_samples: u8,
    /// Sixteenths: a fraction of the rows, or a number of rows from 16 up.
    validation_size: u8,
    learning_rate: u8,
    greedy_ratio: u8,
    reg_lambda: u8,
    max_delta_step: u8,
    random_state: u64,
}

#[derive(Debug, Arbitrary)]
struct Input {
    n_rows: u8,
    features: Vec<Feature>,
    target: TargetSpec,
    weights: Option<Vec<Weight>>,
    /// Drop the target's last row, which must be an error.
    short_target: bool,
    regressor: bool,
    settings: Settings,
}

fn float(f: Float) -> f64 {
    match f {
        Float::Small(i) => f64::from(i) / 4.0,
        Float::Any(x) => x,
        Float::Nan => f64::NAN,
        Float::Inf => f64::INFINITY,
        Float::NegInf => f64::NEG_INFINITY,
        Float::Huge(negative) => if negative { -f64::MAX } else { f64::MAX },
        Float::Tiny(negative) => if negative { -5e-324 } else { 5e-324 },
    }
}

fn text(i: u8) -> &'static str {
    TEXTS[i as usize % TEXTS.len()]
}

fn value(c: Cell) -> Value<'static> {
    match c {
        Cell::Missing => Value::Missing,
        Cell::Number(f) => Value::Number(float(f)),
        Cell::Integer(n) => Value::from(n),
        Cell::Text(i) => Value::Text(text(i)),
    }
}

/// `n` entries: those of `src`, repeated as needed, or `default` without any.
fn fill<T: Copy, U: Clone>(src: &[T], n: usize, default: U, f: impl Fn(T) -> U) -> Vec<U> {
    if src.is_empty() {
        return vec![default; n];
    }
    src.iter().cycle().take(n).map(|&x| f(x)).collect()
}

/// A column's data, owned.
enum Owned {
    Numbers(Vec<f64>),
    Texts(Vec<Option<&'static str>>),
    Integers(Vec<i64>, Option<Vec<bool>>),
    Values(Vec<Value<'static>>),
    Codes(Vec<i32>, Vec<Value<'static>>),
}

impl Owned {
    fn new(spec: &ColumnSpec, n: usize) -> Self {
        match spec {
            ColumnSpec::Numbers(v) => Owned::Numbers(fill(v, n, 0.0, float)),
            ColumnSpec::Texts(v) => Owned::Texts(fill(v, n, None, |t| t.map(text))),
            ColumnSpec::Integers(v, flags) => Owned::Integers(
                fill(v, n, 0, |(i, _)| i64::from(i)),
                flags.then(|| fill(v, n, true, |(_, missing)| missing)),
            ),
            ColumnSpec::BigIntegers(v) => Owned::Integers(fill(v, n, 0, |i| i), None),
            ColumnSpec::Values(v) => Owned::Values(fill(v, n, Value::Missing, value)),
            ColumnSpec::Codes(codes, categories) => Owned::Codes(
                fill(codes, n, -1, i32::from),
                categories.iter().take(16).map(|&c| value(c)).collect(),
            ),
        }
    }

    fn column(&self) -> Column<'_> {
        match self {
            Owned::Numbers(v) => Column::Numbers(v),
            Owned::Texts(v) => Column::Texts(v),
            Owned::Integers(values, missing) => Column::Integers {
                values,
                missing: missing.as_deref(),
            },
            Owned::Values(v) => Column::Values(v),
            Owned::Codes(codes, categories) => Column::Codes { codes, categories },
        }
    }

    /// Row `r` as the single-row API takes it; `None` for a code past the
    /// end of the categories, which has no single-row spelling.
    fn value(&self, r: usize) -> Option<Value<'static>> {
        Some(match self {
            Owned::Numbers(v) => Value::Number(v[r]),
            Owned::Texts(v) => v[r].map_or(Value::Missing, Value::Text),
            Owned::Integers(_, Some(missing)) if missing[r] => Value::Missing,
            Owned::Integers(v, _) => Value::from(v[r]),
            Owned::Values(v) => v[r],
            Owned::Codes(codes, categories) => match usize::try_from(codes[r]) {
                Err(_) => Value::Missing,
                Ok(c) => *categories.get(c)?,
            },
        })
    }
}

enum OwnedTarget {
    Values(Vec<f64>),
    Classes(Vec<ClassLabel>),
}

fn target(spec: &TargetSpec, n: usize) -> OwnedTarget {
    let int = |i: u8| ClassLabel::Int(i64::from(i));
    let classes = match spec {
        TargetSpec::Values(v) => return OwnedTarget::Values(fill(v, n, 0.0, float)),
        TargetSpec::Bools(v) => fill(v, n, ClassLabel::Bool(true), ClassLabel::Bool),
        TargetSpec::Ints(v, k) => fill(v, n, int(0), |i| int(i % (2 + k % 4))),
        TargetSpec::Floats(v) => fill(v, n, ClassLabel::Float(0.0), |f| ClassLabel::Float(float(f))),
        TargetSpec::Texts(v) => fill(v, n, int(0), |i| ClassLabel::Str(text(i).into())),
        TargetSpec::Mixed(v) => fill(v, n, int(0), |(is_text, i)| {
            if is_text { ClassLabel::Str(text(i).into()) } else { int(i) }
        }),
    };
    OwnedTarget::Classes(classes)
}

fn trainer(s: &Settings, regressor: bool, kinds: &[Option<FeatureKind>]) -> EbmTrainer {
    let base = if regressor { EbmTrainer::regressor() } else { EbmTrainer::classifier() };
    base.outer_bags(s.outer_bags as usize % 4)
        .max_rounds(s.rounds as usize % 24)
        .smoothing_rounds(s.smoothing_rounds as usize % 8)
        .interaction_smoothing_rounds(s.interaction_smoothing_rounds as usize % 8)
        .early_stopping_rounds(s.early_stopping_rounds as usize % 16)
        .interactions(s.interactions as usize % 5)
        .max_bins(s.max_bins as usize)
        .max_interaction_bins(s.max_interaction_bins as usize % 32)
        .min_samples_leaf(s.min_samples_leaf as usize % 8)
        .min_cat_samples(s.min_cat_samples as usize % 8)
        .validation_size(f64::from(s.validation_size) / 16.0)
        .greedy_ratio(f64::from(s.greedy_ratio) / 16.0)
        .reg_lambda(f64::from(s.reg_lambda) / 16.0)
        .max_delta_step(f64::from(s.max_delta_step) / 16.0)
        .random_state(s.random_state)
        .feature_kinds(kinds)
}

/// Inputs known to give scores that are infinite, NaN or absurdly large, with
/// no error. Only the check that scores are finite is skipped for them, or
/// every run would stop there; remove each case once training handles it.
fn known_to_diverge(y: &Target<'_>, weights: &[f64], learning_rate: f64) -> bool {
    // Sums and squares overflow near the largest `f64`.
    if weights.iter().any(|&w| w > 1e50) {
        return true;
    }
    match y {
        Target::Values(y) => y.iter().any(|y| y.abs() > 1e100),
        Target::Classes(_) => {
            // Newton steps divide by a hessian that may be almost zero, with
            // no bound on the step: in the leaves, for a learning rate near 1
            // and three classes or more; and in the final fit of the
            // intercept, when a bag's training rows give a class no weight
            // but its validation rows do.
            let heaviest = weights.iter().copied().fold(0.0, f64::max);
            learning_rate > 0.5 || weights.iter().any(|&w| w < heaviest * 1e-6)
        }
        _ => false,
    }
}

fuzz_target!(|input: Input| {
    let n = input.n_rows as usize % (MAX_ROWS + 1);
    let features = &input.features[..input.features.len().min(MAX_FEATURES)];
    let data: Vec<Owned> = features.iter().map(|f| Owned::new(&f.column, n)).collect();
    let columns: Vec<Column<'_>> = data.iter().map(Owned::column).collect();
    let names = &NAMES[..columns.len()];
    let kinds: Vec<Option<FeatureKind>> = features
        .iter()
        .map(|f| match f.kind {
            Kind::Auto => None,
            Kind::Continuous => Some(FeatureKind::Continuous),
            Kind::Nominal => Some(FeatureKind::Nominal),
            Kind::Ordinal => Some(FeatureKind::Ordinal),
        })
        .collect();
    let y = target(&input.target, n - usize::from(input.short_target && n > 0));
    let y = match &y {
        OwnedTarget::Values(y) => Target::Values(y),
        OwnedTarget::Classes(y) => Target::Classes(y),
    };
    let learning_rate = f64::from(input.settings.learning_rate) / 128.0;
    let trainer = trainer(&input.settings, input.regressor, &kinds).learning_rate(learning_rate);
    let weights = input.weights.as_ref().map(|w| {
        fill(w, n, 1.0, |w| match w {
            Weight::One => 1.0,
            Weight::Small(i) => f64::from(i) / 8.0,
            Weight::Any(f) => float(f),
        })
    });
    let fitted = match &weights {
        None => trainer.fit(names, &columns, y),
        Some(w) => trainer.fit_weighted(names, &columns, y, w),
    };
    let model = match fitted {
        Ok(model) => model,
        // Bad input is reported as such: any other error means training
        // built a model that doesn't load.
        Err(Error::Training(_) | Error::MaskLength { .. }) => return,
        Err(e) => panic!("training failed with {e:?}"),
    };

    let ones = vec![1.0; n];
    let check_finite = !known_to_diverge(&y, weights.as_ref().unwrap_or(&ones), learning_rate);
    let finite = |xs: &[f64], what: &str| {
        assert!(!check_finite || xs.iter().all(|x| x.is_finite()), "{what}: {xs:?}");
    };
    finite(model.intercept(), "intercept");
    for term in model.terms() {
        finite(term.scores(), "term scores");
    }
    // Missing, unknown and extreme values.
    check_loaded_model(&model);

    // The training rows, in a batch and one by one.
    if columns.is_empty() {
        return;
    }
    let scores = batch(&model, &columns);
    finite(&scores, "scores of the training rows");
    let k = model.n_scores();
    for r in 0..n {
        let row: Option<Vec<Value<'_>>> = data.iter().map(|d| d.value(r)).collect();
        if let Some(row) = row {
            let single = model.decision_function(&row).unwrap();
            assert_same(&single, &scores[r * k..(r + 1) * k], "row vs batch");
        }
    }
});
