//! Training on arbitrary small data gives an error or a model with finite
//! scores: it never panics, and never leaves a NaN, an infinity or absurdly
//! large log odds behind.
//!
//! Every `Column` type, NaN, infinite and huge values, missing flags, codes
//! out of range, sample weights (zero, huge, negative, NaN), initial scores, every
//! objective, every kind of target
//! and label, and a target of the wrong length. Data, rounds and bags stay
//! small, so that an input trains in milliseconds.

#![no_main]

use arbitrary::Arbitrary;
use ebm::train::{EbmTrainer, RegressionObjective, Target};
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

#[derive(Debug, Clone, Copy, Arbitrary)]
enum Objective {
    Default,
    Poisson,
    Gamma,
    /// A variance power of 1 to 2, in 64ths.
    Tweedie(u8),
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
    init_scores: Option<Vec<Float>>,
    objective: Objective,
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
        .learning_rate(f64::from(s.learning_rate) / 128.0)
        .greedy_ratio(f64::from(s.greedy_ratio) / 16.0)
        .reg_lambda(f64::from(s.reg_lambda) / 16.0)
        .max_delta_step(f64::from(s.max_delta_step) / 16.0)
        .random_state(s.random_state)
        .feature_kinds(kinds)
}

/// Far more than the scores of a classifier can reach: at most 10 per boosting
/// step here, and a few dozen in the intercept. Regressors' depend on the target.
const MAX_LOG_ODDS: f64 = 1e5;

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
    let objective = match input.objective {
        Objective::Default => RegressionObjective::SquaredError,
        Objective::Poisson => RegressionObjective::Poisson,
        Objective::Gamma => RegressionObjective::Gamma,
        Objective::Tweedie(p) => RegressionObjective::Tweedie {
            variance_power: 1.0 + f64::from(p % 65) / 64.0,
        },
    };
    let trainer = trainer(&input.settings, input.regressor, &kinds).objective(objective);
    let weights = input.weights.as_ref().map(|w| {
        fill(w, n, 1.0, |w| match w {
            Weight::One => 1.0,
            Weight::Small(i) => f64::from(i) / 8.0,
            Weight::Any(f) => float(f),
        })
    });
    // As many scores per row as there are classes.
    let k = match &y {
        Target::Classes(y) => {
            let mut classes: Vec<String> = y.iter().map(|c| format!("{c:?}")).collect();
            classes.sort();
            classes.dedup();
            if classes.len() > 2 { classes.len() } else { 1 }
        }
        _ => 1,
    };
    let init = input.init_scores.as_ref().map(|s| fill(s, n * k, 0.0, float));
    let fitted = match (&weights, &init) {
        (None, None) => trainer.fit(names, &columns, y),
        (Some(w), None) => trainer.fit_weighted(names, &columns, y, w),
        (w, Some(init)) => {
            let ones = vec![1.0; n];
            let w = w.as_ref().unwrap_or(&ones);
            trainer.fit_from_scores(names, &columns, y, w, init)
        }
    };
    let model = match fitted {
        Ok(model) => model,
        // Bad input is reported as such: any other error means training
        // built a model that doesn't load.
        Err(Error::Training(_) | Error::MaskLength { .. }) => return,
        Err(e) => panic!("training failed with {e:?}"),
    };

    let max = if input.regressor || init.is_some() { f64::MAX } else { MAX_LOG_ODDS };
    let finite = |xs: &[f64], what: &str| {
        assert!(xs.iter().all(|x| x.abs() <= max), "{what}: {xs:?}");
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
