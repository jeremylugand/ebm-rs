//! Training models in Rust (feature `train`).
#![cfg(feature = "train")]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ebm::train::{EbmTrainer, Progress, RegressionObjective, Stage, Target};
use ebm::{ClassLabel, Column, Ebm, Error, FeatureKind, Link, Task};

/// A deterministic stream of floats in [0, 1).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

const COLORS: [&str; 4] = ["red", "green", "blue", "violet"];

/// Rows with a continuous feature `x` (5% missing), a nominal `color`
/// and a noise feature, plus each row's true additive score.
struct Synthetic {
    x: Vec<f64>,
    color: Vec<Option<&'static str>>,
    noise: Vec<f64>,
    score: Vec<f64>,
}

impl Synthetic {
    fn new(n: usize, seed: u64) -> Self {
        let mut rng = Lcg(seed);
        let mut s = Synthetic {
            x: Vec::new(),
            color: Vec::new(),
            noise: Vec::new(),
            score: Vec::new(),
        };
        for _ in 0..n {
            let x = rng.next() * 10.0;
            let missing = rng.next() < 0.05;
            let c = (rng.next() * 4.0) as usize;
            let effect_x = if missing { 1.0 } else { (x - 5.0) * 0.4 };
            let effect_c = [0.0, 1.0, -1.0, 0.5][c];
            s.x.push(if missing { f64::NAN } else { x });
            s.color.push(Some(COLORS[c]));
            s.noise.push(rng.next());
            s.score.push(effect_x + effect_c);
        }
        s
    }

    fn columns(&self) -> [Column<'_>; 3] {
        [
            Column::Numbers(&self.x),
            Column::Texts(&self.color),
            Column::Numbers(&self.noise),
        ]
    }
}

const NAMES: [&str; 3] = ["x", "color", "noise"];

fn fast(trainer: EbmTrainer) -> EbmTrainer {
    trainer.outer_bags(4).max_rounds(2000)
}

fn binary_labels(data: &Synthetic, seed: u64) -> Vec<ClassLabel> {
    let mut rng = Lcg(seed);
    data.score
        .iter()
        .map(|&s| {
            let p = 1.0 / (1.0 + (-s).exp());
            ClassLabel::Int(i64::from(rng.next() < p))
        })
        .collect()
}

fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut n) = (0.0, 0.0);
    for x in xs {
        sum += x;
        n += 1.0;
    }
    sum / n
}

#[test]
fn regression_recovers_additive_shapes() {
    let train = Synthetic::new(4000, 1);
    let mut rng = Lcg(2);
    let y: Vec<f64> = train
        .score
        .iter()
        .map(|s| s + (rng.next() - 0.5) * 0.5)
        .collect();
    let model = fast(EbmTrainer::regressor())
        .fit(&NAMES, &train.columns(), Target::Values(&y))
        .unwrap();
    assert_eq!(model.link(), Link::Identity);
    assert_eq!(model.task(), &Task::Regression);
    assert_eq!(model.feature_kind(0), Some(FeatureKind::Continuous));
    assert_eq!(model.feature_kind(1), Some(FeatureKind::Nominal));

    let test = Synthetic::new(2000, 3);
    let pred = model.decision_function_batch(&test.columns()).unwrap();
    let mse = mean(pred.iter().zip(&test.score).map(|(p, s)| (p - s).powi(2)));
    let var = {
        let m = mean(test.score.iter().copied());
        mean(test.score.iter().map(|s| (s - m).powi(2)))
    };
    assert!(mse < 0.03 * var, "mse {mse}, variance {var}");

    // The color shape: red 0, green 1, blue -1, violet 0.5, up to a constant.
    let color = model.term(1).unwrap().scores().to_vec();
    let bin = |c: &str| model.feature(1).unwrap().binning(0).unwrap().bin(c.into());
    let red = color[bin("red")];
    for (c, effect) in [("green", 1.0), ("blue", -1.0), ("violet", 0.5)] {
        let got = color[bin(c)] - red;
        assert!((got - effect).abs() < 0.1, "{c}: {got} vs {effect}");
    }
    // The noise term stays small.
    let noise = model.term(2).unwrap().scores();
    assert!(noise.iter().all(|s| s.abs() < 0.1), "{noise:?}");
}

#[test]
fn binary_classification_beats_the_prior() {
    let train = Synthetic::new(5000, 4);
    let labels = binary_labels(&train, 5);
    let model = fast(EbmTrainer::classifier())
        .fit(&NAMES, &train.columns(), Target::Classes(&labels))
        .unwrap();
    assert_eq!(model.link(), Link::Logit);
    assert_eq!(
        model.task(),
        &Task::Classification {
            classes: vec![ClassLabel::Int(0), ClassLabel::Int(1)]
        }
    );

    let test = Synthetic::new(5000, 6);
    let test_labels = binary_labels(&test, 7);
    let proba = model.predict_proba_batch(&test.columns()).unwrap();
    let log_loss = |p1: &dyn Fn(usize) -> f64| {
        mean((0..test_labels.len()).map(|i| {
            let p = p1(i).clamp(1e-15, 1.0 - 1e-15);
            if test_labels[i] == ClassLabel::Int(1) {
                -p.ln()
            } else {
                -(1.0 - p).ln()
            }
        }))
    };
    let model_loss = log_loss(&|i| proba[2 * i + 1]);
    let best_loss = log_loss(&|i| 1.0 / (1.0 + (-test.score[i]).exp()));
    let prior = mean(
        test_labels
            .iter()
            .map(|l| f64::from(*l == ClassLabel::Int(1))),
    );
    let prior_loss = log_loss(&|_| prior);
    // Close to the true model, far from the prior.
    assert!(
        model_loss < best_loss + 0.01,
        "{model_loss} vs best {best_loss}"
    );
    assert!(
        model_loss < prior_loss - 0.1,
        "{model_loss} vs prior {prior_loss}"
    );
}

#[test]
fn multiclass_learns_each_class() {
    let train = Synthetic::new(3000, 8);
    let class_of = |s: f64| match s {
        s if s < -0.5 => "low",
        s if s < 0.8 => "mid",
        _ => "high",
    };
    let labels: Vec<ClassLabel> = train
        .score
        .iter()
        .map(|&s| ClassLabel::Str(class_of(s).into()))
        .collect();
    let model = fast(EbmTrainer::classifier())
        .fit(&NAMES, &train.columns(), Target::Classes(&labels))
        .unwrap();
    assert_eq!(model.link(), Link::Mlogit);
    assert_eq!(model.n_scores(), 3);

    let test = Synthetic::new(2000, 9);
    let preds = model.predict_batch(&test.columns()).unwrap();
    let accuracy = mean(preds.iter().zip(&test.score).map(|(p, &s)| {
        let expected = ClassLabel::Str(class_of(s).into());
        f64::from(matches!(p, ebm::Prediction::Class(c) if **c == expected))
    }));
    assert!(accuracy > 0.85, "accuracy {accuracy}");
}

/// With K classes, a step is the Newton step times (K - 1) / K, and
/// `min_hessian` applies to each class, as in `interpret`.
#[test]
fn multiclass_steps_follow_interpret() {
    // Each class has a third of the rows. On either side of the cut, one class
    // has 10 rows of 15, and another none: gradients of -5 and 5, hessians of
    // 15 * 1/3 * 2/3, so Newton steps of 1.5 and -1.5.
    let x: Vec<f64> = (0..30).map(|r| f64::from(r / 15)).collect();
    let labels: Vec<ClassLabel> = (0..30).map(|r| ClassLabel::Int(r / 10)).collect();
    let fit = |min_hessian: f64| {
        EbmTrainer::classifier()
            .interactions(0)
            .outer_bags(1)
            .validation_size(0.0)
            .max_rounds(1)
            .smoothing_rounds(0)
            .greedy_ratio(0.0)
            .learning_rate(1.0)
            .min_hessian(min_hessian)
            .fit(&["x"], &[Column::Numbers(&x)], Target::Classes(&labels))
            .unwrap()
    };
    // The missing bin, both values, the unknown bin.
    let expected = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
    ];
    let model = fit(3.0);
    let scores = model.term(0).unwrap().scores();
    assert_eq!(scores.len(), 12);
    for (got, want) in scores.iter().zip(expected.as_flattened()) {
        assert!((got - want).abs() < 1e-12, "{scores:?}");
    }

    // Each class has a hessian of 3.33 on either side, and their sum is 10.
    let model = fit(4.0);
    let scores = model.term(0).unwrap().scores();
    assert!(scores.iter().all(|s| s.abs() < 1e-12), "{scores:?}");
}

/// Without bagging, the order of the rows changes nothing: with several
/// classes, categories must not be ordered by rounding errors.
#[test]
fn row_order_does_not_matter_for_nominal_features() {
    let n = 600;
    let category = |r: usize| r * 7 % 10;
    // A number too, so that the rows of a category have different gradients.
    let number = |r: usize| (r as f64 * 0.37).sin();
    let class = |r: usize| {
        let noise = r * r % 5;
        (category(r) + noise + usize::from(number(r) > 0.2)) % 3
    };
    let fit = |rows: &[usize]| {
        let c: Vec<String> = rows.iter().map(|&r| format!("c{}", category(r))).collect();
        let c: Vec<Option<&str>> = c.iter().map(|c| Some(c.as_str())).collect();
        let x: Vec<f64> = rows.iter().map(|&r| number(r)).collect();
        let labels: Vec<ClassLabel> = rows
            .iter()
            .map(|&r| ClassLabel::Int(class(r) as i64))
            .collect();
        EbmTrainer::classifier()
            .interactions(0)
            .outer_bags(1)
            .validation_size(0.0)
            .max_rounds(100)
            .smoothing_rounds(0)
            .fit(
                &["c", "x"],
                &[Column::Texts(&c), Column::Numbers(&x)],
                Target::Classes(&labels),
            )
            .unwrap()
    };
    let rows: Vec<usize> = (0..n).collect();
    // 271 and 600 have no common factor: every row, in another order.
    let mixed: Vec<usize> = (0..n).map(|r| r * 271 % n).collect();
    let (a, b) = (fit(&rows), fit(&mixed));
    for t in 0..2 {
        let (a, b) = (a.term(t).unwrap(), b.term(t).unwrap());
        for (x, y) in a.scores().iter().zip(b.scores()) {
            assert!((x - y).abs() < 1e-9, "term {t}: {x} and {y}");
        }
    }
}

#[test]
fn same_seed_same_model() {
    let data = Synthetic::new(1000, 10);
    let labels = binary_labels(&data, 11);
    let fit = |seed| {
        fast(EbmTrainer::classifier())
            .random_state(seed)
            .fit(&NAMES, &data.columns(), Target::Classes(&labels))
            .unwrap()
            .to_json_string()
            .unwrap()
    };
    assert_eq!(fit(1), fit(1));
    assert_ne!(fit(1), fit(2));
}

#[test]
fn trained_model_round_trips_through_json() {
    let data = Synthetic::new(800, 12);
    let labels = binary_labels(&data, 13);
    let model = fast(EbmTrainer::classifier())
        .fit(&NAMES, &data.columns(), Target::Classes(&labels))
        .unwrap();
    let back = Ebm::from_json_str(&model.to_json_string().unwrap()).unwrap();
    assert_eq!(
        model.decision_function_batch(&data.columns()).unwrap(),
        back.decision_function_batch(&data.columns()).unwrap()
    );
    // What interpret keeps of the bags is there too.
    let term = model.term(0).unwrap();
    assert_eq!(
        term.standard_deviations().unwrap().len(),
        term.scores().len()
    );
    let weights = term.bin_weights().unwrap();
    assert_eq!(weights.iter().sum::<f64>(), 800.0);
}

#[test]
fn terms_are_centered_on_the_training_data() {
    let data = Synthetic::new(1500, 14);
    let y: Vec<f64> = data.score.clone();
    let model = fast(EbmTrainer::regressor())
        .fit(&NAMES, &data.columns(), Target::Values(&y))
        .unwrap();
    for term in model.terms() {
        let weights = term.bin_weights().unwrap();
        let mean: f64 = term
            .scores()
            .iter()
            .zip(weights)
            .map(|(s, w)| s * w)
            .sum::<f64>()
            / weights.iter().sum::<f64>();
        assert!(mean.abs() < 1e-9, "{}: {mean}", term.name());
    }
    // The intercept is then the mean residual: predictions are unbiased.
    let pred = model.decision_function_batch(&data.columns()).unwrap();
    let bias = mean(pred.iter().zip(&y).map(|(p, y)| p - y));
    assert!(bias.abs() < 1e-9, "{bias}");
}

#[test]
fn sample_weights_count_like_repeated_rows() {
    let data = Synthetic::new(600, 15);
    let y: Vec<f64> = data.score.clone();
    let weights: Vec<f64> = (0..600).map(|i| f64::from(i % 3 + 1)).collect();
    let model = fast(EbmTrainer::regressor())
        .fit_weighted(&NAMES, &data.columns(), Target::Values(&y), &weights)
        .unwrap();
    let total: f64 = model.term(0).unwrap().bin_weights().unwrap().iter().sum();
    assert_eq!(total, weights.iter().sum::<f64>());
}

#[test]
fn feature_kinds_can_be_chosen() {
    let data = Synthetic::new(300, 16);
    let y = data.score.clone();
    let codes: Vec<i64> = (0..300).map(|i| i % 5).collect();
    let columns = [
        Column::Numbers(&data.x),
        Column::Integers {
            values: &codes,
            missing: None,
        },
    ];
    let model = fast(EbmTrainer::regressor())
        .feature_kinds(&[None, Some(FeatureKind::Nominal)])
        .fit(&["x", "code"], &columns, Target::Values(&y))
        .unwrap();
    assert_eq!(model.feature_kind(1), Some(FeatureKind::Nominal));
    // Integer categories are spelled as their digits, so they score as integers.
    assert_eq!(model.feature(1).unwrap().binning(0).unwrap().n_bins(), 7);
    let one = model.decision_function(&[ebm::Value::Number(5.0), ebm::Value::Integer(3)]);
    let two = model.decision_function(&[ebm::Value::Number(5.0), ebm::Value::Text("3")]);
    assert_eq!(one.unwrap(), two.unwrap());
}

#[test]
fn bad_input_is_an_error() {
    let x = [1.0, 2.0, 3.0];
    let cols = [Column::Numbers(&x)];
    let y = [1.0, 2.0, 3.0];
    let labels = [ClassLabel::Int(0), ClassLabel::Int(1), ClassLabel::Int(0)];
    let single = [ClassLabel::Int(1), ClassLabel::Int(1), ClassLabel::Int(1)];
    let mixed = [
        ClassLabel::Int(0),
        ClassLabel::Str("a".into()),
        ClassLabel::Int(0),
    ];
    let training_error = |r: Result<Ebm, Error>| matches!(r, Err(Error::Training(_)));

    let reg = EbmTrainer::regressor();
    let clf = EbmTrainer::classifier();
    assert!(training_error(reg.fit(
        &["x"],
        &cols,
        Target::Classes(&labels)
    )));
    assert!(training_error(clf.fit(&["x"], &cols, Target::Values(&y))));
    assert!(training_error(clf.fit(
        &["x"],
        &cols,
        Target::Classes(&single)
    )));
    assert!(training_error(clf.fit(
        &["x"],
        &cols,
        Target::Classes(&mixed)
    )));
    assert!(training_error(reg.fit(
        &["x", "y"],
        &cols,
        Target::Values(&y)
    )));
    assert!(training_error(reg.fit(
        &["x"],
        &cols,
        Target::Values(&y[..2])
    )));
    assert!(training_error(reg.fit(
        &["x"],
        &cols,
        Target::Values(&[1.0, f64::NAN, 2.0])
    )));
    let texts = [Some("1"), Some("two"), None];
    assert!(training_error(
        reg.clone()
            .feature_kinds(&[Some(FeatureKind::Continuous)])
            .fit(&["x"], &[Column::Texts(&texts)], Target::Values(&y))
    ));
    assert!(training_error(
        reg.clone()
            .feature_kinds(&[Some(FeatureKind::Ordinal)])
            .fit(&["x"], &cols, Target::Values(&y))
    ));
    assert!(training_error(reg.clone().outer_bags(0).fit(
        &["x"],
        &cols,
        Target::Values(&y)
    )));
    let two = [Column::Numbers(&x), Column::Numbers(&x)];
    assert!(training_error(reg.fit(
        &["x", "x"],
        &two,
        Target::Values(&y)
    )));
    assert!(training_error(reg.fit(
        &["x"],
        &[Column::Numbers(&x[..2])],
        Target::Values(&y)
    )));
    let integers = [Column::Integers {
        values: &[1, 2, 3],
        missing: Some(&[false, true]),
    }];
    assert!(matches!(
        reg.fit(&["x"], &integers, Target::Values(&y)),
        Err(Error::MaskLength { .. })
    ));
    assert!(training_error(reg.fit(
        &["x"],
        &[Column::Numbers(&[])],
        Target::Values(&[])
    )));
    for weights in [[1.0, -1.0, 1.0], [1.0, f64::NAN, 1.0], [0.0; 3]] {
        assert!(training_error(reg.fit_weighted(
            &["x"],
            &cols,
            Target::Values(&y),
            &weights
        )));
    }
    for bad in [
        reg.clone().max_bins(2),
        reg.clone().learning_rate(0.0),
        reg.clone().validation_size(-0.1),
    ] {
        assert!(training_error(bad.fit(&["x"], &cols, Target::Values(&y))));
    }
    let nan = [
        ClassLabel::Float(0.0),
        ClassLabel::Float(f64::NAN),
        ClassLabel::Float(1.0),
    ];
    assert!(training_error(clf.fit(
        &["x"],
        &cols,
        Target::Classes(&nan)
    )));
}

#[test]
fn float_labels_and_validation_sizes() {
    let data = Synthetic::new(300, 3);
    let labels: Vec<ClassLabel> = binary_labels(&data, 4)
        .into_iter()
        .map(|l| ClassLabel::Float(if l == ClassLabel::Int(1) { 2.5 } else { -1.0 }))
        .collect();
    let cols = data.columns();
    for trainer in [
        EbmTrainer::classifier().validation_size(0.0),
        EbmTrainer::classifier().validation_size(30.0),
    ] {
        let model = fast(trainer.interactions_per_feature(0.0))
            .fit(&NAMES, &cols, Target::Classes(&labels))
            .unwrap();
        assert_eq!(
            model.task(),
            &Task::Classification {
                classes: vec![ClassLabel::Float(-1.0), ClassLabel::Float(2.5)]
            }
        );
        assert_eq!(model.n_terms(), NAMES.len());
    }
}

#[test]
fn tiny_and_degenerate_data_train() {
    // Constant feature, all-missing feature, two rows.
    let constant = [1.0, 1.0];
    let missing = [f64::NAN, f64::NAN];
    let labels = [ClassLabel::Bool(false), ClassLabel::Bool(true)];
    let cols = [Column::Numbers(&constant), Column::Numbers(&missing)];
    let model = EbmTrainer::classifier()
        .outer_bags(2)
        .fit(&["c", "m"], &cols, Target::Classes(&labels))
        .unwrap();
    let p = model.predict_proba_batch(&cols).unwrap();
    assert!(p.iter().all(|p| p.is_finite()));
}

/// `y = sign(a * b)`: a pure interaction, which main effects cannot fit.
fn checkerboard(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = Lcg(seed);
    let (mut a, mut b, mut c, mut y) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let (x1, x2) = (rng.next() * 2.0 - 1.0, rng.next() * 2.0 - 1.0);
        a.push(x1);
        b.push(x2);
        c.push(rng.next());
        y.push((x1 * x2).signum());
    }
    (a, b, c, y)
}

#[test]
fn pairs_capture_an_interaction() {
    let (a, b, c, y) = checkerboard(3000, 21);
    let columns = [
        Column::Numbers(&a),
        Column::Numbers(&b),
        Column::Numbers(&c),
    ];
    let names = ["a", "b", "c"];
    let (ta, tb, tc, ty) = checkerboard(2000, 22);
    let test = [
        Column::Numbers(&ta),
        Column::Numbers(&tb),
        Column::Numbers(&tc),
    ];
    let mse = |model: &Ebm| {
        let pred = model.decision_function_batch(&test).unwrap();
        mean(pred.iter().zip(&ty).map(|(p, y)| (p - y).powi(2)))
    };

    let mains = fast(EbmTrainer::regressor())
        .interactions(0)
        .fit(&names, &columns, Target::Values(&y))
        .unwrap();
    assert_eq!(mains.n_terms(), 3);
    assert!(mse(&mains) > 0.8, "mains only: {}", mse(&mains));

    let one = fast(EbmTrainer::regressor())
        .interactions(1)
        .fit(&names, &columns, Target::Values(&y))
        .unwrap();
    assert_eq!(one.n_terms(), 4);
    assert_eq!(one.term(3).unwrap().name(), "a & b");
    assert!(mse(&one) < 0.15, "with the pair: {}", mse(&one));

    // The default asks for 5 pairs per feature: every pair of 3 features.
    let all = fast(EbmTrainer::regressor())
        .fit(&names, &columns, Target::Values(&y))
        .unwrap();
    let pair_names: Vec<&str> = all.terms().skip(3).map(|t| t.name()).collect();
    assert_eq!(pair_names, ["a & b", "a & c", "b & c"]);

    // A classifier finds it too, and the JSON keeps both binning levels.
    let labels: Vec<ClassLabel> = y
        .iter()
        .map(|&v| ClassLabel::Int(i64::from(v > 0.0)))
        .collect();
    let clf = fast(EbmTrainer::classifier())
        .interactions(1)
        .fit(&names, &columns, Target::Classes(&labels))
        .unwrap();
    let proba = clf.predict_proba_batch(&test).unwrap();
    let correct = proba
        .chunks(2)
        .zip(&ty)
        .filter(|(p, y)| (p[1] > 0.5) == (**y > 0.0))
        .count();
    assert!(correct as f64 / ty.len() as f64 > 0.9, "accuracy {correct}");
    let reloaded = Ebm::from_json_str(&clf.to_json_string().unwrap()).unwrap();
    assert_eq!(
        reloaded.predict_proba_batch(&test).unwrap(),
        clf.predict_proba_batch(&test).unwrap()
    );
}

/// The largest intercept or term score, in absolute value.
fn largest_score(model: &Ebm) -> f64 {
    let scores = model.terms().flat_map(|t| t.scores());
    let largest = |max: f64, s: &f64| {
        assert!(s.is_finite(), "{s}");
        max.max(s.abs())
    };
    model.intercept().iter().chain(scores).fold(0.0, largest)
}

/// Most bags have no training weight for a class whose rows weigh 0 but for
/// one, so they start it from almost no probability. The final intercept
/// still gives each class its share of the weight.
#[test]
fn a_class_with_little_weight_keeps_its_share() {
    let n = 200;
    let x: Vec<f64> = (0..n).map(|i| f64::from(i * 7919 % 101)).collect();
    let weights: Vec<f64> = (0..n)
        .map(|i| f64::from(u8::from(i % 20 != 0 || i == 0)))
        .collect();
    let total: f64 = weights.iter().sum();
    for k in [2, 3] {
        let last = k as i32 - 1;
        let class = |i: i32| if i % 20 == 0 { last } else { i % last };
        let y: Vec<ClassLabel> = (0..n).map(|i| ClassLabel::Int(class(i).into())).collect();
        for seed in [1, 42] {
            let columns = [Column::Numbers(&x)];
            let model = EbmTrainer::classifier()
                .random_state(seed)
                .fit_weighted(&["x"], &columns, Target::Classes(&y), &weights)
                .unwrap();
            assert!(largest_score(&model) < 50.0, "{:?}", model.intercept());
            let proba = model.predict_proba_batch(&columns).unwrap();
            let (mut predicted, mut actual) = (vec![0.0; k], vec![0.0; k]);
            for (i, &w) in (0..n).zip(&weights) {
                actual[class(i) as usize] += w / total;
                for c in 0..k {
                    predicted[c] += proba[i as usize * k + c] * w / total;
                }
            }
            for (p, a) in predicted.iter().zip(&actual) {
                assert!((p - a).abs() < 1e-5, "{predicted:?} for {actual:?}");
            }
        }
    }
}

/// Newton steps don't overshoot further and further with a high learning rate.
#[test]
fn a_high_learning_rate_does_not_diverge() {
    let trainer = EbmTrainer::classifier()
        .outer_bags(1)
        .min_samples_leaf(1)
        .validation_size(0.0);
    let x = [0., 1., 1., 1., 2., 0., 1., 1.];
    let y = [1, 1, 3, 0, 1, 2, 1, 1].map(ClassLabel::Int);
    for rounds in [3, 11, 100] {
        let model = trainer
            .clone()
            .max_rounds(rounds)
            .learning_rate(1.0)
            .fit(&["x"], &[Column::Numbers(&x)], Target::Classes(&y))
            .unwrap();
        let largest = largest_score(&model);
        assert!(largest < 500.0, "{rounds} rounds: {largest}");
    }

    let mut rng = Lcg(61);
    let mut below = |n: usize| (rng.next() * n as f64) as usize;
    for i in 0..150 {
        let k = 2 + i % 3;
        let n = 8 + below(24);
        let a: Vec<f64> = (0..n).map(|_| below(4) as f64).collect();
        let b: Vec<f64> = (0..n).map(|_| below(4) as f64).collect();
        let y: Vec<ClassLabel> = (0..n)
            .map(|r| ClassLabel::Int(if r < k { r } else { below(k) } as i64))
            .collect();
        let model = trainer
            .clone()
            .interactions(i % 2)
            .max_rounds(30)
            .learning_rate(if i % 4 < 2 { 1.0 } else { 1.5 })
            .fit(
                &["a", "b"],
                &[Column::Numbers(&a), Column::Numbers(&b)],
                Target::Classes(&y),
            )
            .unwrap();
        let largest = largest_score(&model);
        assert!(largest < 500.0, "dataset {i}, {k} classes: {largest}");
    }
}

/// Finite targets and weights whose sums or squares are not.
#[test]
fn overflows_are_errors() {
    let x = [0., 1., 1., 1., 2., 0., 1., 1.];
    let columns = [Column::Numbers(&x)];
    let y = [1., 2., 3., 2., 1., 1., 3., 1.];
    let classes = y.map(|y| ClassLabel::Int(y as i64));
    let ones = [1.0; 8];
    let regressor = EbmTrainer::regressor().max_rounds(10).min_samples_leaf(1);
    let fit = |y: &[f64], w: &[f64]| {
        let model = regressor.fit_weighted(&["x"], &columns, Target::Values(y), w)?;
        Ok::<f64, Error>(largest_score(&model))
    };
    let message = |result: Result<f64, Error>| match result {
        Err(Error::Training(message)) => message,
        other => panic!("{other:?}"),
    };
    for largest in [f64::MAX, -f64::MAX, 1e160] {
        let mut y = y;
        y[2] = largest;
        assert!(message(fit(&y, &ones)).contains("too large"), "{largest}");
    }
    for w in [1e308, 1e160] {
        assert!(message(fit(&y, &[w; 8])).contains("too large"), "{w}");
        let result = EbmTrainer::classifier()
            .fit_weighted(&["x"], &columns, Target::Classes(&classes), &[w; 8])
            .map(|model| largest_score(&model));
        assert!(message(result).contains("too large"), "{w}");
    }
    // Large ones that don't overflow train the same model, scaled.
    let largest = fit(&y, &ones).unwrap();
    let scaled = fit(&y.map(|y| y * 1e100), &ones).unwrap() / 1e100;
    assert!((scaled / largest - 1.0).abs() < 1e-9, "{scaled} {largest}");
    let weighted = fit(&y, &[1e100; 8]).unwrap();
    assert!((weighted / largest - 1.0).abs() < 1e-9, "{weighted}");

    // Steps of more than twice the error grow it each time.
    let result = regressor
        .clone()
        .learning_rate(3.0)
        .max_rounds(2000)
        .validation_size(0.0)
        .fit(&["x"], &columns, Target::Values(&y))
        .map(|model| largest_score(&model));
    assert!(message(result).contains("learning_rate"));
}

/// Missing values and unknown categories that training never saw add
/// nothing, in main effects and pairs, as in `interpret`.
#[test]
fn values_never_seen_in_training_add_nothing() {
    let train = Synthetic::new(1500, 31); // only `x` has missing values
    let values = train.score.clone();
    let binary = binary_labels(&train, 32);
    let three: Vec<ClassLabel> = train
        .score
        .iter()
        .map(|&s| ClassLabel::Int(i64::from(s > -1.0) + i64::from(s > 1.0)))
        .collect();
    let cases = [
        (EbmTrainer::regressor(), Target::Values(&values)),
        (EbmTrainer::classifier(), Target::Classes(&binary)),
        (EbmTrainer::classifier(), Target::Classes(&three)),
    ];
    for (trainer, target) in cases {
        let model = trainer
            .outer_bags(2)
            .max_rounds(200)
            .interactions(3)
            .fit(&NAMES, &train.columns(), target)
            .unwrap();
        let k = model.n_scores();
        assert_eq!(model.n_terms(), 6);
        for term in model.terms() {
            let axes = &term.shape()[..term.features().len()];
            let deviations = term.standard_deviations().unwrap();
            let mut seen = 0;
            for (cell, scores) in term.scores().chunks(k).enumerate() {
                // The bin on each axis, from the last (fastest) to the first.
                let mut rest = cell;
                let unseen = axes.iter().zip(term.features()).rev().any(|(&n, &f)| {
                    let bin = rest % n;
                    rest /= n;
                    bin == n - 1 || (bin == 0 && NAMES[f] != "x")
                });
                if unseen {
                    let deviations = &deviations[cell * k..(cell + 1) * k];
                    assert!(
                        scores.iter().chain(deviations).all(|&s| s == 0.0),
                        "{}, cell {cell}: {scores:?} ± {deviations:?}",
                        term.name()
                    );
                } else {
                    seen += usize::from(scores.iter().any(|&s| s != 0.0));
                }
            }
            assert!(seen > 0, "{} has scores", term.name());
        }
        // Missing values that training did see keep what it learned.
        let x_missing = &model.term(0).unwrap().scores()[..k];
        assert!(x_missing.iter().any(|&s| s != 0.0));
    }
}

/// Setting the flag stops training soon, whatever it is doing; a flag that
/// is never set changes nothing.
#[test]
fn a_cancel_flag_stops_training() {
    let data = Synthetic::new(1000, 41);
    let labels = binary_labels(&data, 42);
    let fit = |trainer: EbmTrainer| {
        let target = Target::Classes(&labels);
        trainer.fit(&NAMES, &data.columns(), target)
    };
    let fit = &fit;
    let flag = Arc::new(AtomicBool::new(false));

    let short = EbmTrainer::classifier().outer_bags(2).max_rounds(100);
    let plain = fit(short.clone()).unwrap().to_json_string().unwrap();
    let watched = fit(short.clone().cancel_flag(Arc::clone(&flag))).unwrap();
    assert_eq!(watched.to_json_string().unwrap(), plain);

    // Years of boosting.
    let endless = EbmTrainer::classifier()
        .early_stopping_rounds(0)
        .max_rounds(1 << 40)
        .cancel_flag(Arc::clone(&flag));
    let (result, waited) = std::thread::scope(|scope| {
        // On its own threads: other tests' bags would delay the end of this one.
        let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
        let training = scope.spawn(move || pool.install(|| fit(endless)));
        std::thread::sleep(Duration::from_millis(300));
        assert!(!training.is_finished());
        flag.store(true, Ordering::Relaxed);
        let set = Instant::now();
        (training.join().unwrap(), set.elapsed())
    });
    assert!(matches!(result, Err(Error::Cancelled)), "{result:?}");
    assert!(waited < Duration::from_secs(1), "{waited:?}");

    // Already set: nothing is trained.
    let result = fit(short.cancel_flag(flag));
    assert!(matches!(result, Err(Error::Cancelled)), "{result:?}");
}

/// Train with `trainer`, and return the model with every progress report.
fn fit_with_reports(trainer: EbmTrainer, data: &Synthetic) -> (Ebm, Vec<Progress>) {
    let labels = binary_labels(data, 42);
    let reports = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&reports);
    let model = trainer
        .on_progress(move |p| sink.lock().unwrap().push(*p))
        .fit(&NAMES, &data.columns(), Target::Classes(&labels))
        .unwrap();
    let reports = reports.lock().unwrap().clone();
    (model, reports)
}

/// Reports go through the stages in order, never go back, and end with 1,
/// told once; watching changes nothing to the model.
#[test]
fn progress_goes_from_binning_to_a_ready_model() {
    let data = Synthetic::new(1000, 41);
    let labels = binary_labels(&data, 42);
    for (pairs, stages) in [
        (
            2,
            &[
                Stage::Binning,
                Stage::MainEffects,
                Stage::Pairs,
                Stage::Finishing,
            ][..],
        ),
        (
            0,
            &[Stage::Binning, Stage::MainEffects, Stage::Finishing][..],
        ),
    ] {
        let trainer = fast(EbmTrainer::classifier()).interactions(pairs);
        let plain = trainer
            .fit(&NAMES, &data.columns(), Target::Classes(&labels))
            .unwrap();
        let (model, reports) = fit_with_reports(trainer, &data);
        assert_eq!(
            model.to_json_string().unwrap(),
            plain.to_json_string().unwrap()
        );

        assert_eq!(reports[0].fraction, 0.0);
        assert!(reports.is_sorted_by(|a, b| a.stage <= b.stage && a.fraction <= b.fraction));
        let mut seen: Vec<Stage> = reports.iter().map(|p| p.stage).collect();
        seen.dedup();
        // Too quick to be always seen, and only there with pairs.
        assert!(pairs > 0 || !seen.contains(&Stage::RankingPairs));
        seen.retain(|s| *s != Stage::RankingPairs);
        assert_eq!(seen, stages);
        let (last, before) = reports.split_last().unwrap();
        assert_eq!((last.stage, last.fraction), (Stage::Finishing, 1.0));
        assert!(before.iter().all(|p| p.fraction < 1.0));
        for p in &reports {
            if let Some(bag) = p.bag {
                assert!(bag.index < 4, "{p:?}");
                assert!(bag.metric.is_some_and(|m| m > 0.0 && m < 1.0), "{p:?}");
            }
        }
    }
}

/// Without early stopping, the number of steps is known: the fraction is
/// exact. Without validation rows, there is no metric.
#[test]
fn progress_without_early_stopping_is_exact() {
    let data = Synthetic::new(1000, 41);
    let trainer = EbmTrainer::classifier()
        .outer_bags(1)
        .validation_size(0.0)
        .interactions(0)
        .max_rounds(10_000);
    let (_, reports) = fit_with_reports(trainer, &data);
    let bags: Vec<_> = reports
        .iter()
        .filter_map(|p| p.bag.map(|bag| (p.fraction, bag)))
        .collect();
    assert!(!bags.is_empty());
    for (fraction, bag) in bags {
        assert_eq!((bag.index, bag.metric), (0, None));
        // Binning and finishing are 1% each.
        let expected = 0.01 + 0.98 * bag.step as f64 / 30_000.0;
        assert!((fraction - expected).abs() < 1e-9, "{fraction} {bag:?}");
    }
}

/// The callback can stop training with the cancel flag, and use rayon, whose
/// threads may then take other bags in the middle of a call.
#[test]
fn a_progress_callback_can_cancel_and_use_rayon() {
    let data = Synthetic::new(1000, 41);
    let labels = binary_labels(&data, 42);
    let flag = Arc::new(AtomicBool::new(false));
    let stop = Arc::clone(&flag);
    let last = Arc::new(Mutex::new(None));
    let sink = Arc::clone(&last);
    let result = EbmTrainer::classifier()
        .early_stopping_rounds(0)
        .max_rounds(1 << 40)
        .cancel_flag(flag)
        .on_progress(move |p| {
            rayon::join(
                || std::thread::sleep(Duration::from_millis(5)),
                || std::thread::sleep(Duration::from_millis(5)),
            );
            *sink.lock().unwrap() = Some(*p);
            if p.bag.is_some_and(|bag| bag.step > 100) {
                stop.store(true, Ordering::Relaxed);
            }
        })
        .fit(&NAMES, &data.columns(), Target::Classes(&labels));
    assert!(matches!(result, Err(Error::Cancelled)), "{result:?}");
    let last = last.lock().unwrap().unwrap();
    assert_eq!(last.stage, Stage::MainEffects);
    assert!(last.fraction < 0.5, "{last:?}");
}

#[test]
fn meaningless_settings_are_errors() {
    let x = [1.0, 2.0, 3.0];
    let nan = f64::NAN;
    let reg = EbmTrainer::regressor;
    for (name, trainer) in [
        ("min_hessian", reg().min_hessian(nan)),
        ("min_hessian", reg().min_hessian(-1.0)),
        ("reg_lambda", reg().reg_lambda(nan)),
        ("reg_lambda", reg().reg_lambda(-5.0)),
        ("greedy_ratio", reg().greedy_ratio(nan)),
        ("greedy_ratio", reg().greedy_ratio(-1.0)),
        ("cat_smooth", reg().cat_smooth(nan)),
        ("cat_smooth", reg().cat_smooth(-1.0)),
        ("gain_scale", reg().gain_scale(nan)),
        ("gain_scale", reg().gain_scale(-1.0)),
        ("gain_scale", reg().gain_scale(f64::INFINITY)),
        ("max_delta_step", reg().max_delta_step(nan)),
        (
            "early_stopping_tolerance",
            reg().early_stopping_tolerance(nan),
        ),
        ("max_interaction_bins", reg().max_interaction_bins(0)),
        ("max_interaction_bins", reg().max_interaction_bins(2)),
        (
            "interactions_per_feature",
            reg().interactions_per_feature(nan),
        ),
        (
            "interactions_per_feature",
            reg().interactions_per_feature(-1.0),
        ),
        ("learning_rate", reg().learning_rate(nan)),
        ("validation_size", reg().validation_size(nan)),
    ] {
        match trainer.fit(&["x"], &[Column::Numbers(&x)], Target::Values(&x)) {
            Err(Error::Training(message)) => assert!(message.starts_with(name), "{message}"),
            other => panic!("{name}: {other:?}"),
        }
    }
}

/// Unusual settings that `interpret` accepts too, and that mean something.
#[test]
fn extreme_settings_train() {
    let data = Synthetic::new(400, 51);
    let labels = binary_labels(&data, 52);
    let inf = f64::INFINITY;
    let clf = || EbmTrainer::classifier().outer_bags(2).max_rounds(50);
    for (i, trainer) in [
        clf().min_hessian(0.0),
        clf().min_hessian(inf),
        clf().reg_lambda(inf),
        clf().greedy_ratio(0.0),
        clf().greedy_ratio(inf),
        clf().cat_smooth(0.0),
        clf().cat_smooth(inf),
        clf().gain_scale(0.0),
        clf().max_delta_step(-1.0),
        clf().max_delta_step(inf),
        clf().early_stopping_tolerance(-0.01),
        clf().early_stopping_tolerance(1.5),
        clf().early_stopping_tolerance(inf),
        clf().max_interaction_bins(3),
        clf().interactions_per_feature(inf),
        clf().smoothing_rounds(usize::MAX),
        clf().min_samples_leaf(0).min_cat_samples(0),
        clf().max_rounds(0),
    ]
    .into_iter()
    .enumerate()
    {
        let model = trainer
            .fit(&NAMES, &data.columns(), Target::Classes(&labels))
            .unwrap();
        let mut scores = model.terms().flat_map(|t| t.scores());
        assert!(scores.all(|s| s.is_finite()), "case {i}");
    }
}

/// More rounds than are ever boosted turn early stopping off, like 0,
/// without allocating a window of that size.
#[test]
fn huge_early_stopping_rounds_turn_it_off() {
    let data = Synthetic::new(300, 53);
    let fit = |rounds| {
        EbmTrainer::regressor()
            .outer_bags(2)
            .smoothing_rounds(10)
            .max_rounds(400)
            .early_stopping_rounds(rounds)
            .fit(&NAMES, &data.columns(), Target::Values(&data.score))
            .unwrap()
            .to_json_string()
            .unwrap()
    };
    let off = fit(0);
    assert_ne!(fit(1), off);
    for rounds in [400, 1 << 60, usize::MAX] {
        assert_eq!(fit(rounds), off, "{rounds}");
    }
}

#[test]
fn text_that_spells_numbers_is_continuous() {
    let y: Vec<f64> = (0..300).map(|i| f64::from(i) / 50.0).collect();
    let digits: Vec<String> = (0..300).map(|i| format!("{i}.50")).collect();
    let mut texts: Vec<Option<&str>> = digits.iter().map(|s| Some(s.as_str())).collect();
    texts[7] = None;
    let kind = |column: Column<'_>| {
        fast(EbmTrainer::regressor())
            .fit(&["x"], &[column], Target::Values(&y))
            .unwrap()
            .feature_kind(0)
            .unwrap()
    };
    assert_eq!(kind(Column::Texts(&texts)), FeatureKind::Continuous);
    let mut values: Vec<ebm::Value<'_>> = texts
        .iter()
        .map(|t| t.map_or(ebm::Value::Missing, ebm::Value::Text))
        .collect();
    values[0] = ebm::Value::Integer(0);
    assert_eq!(kind(Column::Values(&values)), FeatureKind::Continuous);
    // One value that isn't a number makes the column nominal.
    texts[9] = Some("n/a");
    values[9] = ebm::Value::Text("n/a");
    assert_eq!(kind(Column::Texts(&texts)), FeatureKind::Nominal);
    assert_eq!(kind(Column::Values(&values)), FeatureKind::Nominal);
    // Codes are categories, whatever they spell.
    let codes: Vec<i32> = (0..300).map(|i| i % 3).collect();
    let categories = ["1", "2", "3"].map(ebm::Value::Text);
    let codes = Column::Codes {
        codes: &codes,
        categories: &categories,
    };
    assert_eq!(kind(codes), FeatureKind::Nominal);
}

/// As in `interpret`, the random cuts of the smoothing rounds take no limit on
/// the rows of a leaf or of a category: with only such rounds, those settings
/// change nothing.
#[test]
fn smoothing_rounds_ignore_the_leaf_limits() {
    let data = Synthetic::new(500, 61);
    let labels = binary_labels(&data, 62);
    let base = EbmTrainer::classifier()
        .outer_bags(1)
        .validation_size(0.0)
        .interactions(1)
        .max_rounds(20)
        .smoothing_rounds(20)
        .interaction_smoothing_rounds(20);
    let json = |trainer: EbmTrainer| {
        // Pairs are ranked by cuts that follow the limits: one pair only.
        let columns = data.columns();
        trainer
            .fit(&NAMES[..2], &columns[..2], Target::Classes(&labels))
            .unwrap()
            .to_json_string()
            .unwrap()
    };
    let expected = json(base.clone());
    assert_eq!(expected, json(base.clone().min_samples_leaf(200)));
    assert_eq!(expected, json(base.clone().min_cat_samples(200)));
    assert_eq!(expected, json(base.clone().min_hessian(50.0)));
}

/// As in `interpret`, smoothing rounds cut the categories in the order of their
/// names, which often means something (dates): one step gives two scores, each
/// to neighbors.
#[test]
fn smoothing_rounds_cut_categories_in_name_order() {
    let n = 400;
    let texts: Vec<String> = (0..n).map(|r| format!("day {:02}", r * 7 % 20)).collect();
    let texts: Vec<Option<&str>> = texts.iter().map(|t| Some(t.as_str())).collect();
    let values: Vec<f64> = (0..n).map(|r| (r * 13 % 29) as f64).collect();
    let labels: Vec<ClassLabel> = (0..n).map(|r| ClassLabel::Int(r * 13 % 29 % 3)).collect();
    let one_step = |trainer: EbmTrainer| {
        trainer
            .outer_bags(1)
            .validation_size(0.0)
            .interactions(0)
            .max_rounds(1)
    };
    for seed in 0..20 {
        let columns = [Column::Texts(&texts)];
        let models = [
            one_step(EbmTrainer::regressor()).random_state(seed).fit(
                &["day"],
                &columns,
                Target::Values(&values),
            ),
            one_step(EbmTrainer::classifier()).random_state(seed).fit(
                &["day"],
                &columns,
                Target::Classes(&labels),
            ),
        ];
        for model in models {
            let model = model.unwrap();
            let term = model.term(0).unwrap();
            let k = term.scores().len() / 22; // 20 days, missing and unknown
            let first: Vec<f64> = term.scores().iter().step_by(k).copied().collect();
            let changes = first[1..21].windows(2).filter(|w| w[0] != w[1]).count();
            assert_eq!(changes, 1, "seed {seed}: {first:?}");
        }
    }
}

/// Categories given as codes are sorted by name, or keep their order when asked:
/// then those no row has are kept too.
#[test]
fn categories_keep_their_order_when_asked() {
    let categories = ["low", "never seen", "mid", "high"].map(ebm::Value::Text);
    let codes: Vec<i32> = (0..90).map(|r| [3, 0, 2][r % 3]).collect();
    let y: Vec<f64> = codes.iter().map(|&c| f64::from(c)).collect();
    let column = Column::Codes {
        codes: &codes,
        categories: &categories,
    };
    let order = |keep: &[bool]| {
        let model = EbmTrainer::regressor()
            .outer_bags(1)
            .keep_category_order(keep)
            .fit(&["size"], &[column], Target::Values(&y))
            .unwrap();
        // Through a file: the order is kept there too, and so are the scores.
        let loaded = Ebm::from_json_str(&model.to_json_string().unwrap()).unwrap();
        assert_eq!(
            model.predict_batch(&[column]).unwrap(),
            loaded.predict_batch(&[column]).unwrap()
        );
        let feature = loaded.feature(0).unwrap();
        let bins = feature.binning(0).unwrap();
        let mut names: Vec<(usize, String)> = ["low", "never seen", "mid", "high"]
            .iter()
            .filter(|c| bins.bin(ebm::Value::Text(c)) != bins.unknown_bin())
            .map(|c| (bins.bin(ebm::Value::Text(c)), (*c).to_string()))
            .collect();
        names.sort();
        names.into_iter().map(|(_, c)| c).collect::<Vec<_>>()
    };
    assert_eq!(order(&[true]), ["low", "never seen", "mid", "high"]);
    assert_eq!(order(&[false]), ["high", "low", "mid"]);
    assert_eq!(order(&[]), ["high", "low", "mid"]);
}

/// As in `interpret`, a category without rows (in the whole table, or only in a
/// bag's training rows) takes the score of the side of the cut it is on: when
/// smoothing, its neighbors'; then, the rare categories'.
#[test]
fn categories_without_rows_take_a_score() {
    let categories = ["a", "b", "never seen", "c", "d"].map(ebm::Value::Text);
    let codes: Vec<i32> = (0..400).map(|r| [0, 1, 3, 4][r % 4]).collect();
    let column = Column::Codes {
        codes: &codes,
        categories: &categories,
    };
    let values: Vec<f64> = codes.iter().map(|&c| f64::from(c)).collect();
    let labels: Vec<ClassLabel> = (0..400).map(|r| ClassLabel::Int(r % 4 % 3)).collect();
    let fit = |trainer: EbmTrainer, target: Target<'_>, smoothing: usize| {
        let model = trainer
            .outer_bags(1)
            .validation_size(0.0)
            .interactions(0)
            .smoothing_rounds(smoothing)
            .max_rounds(300)
            .keep_category_order(&[true])
            .fit(&["x"], &[column], target)
            .unwrap();
        let scores = model.term(0).unwrap().scores().to_vec();
        let k = scores.len() / 7; // 5 categories, missing and unknown
        (0..7)
            .map(|b| scores[b * k..(b + 1) * k].to_vec())
            .collect::<Vec<_>>()
    };
    let smooth = fit(EbmTrainer::regressor(), Target::Values(&values), 300);
    let of = |b: usize| smooth[b][0];
    assert!(of(2) + 0.1 < of(3) && of(3) + 0.1 < of(4), "{smooth:?}");
    assert_eq!(smooth[6], [0.0], "unknown values still add nothing");
    // Greedy steps, with one score or several.
    let greedy = fit(EbmTrainer::regressor(), Target::Values(&values), 0);
    assert_ne!(greedy[3], [0.0], "{greedy:?}");
    let classes = fit(EbmTrainer::classifier(), Target::Classes(&labels), 0);
    assert!(classes[3].iter().any(|&s| s != 0.0), "{classes:?}");
}

/// As in `interpret`, a pair whose table would have over 2^20 cells ranks last,
/// however strong it is. The missing bin counts only when a row is in it.
#[test]
fn pairs_with_huge_tables_rank_last() {
    let names = ["a", "b", "x"];
    let picked = |n_a: usize, n_b: usize, missing: bool, n_features: usize| {
        let n = 4 * n_a.max(n_b);
        // Every category of both columns, matched differently each time.
        let (i, j): (Vec<usize>, Vec<usize>) = (0..n).map(|r| (r % n_a, r * 7 % n % n_b)).unzip();
        let y: Vec<f64> = (0..n)
            .map(|r| {
                if (i[r] < n_a / 2) == (j[r] < n_b / 2) {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
        let texts = |v: &[usize]| -> Vec<String> { v.iter().map(|v| format!("c{v:05}")).collect() };
        let (a, b) = (texts(&i), texts(&j));
        let mut a: Vec<Option<&str>> = a.iter().map(|s| Some(s.as_str())).collect();
        let b: Vec<Option<&str>> = b.iter().map(|s| Some(s.as_str())).collect();
        if missing {
            a[0] = None;
        }
        let x: Vec<f64> = (0..n).map(|r| (r * 31 % 97) as f64).collect();
        let columns = [Column::Texts(&a), Column::Texts(&b), Column::Numbers(&x)];
        let model = EbmTrainer::regressor()
            .outer_bags(1)
            .validation_size(0.0)
            .max_rounds(1)
            .interactions(1)
            .fit(
                &names[..n_features],
                &columns[..n_features],
                Target::Values(&y),
            )
            .unwrap();
        model.term_names().last().unwrap().to_string()
    };
    assert_eq!(picked(1024, 1024, false, 3), "a & b");
    assert_ne!(picked(1024, 1025, false, 3), "a & b");
    assert_ne!(picked(1024, 1024, true, 3), "a & b");
    // Last, but still picked when no other pair is left.
    assert_eq!(picked(1024, 1025, false, 2), "a & b");
}

/// Its callback must not take these from it: that would break code that
/// trains inside `catch_unwind`.
#[test]
fn trainers_are_unwind_safe() {
    fn check<T: std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}
    check::<EbmTrainer>();
}

const LOG_OBJECTIVES: [RegressionObjective; 3] = [
    RegressionObjective::Poisson,
    RegressionObjective::Gamma,
    RegressionObjective::Tweedie {
        variance_power: 1.5,
    },
];

/// Values equal to their expectation (a count's times the exposure), which
/// any objective should find.
#[test]
fn log_link_objectives_recover_multiplicative_effects() {
    let data = Synthetic::new(1500, 31);
    let mut rng = Lcg(32);
    let offsets: Vec<f64> = (0..1500).map(|_| (0.1 + 0.9 * rng.next()).ln()).collect();
    let y: Vec<f64> = data.score.iter().map(|s| s.exp()).collect();
    let exposed: Vec<f64> = y.iter().zip(&offsets).map(|(y, o)| y * o.exp()).collect();
    for objective in LOG_OBJECTIVES {
        let trainer = fast(EbmTrainer::regressor())
            .objective(objective)
            .outer_bags(2)
            .interactions(0);
        let plain = trainer
            .fit(
                &["x", "color", "noise"],
                &data.columns(),
                Target::Values(&y),
            )
            .unwrap();
        let offset = trainer
            .fit_from_scores(
                &["x", "color", "noise"],
                &data.columns(),
                Target::Values(&exposed),
                &vec![1.0; 1500],
                &offsets,
            )
            .unwrap();
        for model in [plain, offset] {
            assert_eq!(model.link(), Link::Log);
            assert_eq!(model.task(), &Task::Regression);
            let scores = model.decision_function_batch(&data.columns()).unwrap();
            let error = mean(scores.iter().zip(&data.score).map(|(a, b)| (a - b).abs()));
            assert!(error < 0.1, "{objective}: {error}");
        }
    }
}

/// The final intercept makes the predictions add up to the targets.
#[test]
fn poisson_predictions_add_up() {
    let data = Synthetic::new(1000, 33);
    let mut rng = Lcg(34);
    let y: Vec<f64> = (0..1000).map(|_| (rng.next() * 3.0).floor()).collect();
    let offsets: Vec<f64> = (0..1000).map(|_| rng.next() * 4.0 - 2.0).collect();
    let weights: Vec<f64> = (0..1000).map(|_| rng.next()).collect();
    let model = fast(EbmTrainer::regressor())
        .objective(RegressionObjective::Poisson)
        .fit_from_scores(
            &["x", "color", "noise"],
            &data.columns(),
            Target::Values(&y),
            &weights,
            &offsets,
        )
        .unwrap();
    let scores = model.decision_function_batch(&data.columns()).unwrap();
    let predicted: f64 = (0..1000)
        .map(|r| (scores[r] + offsets[r]).exp() * weights[r])
        .sum();
    let total: f64 = (0..1000).map(|r| y[r] * weights[r]).sum();
    assert!(
        (predicted / total - 1.0).abs() < 1e-9,
        "{predicted} {total}"
    );
}

/// What the initial scores explain is not learned again, for each kind of
/// model, and constants added to them only move the intercept.
#[test]
fn initial_scores_are_not_learned_again() {
    let n = 1000;
    let data = Synthetic::new(n, 35);
    let names = ["x", "color", "noise"];
    let spread = |model: &Ebm, class: usize| {
        let k = model.n_scores();
        let scores = model.decision_function_batch(&data.columns()).unwrap();
        let of = |r: usize| scores[r * k + class] - scores[r * k];
        let score = |r: usize| if k == 1 { scores[r] } else { of(r) };
        let center = mean((0..n).map(score));
        mean((0..n).map(|r| (score(r) - center).abs()))
    };

    let labels = binary_labels(&data, 36);
    let trainer = fast(EbmTrainer::classifier()).outer_bags(2).interactions(0);
    let target = Target::Classes(&labels);
    let alone = trainer.fit(&names, &data.columns(), target).unwrap();
    let ones = vec![1.0; n];
    let from = |init: &[f64]| {
        trainer
            .fit_from_scores(&names, &data.columns(), target, &ones, init)
            .unwrap()
    };
    let learned = alone.decision_function_batch(&data.columns()).unwrap();
    let rest = from(&learned);
    assert!(spread(&rest, 0) < 0.25 * spread(&alone, 0));

    // Three classes, by their scores relative to the first one's.
    let mut rng = Lcg(37);
    let labels: Vec<ClassLabel> = data
        .score
        .iter()
        .map(|&s| s + 3.0 * (rng.next() - 0.5))
        .map(|s| ClassLabel::Int(i64::from(s > -0.5) + i64::from(s > 0.8)))
        .collect();
    let alone = trainer
        .fit(&names, &data.columns(), Target::Classes(&labels))
        .unwrap();
    let learned = alone.decision_function_batch(&data.columns()).unwrap();
    let rest = trainer
        .fit_from_scores(
            &names,
            &data.columns(),
            Target::Classes(&labels),
            &ones,
            &learned,
        )
        .unwrap();
    assert!(spread(&rest, 2) < 0.5 * spread(&alone, 2));

    let trainer = fast(EbmTrainer::regressor()).outer_bags(2);
    let fit = |init: &[f64]| {
        trainer
            .fit_from_scores(
                &names,
                &data.columns(),
                Target::Values(&data.score),
                &ones,
                init,
            )
            .unwrap()
    };
    let rest = fit(&data.score);
    assert!(spread(&rest, 0) < 1e-9);
    let (zero, moved) = (fit(&vec![0.0; n]), fit(&vec![2.0; n]));
    assert!((zero.intercept()[0] - moved.intercept()[0] - 2.0).abs() < 1e-9);
    let alone = trainer
        .fit(&names, &data.columns(), Target::Values(&data.score))
        .unwrap();
    assert_eq!(
        zero.to_json_string().unwrap(),
        alone.to_json_string().unwrap()
    );
}

#[test]
fn objectives_have_interpret_names() {
    let parse = |text: &str| text.parse::<RegressionObjective>();
    for objective in LOG_OBJECTIVES
        .into_iter()
        .chain([RegressionObjective::default()])
    {
        assert_eq!(parse(&objective.to_string()).unwrap(), objective);
    }
    let tweedie = |variance_power| RegressionObjective::Tweedie { variance_power };
    assert_eq!(parse("tweedie_deviance").unwrap(), tweedie(1.5));
    assert_eq!(
        parse(" Tweedie_Deviance : variance_power = 1.3 ").unwrap(),
        tweedie(1.3)
    );
    for bad in [
        "",
        "poisson",
        "rmse:x=1",
        "poisson_deviance:max_delta_step=1",
        "tweedie_deviance:power=1.5",
        "tweedie_deviance:variance_power=x",
        "tweedie_deviance:variance_power",
    ] {
        let error = parse(bad).unwrap_err().to_string();
        assert!(error.contains("unsupported objective"), "{bad}: {error}");
    }
}

#[test]
fn bad_targets_and_initial_scores_are_errors() {
    let x = [1.0, 2.0, 3.0];
    let columns = [Column::Numbers(&x)];
    let labels = [0, 1, 0].map(ClassLabel::Int);
    let fails = |trainer: EbmTrainer, target: Target<'_>, init: &[f64], expected: &str| {
        let result = trainer.fit_from_scores(&["x"], &columns, target, &[1.0; 3], init);
        match result {
            Err(Error::Training(message)) => {
                assert!(message.contains(expected), "{message} / {expected}");
            }
            other => panic!("{expected}: {other:?}"),
        }
    };
    let with = |objective| EbmTrainer::regressor().objective(objective);
    let zeros = [0.0; 3];
    let [poisson, gamma, tweedie] = LOG_OBJECTIVES;
    for (objective, y, expected) in [
        (poisson, [1.0, -1.0, 0.0], "must be 0 or more"),
        (tweedie, [1.0, -1.0, 0.0], "must be 0 or more"),
        (gamma, [1.0, 1.0, 0.0], "must be positive"),
    ] {
        fails(with(objective), Target::Values(&y), &zeros, expected);
    }
    for variance_power in [1.0, 2.0, 0.0, f64::NAN] {
        let trainer = with(RegressionObjective::Tweedie { variance_power });
        fails(trainer, Target::Values(&x), &zeros, "variance_power");
    }
    let classifier = EbmTrainer::classifier();
    let target = Target::Classes(&labels);
    fails(
        classifier.clone().objective(poisson),
        target,
        &zeros,
        "can't have",
    );
    fails(classifier, target, &[0.0; 6], "6 initial scores for 3 rows");
    let regressor = EbmTrainer::regressor();
    for bad in [f64::NAN, f64::INFINITY] {
        let target = Target::Values(&x);
        fails(
            regressor.clone(),
            target,
            &[0.0, bad, 0.0],
            "initial scores",
        );
    }
    fails(
        regressor.clone(),
        Target::Values(&x),
        &[0.0; 2],
        "2 initial",
    );
    fails(
        regressor,
        Target::Values(&x),
        &[1e200, 0.0, 0.0],
        "too large",
    );
}

/// Few claims or none, far apart targets and far off offsets: the scores stay
/// finite, and the predictions close to the targets.
#[test]
fn extreme_counts_and_amounts_train() {
    let n = 400;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let columns = [Column::Numbers(&x)];
    let trainer = fast(EbmTrainer::regressor()).max_rounds(2000);
    let fit = |objective, y: &[f64], init: &[f64]| {
        let model = trainer
            .clone()
            .objective(objective)
            .fit_from_scores(&["x"], &columns, Target::Values(y), &vec![1.0; n], init)
            .unwrap();
        let scores = model.decision_function_batch(&columns).unwrap();
        let rows = scores.iter().zip(init);
        rows.map(|(s, o)| (s + o).exp()).collect::<Vec<f64>>()
    };
    let zeros = vec![0.0; n];
    let [poisson, gamma, tweedie] = LOG_OBJECTIVES;
    // No claim at all, then a single one: bags may train without any.
    for objective in [poisson, tweedie] {
        assert!(fit(objective, &zeros, &zeros).iter().all(|&p| p < 1e-12));
    }
    let mut one = zeros.clone();
    one[7] = 1.0;
    let total: f64 = fit(poisson, &one, &zeros).iter().sum();
    assert!((total - 1.0).abs() < 1e-6, "{total}");
    // Two levels a million times apart, where a Newton step from their mean
    // is a million times too long (interpret predicts 500 everywhere).
    let y: Vec<f64> = (0..n).map(|i| if i < 200 { 1e-3 } else { 1e3 }).collect();
    for objective in [poisson, gamma, tweedie] {
        let p = fit(objective, &y, &zeros);
        assert!((p[300] / 1e3).ln().abs() < 0.25, "{objective}: {}", p[300]);
    }
    // Offsets that overflow on their own.
    let far = vec![1000.0; n];
    let total: f64 = fit(poisson, &one, &far).iter().sum();
    assert!((total - 1.0).abs() < 1e-6, "{total}");
}

#[test]
fn missing_columns_train_as_missing_values() {
    let train = Synthetic::new(1000, 1);
    let target = Target::Values(&train.score);
    let (nan, none) = (vec![f64::NAN; 1000], vec![None; 1000]);
    let fit = |kind: FeatureKind, column: Column<'_>| {
        fast(EbmTrainer::regressor())
            .feature_kinds(&[Some(FeatureKind::Continuous), Some(kind)])
            .fit(&["x", "none"], &[Column::Numbers(&train.x), column], target)
            .unwrap()
            .to_json_string()
            .unwrap()
    };
    for (kind, same) in [
        (FeatureKind::Continuous, Column::Numbers(&nan)),
        (FeatureKind::Nominal, Column::Texts(&none)),
    ] {
        assert_eq!(fit(kind, Column::Missing(1000)), fit(kind, same));
    }
    assert_eq!(
        ebm::train::default_kind(&Column::Missing(3)),
        FeatureKind::Continuous
    );
}
