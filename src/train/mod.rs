//! Training Explainable Boosting Machines in Rust, without `interpret`
//! (feature `train`, experimental).
//!
//! The trainer follows `interpret`'s algorithm and defaults: quantile
//! binning, outer bags with a validation split each, cyclic smoothing rounds
//! with random splits, then greedy boosting of the term with the largest
//! gain, early stopping on the validation rows, and bagged term scores
//! averaged and centered. Pairs of features are then picked by FAST (the
//! best ranked on average over the bags) and boosted with 2D trees from each
//! bag's main effects, on a second, coarser binning. The result is an ordinary [`Ebm`], with the
//! standard deviations, bagged scores and bin weights that `interpret`
//! writes, so it can be scored, explained, edited and saved like a model
//! exported from Python.
//!
//! It doesn't reproduce `interpret`'s models bit for bit (the random streams
//! differ, among other details), but aims at the same accuracy.
//!
//! ```
//! use ebm::train::{EbmTrainer, Target};
//! use ebm::{ClassLabel, Column};
//!
//! let age = [25.0, 32.0, 47.0, 51.0, 62.0, 23.0, 44.0, 36.0];
//! let color = [Some("red"), Some("blue"), None, Some("red"),
//!              Some("blue"), Some("red"), Some("blue"), Some("red")];
//! let bought: Vec<ClassLabel> =
//!     [0, 0, 1, 1, 1, 0, 1, 0].into_iter().map(ClassLabel::Int).collect();
//!
//! let model = EbmTrainer::classifier()
//!     .outer_bags(2)
//!     .min_samples_leaf(1)
//!     .fit(
//!         &["age", "color"],
//!         &[Column::Numbers(&age), Column::Texts(&color)],
//!         Target::Classes(&bought),
//!     )?;
//! let proba = model.predict_proba_batch(&[Column::Numbers(&age), Column::Texts(&color)])?;
//! # Ok::<(), ebm::Error>(())
//! ```
//!
//! Not supported yet: ordinal features, monotone constraints, inner bags,
//! chosen pairs, objectives other than those of [`RegressionObjective`] and log
//! loss.

mod bin;
mod boost;
mod fastmath;
mod progress;
mod rng;

use std::cmp::Ordering;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::batch::Column;
use crate::error::{Error, Result};
use crate::json::{
    CategoryEntry, ClassLabel, Classes, JsonF64, RawEbm, RawFeature, RawFile, RawOutput, RawTerm,
};
use crate::kept::{Fields, Kept};
use crate::model::{Ebm, FeatureKind};

pub use bin::default_kind;
use bin::{BinnedFeature, Binning, PairBinning};
use boost::{Data, Deviance, Init, Labels, Objective, Params, Role};
pub use progress::{BagProgress, Progress, Stage};
use progress::{Callback, Costs, Reporter};
use rng::Rng;

/// What the model learns to predict, one entry per row.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum Target<'a> {
    /// Values to regress on (for [`EbmTrainer::regressor`]).
    Values(&'a [f64]),
    /// Class labels (for [`EbmTrainer::classifier`]). Classes are ordered
    /// like `interpret` orders them: sorted. All labels must be of the same
    /// kind (all integers, all strings, ...).
    Classes(&'a [ClassLabel]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaskKind {
    Classification,
    Regression,
}

/// What a regressor minimizes. All but squared error have a log link: their
/// predictions are the exponential of the score, so they are positive, and
/// the effects of the features multiply each other.
///
/// Parsed from and written as the names `interpret` gives them.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum RegressionObjective {
    /// `"rmse"`, for any target.
    #[default]
    SquaredError,
    /// `"poisson_deviance"`, for counts and frequencies: 0 or more.
    Poisson,
    /// `"gamma_deviance"`, for positive amounts, such as the cost of a claim.
    Gamma,
    /// `"tweedie_deviance:variance_power=1.5"`, for amounts that are often
    /// zero, such as the cost of a year of claims: 0 or more.
    Tweedie {
        /// The variance is the mean to this power: between 1 (Poisson) and 2
        /// (Gamma), both excluded. 1.5 when the name leaves it out.
        variance_power: f64,
    },
}

impl std::fmt::Display for RegressionObjective {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SquaredError => f.write_str("rmse"),
            Self::Poisson => f.write_str("poisson_deviance"),
            Self::Gamma => f.write_str("gamma_deviance"),
            Self::Tweedie { variance_power } => {
                write!(f, "tweedie_deviance:variance_power={variance_power}")
            }
        }
    }
}

impl std::str::FromStr for RegressionObjective {
    type Err = Error;

    /// Case and spaces don't matter, as in `interpret`.
    fn from_str(text: &str) -> Result<Self> {
        let lower = text.to_ascii_lowercase();
        let (name, param) = match lower.split_once(':') {
            Some((name, param)) => (name, Some(param.trim())),
            None => (lower.as_str(), None),
        };
        let param = param.filter(|p| !p.is_empty());
        match (name.trim(), param) {
            ("rmse", None) => return Ok(Self::SquaredError),
            ("poisson_deviance", None) => return Ok(Self::Poisson),
            ("gamma_deviance", None) => return Ok(Self::Gamma),
            ("tweedie_deviance", None) => {
                return Ok(Self::Tweedie {
                    variance_power: 1.5,
                });
            }
            ("tweedie_deviance", Some(param)) => {
                if let Some((name, value)) = param.split_once('=')
                    && name.trim() == "variance_power"
                    && let Ok(variance_power) = value.trim().parse()
                {
                    return Ok(Self::Tweedie { variance_power });
                }
            }
            _ => {}
        }
        Err(Error::Training(format!(
            "unsupported objective '{text}': expected rmse, poisson_deviance, gamma_deviance \
             or tweedie_deviance:variance_power=1.5"
        )))
    }
}

impl From<RegressionObjective> for Objective {
    fn from(objective: RegressionObjective) -> Self {
        Objective::Deviance(match objective {
            RegressionObjective::SquaredError => return Objective::Rmse,
            RegressionObjective::Poisson => Deviance::Poisson,
            RegressionObjective::Gamma => Deviance::Gamma,
            RegressionObjective::Tweedie { variance_power } => Deviance::Tweedie(variance_power),
        })
    }
}

/// Trains an [`Ebm`]. Start from [`classifier`](Self::classifier) or
/// [`regressor`](Self::regressor), which hold `interpret`'s defaults, change
/// settings with the builder methods, then call [`fit`](Self::fit).
#[derive(Debug, Clone)]
pub struct EbmTrainer {
    task: TaskKind,
    objective: RegressionObjective,
    max_bins: usize,
    validation_size: f64,
    outer_bags: usize,
    random_state: u64,
    feature_kinds: Vec<Option<FeatureKind>>,
    keep_category_order: Vec<bool>,
    params: Params,
    interactions: Interactions,
    max_interaction_bins: usize,
    interaction_smoothing_rounds: usize,
    cancel: Option<Arc<AtomicBool>>,
    progress: Option<Callback>,
}

/// How many pairs to add to the main effects.
#[derive(Debug, Clone, Copy)]
enum Interactions {
    Count(usize),
    PerFeature(f64),
}

macro_rules! setters {
    ($($(#[$doc:meta])* $name:ident: $ty:ty => $($field:ident).+;)*) => {$(
        $(#[$doc])*
        pub fn $name(mut self, value: $ty) -> Self {
            self.$($field).+ = value;
            self
        }
    )*};
}

impl EbmTrainer {
    /// A classifier, with the defaults of `interpret`'s
    /// `ExplainableBoostingClassifier`.
    pub fn classifier() -> Self {
        EbmTrainer {
            task: TaskKind::Classification,
            objective: RegressionObjective::default(),
            max_bins: 1024,
            validation_size: 0.15,
            outer_bags: 14,
            random_state: 42,
            feature_kinds: Vec::new(),
            keep_category_order: Vec::new(),
            interactions: Interactions::PerFeature(3.0),
            max_interaction_bins: 64,
            interaction_smoothing_rounds: 75,
            cancel: None,
            progress: None,
            params: Params {
                learning_rate: 0.015,
                greedy_ratio: 10.0,
                cyclic_progress: 0.0,
                smoothing_rounds: 75,
                max_rounds: 50_000,
                early_stopping_rounds: 100,
                early_stopping_tolerance: 1e-5,
                min_samples_leaf: 4,
                min_hessian: 1e-4,
                reg_lambda: 0.0,
                max_delta_step: 0.0,
                gain_scale: 5.0,
                min_cat_samples: 10,
                cat_smooth: 10.0,
            },
        }
    }

    /// A regressor (of squared error, unless another
    /// [`objective`](Self::objective) is chosen), with the defaults of `interpret`'s
    /// `ExplainableBoostingRegressor`.
    pub fn regressor() -> Self {
        let mut this = Self::classifier();
        this.task = TaskKind::Regression;
        this.params.learning_rate = 0.04;
        this.params.smoothing_rounds = 500;
        this.params.min_hessian = 0.0;
        this.interactions = Interactions::PerFeature(5.0);
        this.interaction_smoothing_rounds = 100;
        this
    }

    setters! {
        /// Most bins per continuous feature, including those of missing and
        /// unknown values (default 1024).
        max_bins: usize => max_bins;
        /// Rows held out of each bag for early stopping: a fraction below 1,
        /// or a number of rows from 1 up (default 0.15). 0 turns early
        /// stopping off.
        validation_size: f64 => validation_size;
        /// Number of bags, each trained on its own split of the rows; the
        /// model averages them (default 14).
        outer_bags: usize => outer_bags;
        /// Seed of every random choice: the same seed and data give the same
        /// model (default 42).
        random_state: u64 => random_state;
        /// Step size of each boosting update (default 0.015 for classifiers,
        /// 0.04 for regressors).
        learning_rate: f64 => params.learning_rate;
        /// Greedy steps per cyclic round, as a multiple of the number of
        /// terms (default 10). 0 boosts every term in turn.
        greedy_ratio: f64 => params.greedy_ratio;
        /// Initial rounds that split at random, which smooths the shapes
        /// (default 75 for classifiers, 500 for regressors).
        smoothing_rounds: usize => params.smoothing_rounds;
        /// Most rounds over all terms (default 50,000).
        max_rounds: usize => params.max_rounds;
        /// Stop when this many rounds bring no improvement on the validation
        /// rows (default 100). 0 turns early stopping off, and so does any
        /// number from `max_rounds` up.
        early_stopping_rounds: usize => params.early_stopping_rounds;
        /// Smallest relative improvement counted by early stopping (default
        /// 1e-5). Negative values boost on past the best validation metric.
        early_stopping_tolerance: f64 => params.early_stopping_tolerance;
        /// Fewest training rows on each side of a split (default 4). The
        /// random splits of the smoothing rounds ignore it.
        min_samples_leaf: usize => params.min_samples_leaf;
        /// Smallest hessian sum on each side of a split (default 1e-4 for
        /// classifiers, 0 for regressors).
        min_hessian: f64 => params.min_hessian;
        /// L2 regularization of the leaf values (default 0).
        reg_lambda: f64 => params.reg_lambda;
        /// Largest leaf value before the learning rate, 0 or less for no
        /// limit (default 0).
        max_delta_step: f64 => params.max_delta_step;
        /// How much the gain of nominal features is scaled up when picking the
        /// next term to boost (default 5).
        gain_scale: f64 => params.gain_scale;
        /// Fewest rows for a category to be split on its own; rarer
        /// categories are grouped (default 10), except in the smoothing
        /// rounds.
        min_cat_samples: usize => params.min_cat_samples;
        /// Smoothing of the gradient ratio that orders categories (default 10).
        cat_smooth: f64 => params.cat_smooth;
        /// Most bins per continuous feature in pairs, counted like
        /// [`max_bins`](Self::max_bins) (default 64).
        max_interaction_bins: usize => max_interaction_bins;
        /// Rounds of random splits when boosting pairs (default 75 for
        /// classifiers, 100 for regressors).
        interaction_smoothing_rounds: usize => interaction_smoothing_rounds;
    }

    /// What a regressor minimizes (default: squared error).
    pub fn objective(mut self, objective: RegressionObjective) -> Self {
        self.objective = objective;
        self
    }

    /// Number of pairs of features to add to the main effects, picked by
    /// FAST (default: 3 per feature for classifiers, 5 for regressors).
    /// 0 trains main effects only.
    pub fn interactions(mut self, count: usize) -> Self {
        self.interactions = Interactions::Count(count);
        self
    }

    /// Number of pairs as a multiple of the number of features, rounded up,
    /// like `interpret`'s `interactions="3x"`.
    pub fn interactions_per_feature(mut self, multiple: f64) -> Self {
        self.interactions = Interactions::PerFeature(multiple);
        self
    }

    /// The number of pairs to pick among `n_features` features.
    fn n_pairs(&self, n_features: usize) -> usize {
        let wanted = match self.interactions {
            Interactions::Count(n) => n,
            Interactions::PerFeature(x) if x > 0.0 => (n_features as f64 * x).ceil() as usize,
            Interactions::PerFeature(_) => 0,
        };
        wanted.min(n_features * n_features.saturating_sub(1) / 2)
    }

    /// How each feature is binned, in feature order; `None` picks the kind
    /// from the column, with [`default_kind`]: numbers, and text when all of
    /// it spells numbers, are continuous; other text and codes are nominal.
    /// By default, every feature is picked from its column.
    pub fn feature_kinds(mut self, kinds: &[Option<FeatureKind>]) -> Self {
        self.feature_kinds = kinds.to_vec();
        self
    }

    /// Whether each feature, in feature order, keeps the order of its
    /// categories when it is nominal and given as [`Column::Codes`]. Then the
    /// categories no row has are kept too, and score like their neighbors
    /// (in a pair, like the closest category that has rows).
    /// By default, they are dropped, and the others are sorted by name (by
    /// value when they are all numbers).
    ///
    /// The first rounds of boosting learn neighboring categories together,
    /// so an order that means something (days, sizes) helps when many
    /// categories have few rows.
    pub fn keep_category_order(mut self, keep: &[bool]) -> Self {
        self.keep_category_order = keep.to_vec();
        self
    }

    /// A flag that stops training: once another thread sets it,
    /// [`fit`](Self::fit) returns [`Error::Cancelled`], usually within
    /// milliseconds (longer on millions of rows, while they are being
    /// binned). Until then it changes nothing to the model.
    ///
    /// ```
    /// use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
    /// # use ebm::{Column, Error, train::{EbmTrainer, Target}};
    ///
    /// let stop = Arc::new(AtomicBool::new(false));
    /// let trainer = EbmTrainer::regressor().cancel_flag(Arc::clone(&stop));
    /// stop.store(true, Ordering::Relaxed); // from a signal handler, a UI, ...
    /// let x = [1.0, 2.0, 3.0];
    /// let result = trainer.fit(&["x"], &[Column::Numbers(&x)], Target::Values(&x));
    /// assert!(matches!(result, Err(Error::Cancelled)));
    /// ```
    pub fn cancel_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.cancel = Some(flag);
        self
    }

    /// A function called while [`fit`](Self::fit) runs, to show how far it is:
    /// at the start of every stage, then about every 50 ms, and with a
    /// [`fraction`](Progress::fraction) of 1 when the model is ready. It
    /// changes nothing to the model.
    ///
    /// It is called from the threads that train, one call at a time. Those not
    /// in a call go on training, but the one that is waits: keep it short.
    /// To stop training from it, set the [`cancel_flag`](Self::cancel_flag).
    ///
    /// ```
    /// # use ebm::{Column, train::{EbmTrainer, Target}};
    /// let trainer = EbmTrainer::regressor().on_progress(|p| {
    ///     eprint!("\r{:3.0}% {:<13}", 100.0 * p.fraction, p.stage);
    /// });
    /// let x: Vec<f64> = (0..100).map(f64::from).collect();
    /// let model = trainer.fit(&["x"], &[Column::Numbers(&x)], Target::Values(&x))?;
    /// # Ok::<(), ebm::Error>(())
    /// ```
    pub fn on_progress(mut self, callback: impl Fn(&Progress) + Send + Sync + 'static) -> Self {
        self.progress = Some(Callback::new(callback));
        self
    }

    /// Train a model on these features (one column per feature) and target.
    pub fn fit(
        &self,
        feature_names: &[&str],
        columns: &[Column<'_>],
        target: Target<'_>,
    ) -> Result<Ebm> {
        let n = columns.first().map_or(target_len(&target), Column::len);
        self.fit_weighted(feature_names, columns, target, &vec![1.0; n])
    }

    /// Like [`fit`](Self::fit), with a weight per row.
    pub fn fit_weighted(
        &self,
        feature_names: &[&str],
        columns: &[Column<'_>],
        target: Target<'_>,
        sample_weight: &[f64],
    ) -> Result<Ebm> {
        self.fit_rows(feature_names, columns, target, sample_weight, None)
    }

    /// Like [`fit_weighted`](Self::fit_weighted), with what each row's score
    /// starts from, before the link function (`init_score` in `interpret`):
    /// an offset, such as the log of the exposure for a number of claims, or
    /// the scores of another model to improve on. Row by row, with one score
    /// per class for 3 classes or more.
    ///
    /// The model doesn't include them: add them to its scores to predict,
    /// then call [`Ebm::predict_from_scores`].
    ///
    /// ```
    /// use ebm::train::{EbmTrainer, RegressionObjective, Target};
    /// use ebm::Column;
    ///
    /// let age = [19.0, 23.0, 35.0, 41.0, 52.0, 58.0, 64.0, 71.0];
    /// let years = [0.5, 1.0, 1.0, 0.25, 1.0, 1.0, 0.75, 1.0];
    /// let claims = [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    /// let offsets: Vec<f64> = years.iter().map(|y: &f64| y.ln()).collect();
    ///
    /// let columns = [Column::Numbers(&age)];
    /// let model = EbmTrainer::regressor()
    ///     .objective(RegressionObjective::Poisson)
    ///     .fit_from_scores(&["age"], &columns, Target::Values(&claims), &[1.0; 8], &offsets)?;
    ///
    /// // The claims expected in a year, then in the time each row covers.
    /// let mut scores = model.decision_function_batch(&columns)?;
    /// let per_year = model.predict_batch(&columns)?;
    /// for (score, offset) in scores.iter_mut().zip(&offsets) {
    ///     *score += offset;
    /// }
    /// let expected = model.predict_from_scores(&scores)?;
    /// # Ok::<(), ebm::Error>(())
    /// ```
    pub fn fit_from_scores(
        &self,
        feature_names: &[&str],
        columns: &[Column<'_>],
        target: Target<'_>,
        sample_weight: &[f64],
        init_scores: &[f64],
    ) -> Result<Ebm> {
        self.fit_rows(
            feature_names,
            columns,
            target,
            sample_weight,
            Some(init_scores),
        )
    }

    fn fit_rows(
        &self,
        feature_names: &[&str],
        columns: &[Column<'_>],
        target: Target<'_>,
        sample_weight: &[f64],
        init_scores: Option<&[f64]>,
    ) -> Result<Ebm> {
        let n_rows = sample_weight.len();
        self.check(feature_names, columns, &target, sample_weight, init_scores)?;

        // Labels and objective.
        let (labels, objective, classes) = match (self.task, target) {
            (TaskKind::Regression, Target::Values(y)) => {
                (Labels::Values(y.to_vec()), self.objective.into(), None)
            }
            (TaskKind::Classification, Target::Classes(y)) => {
                let (classes, codes) = encode_classes(y)?;
                let objective = match classes.len() {
                    1 => {
                        return Err(Error::Training(
                            "the target has a single class; at least two are needed".into(),
                        ));
                    }
                    2 => Objective::Binary,
                    k => Objective::Multiclass(k),
                };
                (Labels::Classes(codes), objective, Some(classes))
            }
            (TaskKind::Regression, Target::Classes(_)) => {
                return Err(Error::Training(
                    "a regressor needs Target::Values, not class labels".into(),
                ));
            }
            (TaskKind::Classification, Target::Values(_)) => {
                return Err(Error::Training(
                    "a classifier needs Target::Classes, not values".into(),
                ));
            }
        };

        if let Some(init) = init_scores {
            let k = objective.n_scores();
            if init.len() != n_rows * k {
                let per_row = if k == 1 {
                    String::new()
                } else {
                    format!(" of {k} classes")
                };
                return Err(Error::Training(format!(
                    "there are {} initial scores for {n_rows} rows{per_row}",
                    init.len()
                )));
            }
        }

        let mut params = self.params.clone();
        params.learning_rate *= objective.step_scale();

        // Binning; a second, coarser level for pairs.
        let cancel = self.cancel.as_deref();
        let reporter = self.progress.as_ref().map(Reporter::new);
        let reporter = reporter.as_ref();
        let n_pairs = self.n_pairs(columns.len());
        let pair_bins = (n_pairs > 0).then_some(self.max_interaction_bins);
        let mut features: Vec<BinnedFeature> = columns
            .iter()
            .enumerate()
            .map(|(i, column)| {
                boost::check_cancelled(cancel)?;
                if let Some(reporter) = reporter {
                    reporter.binning(i, columns.len());
                }
                let kind = self
                    .feature_kinds
                    .get(i)
                    .copied()
                    .flatten()
                    .unwrap_or_else(|| default_kind(column));
                bin::bin_feature(
                    feature_names[i],
                    column,
                    sample_weight,
                    kind,
                    self.max_bins,
                    pair_bins,
                    self.keep_category_order.get(i) == Some(&true),
                )
            })
            .collect::<Result<_>>()?;
        let mains: Vec<Vec<usize>> = (0..features.len()).map(|i| vec![i]).collect();

        // Main effects, bag by bag (in parallel with the `parallel`
        // feature), then how strongly each pair interacts on each bag.
        let candidates: Vec<[usize; 2]> = if n_pairs > 0 {
            (0..features.len())
                .flat_map(|a| (a + 1..features.len()).map(move |b| [a, b]))
                .collect()
        } else {
            Vec::new()
        };
        let costs = self.costs(&features, n_rows, candidates.len(), n_pairs);
        let bags: Vec<Bag> = {
            let pass = reporter.map(|r| r.main_effects(self.outer_bags, &costs));
            if let Some(pass) = &pass {
                pass.start();
            }
            let data = Data {
                features: &features,
                objective,
                labels: &labels,
                weights: sample_weight,
                init_scores,
                cancel,
            };
            map_bags(self.outer_bags, |bag| {
                let mut watch = pass.as_ref().map(|p| p.bag(bag));
                let mut rng = Rng::fork(self.random_state, bag as u64 + 1);
                let roles = self.split(&labels, n_rows, &mut rng);
                let train = (0..n_rows).filter(|&r| roles[r] == Role::Train);
                let intercept = data.base_scores(train)?;
                let init = Init {
                    intercept: &intercept,
                    base: None,
                };
                let (tables, steps) = boost::boost_bag(
                    &data,
                    &params,
                    &roles,
                    &mains,
                    &init,
                    &mut rng,
                    watch.as_mut(),
                )?;
                if let Some(watch) = &mut watch {
                    watch.boosting_done();
                }
                let strengths = if candidates.is_empty() {
                    Vec::new()
                } else {
                    let init = Init {
                        intercept: &intercept,
                        base: Some((&mains, &tables)),
                    };
                    boost::pair_strengths(
                        &data,
                        &params,
                        &roles,
                        &candidates,
                        &init,
                        watch.as_mut(),
                    )?
                };
                Ok(Bag {
                    roles,
                    rng,
                    intercept,
                    tables,
                    steps: vec![steps],
                    strengths,
                })
            })?
        };

        // Pairs: the best ranked on average over the bags, boosted from the
        // main effects of each bag.
        let pairs = pick_pairs(&candidates, &bags, n_pairs);
        let mut bags = bags;
        if !pairs.is_empty() {
            let used: Vec<bool> = (0..features.len())
                .map(|f| pairs.iter().any(|p| p.contains(&f)))
                .collect();
            for (f, used) in features.iter_mut().zip(used) {
                if !used {
                    f.pair = None;
                }
            }
            let data = Data {
                features: &features,
                objective,
                labels: &labels,
                weights: sample_weight,
                init_scores,
                cancel,
            };
            params.smoothing_rounds = self.interaction_smoothing_rounds;
            let terms: Vec<Vec<usize>> = pairs.iter().map(|p| p.to_vec()).collect();
            let pass = reporter.map(|r| r.pairs(bags.len(), &costs));
            if let Some(pass) = &pass {
                pass.start();
            }
            let pair_tables = map_bags(bags.len(), |i| {
                let mut watch = pass.as_ref().map(|p| p.bag(i));
                let bag = &bags[i];
                let init = Init {
                    intercept: &bag.intercept,
                    base: Some((&mains, &bag.tables)),
                };
                let mut rng = bag.rng.clone();
                let boosted = boost::boost_bag(
                    &data,
                    &params,
                    &bag.roles,
                    &terms,
                    &init,
                    &mut rng,
                    watch.as_mut(),
                )?;
                if let Some(watch) = &mut watch {
                    watch.boosting_done();
                }
                Ok(boosted)
            })?;
            for (bag, (tables, steps)) in bags.iter_mut().zip(pair_tables) {
                bag.tables.extend(tables);
                bag.steps.push(steps);
            }
            ungroup_categories(&mut features, &pairs, &mut bags);
        }
        let terms: Vec<Vec<usize>> = mains
            .into_iter()
            .chain(pairs.iter().map(|p| p.to_vec()))
            .collect();

        let data = Data {
            features: &features,
            objective,
            labels: &labels,
            weights: sample_weight,
            init_scores,
            cancel,
        };
        if let Some(reporter) = reporter {
            reporter.finishing(false);
        }
        let model = finish(&data, &terms, bags)?;
        let model = to_ebm(&data, &terms, classes, model)?;
        if let Some(reporter) = reporter {
            reporter.finishing(true);
        }
        Ok(model)
    }

    /// What the parts of a bag's training should take, to tell progress:
    /// measured on 500 to 100,000 rows, and only roughly right.
    fn costs(
        &self,
        features: &[BinnedFeature],
        n_rows: usize,
        n_candidates: usize,
        n_pairs: usize,
    ) -> Costs {
        /// Rounds main effects go on improving for after the smoothing ones.
        const IMPROVING: usize = 250;
        /// The time a main effect's step takes per row, when a pair's takes 1
        /// per row and 1 per cell of its table.
        const MAIN_ROW: f64 = 0.9;

        let max_rounds = self.params.max_rounds.max(1);
        let window = self.params.early_stopping_rounds;
        let rounds = |smoothing: usize, improving: usize| {
            if window == 0 || self.validation_size == 0.0 {
                return max_rounds as f64;
            }
            let rounds = smoothing.saturating_add(improving).saturating_add(window);
            rounds.min(max_rounds) as f64
        };
        let rows = n_rows as f64;
        let n = features.len() as f64;
        // The mean table over all pairs of two different features.
        let bins = || features.iter().map(|f| f.level(true).1 as f64);
        let cells = bins().sum::<f64>().powi(2) - bins().map(|b| b * b).sum::<f64>();
        let pair_step = rows + cells / (n * (n - 1.0)).max(1.0);
        let main_steps = n.max(1.0) * rounds(self.params.smoothing_rounds, IMPROVING);
        Costs {
            main_steps,
            mains: MAIN_ROW * rows * main_steps,
            ranking: pair_step * n_candidates as f64,
            pairs: pair_step * n_pairs as f64 * rounds(self.interaction_smoothing_rounds, 0),
        }
    }

    fn check(
        &self,
        feature_names: &[&str],
        columns: &[Column<'_>],
        target: &Target<'_>,
        sample_weight: &[f64],
        init_scores: Option<&[f64]>,
    ) -> Result<()> {
        let err = |msg: String| Err(Error::Training(msg));
        let n_rows = columns.first().map_or(target_len(target), Column::len);
        if feature_names.len() != columns.len() {
            return err(format!(
                "{} feature names for {} columns",
                feature_names.len(),
                columns.len()
            ));
        }
        for (i, name) in feature_names.iter().enumerate() {
            if feature_names[..i].contains(name) {
                return err(format!("duplicate feature name '{name}'"));
            }
        }
        for (i, column) in columns.iter().enumerate() {
            if column.len() != n_rows {
                return err(format!(
                    "column {i} has {} rows, but column 0 has {n_rows}",
                    column.len()
                ));
            }
            column.check_mask(i)?;
        }
        if target_len(target) != n_rows {
            return err(format!(
                "the target has {} rows, but the columns have {n_rows}",
                target_len(target)
            ));
        }
        if sample_weight.len() != n_rows {
            return err(format!(
                "there are {} sample weights for {n_rows} rows",
                sample_weight.len()
            ));
        }
        if n_rows == 0 {
            return err("there are no rows".into());
        }
        if let Target::Values(y) = target
            && y.iter().any(|y| !y.is_finite())
        {
            return err("the target has values that are NaN or infinite".into());
        }
        if self.task == TaskKind::Classification && self.objective != RegressionObjective::default()
        {
            return err(format!(
                "a classifier can't have the objective {}",
                self.objective
            ));
        }
        if let RegressionObjective::Tweedie { variance_power: p } = self.objective
            && !(p > 1.0 && p < 2.0)
        {
            return err(format!(
                "variance_power must be between 1 and 2, both excluded, got {p}"
            ));
        }
        if let Target::Values(y) = target {
            let refused = match self.objective {
                RegressionObjective::SquaredError => None,
                RegressionObjective::Gamma => y.iter().find(|y| **y <= 0.0).zip(Some("positive")),
                RegressionObjective::Poisson | RegressionObjective::Tweedie { .. } => {
                    y.iter().find(|y| **y < 0.0).zip(Some("0 or more"))
                }
            };
            if let Some((y, expected)) = refused {
                return err(format!(
                    "the target must be {expected} for {}, got {y}",
                    self.objective
                ));
            }
        }
        if init_scores.is_some_and(|init| init.iter().any(|s| !s.is_finite())) {
            return err("the initial scores have values that are NaN or infinite".into());
        }
        if sample_weight.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return err("sample weights must be finite and not negative".into());
        }
        if sample_weight.iter().sum::<f64>() <= 0.0 {
            return err("sample weights sum to zero".into());
        }
        // Boosting squares weighted sums of the gradients, which are at most
        // twice the largest target (less its initial score) for squared
        // error, and 1 for log loss. Those of deviances start from the
        // scores that balance them, and are no larger than the targets.
        let largest = |xs: &[f64]| xs.iter().fold(0.0, |max: f64, x| max.max(x.abs()));
        let largest_gradient = match target {
            Target::Values(y) => 2.0 * (largest(y) + init_scores.map_or(0.0, largest)),
            Target::Classes(_) => 1.0,
        };
        let largest_sum = largest_gradient.max(1.0) * sample_weight.iter().sum::<f64>().max(1.0);
        if !(largest_sum * largest_sum).is_finite() {
            return err("the target or the sample weights are too large to train on".into());
        }
        if self.outer_bags == 0 {
            return err("outer_bags must be at least 1".into());
        }
        for (name, bins) in [
            ("max_bins", self.max_bins),
            ("max_interaction_bins", self.max_interaction_bins),
        ] {
            if bins < 3 {
                return err(format!(
                    "{name} must be at least 3 (missing values, unknown values \
                     and the others), got {bins}"
                ));
            }
        }
        if let Interactions::PerFeature(x) = self.interactions
            && (x.is_nan() || x < 0.0)
        {
            return err(format!(
                "interactions_per_feature must be 0 or more, got {x}"
            ));
        }
        let p = &self.params;
        // Infinity is fine for these: as many greedy steps as rounds, no
        // split, no effect or no ordering of the categories.
        for (name, value) in [
            ("greedy_ratio", p.greedy_ratio),
            ("min_hessian", p.min_hessian),
            ("reg_lambda", p.reg_lambda),
            ("cat_smooth", p.cat_smooth),
        ] {
            if value.is_nan() || value < 0.0 {
                return err(format!("{name} must be 0 or more, got {value}"));
            }
        }
        if !(p.gain_scale >= 0.0 && p.gain_scale.is_finite()) {
            return err(format!(
                "gain_scale must be finite and 0 or more, got {}",
                p.gain_scale
            ));
        }
        // Negative values have a meaning, in interpret too: no limit, and
        // boosting on past the best validation metric.
        for (name, value) in [
            ("max_delta_step", p.max_delta_step),
            ("early_stopping_tolerance", p.early_stopping_tolerance),
        ] {
            if value.is_nan() {
                return err(format!("{name} must not be NaN"));
            }
        }
        if !(p.learning_rate > 0.0 && p.learning_rate.is_finite()) {
            return err("learning_rate must be positive".into());
        }
        if !(self.validation_size >= 0.0 && self.validation_size.is_finite()) {
            return err("validation_size must be 0 or more".into());
        }
        Ok(())
    }

    /// Hold out `validation_size` of the rows for validation, stratified by
    /// class for classification.
    fn split(&self, labels: &Labels, n_rows: usize, rng: &mut Rng) -> Vec<Role> {
        let mut roles = vec![Role::Train; n_rows];
        let fraction = if self.validation_size < 1.0 {
            self.validation_size
        } else {
            (self.validation_size / n_rows as f64).min(1.0)
        };
        if fraction <= 0.0 {
            return roles;
        }
        let strata: Vec<Vec<usize>> = match labels {
            Labels::Values(_) => vec![(0..n_rows).collect()],
            Labels::Classes(y) => {
                let n_classes = y.iter().max().map_or(0, |&m| m as usize + 1);
                let mut strata = vec![Vec::new(); n_classes];
                for (r, &c) in y.iter().enumerate() {
                    strata[c as usize].push(r);
                }
                strata
            }
        };
        for mut rows in strata {
            rng.shuffle(&mut rows);
            let n_val = (rows.len() as f64 * fraction).round() as usize;
            // Keep at least one training row in each class.
            let n_val = n_val.min(rows.len().saturating_sub(1));
            for &r in &rows[..n_val] {
                roles[r] = Role::Validation;
            }
        }
        roles
    }
}

fn target_len(target: &Target<'_>) -> usize {
    match target {
        Target::Values(y) => y.len(),
        Target::Classes(y) => y.len(),
    }
}

/// Sorted distinct classes, and each row's index among them.
fn encode_classes(y: &[ClassLabel]) -> Result<(Vec<ClassLabel>, Vec<u32>)> {
    fn rank(label: &ClassLabel) -> u8 {
        match label {
            ClassLabel::Bool(_) => 0,
            ClassLabel::Int(_) => 1,
            ClassLabel::Float(_) => 2,
            ClassLabel::Str(_) => 3,
        }
    }
    fn cmp(a: &ClassLabel, b: &ClassLabel) -> Ordering {
        match (a, b) {
            (ClassLabel::Bool(a), ClassLabel::Bool(b)) => a.cmp(b),
            (ClassLabel::Int(a), ClassLabel::Int(b)) => a.cmp(b),
            (ClassLabel::Float(a), ClassLabel::Float(b)) => a.total_cmp(b),
            (ClassLabel::Str(a), ClassLabel::Str(b)) => a.cmp(b),
            _ => rank(a).cmp(&rank(b)),
        }
    }
    if let Some(first) = y.first()
        && y.iter().any(|l| rank(l) != rank(first))
    {
        return Err(Error::Training(
            "class labels mix kinds (integers, strings, ...)".into(),
        ));
    }
    if y.iter()
        .any(|l| matches!(l, ClassLabel::Float(x) if !x.is_finite()))
    {
        return Err(Error::Training(
            "class labels must not be NaN or infinite".into(),
        ));
    }
    let mut classes = y.to_vec();
    classes.sort_by(cmp);
    classes.dedup_by(|a, b| cmp(a, b) == Ordering::Equal);
    let codes = y
        .iter()
        .map(|l| {
            classes
                .binary_search_by(|c| cmp(c, l))
                .expect("every label is a class") as u32
        })
        .collect();
    Ok((classes, codes))
}

/// One bag: its split, its random state, and what it learned.
struct Bag {
    roles: Vec<Role>,
    rng: Rng,
    /// The intercept boosting started from.
    intercept: Vec<f64>,
    /// One table per term: `n_bins * n_scores` values, class axis innermost.
    tables: Vec<Vec<f64>>,
    /// Steps boosted: for the main effects, then for the pairs if any.
    steps: Vec<usize>,
    /// How strongly each candidate pair interacts on this bag.
    strengths: Vec<f64>,
}

/// `f(bag)` for every bag, in parallel with the `parallel` feature, or the
/// first error met: bags not started by then are skipped.
fn map_bags<T: Send>(
    n_bags: usize,
    f: impl Fn(usize) -> Result<T> + Sync + Send,
) -> Result<Vec<T>> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (0..n_bags).into_par_iter().map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..n_bags).map(f).collect()
    }
}

/// The `n` pairs with the best rank on average over the bags (ties to the
/// first pair), sorted, as `interpret` picks and orders them.
fn pick_pairs(candidates: &[[usize; 2]], bags: &[Bag], n: usize) -> Vec<[usize; 2]> {
    if n == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let mut rank_sums = vec![0usize; candidates.len()];
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    for bag in bags {
        order.sort_by(|&a, &b| bag.strengths[b].total_cmp(&bag.strengths[a]));
        for (rank, &i) in order.iter().enumerate() {
            rank_sums[i] += rank;
        }
        order.sort_unstable();
    }
    order.sort_by_key(|&i| rank_sums[i]);
    let mut pairs: Vec<[usize; 2]> = order[..n].iter().map(|&i| candidates[i]).collect();
    pairs.sort_unstable();
    pairs
}

/// The most categories a feature can have for [`ungroup_categories`] to give
/// each its own bin: as many bins as a continuous feature has by default.
const MAX_UNGROUPED: usize = 1024;

/// Give the categories without rows, which shared the bin of another one while
/// pairs were boosted, a bin of their own with the same scores: `interpret`
/// can't merge models whose categories share bins. A feature with too many
/// keeps them grouped, or its tables would be huge.
fn ungroup_categories(features: &mut [BinnedFeature], pairs: &[[usize; 2]], bags: &mut [Bag]) {
    let n_mains = features.len();
    let old_sizes: Vec<usize> = features.iter().map(|f| f.level(true).1).collect();
    // The old bin of each new bin, for the features that change.
    let mut old_bins: Vec<Option<Vec<usize>>> = vec![None; n_mains];
    for (f, old) in features.iter_mut().zip(&mut old_bins) {
        if let Some(pair) = &f.pair
            && let PairBinning::Groups(groups) = &pair.binning
            && groups.len() <= MAX_UNGROUPED
        {
            let mut bins = vec![0];
            bins.extend(groups);
            bins.push(pair.n_bins - 1);
            *old = Some(bins);
            f.pair = None;
        }
    }
    for (i, &[a, b]) in pairs.iter().enumerate() {
        if old_bins[a].is_none() && old_bins[b].is_none() {
            continue;
        }
        let of = |f: usize| old_bins[f].clone().unwrap_or((0..old_sizes[f]).collect());
        let (rows, columns) = (of(a), of(b));
        for bag in bags.iter_mut() {
            let table = &mut bag.tables[n_mains + i];
            let k = table.len() / (old_sizes[a] * old_sizes[b]);
            let mut new = Vec::with_capacity(rows.len() * columns.len() * k);
            for &r in &rows {
                for &c in &columns {
                    let cell = (r * old_sizes[b] + c) * k;
                    new.extend_from_slice(&table[cell..cell + k]);
                }
            }
            *table = new;
        }
    }
}

/// The averaged model, and what `interpret` keeps of the bags.
struct Model {
    intercept: Vec<f64>,
    bagged_intercept: Vec<Vec<f64>>,
    term_scores: Vec<Vec<f64>>,
    standard_deviations: Vec<Vec<f64>>,
    /// Per term: the table of each bag, one after the other.
    bagged_scores: Vec<Vec<f64>>,
    /// Per term: the training weight in each bin.
    bin_weights: Vec<Vec<f64>>,
    /// Per bag: the weight of its training rows.
    bag_weights: Vec<f64>,
    /// Per stage (main effects, pairs), per bag: steps boosted.
    steps: Vec<Vec<usize>>,
}

/// Zero the missing and unknown bins of a term that hold no training weight,
/// on each axis of its table (`axes`, in bins, without the class axis), as
/// `interpret` does: whatever boosting and centering left there was not
/// learned from any row, and would shift the score of rows with a missing
/// value or a new category.
fn zero_unseen_edges(scores: &mut [f64], weights: &[f64], axes: &[usize], k: usize) {
    let mut stride = weights.len();
    for &n in axes {
        // Cell `c` is in bin `c / stride % n` of this axis.
        stride /= n;
        for edge in [0, n - 1] {
            let cells = || (0..weights.len()).filter(|c| c / stride % n == edge);
            if cells().all(|c| weights[c] == 0.0) {
                for c in cells() {
                    scores[c * k..(c + 1) * k].fill(0.0);
                }
            }
        }
    }
}

/// Center every bag's terms (their weighted mean goes to the intercept),
/// zero the missing and unknown bins without training weight, average the
/// bags, and fit the intercept to the whole training set, as `interpret`
/// does after boosting.
fn finish(data: &Data<'_>, terms: &[Vec<usize>], mut bags: Vec<Bag>) -> Result<Model> {
    data.check_cancelled()?;
    let k = data.objective.n_scores();
    let n_terms = terms.len();
    let bin_weights: Vec<Vec<f64>> = terms
        .iter()
        .map(|t| {
            let mut w = vec![0.0; data.term_n_bins(t)];
            for r in 0..data.n_rows() {
                w[data.term_bin(t, r)] += data.weights[r];
            }
            w
        })
        .collect();

    for bag in &mut bags {
        for ((scores, weights), term) in bag.tables.iter_mut().zip(&bin_weights).zip(terms) {
            for c in 0..k {
                let (mut sum, mut total) = (0.0, 0.0);
                for (b, &w) in weights.iter().enumerate() {
                    let s = scores[b * k + c];
                    if s.is_finite() {
                        sum += s * w;
                        total += w;
                    }
                }
                if total > 0.0 {
                    let mean = sum / total;
                    bag.intercept[c] += mean;
                    for b in 0..weights.len() {
                        scores[b * k + c] -= mean;
                    }
                }
            }
            zero_unseen_edges(scores, weights, &data.term_axes(term), k);
        }
    }

    let n_bags = bags.len() as f64;
    let mean_of = |values: &mut dyn Iterator<Item = f64>| values.sum::<f64>() / n_bags;
    let mut intercept: Vec<f64> = (0..k)
        .map(|c| mean_of(&mut bags.iter().map(|b| b.intercept[c])))
        .collect();
    let mut term_scores = Vec::with_capacity(n_terms);
    let mut standard_deviations = Vec::with_capacity(n_terms);
    let mut bagged_scores = Vec::with_capacity(n_terms);
    for t in 0..n_terms {
        // Moved out of the bags, so that two copies of all the tables, which
        // can be most of the memory of training, never exist at once.
        let len = bags[0].tables[t].len();
        let mut bagged = Vec::with_capacity(len * bags.len());
        for bag in &mut bags {
            bagged.append(&mut std::mem::take(&mut bag.tables[t]));
        }
        let of_bags = |i: usize| bagged[i..].iter().step_by(len);
        let mean: Vec<f64> = (0..len)
            .map(|i| mean_of(&mut of_bags(i).copied()))
            .collect();
        let std: Vec<f64> = (0..len)
            .map(|i| mean_of(&mut of_bags(i).map(|s| (s - mean[i]).powi(2))).sqrt())
            .collect();
        term_scores.push(mean);
        standard_deviations.push(std);
        bagged_scores.push(bagged);
    }
    let mut bagged_intercept: Vec<Vec<f64>> = bags.iter().map(|b| b.intercept.clone()).collect();

    // Fit the intercept to every row, with the terms fixed.
    let n = data.n_rows();
    let mut row_scores = match data.init_scores {
        Some(init) => init.to_vec(),
        None => vec![0.0; n * k],
    };
    for (t, term) in terms.iter().enumerate() {
        data.check_cancelled()?;
        for r in 0..n {
            let b = data.term_bin(term, r);
            for c in 0..k {
                row_scores[r * k + c] += term_scores[t][b * k + c];
            }
        }
    }
    let change = data.fit_intercept(&row_scores, &intercept)?;
    for c in 0..k {
        intercept[c] += change[c];
        for b in &mut bagged_intercept {
            b[c] += change[c];
        }
    }
    if k > 1 {
        // Multiclass scores are defined up to a constant: zero the largest
        // intercept, like interpret.
        let zero = (0..k)
            .max_by(|&a, &b| intercept[a].total_cmp(&intercept[b]))
            .expect("k > 1");
        let shift = intercept[zero];
        for x in &mut intercept {
            *x -= shift;
        }
        for b in &mut bagged_intercept {
            let shift = b[zero];
            for x in b.iter_mut() {
                *x -= shift;
            }
        }
    }

    let bag_weights = bags
        .iter()
        .map(|b| {
            let train = b.roles.iter().zip(data.weights);
            train
                .filter(|(role, _)| **role == Role::Train)
                .map(|(_, w)| w)
                .sum()
        })
        .collect();
    let steps = (0..bags[0].steps.len())
        .map(|stage| bags.iter().map(|b| b.steps[stage]).collect())
        .collect();

    Ok(Model {
        intercept,
        bagged_intercept,
        term_scores,
        standard_deviations,
        bagged_scores,
        bin_weights,
        bag_weights,
        steps,
    })
}

/// Build the model as if read from a file with every field `interpret` needs
/// to load it back (those of `detail="all"`).
fn to_ebm(
    data: &Data<'_>,
    terms: &[Vec<usize>],
    classes: Option<Vec<ClassLabel>>,
    model: Model,
) -> Result<Ebm> {
    let finite = |table: &Vec<f64>| table.iter().all(|s| s.is_finite());
    if !(model.term_scores.iter().all(finite)
        && model.standard_deviations.iter().all(finite)
        && finite(&model.intercept))
    {
        return Err(Error::Training(
            "the scores became infinite; a lower learning_rate may help".into(),
        ));
    }
    let k = data.objective.n_scores();
    let n_bags = model.bag_weights.len();
    let named = |fields: Vec<(&str, Kept)>| -> Fields {
        let fields = fields.into_iter();
        fields.map(|(name, v)| (name.to_string(), v)).collect()
    };
    let wrap = |xs: &[f64]| xs.iter().copied().map(JsonF64).collect::<Vec<_>>();

    let mut target_range = Vec::new();
    if let Labels::Values(y) = data.labels {
        let low = y.iter().copied().fold(f64::INFINITY, f64::min);
        let high = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        target_range = vec![
            ("min_target", Kept::float(low)),
            ("max_target", Kept::float(high)),
        ];
    }
    let task = match classes {
        Some(_) => "classification",
        None => "regression",
    };
    let link = match data.objective {
        Objective::Rmse => "identity",
        Objective::Deviance(_) => "log",
        Objective::Binary => "logit",
        Objective::Multiclass(_) => "mlogit",
    };
    let output = RawOutput {
        task: task.into(),
        classes: Classes(classes),
        link: link.into(),
        link_param: Some(JsonF64(f64::NAN)),
        others: named(target_range),
    };

    let features = data.features.iter().map(|f| {
        let mut others = vec![("num_unique_vals", Kept::integer(f.summary.n_unique))];
        let (kind, cuts, categories) = match &f.binning {
            Binning::Continuous(cuts) => {
                let mut levels = vec![wrap(cuts)];
                if let Some(PairBinning::Cuts(cuts)) = f.pair.as_ref().map(|pair| &pair.binning) {
                    levels.push(wrap(cuts));
                }
                if let Some((low, high, histogram)) = &f.summary.range {
                    let shape = vec![histogram.len()];
                    others.extend([
                        ("min", Kept::float(*low)),
                        ("max", Kept::float(*high)),
                        ("histogram_weights", Kept::floats(histogram.clone(), shape)),
                    ]);
                }
                ("continuous", Some(levels), None)
            }
            Binning::Nominal(categories) => {
                let one = |c: &String| CategoryEntry::One(c.clone());
                let mut levels: Vec<Vec<CategoryEntry>> =
                    vec![categories.iter().map(one).collect()];
                if let Some(PairBinning::Groups(groups)) = f.pair.as_ref().map(|pair| &pair.binning)
                {
                    // Runs of categories: `groups` is increasing.
                    let members = categories.iter().zip(groups).collect::<Vec<_>>();
                    let runs = members.chunk_by(|a, b| a.1 == b.1);
                    let entry = |run: &[(&String, &usize)]| match run {
                        [(c, _)] => one(c),
                        run => CategoryEntry::Many(run.iter().map(|(c, _)| (*c).clone()).collect()),
                    };
                    levels.push(runs.map(entry).collect());
                }
                ("nominal", None, Some(levels))
            }
        };
        RawFeature {
            name: f.name.clone(),
            kind: kind.into(),
            categories,
            cuts,
            others: named(others),
        }
    });

    let tables = model
        .term_scores
        .into_iter()
        .zip(model.standard_deviations)
        .zip(model.bagged_scores.into_iter().zip(model.bin_weights));
    let raw_terms =
        terms
            .iter()
            .zip(tables)
            .map(|(feats, ((scores, deviations), (bagged, weights)))| {
                let axes = data.term_axes(feats);
                let mut shape = axes.clone();
                if k > 1 {
                    shape.push(k);
                }
                let bagged_shape = [&[n_bags], shape.as_slice()].concat();
                let name = |&f: &usize| data.features[f].name.clone();
                RawTerm {
                    term_features: feats.iter().map(name).collect(),
                    scores: Kept::floats(scores, shape.clone()),
                    others: named(vec![
                        ("standard_deviations", Kept::floats(deviations, shape)),
                        ("bagged_scores", Kept::floats(bagged, bagged_shape)),
                        ("bin_weights", Kept::floats(weights, axes)),
                    ]),
                }
            });

    let intercept_shape = if k == 1 {
        vec![n_bags]
    } else {
        vec![n_bags, k]
    };
    let bagged_intercept = model.bagged_intercept.concat();
    let steps_shape = vec![model.steps.len(), n_bags];
    let others = named(vec![
        (
            "bagged_intercept",
            Kept::floats(bagged_intercept, intercept_shape),
        ),
        ("bag_weights", Kept::floats(model.bag_weights, vec![n_bags])),
        (
            "best_iteration",
            Kept::integers(model.steps.concat(), steps_shape),
        ),
        ("implementation", Kept::Other("ebm-rs".into())),
    ]);
    Ebm::from_raw_keeping_all(RawFile {
        version: "1.0".into(),
        ebm: RawEbm {
            outputs: vec![output],
            intercept: wrap(&model.intercept),
            features: features.collect(),
            terms: raw_terms.collect(),
            others,
        },
        others: Fields::new(),
    })
}
