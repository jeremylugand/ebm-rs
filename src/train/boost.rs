//! Boosting one outer bag: the schedule of `interpret`'s `boost()` (cyclic
//! smoothing rounds with random splits, then greedy steps that pick the
//! term with the largest gain, with early stopping on the validation rows),
//! growing one tree with two leaves per step, plus a separate leaf for the
//! missing bin.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use crate::access::BinIndex;
use crate::binned::{Bins, with_bins};
use crate::error::{Error, Result};

use super::bin::BinnedFeature;
use super::fastmath;
use super::progress::BagWatch;
use super::rng::Rng;

/// The loss being minimized.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Objective {
    /// Squared error.
    Rmse,
    /// A deviance of positive predictions, whose score is their log.
    Deviance(Deviance),
    /// Log loss on two classes, one score per row.
    Binary,
    /// Log loss on this many classes (3 or more), one score per class.
    Multiclass(usize),
}

impl Objective {
    pub fn n_scores(self) -> usize {
        match self {
            Objective::Rmse | Objective::Deviance(_) | Objective::Binary => 1,
            Objective::Multiclass(k) => k,
        }
    }

    /// The validation metric from the summed losses: RMSE, mean deviance or
    /// mean log loss.
    fn metric(self, loss_sum: f64, weight_sum: f64) -> f64 {
        let mean = loss_sum / weight_sum;
        match self {
            Objective::Rmse => mean.sqrt(),
            Objective::Deviance(_) => 2.0 * mean,
            Objective::Binary | Objective::Multiclass(_) => mean,
        }
    }

    /// What multiplies every Newton step: (K - 1) / K with K classes, as in
    /// `interpret`, which takes it from <https://arxiv.org/abs/1006.5051>.
    pub fn step_scale(self) -> f64 {
        match self {
            Objective::Rmse | Objective::Deviance(_) | Objective::Binary => 1.0,
            Objective::Multiclass(k) => (k as f64 - 1.0) / k as f64,
        }
    }

    /// The most one update may add to a score. A Newton step divides by the
    /// hessian, which is almost zero once a score is far off: for log loss, a
    /// step too far is followed by a larger one back, until the scores
    /// overflow. `min_hessian` makes it rare but doesn't prevent it. For
    /// squared error, the hessian is constant.
    fn max_update(self) -> f64 {
        match self {
            Objective::Rmse => f64::INFINITY,
            Objective::Deviance(_) => MAX_LOG_UPDATE,
            Objective::Binary | Objective::Multiclass(_) => MAX_LOG_ODDS_UPDATE,
        }
    }
}

/// Multiplies or divides the odds by 22,000: more than the steps of ordinary
/// training, even for a leaf that holds only a rare class.
const MAX_LOG_ODDS_UPDATE: f64 = 10.0;

/// Multiplies or divides a prediction by e. Where predictions are far below
/// the targets (or far above, for Gamma), a Newton step is exponentially too
/// long, and each step back only undoes a learning rate's worth of it.
const MAX_LOG_UPDATE: f64 = 1.0;

/// The deviances of the Tweedie family, whose variance is the mean to a power
/// `p`, as a function of the score `s`, the log of the prediction. Their
/// gradient is `e^((2 - p) s) - y e^((1 - p) s)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Deviance {
    /// `p` = 1.
    Poisson,
    /// `p` = 2.
    Gamma,
    /// This `p`, between 1 and 2.
    Tweedie(f64),
}

impl Deviance {
    fn power(self) -> f64 {
        match self {
            Deviance::Poisson => 1.0,
            Deviance::Gamma => 2.0,
            Deviance::Tweedie(p) => p,
        }
    }

    /// The part of a row's loss that its score doesn't change, left out of
    /// [`loss`]. As in `interpret`, Tweedie's is left out of the metric too.
    fn constant(self, y: f64) -> f64 {
        match self {
            Deviance::Poisson if y > 0.0 => y * y.ln() - y,
            Deviance::Poisson | Deviance::Tweedie(_) => 0.0,
            Deviance::Gamma => -1.0 - y.ln(),
        }
    }

    /// The best constant to add to the scores of these rows, each given as
    /// its target, weight and score: where the gradients sum to zero. Summed
    /// as logs, so that no score is too large. `None` when no row with a
    /// weight has a positive target.
    fn best_shift(self, rows: impl Iterator<Item = (f64, f64, f64)>) -> Option<f64> {
        let p = self.power();
        let (mut targets, mut predictions) = (LogSum::default(), LogSum::default());
        for (y, w, s) in rows {
            if w > 0.0 {
                predictions.add(w.ln() + (2.0 - p) * s);
                if y > 0.0 {
                    targets.add(w.ln() + y.ln() + (1.0 - p) * s);
                }
            }
        }
        (targets.sum > 0.0).then(|| targets.ln() - predictions.ln())
    }
}

/// A sum of exponentials, held as `sum * e^max`.
struct LogSum {
    max: f64,
    sum: f64,
}

impl Default for LogSum {
    fn default() -> Self {
        LogSum {
            max: f64::NEG_INFINITY,
            sum: 0.0,
        }
    }
}

impl LogSum {
    fn add(&mut self, x: f64) {
        if x > self.max {
            self.sum = self.sum * (self.max - x).exp() + 1.0;
            self.max = x;
        } else {
            self.sum += (x - self.max).exp();
        }
    }

    fn ln(&self) -> f64 {
        self.max + self.sum.ln()
    }
}

/// The log of the prediction when every target is zero, whose best score is
/// minus infinity.
const LOG_OF_ZERO: f64 = -34.5; // about ln(1e-15)

/// What each row should predict.
#[derive(Debug, Clone)]
pub(crate) enum Labels {
    Values(Vec<f64>),
    Classes(Vec<u32>),
}

impl Labels {
    /// Row `r`'s label as a float: the value, or the class index.
    fn get(&self, r: usize) -> f64 {
        match self {
            Labels::Values(y) => y[r],
            Labels::Classes(y) => f64::from(y[r]),
        }
    }
}

/// The training data shared by every bag.
pub(crate) struct Data<'a> {
    pub features: &'a [BinnedFeature],
    pub objective: Objective,
    pub labels: &'a Labels,
    pub weights: &'a [f64],
    /// What each row's scores start from: `n * k` scores, row-major.
    pub init_scores: Option<&'a [f64]>,
    /// Set from another thread to stop training.
    pub cancel: Option<&'a AtomicBool>,
}

/// An error once `cancel` is set. Cheap enough for every boosting step.
#[inline]
pub(crate) fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<()> {
    match cancel {
        Some(flag) if flag.load(Relaxed) => Err(Error::Cancelled),
        _ => Ok(()),
    }
}

impl Data<'_> {
    pub fn check_cancelled(&self) -> Result<()> {
        check_cancelled(self.cancel)
    }

    pub fn n_rows(&self) -> usize {
        self.weights.len()
    }

    /// The number of bins on each axis of a term's table (without the class
    /// axis): a pair uses its features' bins in interactions.
    pub fn term_axes(&self, term: &[usize]) -> Vec<usize> {
        let pair = term.len() > 1;
        term.iter()
            .map(|&f| self.features[f].level(pair).1)
            .collect()
    }

    /// The number of cells of a term's table (without the class axis).
    pub fn term_n_bins(&self, term: &[usize]) -> usize {
        self.term_axes(term).iter().product()
    }

    /// The cell of a term's table that row `r` falls in (first feature major).
    pub fn term_bin(&self, term: &[usize], r: usize) -> usize {
        match *term {
            [f] => self.features[f].bins.get(r),
            [a, b] => {
                let (bins_a, _) = self.features[a].level(true);
                let (bins_b, n_b) = self.features[b].level(true);
                bins_a.get(r) * n_b + bins_b.get(r)
            }
            _ => unreachable!("terms have one or two features"),
        }
    }

    /// Every row's scores: the intercept, plus each term's score and the
    /// initial score.
    pub fn row_scores(&self, init: &Init<'_>, rows: &[usize]) -> Vec<f64> {
        let k = init.intercept.len();
        let mut scores = Vec::with_capacity(rows.len() * k);
        for _ in rows {
            scores.extend_from_slice(init.intercept);
        }
        if let Some((terms, tables)) = init.base {
            for (term, table) in terms.iter().zip(tables) {
                for (i, &r) in rows.iter().enumerate() {
                    let b = self.term_bin(term, r);
                    for c in 0..k {
                        scores[i * k + c] += table[b * k + c];
                    }
                }
            }
        }
        if let Some(init) = self.init_scores {
            for (row, &r) in scores.chunks_exact_mut(k).zip(rows) {
                for (s, x) in row.iter_mut().zip(&init[r * k..(r + 1) * k]) {
                    *s += x;
                }
            }
        }
        scores
    }

    /// Row `r`'s initial score, with one score per row.
    fn init_score(&self, r: usize) -> f64 {
        self.init_scores.map_or(0.0, |init| init[r])
    }

    /// The best constant scores for these rows, on top of their initial
    /// scores: the mean, its log, or the log odds of the class frequencies.
    pub fn base_scores(&self, rows: impl Iterator<Item = usize> + Clone) -> Result<Vec<f64>> {
        let k = self.objective.n_scores();
        Ok(match self.labels {
            Labels::Values(y) => {
                if let Objective::Deviance(deviance) = self.objective {
                    return Ok(vec![self.best_log_shift(deviance, y, rows)]);
                }
                let (mut sum, mut total) = (0.0, 0.0);
                for r in rows {
                    sum += (y[r] - self.init_score(r)) * self.weights[r];
                    total += self.weights[r];
                }
                vec![if total > 0.0 { sum / total } else { 0.0 }]
            }
            Labels::Classes(y) => {
                if let Some(init) = self.init_scores {
                    // As many steps as `interpret` takes.
                    return self.intercept_change(y, rows, 25, |r, c| init[r * k + c]);
                }
                let mut counts = vec![0.0; k.max(2)];
                for r in rows {
                    counts[y[r] as usize] += self.weights[r];
                }
                let total: f64 = counts.iter().sum();
                // A class missing from the bag would give an infinite score.
                let log_p = |c: f64| (c / total).max(1e-15).ln();
                if self.objective == Objective::Binary {
                    vec![log_p(counts[1]) - log_p(counts[0])]
                } else {
                    counts.iter().map(|&c| log_p(c)).collect()
                }
            }
        })
    }

    /// [`base_scores`](Self::base_scores) for a deviance. When these rows'
    /// targets are all zero (no claim in the bag), the best score for every
    /// row: theirs is minus infinity.
    fn best_log_shift(
        &self,
        deviance: Deviance,
        y: &[f64],
        rows: impl Iterator<Item = usize>,
    ) -> f64 {
        let row = |r: usize| (y[r], self.weights[r], self.init_score(r));
        deviance
            .best_shift(rows.map(row))
            .or_else(|| deviance.best_shift((0..self.n_rows()).map(row)))
            .unwrap_or(LOG_OF_ZERO)
    }

    /// How much to add to `intercept` to best fit every row, given the other
    /// scores of each row.
    ///
    /// The mean residual for squared error, the exact solution for a
    /// deviance; for log loss, 100 Newton steps, as `interpret`'s final
    /// intercept rounds.
    pub fn fit_intercept(&self, row_scores: &[f64], intercept: &[f64]) -> Result<Vec<f64>> {
        let k = intercept.len();
        let n = self.n_rows();
        match self.labels {
            Labels::Values(y) => {
                if let Objective::Deviance(deviance) = self.objective {
                    let rows =
                        (0..n).map(|r| (y[r], self.weights[r], row_scores[r] + intercept[0]));
                    return Ok(vec![deviance.best_shift(rows).unwrap_or(0.0)]);
                }
                let (mut sum, mut total) = (0.0, 0.0);
                for r in 0..n {
                    sum += (y[r] - intercept[0] - row_scores[r]) * self.weights[r];
                    total += self.weights[r];
                }
                Ok(vec![sum / total])
            }
            Labels::Classes(y) => {
                let score = |r: usize, c: usize| row_scores[r * k + c] + intercept[c];
                self.intercept_change(y, 0..n, 100, score)
            }
        }
    }

    /// `rounds` Newton steps of size 0.25 (see [`Objective::step_scale`]) to
    /// fit what to add to the scores of these rows, for log loss.
    fn intercept_change(
        &self,
        y: &[u32],
        rows: impl Iterator<Item = usize> + Clone,
        rounds: usize,
        score: impl Fn(usize, usize) -> f64,
    ) -> Result<Vec<f64>> {
        let k = self.objective.n_scores();
        let step_size = 0.25 * self.objective.step_scale();
        let mut change = vec![0.0; k];
        let mut s = vec![0.0; k];
        let mut p = vec![0.0; k];
        for _ in 0..rounds {
            self.check_cancelled()?;
            let mut g = vec![0.0; k];
            let mut h = vec![0.0; k];
            for r in rows.clone() {
                for c in 0..k {
                    s[c] = score(r, c) + change[c];
                }
                let w = self.weights[r];
                if k == 1 {
                    let q = sigmoid(s[0]);
                    g[0] += (q - f64::from(y[r])) * w;
                    h[0] += q * (1.0 - q) * w;
                } else {
                    softmax(&s, &mut p);
                    for c in 0..k {
                        g[c] += (p[c] - f64::from(c as u32 == y[r])) * w;
                        h[c] += p[c] * (1.0 - p[c]) * w;
                    }
                }
            }
            for c in 0..k {
                // The hessian can be zero with rows left to fit, when all
                // scores are far off: step by the most then.
                if g[c] != 0.0 {
                    let step = step_size * g[c] / h[c];
                    change[c] -= step.clamp(-MAX_INTERCEPT_STEP, MAX_INTERCEPT_STEP);
                }
            }
        }
        Ok(change)
    }
}

/// The most one step of [`Data::intercept_change`] may move a class's
/// intercept. The final intercept starts close to the best one, unless some
/// bags had no training weight for a class: it then starts so low that the
/// hessian is almost zero, and a full Newton step would send it past any
/// useful value. The 100 steps still add up to more than the lowest start
/// (`ln(1e-15)`).
const MAX_INTERCEPT_STEP: f64 = 1.0;

pub(crate) use super::fastmath::sigmoid;

pub(crate) fn softmax(scores: &[f64], out: &mut [f64]) {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for (o, &s) in out.iter_mut().zip(scores) {
        *o = fastmath::exp(s - max);
        sum += *o;
    }
    for o in out.iter_mut() {
        *o /= sum;
    }
}

fn log_sum_exp(scores: &[f64]) -> f64 {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    max + scores
        .iter()
        .map(|&s| fastmath::exp(s - max))
        .sum::<f64>()
        .ln()
}

/// Gradient and hessian of the Poisson deviance.
#[inline(always)]
fn poisson(y: f64, s: f64) -> (f64, f64) {
    let m = fastmath::exp(s);
    (m - y, m)
}

/// Gradient and hessian of the Gamma deviance.
#[inline(always)]
fn gamma(y: f64, s: f64) -> (f64, f64) {
    let ratio = y * fastmath::exp(-s);
    (1.0 - ratio, ratio)
}

/// Gradient and hessian of the Tweedie deviance of variance power `p`.
#[inline(always)]
fn tweedie(p: f64, y: f64, s: f64) -> (f64, f64) {
    let a = fastmath::exp((2.0 - p) * s);
    let b = y * fastmath::exp((1.0 - p) * s);
    (a - b, (2.0 - p) * a + (p - 1.0) * b)
}

/// Gradient and hessian of one row's loss at `s`, times its weight `w`.
#[inline(always)]
fn gradients(objective: Objective, y: f64, w: f64, s: &[f64], g: &mut [f64], h: &mut [f64]) {
    match objective {
        Objective::Rmse => {
            g[0] = (s[0] - y) * w;
            h[0] = w;
        }
        Objective::Deviance(deviance) => {
            let (gradient, hessian) = match deviance {
                Deviance::Poisson => poisson(y, s[0]),
                Deviance::Gamma => gamma(y, s[0]),
                Deviance::Tweedie(p) => tweedie(p, y, s[0]),
            };
            g[0] = gradient * w;
            h[0] = hessian * w;
        }
        Objective::Binary => {
            let p = sigmoid(s[0]);
            g[0] = (p - y) * w;
            h[0] = p * (1.0 - p) * w;
        }
        Objective::Multiclass(_) => {
            softmax(s, g);
            let y = y as usize;
            for (c, (gc, hc)) in g.iter_mut().zip(h.iter_mut()).enumerate() {
                let p = *gc;
                *hc = p * (1.0 - p) * w;
                *gc = (p - f64::from(c == y)) * w;
            }
        }
    }
}

/// One row's loss at `s`, times its weight (squared error for RMSE, half the
/// deviance without its [`constant`](Deviance::constant) for a deviance).
#[inline(always)]
fn loss(objective: Objective, y: f64, w: f64, s: &[f64]) -> f64 {
    match objective {
        Objective::Rmse => {
            let d = s[0] - y;
            d * d * w
        }
        Objective::Deviance(deviance) => {
            let s = s[0];
            let loss = match deviance {
                Deviance::Poisson => fastmath::exp(s) - y * s,
                Deviance::Gamma => y * fastmath::exp(-s) + s,
                Deviance::Tweedie(p) => {
                    fastmath::exp((2.0 - p) * s) / (2.0 - p)
                        + y * fastmath::exp((1.0 - p) * s) / (p - 1.0)
                }
            };
            loss * w
        }
        Objective::Binary => {
            // log(1 + e^s) - y * s.
            (fastmath::softplus(s[0]) - y * s[0]) * w
        }
        Objective::Multiclass(_) => (log_sum_exp(s) - s[y as usize]) * w,
    }
}

/// Boosting settings, as in `interpret`'s estimators.
#[derive(Debug, Clone)]
pub(crate) struct Params {
    pub learning_rate: f64,
    pub greedy_ratio: f64,
    pub cyclic_progress: f64,
    pub smoothing_rounds: usize,
    pub max_rounds: usize,
    pub early_stopping_rounds: usize,
    pub early_stopping_tolerance: f64,
    pub min_samples_leaf: usize,
    pub min_hessian: f64,
    pub reg_lambda: f64,
    pub max_delta_step: f64,
    pub gain_scale: f64,
    pub min_cat_samples: usize,
    pub cat_smooth: f64,
}

/// Which rows a bag trains on and which it validates on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    Train,
    Validation,
}

/// Where boosting starts: the intercept, plus terms already learned (the
/// main effects, when boosting interactions).
pub(crate) struct Init<'a> {
    pub intercept: &'a [f64],
    pub base: Option<BaseTerms<'a>>,
}

/// Terms already learned, and their tables.
pub(crate) type BaseTerms<'a> = (&'a [Vec<usize>], &'a [Vec<f64>]);

/// A pair's tree: the feature cut first (0 or 1), where, the cut of each
/// side on the other feature, and the leaves' score.
type PairTree = (usize, usize, Option<usize>, Option<usize>, f64);

/// A cut of a main effect: the number of groups on its low side, and whether
/// the rare categories are on that side too.
type Cut = (usize, bool);

impl Params {
    fn gain(&self) -> Gain {
        Gain {
            lambda: self.reg_lambda,
            max_step: if self.max_delta_step > 0.0 {
                self.max_delta_step
            } else {
                f64::INFINITY
            },
        }
    }

    /// Fewest rows on each side of a split. As in `interpret`, the random
    /// splits of the smoothing rounds only need one: with a high limit, most
    /// of a feature could never be split.
    fn min_leaf(&self, random: bool) -> usize {
        if random {
            1
        } else {
            self.min_samples_leaf.max(1)
        }
    }

    /// Least hessian on each side of a split. Random splits don't follow a
    /// high limit either, only one that keeps out leaves whose every row is
    /// settled: the classifiers' default.
    fn min_leaf_hessian(&self, random: bool) -> f64 {
        if random {
            self.min_hessian.min(1e-4)
        } else {
            self.min_hessian
        }
    }
}

/// The smallest hessian of a leaf over the scores. `min_hessian` applies to
/// every class, as in `interpret`: on their sum, a leaf where one class is
/// settled would keep pushing its score away for the sake of the others.
#[inline(always)]
fn smallest(h: &[f64]) -> f64 {
    h.iter().copied().fold(f64::INFINITY, f64::min)
}

/// The better of the two trees that cut one side of a primary cut: each
/// side's best cut with its leaves' score, if any is allowed, and each side's
/// score as a single leaf. Returns the low side's cut, the high side's, and
/// the tree's score.
///
/// As in `interpret`, a tree cuts each feature once, so it has three leaves,
/// and there is none when neither side can be cut. The primary cut alone would
/// do harm: once the hessian left allows nothing else, it often brings tiny
/// gains for millions of steps, too steadily for early stopping.
fn cut_one_side(
    low: Option<(usize, f64)>,
    high: Option<(usize, f64)>,
    low_leaf: f64,
    high_leaf: f64,
) -> Option<(Option<usize>, Option<usize>, f64)> {
    let low = low.map(|(j, score)| (Some(j), None, score + high_leaf));
    let high = high.map(|(j, score)| (None, Some(j), low_leaf + score));
    match (low, high) {
        (Some(l), Some(h)) if h.2 > l.2 => Some(h),
        (low, high) => low.or(high),
    }
}

/// How a term's table is split.
#[derive(Debug, Clone, Copy)]
enum Shape {
    Main { nominal: bool, n_bins: usize },
    Pair { n1: usize, n2: usize },
}

/// A term's candidate update, ranked by gain in the greedy phase.
#[derive(Debug, Clone, Copy)]
struct Key {
    gain: f64,
    /// Random tie-breaker.
    seed: u64,
    term: usize,
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Key {
    /// Greater is better: a larger gain, then a smaller seed.
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain
            .total_cmp(&other.gain)
            .then_with(|| other.seed.cmp(&self.seed))
            .then_with(|| other.term.cmp(&self.term))
    }
}

/// The training or the validation rows of a bag, gathered together.
struct Part {
    /// Per term.
    bins: Vec<Bins>,
    y: Vec<f64>,
    w: Vec<f64>,
    /// `n * k` scores, row-major.
    scores: Vec<f64>,
}

impl Part {
    fn new(data: &Data<'_>, rows: &[usize], terms: &[Vec<usize>], init: &Init<'_>) -> Self {
        Part {
            bins: terms
                .iter()
                .map(|t| {
                    let bins = rows.iter().map(|&r| data.term_bin(t, r));
                    Bins::new(data.term_n_bins(t), bins)
                })
                .collect(),
            y: rows.iter().map(|&r| data.labels.get(r)).collect(),
            w: rows.iter().map(|&r| data.weights[r]).collect(),
            scores: data.row_scores(init, rows),
        }
    }

    fn weight(&self) -> f64 {
        self.w.iter().sum()
    }

    fn loss(&self, objective: Objective, k: usize) -> f64 {
        (0..self.y.len())
            .map(|i| {
                loss(
                    objective,
                    self.y[i],
                    self.w[i],
                    &self.scores[i * k..(i + 1) * k],
                )
            })
            .sum()
    }
}

/// Per-bin sums for one term, reused from step to step.
#[derive(Default)]
struct Histogram {
    g: Vec<f64>,
    h: Vec<f64>,
    count: Vec<u32>,
}

impl Histogram {
    fn reset(&mut self, n_bins: usize, k: usize) {
        self.g.clear();
        self.g.resize(n_bins * k, 0.0);
        self.h.clear();
        self.h.resize(n_bins * k, 0.0);
        self.count.clear();
        self.count.resize(n_bins, 0);
    }
}

/// Add the training rows' gradients and hessians to `hist`, row by row
/// (with several scores per row: one score per row sums by bin instead).
#[inline(always)]
fn fill_histogram<B: BinIndex>(
    bins: &[B],
    grad: &[f64],
    hess: &[f64],
    k: usize,
    hist: &mut Histogram,
) {
    for (i, &b) in bins.iter().enumerate() {
        let b = b.index();
        for c in 0..k {
            hist.g[b * k + c] += grad[i * k + c];
            hist.h[b * k + c] += hess[i * k + c];
        }
    }
}

/// Add `update` to the training rows' scores and refresh their gradients.
/// With `FUSE`, also add the new gradients (and hessians, unless they are
/// fixed) to `next_hist`, the histogram of the term binned by `next`: the
/// next step's histogram, built without another pass over the rows. With
/// one score per row, that is in passes over the rows: their scores, their
/// gradients (a loop on plain arrays, which the compiler vectorizes), then
/// the histogram (see [`sum_rows`]); `by_bin` lists the rows by bin of the
/// term of `next`, when it has fewer bins than rows.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn apply_train<B: BinIndex, N: BinIndex, const FUSE: bool>(
    objective: Objective,
    bins: &[B],
    update: &[f64],
    (y, w, scores): (&[f64], &[f64], &mut [f64]),
    grad: &mut [f64],
    hess: &mut [f64],
    k: usize,
    next: &[N],
    next_hist: &mut Histogram,
    by_bin: Option<(&[u32], &[u32])>,
) {
    // For RMSE, whose gradients are cheap, a histogram summed by row is
    // added in the same pass as the gradients, where its waits overlap with
    // the arithmetic; otherwise the histogram is a pass of its own.
    let by_bin = by_bin.filter(|_| FUSE);
    match objective {
        Objective::Rmse => match by_bin {
            Some(by_bin) => {
                for (i, &b) in bins.iter().enumerate() {
                    let s = &mut scores[i];
                    *s += update[b.index()];
                    grad[i] = (*s - y[i]) * w[i];
                }
                sum_rows(Some(by_bin), next, grad, &mut next_hist.g);
            }
            None => {
                for (i, &b) in bins.iter().enumerate() {
                    let s = &mut scores[i];
                    *s += update[b.index()];
                    grad[i] = (*s - y[i]) * w[i];
                    if FUSE {
                        next_hist.g[next[i].index()] += grad[i];
                    }
                }
            }
        },
        Objective::Binary | Objective::Deviance(_) => {
            // In passes, so that the gradients' loop runs on plain arrays,
            // which the compiler vectorizes.
            for (s, &b) in scores.iter_mut().zip(bins) {
                *s += update[b.index()];
            }
            match objective {
                Objective::Deviance(deviance) => {
                    deviance_gradients(deviance, y, w, scores, grad, hess);
                }
                _ => binary_gradients(y, w, scores, grad, hess),
            }
            if FUSE {
                sum_rows_2(
                    by_bin,
                    next,
                    (grad, hess),
                    (&mut next_hist.g, &mut next_hist.h),
                );
            }
        }
        Objective::Multiclass(_) => {
            for (i, &b) in bins.iter().enumerate() {
                let b = b.index();
                let rows = i * k..(i + 1) * k;
                let s = &mut scores[rows.clone()];
                for c in 0..k {
                    s[c] += update[b * k + c];
                }
                gradients(
                    objective,
                    y[i],
                    w[i],
                    s,
                    &mut grad[rows.clone()],
                    &mut hess[rows],
                );
                if FUSE {
                    let n = next[i].index();
                    for c in 0..k {
                        next_hist.g[n * k + c] += grad[i * k + c];
                        next_hist.h[n * k + c] += hess[i * k + c];
                    }
                }
            }
        }
    }
}

/// Add `update` to the validation rows' scores, and return their loss sum.
/// For log loss on two classes and deviances, in three passes: the scores, then each
/// row's loss into `losses` (a loop on plain arrays, which the compiler
/// vectorizes), then their sum, in row order.
#[inline(never)]
fn apply_validation<B: BinIndex>(
    objective: Objective,
    bins: &[B],
    update: &[f64],
    (y, w, scores): (&[f64], &[f64], &mut [f64]),
    k: usize,
    losses: &mut Vec<f64>,
) -> f64 {
    if matches!(objective, Objective::Binary | Objective::Deviance(_)) {
        return validation_in_passes(objective, bins, update, (y, w, scores), losses);
    }
    let mut total = 0.0;
    for (i, &b) in bins.iter().enumerate() {
        let b = b.index();
        let s = &mut scores[i * k..(i + 1) * k];
        for c in 0..k {
            s[c] += update[b * k + c];
        }
        total += loss(objective, y[i], w[i], s);
    }
    total
}

/// Add each row's value to `sums[bin]`. With `by_bin`, bin by bin:
/// `order` lists the rows by bin, in row order within a bin, and bin `b`'s
/// rows are `order[starts[b]..starts[b + 1]]`; each bin is summed in a
/// register, with no wait on the previous row's sum when consecutive rows
/// share a bin. Otherwise row by row, for terms with more bins than rows.
/// Either way, the same sums in the same order.
#[inline(always)]
fn sum_rows<N: BinIndex>(
    by_bin: Option<(&[u32], &[u32])>,
    bins: &[N],
    values: &[f64],
    sums: &mut [f64],
) {
    match by_bin {
        Some((order, starts)) => sum_by_bin(order, starts, values, sums),
        None => {
            for (&b, &v) in bins.iter().zip(values) {
                sums[b.index()] += v;
            }
        }
    }
}

/// Sum a term's histogram by bin when two rows fall in the same bin at
/// least this often, and there are at least this many rows per bin on
/// average (see `Booster::by_bin`).
const SAME_BIN_MIN: f64 = 1.0 / 16.0;
const ROWS_PER_BIN_MIN: usize = 8;

// Not inlined, to keep the boosting loop's code as it was where the
// histograms are summed by row.
#[inline(never)]
fn sum_by_bin(order: &[u32], starts: &[u32], values: &[f64], sums: &mut [f64]) {
    for (b, sum) in sums.iter_mut().enumerate() {
        let mut total = *sum;
        for &r in &order[starts[b] as usize..starts[b + 1] as usize] {
            total += values[r as usize];
        }
        *sum = total;
    }
}

#[inline(never)]
fn sum_by_bin_2(
    order: &[u32],
    starts: &[u32],
    (a, b): (&[f64], &[f64]),
    (sums_a, sums_b): (&mut [f64], &mut [f64]),
) {
    for bin in 0..sums_a.len() {
        let (mut ta, mut tb) = (sums_a[bin], sums_b[bin]);
        for &r in &order[starts[bin] as usize..starts[bin + 1] as usize] {
            ta += a[r as usize];
            tb += b[r as usize];
        }
        sums_a[bin] = ta;
        sums_b[bin] = tb;
    }
}

/// [`sum_rows`] for two values per row.
#[inline(always)]
fn sum_rows_2<N: BinIndex>(
    by_bin: Option<(&[u32], &[u32])>,
    bins: &[N],
    (a, b): (&[f64], &[f64]),
    (sums_a, sums_b): (&mut [f64], &mut [f64]),
) {
    match by_bin {
        Some((order, starts)) => sum_by_bin_2(order, starts, (a, b), (sums_a, sums_b)),
        None => {
            for (i, &bin) in bins.iter().enumerate() {
                sums_a[bin.index()] += a[i];
                sums_b[bin.index()] += b[i];
            }
        }
    }
}

fn binary_gradients(y: &[f64], w: &[f64], scores: &[f64], grad: &mut [f64], hess: &mut [f64]) {
    let n = scores.len();
    let (y, w, grad, hess) = (&y[..n], &w[..n], &mut grad[..n], &mut hess[..n]);
    for i in 0..n {
        let p = sigmoid(scores[i]);
        grad[i] = (p - y[i]) * w[i];
        hess[i] = p * (1.0 - p) * w[i];
    }
}

// Not inlined, to keep the other objectives' loops as they were.
#[inline(never)]
fn deviance_gradients(
    deviance: Deviance,
    y: &[f64],
    w: &[f64],
    scores: &[f64],
    grad: &mut [f64],
    hess: &mut [f64],
) {
    #[inline(always)]
    fn each(
        (y, w, scores): (&[f64], &[f64], &[f64]),
        (grad, hess): (&mut [f64], &mut [f64]),
        f: impl Fn(f64, f64) -> (f64, f64),
    ) {
        let n = scores.len();
        let (y, w, grad, hess) = (&y[..n], &w[..n], &mut grad[..n], &mut hess[..n]);
        for i in 0..n {
            let (g, h) = f(y[i], scores[i]);
            grad[i] = g * w[i];
            hess[i] = h * w[i];
        }
    }
    let (rows, out) = ((y, w, scores), (grad, hess));
    // One loop each, for the compiler to vectorize.
    match deviance {
        Deviance::Poisson => each(rows, out, poisson),
        Deviance::Gamma => each(rows, out, gamma),
        Deviance::Tweedie(p) => each(rows, out, |y, s| tweedie(p, y, s)),
    }
}

/// [`apply_validation`] in passes. Not inlined, to keep the other
/// objectives' loop as it was.
#[inline(never)]
fn validation_in_passes<B: BinIndex>(
    objective: Objective,
    bins: &[B],
    update: &[f64],
    (y, w, scores): (&[f64], &[f64], &mut [f64]),
    losses: &mut Vec<f64>,
) -> f64 {
    for (s, &b) in scores.iter_mut().zip(bins) {
        *s += update[b.index()];
    }
    losses.clear();
    losses.resize(scores.len(), 0.0);
    // One loop each, for the compiler to vectorize.
    match objective {
        Objective::Deviance(Deviance::Poisson) => {
            row_losses(Objective::Deviance(Deviance::Poisson), y, w, scores, losses);
        }
        Objective::Deviance(Deviance::Gamma) => {
            row_losses(Objective::Deviance(Deviance::Gamma), y, w, scores, losses);
        }
        Objective::Deviance(Deviance::Tweedie(p)) => {
            row_losses(
                Objective::Deviance(Deviance::Tweedie(p)),
                y,
                w,
                scores,
                losses,
            );
        }
        _ => row_losses(Objective::Binary, y, w, scores, losses),
    }
    losses.iter().fold(0.0, |total, &l| total + l)
}

#[inline(always)]
fn row_losses(objective: Objective, y: &[f64], w: &[f64], scores: &[f64], out: &mut [f64]) {
    let n = out.len();
    let (y, w, scores) = (&y[..n], &w[..n], &scores[..n]);
    for i in 0..n {
        out[i] = loss(objective, y[i], w[i], &scores[i..i + 1]);
    }
}

/// One leaf's sums.
#[derive(Clone)]
struct Leaf {
    g: Vec<f64>,
    h: Vec<f64>,
    count: usize,
}

impl Leaf {
    fn new(k: usize) -> Self {
        Leaf {
            g: vec![0.0; k],
            h: vec![0.0; k],
            count: 0,
        }
    }

    #[inline(always)]
    fn add_bin(&mut self, hist: &Histogram, bin: usize) {
        let k = self.g.len();
        for c in 0..k {
            self.g[c] += hist.g[bin * k + c];
            self.h[c] += hist.h[bin * k + c];
        }
        self.count += hist.count[bin] as usize;
    }

    #[inline(always)]
    fn add(&mut self, other: &Leaf) {
        for c in 0..self.g.len() {
            self.g[c] += other.g[c];
            self.h[c] += other.h[c];
        }
        self.count += other.count;
    }

    #[inline(always)]
    fn sub_into(&self, other: &Leaf, out: &mut Leaf) {
        for c in 0..self.g.len() {
            out.g[c] = self.g[c] - other.g[c];
            out.h[c] = self.h[c] - other.h[c];
        }
        out.count = self.count - other.count;
    }

    /// What `min_hessian` applies to.
    #[inline(always)]
    fn smallest_hessian(&self) -> f64 {
        smallest(&self.h)
    }

    /// The loss decrease this leaf would bring on its own.
    #[inline(always)]
    fn score(&self, gain: Gain) -> f64 {
        gain.sum(&self.g, &self.h)
    }

    /// The leaf's update: a Newton step, times the learning rate, no larger
    /// than `max_update` (see [`Objective::max_update`]).
    fn values(&self, p: &Params, max_update: f64) -> Vec<f64> {
        self.g
            .iter()
            .zip(&self.h)
            .map(|(&g, &h)| {
                let d = h + p.reg_lambda;
                let mut v = if d > 0.0 { -g / d } else { 0.0 };
                if p.max_delta_step > 0.0 {
                    v = v.clamp(-p.max_delta_step, p.max_delta_step);
                }
                (v * p.learning_rate).clamp(-max_update, max_update)
            })
            .collect()
    }
}

/// The loss decrease a leaf brings on its own, which is what splits are
/// compared by.
#[derive(Clone, Copy)]
struct Gain {
    lambda: f64,
    /// The largest step (`max_delta_step`), infinite without a limit.
    max_step: f64,
}

impl Gain {
    /// For one score: `G² / (H + λ)`, or less when the step is limited.
    #[inline(always)]
    fn of(self, g: f64, h: f64) -> f64 {
        let d = h + self.lambda;
        if d > 0.0 {
            if self.max_step == f64::INFINITY || g.abs() <= self.max_step * d {
                g * g / d
            } else {
                self.max_step * (2.0 * g.abs() - self.max_step * d)
            }
        } else {
            0.0
        }
    }

    /// Over the scores.
    #[inline(always)]
    fn sum(self, g: &[f64], h: &[f64]) -> f64 {
        g.iter().zip(h).map(|(&g, &h)| self.of(g, h)).sum()
    }
}

/// The hessian sum of each bin when a row's hessian is its weight.
enum FixedHessians {
    /// Every weight is one: they are the counts.
    Counts,
    /// Per term.
    Sums(Vec<Vec<f64>>),
}

/// The boosting state of one bag.
struct Booster<'a> {
    params: &'a Params,
    objective: Objective,
    k: usize,
    train: Part,
    validation: Part,
    /// Gradients and hessians of the training rows, times their weights. No
    /// hessians when they are fixed.
    grad: Vec<f64>,
    hess: Vec<f64>,
    train_weight: f64,
    validation_weight: f64,
    /// The part of the validation rows' loss that no update changes.
    validation_constant: f64,
    hist: Histogram,
    /// The histogram of term `next_term`, built by the last
    /// [`apply`](Self::apply) from the gradients as they are now.
    next_hist: Histogram,
    next_term: Option<usize>,
    /// Scratch space for the validation rows' losses.
    losses: Vec<f64>,
    /// Per term whose histogram is summed by bin (see [`sum_rows`]; one
    /// score per row only): the training rows sorted by bin (in row order
    /// within a bin), and where each bin's rows start, with a last entry
    /// for the end.
    by_bin: Vec<Option<(Vec<u32>, Vec<u32>)>>,
    shapes: Vec<Shape>,
    /// Per term: the training rows in each bin, which never change.
    counts: Vec<Vec<u32>>,
    /// For RMSE only: the hessian sums, which never change either.
    fixed_hessians: Option<FixedHessians>,
}

impl<'a> Booster<'a> {
    fn new(
        data: &Data<'_>,
        params: &'a Params,
        roles: &[Role],
        terms: &[Vec<usize>],
        init: &Init<'_>,
    ) -> Self {
        let k = data.objective.n_scores();
        let rows =
            |role| -> Vec<usize> { (0..roles.len()).filter(|&r| roles[r] == role).collect() };
        let train = Part::new(data, &rows(Role::Train), terms, init);
        let validation = Part::new(data, &rows(Role::Validation), terms, init);
        let shapes = terms
            .iter()
            .map(|t| match *t.as_slice() {
                [f] => Shape::Main {
                    nominal: data.features[f].is_nominal(),
                    n_bins: data.features[f].n_bins,
                },
                [a, b] => Shape::Pair {
                    n1: data.features[a].level(true).1,
                    n2: data.features[b].level(true).1,
                },
                _ => unreachable!("terms have one or two features"),
            })
            .collect();
        let n = train.y.len();
        let mut grad = vec![0.0; n * k];
        let mut hess = vec![0.0; n * k];
        for i in 0..n {
            let s = i * k..(i + 1) * k;
            gradients(
                data.objective,
                train.y[i],
                train.w[i],
                &train.scores[s.clone()],
                &mut grad[s.clone()],
                &mut hess[s],
            );
        }
        let counts: Vec<Vec<u32>> = terms
            .iter()
            .zip(&train.bins)
            .map(|(t, column)| {
                let mut counts = vec![0; data.term_n_bins(t)];
                with_bins!(column, bins => for &b in bins {
                    counts[b.index()] += 1;
                });
                counts
            })
            .collect();
        let fixed_hessians = (data.objective == Objective::Rmse).then(|| {
            // The rows' own are only needed to sum them.
            let hess = std::mem::take(&mut hess);
            if hess.iter().all(|&h| h == 1.0) {
                return FixedHessians::Counts;
            }
            let sums = terms.iter().zip(&train.bins).map(|(t, column)| {
                let mut sums = vec![0.0; data.term_n_bins(t)];
                with_bins!(column, bins => for (&b, &h) in bins.iter().zip(&hess) {
                    sums[b.index()] += h;
                });
                sums
            });
            FixedHessians::Sums(sums.collect())
        });
        let by_bin = counts
            .iter()
            .zip(&train.bins)
            .map(|(counts, column)| {
                // Summing by bin pays when rows would wait on each other,
                // falling in the same bin as the previous row (about as often
                // as two random rows do); not with few rows per bin, where
                // going over the bins costs more.
                let same_bin: f64 = counts
                    .iter()
                    .map(|&c| (c as f64 / n.max(1) as f64).powi(2))
                    .sum();
                let by_bin =
                    k == 1 && n >= ROWS_PER_BIN_MIN * counts.len() && same_bin >= SAME_BIN_MIN;
                if !by_bin {
                    return None;
                }
                let mut starts = Vec::with_capacity(counts.len() + 1);
                let mut at = 0u32;
                starts.push(0);
                for &c in counts {
                    at += c;
                    starts.push(at);
                }
                let mut next = starts.clone();
                let mut order = vec![0u32; n];
                with_bins!(column, bins => for (r, &b) in bins.iter().enumerate() {
                    let slot = &mut next[b.index()];
                    order[*slot as usize] = r as u32;
                    *slot += 1;
                });
                Some((order, starts))
            })
            .collect();
        let validation_constant = match data.objective {
            Objective::Deviance(deviance) => {
                let rows = validation.y.iter().zip(&validation.w);
                rows.map(|(&y, &w)| deviance.constant(y) * w).sum()
            }
            _ => 0.0,
        };
        Booster {
            params,
            objective: data.objective,
            k,
            train_weight: train.weight(),
            validation_weight: validation.weight(),
            validation_constant,
            train,
            validation,
            grad,
            hess,
            hist: Histogram::default(),
            next_hist: Histogram::default(),
            next_term: None,
            losses: Vec::new(),
            by_bin,
            shapes,
            counts,
            fixed_hessians,
        }
    }

    /// Reset `hist` (or `next_hist`) for term `fi`, with what never
    /// changes filled in: the bin counts, and the hessians when fixed.
    fn start_histogram(&mut self, fi: usize, next: bool) {
        let n_bins = self.counts[fi].len();
        let hist = if next {
            &mut self.next_hist
        } else {
            &mut self.hist
        };
        hist.reset(n_bins, self.k);
        hist.count.copy_from_slice(&self.counts[fi]);
        match &self.fixed_hessians {
            Some(FixedHessians::Counts) => {
                for (h, &count) in hist.h.iter_mut().zip(&self.counts[fi]) {
                    *h = f64::from(count);
                }
            }
            Some(FixedHessians::Sums(sums)) => hist.h.copy_from_slice(&sums[fi]),
            None => {}
        }
    }

    fn validation_metric(&self) -> f64 {
        self.metric(self.validation.loss(self.objective, self.k))
    }

    /// The validation metric from the loss sum of the validation rows.
    fn metric(&self, loss: f64) -> f64 {
        let loss = loss + self.validation_constant;
        self.objective.metric(loss, self.validation_weight)
    }

    /// The update of term `fi`, and its gain per unit of training weight.
    /// With `random`, splits are picked at random among the valid ones
    /// (`interpret`'s smoothing rounds).
    fn term_update(&mut self, fi: usize, random: bool, rng: &mut Rng) -> (Vec<f64>, f64) {
        let k = self.k;
        if self.next_term == Some(fi) {
            // Built by the last update, from the same gradients.
            std::mem::swap(&mut self.hist, &mut self.next_hist);
            self.next_term = None;
        } else {
            self.start_histogram(fi, false);
            let hess = self
                .fixed_hessians
                .is_none()
                .then_some(self.hess.as_slice());
            if k == 1 {
                let by_bin = self.by_bin[fi].as_ref().map(|(o, s)| (&o[..], &s[..]));
                let hist = &mut self.hist;
                with_bins!(&self.train.bins[fi], bins => match hess {
                    None => sum_rows(by_bin, bins, &self.grad, &mut hist.g),
                    Some(hess) => sum_rows_2(
                        by_bin,
                        bins,
                        (&self.grad, hess),
                        (&mut hist.g, &mut hist.h),
                    ),
                });
            } else {
                with_bins!(&self.train.bins[fi], bins => {
                    fill_histogram(bins, &self.grad, &self.hess, k, &mut self.hist)
                });
            }
        }
        let (update, gain) = match self.shapes[fi] {
            Shape::Main { nominal, n_bins } => self.main_split(nominal, n_bins, random, rng),
            Shape::Pair { n1, n2 } if k == 1 => self.pair_split_1(n1, n2, random, rng),
            Shape::Pair { n1, n2 } => self.pair_split(n1, n2, random, rng),
        };
        let gain = if self.train_weight > 0.0 {
            gain / self.train_weight
        } else {
            0.0
        };
        (update, gain)
    }

    /// The update of a one-feature term from `hist`, and its gain.
    fn main_split(
        &self,
        nominal: bool,
        n_bins: usize,
        random: bool,
        rng: &mut Rng,
    ) -> (Vec<f64>, f64) {
        let p = self.params;
        let max_update = self.objective.max_update();
        let k = self.k;
        let hist = &self.hist;

        // The bins to split, as groups in split order: every interval for a
        // continuous feature; for a nominal one, the categories seen often
        // enough, ordered by their mean gradient (at random with several
        // classes), then the rare ones together, those without rows here
        // included: they take the score of the side they are on, as in
        // `interpret`. Random splits take a nominal feature as a continuous
        // one, its categories in the order of their bins (their names, or
        // the one given): when it means something (dates), neighbors learn
        // from each other.
        // A group is a range of `order`, which lists bins.
        let mut order: Vec<usize> = Vec::with_capacity(n_bins);
        let mut groups: Vec<(usize, usize)> = Vec::with_capacity(n_bins);
        let mut stats: Vec<Leaf> = Vec::new();
        // The group of rare categories, if any: the last one.
        let mut rare_group = None;
        if nominal && !random {
            let min_cat_samples = p.min_cat_samples.max(1);
            let mut frequent: Vec<usize> = Vec::new();
            let mut rare: Vec<usize> = Vec::new();
            for (b, &count) in hist.count.iter().enumerate().take(n_bins - 1).skip(1) {
                let count = count as usize;
                if count >= min_cat_samples {
                    frequent.push(b);
                } else {
                    rare.push(b);
                }
            }
            if k > 1 {
                // With several classes, no order suits them all (a category's
                // gradients sum to zero over the classes): each step tries a
                // random one, as in `interpret`.
                rng.shuffle(&mut frequent);
            } else {
                let ratio = |b: usize| hist.g[b] / (hist.h[b] + p.cat_smooth);
                frequent.sort_by(|&a, &b| ratio(a).total_cmp(&ratio(b)));
            }
            for &b in &frequent {
                groups.push((order.len(), order.len() + 1));
                order.push(b);
                let mut leaf = Leaf::new(k);
                leaf.add_bin(hist, b);
                stats.push(leaf);
            }
            if !rare.is_empty() {
                let mut leaf = Leaf::new(k);
                for &b in rare.iter().filter(|&&b| hist.count[b] > 0) {
                    leaf.add_bin(hist, b);
                }
                rare_group = Some(groups.len());
                groups.push((order.len(), order.len() + rare.len()));
                order.extend(rare);
                stats.push(leaf);
            }
        } else {
            order.extend(1..n_bins - 1);
            groups.extend((0..order.len()).map(|i| (i, i + 1)));
        }
        // The sums of group `i` (continuous groups are single bins).
        let group_add = |leaf: &mut Leaf, i: usize| {
            if stats.is_empty() {
                leaf.add_bin(hist, order[groups[i].0]);
            } else {
                leaf.add(&stats[i]);
            }
        };

        let mut total = Leaf::new(k);
        for i in 0..groups.len() {
            group_add(&mut total, i);
        }
        let min_leaf = p.min_leaf(random);
        let min_hessian = p.min_leaf_hessian(random);

        // Candidate splits: after group `i`, for each valid `i`. Random
        // splits pick among all of them; otherwise keep the best, the first
        // one on ties.
        let gain_of = p.gain();
        let mut best: Option<(Cut, f64)> = None;
        let mut valid: Vec<(Cut, f64)> = Vec::new();
        let mut consider = |at: Cut, score: f64| {
            if random {
                valid.push((at, score));
            } else if best.is_none_or(|(_, s)| score.total_cmp(&s) == Ordering::Greater) {
                best = Some((at, score));
            }
        };
        let mut right = Leaf::new(k);
        if k == 1 && stats.is_empty() {
            // One score, groups are the bins in order: plain running sums,
            // the same arithmetic as the general case below.
            let (tg, th, tc) = (total.g[0], total.h[0], total.count);
            let (mut lg, mut lh, mut lc) = (0.0, 0.0, 0);
            for (i, &b) in order
                .iter()
                .enumerate()
                .take(groups.len().saturating_sub(1))
            {
                lg += hist.g[b];
                lh += hist.h[b];
                lc += hist.count[b] as usize;
                if lc < min_leaf {
                    continue;
                }
                if tc - lc < min_leaf {
                    break;
                }
                let (rg, rh) = (tg - lg, th - lh);
                if lh >= min_hessian && rh >= min_hessian {
                    consider((i + 1, false), gain_of.of(lg, lh) + gain_of.of(rg, rh));
                }
            }
        } else {
            // The rare categories go with the last ones, then with the first
            // ones: never alone on a side, as in `interpret`.
            let ends: &[bool] = if rare_group.is_some() {
                &[false, true]
            } else {
                &[false]
            };
            let n_single = rare_group.unwrap_or(groups.len());
            for &rare_first in ends {
                let mut prefix = Leaf::new(k);
                if rare_first {
                    group_add(&mut prefix, n_single);
                }
                for i in 0..n_single.saturating_sub(1) {
                    group_add(&mut prefix, i);
                    if prefix.count < min_leaf {
                        continue;
                    }
                    if total.count - prefix.count < min_leaf {
                        break;
                    }
                    total.sub_into(&prefix, &mut right);
                    if prefix.smallest_hessian() >= min_hessian
                        && right.smallest_hessian() >= min_hessian
                    {
                        consider(
                            (i + 1, rare_first),
                            prefix.score(gain_of) + right.score(gain_of),
                        );
                    }
                }
            }
        }
        let split = if random && !valid.is_empty() {
            Some(valid[rng.below(valid.len())])
        } else {
            best
        };

        let mut update = vec![0.0; n_bins * k];
        let mut set = |from: usize, to: usize, values: &[f64]| {
            for &b in &order[from..to] {
                update[b * k..(b + 1) * k].copy_from_slice(values);
            }
        };
        let mut leaves_score = 0.0;
        match split {
            Some(((at, rare_first), score)) => {
                let mut left = Leaf::new(k);
                let rare = rare_group.filter(|_| rare_first);
                for i in (0..at).chain(rare) {
                    group_add(&mut left, i);
                }
                total.sub_into(&left, &mut right);
                let mid = groups[at].0;
                let end = rare.map_or(order.len(), |i| groups[i].0);
                let left = left.values(p, max_update);
                set(0, mid, &left);
                set(mid, end, &right.values(p, max_update));
                set(end, order.len(), &left);
                leaves_score += score;
            }
            None if total.count > 0 && total.smallest_hessian() >= min_hessian => {
                set(0, order.len(), &total.values(p, max_update));
                leaves_score += total.score(gain_of);
            }
            None => {}
        }
        // Bins without rows took their side's value above.

        // The missing bin is its own leaf.
        let mut missing = Leaf::new(k);
        missing.add_bin(hist, 0);
        let mut parent = total;
        if missing.count > 0 && missing.smallest_hessian() >= min_hessian {
            update[..k].copy_from_slice(&missing.values(p, max_update));
            leaves_score += missing.score(gain_of);
            parent.add(&missing);
        }
        let gain = (leaves_score - parent.score(gain_of)).max(0.0);
        (update, gain)
    }

    /// The update of a pair from `hist` (`n1 * n2` cells, first feature
    /// major), and its gain: the best tree of three leaves, which cuts one
    /// feature, then one side on the other feature (see [`cut_one_side`]),
    /// every bin (missing included) taken in index order. When `random`, the
    /// cuts are drawn instead, on both sides where they are allowed. Sums are
    /// kept in flat arrays, `k` values per bin;
    /// [`pair_split_1`](Self::pair_split_1) is the same for one score.
    fn pair_split(&self, n1: usize, n2: usize, random: bool, rng: &mut Rng) -> (Vec<f64>, f64) {
        let k = self.k;
        let p = self.params;
        let max_update = self.objective.max_update();
        let (g, h, count) = (&self.hist.g[..], &self.hist.h[..], &self.hist.count[..]);
        let min_hessian = p.min_leaf_hessian(random);
        let min_leaf = p.min_leaf(random);
        let gain_of = p.gain();
        let score_of = |g: &[f64], h: &[f64]| gain_of.sum(g, h);
        let n = n1 * n2;
        let (mut tg, mut th, mut tc) = (vec![0.0; k], vec![0.0; k], 0usize);
        for c in 0..n {
            for x in 0..k {
                tg[x] += g[c * k + x];
                th[x] += h[c * k + x];
            }
            tc += count[c] as usize;
        }
        let cell = |d: usize, a: usize, b: usize| if d == 0 { a * n2 + b } else { b * n2 + a };
        let dims = |d: usize| if d == 0 { (n1, n2) } else { (n2, n1) };
        // The sums of each bin of the first feature (`rows`) and of the
        // second (`cols`), in one pass over the cells.
        let (mut row_g, mut row_h, mut row_c) = (vec![0.0; n1 * k], vec![0.0; n1 * k], vec![0; n1]);
        let (mut col_g, mut col_h, mut col_c) = (vec![0.0; n2 * k], vec![0.0; n2 * k], vec![0; n2]);
        for r in 0..n1 {
            for q in 0..n2 {
                let c = r * n2 + q;
                for x in 0..k {
                    row_g[r * k + x] += g[c * k + x];
                    row_h[r * k + x] += h[c * k + x];
                    col_g[q * k + x] += g[c * k + x];
                    col_h[q * k + x] += h[c * k + x];
                }
                row_c[r] += count[c] as usize;
                col_c[q] += count[c] as usize;
            }
        }

        // Per secondary bin: low side, high side; and the totals of both.
        let m = n1.max(n2);
        let (mut low_g, mut low_h, mut low_c) = (vec![0.0; m * k], vec![0.0; m * k], vec![0; m]);
        let (mut high_g, mut high_h, mut high_c) = (vec![0.0; m * k], vec![0.0; m * k], vec![0; m]);
        let (mut ltg, mut lth) = (vec![0.0; k], vec![0.0; k]);
        let (mut htg, mut hth) = (vec![0.0; k], vec![0.0; k]);
        // Scratch of `side_split`: the prefix and the rest of a side.
        let (mut pg, mut ph) = (vec![0.0; k], vec![0.0; k]);
        let (mut rg, mut rh) = (vec![0.0; k], vec![0.0; k]);
        let mut valid_sides: Vec<(usize, f64)> = Vec::new();
        // The best (or a random) cut of one side on the other feature, from
        // its sums per bin, and its leaves' score.
        let mut side_split = |lg: &[f64],
                              lh: &[f64],
                              lc: &[usize],
                              (sg, sh, sc): (&[f64], &[f64], usize),
                              rng: &mut Rng|
         -> Option<(usize, f64)> {
            valid_sides.clear();
            pg.fill(0.0);
            ph.fill(0.0);
            let mut pc = 0;
            let mut best: Option<(usize, f64)> = None;
            for j in 1..lc.len() {
                if !random && lc[j - 1] == 0 {
                    // The same leaves as the cut before: not better.
                    continue;
                }
                for x in 0..k {
                    pg[x] += lg[(j - 1) * k + x];
                    ph[x] += lh[(j - 1) * k + x];
                }
                pc += lc[j - 1];
                if pc < min_leaf {
                    continue;
                }
                if sc - pc < min_leaf {
                    break;
                }
                for x in 0..k {
                    rg[x] = sg[x] - pg[x];
                    rh[x] = sh[x] - ph[x];
                }
                if smallest(&ph) >= min_hessian && smallest(&rh) >= min_hessian {
                    let score = score_of(&pg, &ph) + score_of(&rg, &rh);
                    if random {
                        valid_sides.push((j, score));
                    } else if best.is_none_or(|(_, b)| score.total_cmp(&b) == Ordering::Greater) {
                        best = Some((j, score));
                    }
                }
            }
            if random && !valid_sides.is_empty() {
                Some(valid_sides[rng.below(valid_sides.len())])
            } else {
                best
            }
        };

        // Primary cuts: every valid (feature, cut). Random splits pick one,
        // then random secondary cuts; otherwise keep the best tree, the first
        // one on ties.
        let mut best: Option<PairTree> = None;
        let mut valid: Vec<(usize, usize)> = Vec::new();
        for d in 0..2 {
            let (np, ns) = dims(d);
            // Sums of each primary bin, and of each secondary bin.
            let (lines_g, lines_h, lines_c) = if d == 0 {
                (&row_g, &row_h, &row_c)
            } else {
                (&col_g, &col_h, &col_c)
            };
            let (cols_g, cols_h, cols_c) = if d == 0 {
                (&col_g, &col_h, &col_c)
            } else {
                (&row_g, &row_h, &row_c)
            };
            low_g[..ns * k].fill(0.0);
            low_h[..ns * k].fill(0.0);
            low_c[..ns].fill(0);
            ltg.fill(0.0);
            lth.fill(0.0);
            let mut ltc = 0;
            for i in 1..np {
                if lines_c[i - 1] == 0 && !random {
                    // The same sides as the cut before: not better.
                    continue;
                }
                if random {
                    // Only the sides' totals matter until a cut is picked.
                    for x in 0..k {
                        ltg[x] += lines_g[(i - 1) * k + x];
                        lth[x] += lines_h[(i - 1) * k + x];
                    }
                    ltc += lines_c[i - 1];
                } else {
                    for b in 0..ns {
                        let c = cell(d, i - 1, b);
                        for x in 0..k {
                            low_g[b * k + x] += g[c * k + x];
                            low_h[b * k + x] += h[c * k + x];
                        }
                        low_c[b] += count[c] as usize;
                        for x in 0..k {
                            ltg[x] += g[c * k + x];
                            lth[x] += h[c * k + x];
                        }
                        ltc += count[c] as usize;
                    }
                }
                if ltc < min_leaf {
                    continue;
                }
                if tc - ltc < min_leaf {
                    break;
                }
                for x in 0..k {
                    htg[x] = tg[x] - ltg[x];
                    hth[x] = th[x] - lth[x];
                }
                let htc = tc - ltc;
                if smallest(&lth) < min_hessian || smallest(&hth) < min_hessian {
                    continue;
                }
                if random {
                    valid.push((d, i));
                    continue;
                }
                for x in 0..ns * k {
                    high_g[x] = cols_g[x] - low_g[x];
                    high_h[x] = cols_h[x] - low_h[x];
                }
                for b in 0..ns {
                    high_c[b] = cols_c[b] - low_c[b];
                }
                let low = side_split(
                    &low_g[..ns * k],
                    &low_h[..ns * k],
                    &low_c[..ns],
                    (&ltg, &lth, ltc),
                    rng,
                );
                let high = side_split(
                    &high_g[..ns * k],
                    &high_h[..ns * k],
                    &high_c[..ns],
                    (&htg, &hth, htc),
                    rng,
                );
                let tree = cut_one_side(low, high, score_of(&ltg, &lth), score_of(&htg, &hth));
                if let Some((jl, jh, score)) = tree
                    && best.is_none_or(|(.., s)| score.total_cmp(&s) == Ordering::Greater)
                {
                    best = Some((d, i, jl, jh, score));
                }
            }
        }
        if random && !valid.is_empty() {
            let (d, i) = valid[rng.below(valid.len())];
            let (np, ns) = dims(d);
            for v in [
                &mut low_g,
                &mut low_h,
                &mut high_g,
                &mut high_h,
                &mut ltg,
                &mut lth,
                &mut htg,
                &mut hth,
            ] {
                v.fill(0.0);
            }
            low_c.fill(0);
            high_c.fill(0);
            let (mut ltc, mut htc) = (0, 0);
            for a in 0..np {
                for b in 0..ns {
                    let c = cell(d, a, b);
                    let (sg, sh, sc, tg, th, tc) = if a < i {
                        (
                            &mut low_g, &mut low_h, &mut low_c, &mut ltg, &mut lth, &mut ltc,
                        )
                    } else {
                        (
                            &mut high_g,
                            &mut high_h,
                            &mut high_c,
                            &mut htg,
                            &mut hth,
                            &mut htc,
                        )
                    };
                    for x in 0..k {
                        sg[b * k + x] += g[c * k + x];
                        sh[b * k + x] += h[c * k + x];
                    }
                    sc[b] += count[c] as usize;
                    for x in 0..k {
                        tg[x] += g[c * k + x];
                        th[x] += h[c * k + x];
                    }
                    *tc += count[c] as usize;
                }
            }
            let low = side_split(
                &low_g[..ns * k],
                &low_h[..ns * k],
                &low_c[..ns],
                (&ltg, &lth, ltc),
                rng,
            );
            let high = side_split(
                &high_g[..ns * k],
                &high_h[..ns * k],
                &high_c[..ns],
                (&htg, &hth, htc),
                rng,
            );
            let score = low.map_or(score_of(&ltg, &lth), |(_, s)| s)
                + high.map_or(score_of(&htg, &hth), |(_, s)| s);
            best = Some((d, i, low.map(|(j, _)| j), high.map(|(j, _)| j), score));
        }

        let mut update = vec![0.0; n * k];
        let Some((d, i, jl, jh, score)) = best else {
            if tc > 0 && smallest(&th) >= min_hessian {
                let values = Leaf {
                    g: tg,
                    h: th,
                    count: tc,
                }
                .values(p, max_update);
                for c in 0..n {
                    update[c * k..(c + 1) * k].copy_from_slice(&values);
                }
            }
            return (update, 0.0);
        };
        // Leaf of each cell: low/high side, then below/above its cut.
        let leaf_of = |r: usize, q: usize| {
            let (a, b) = if d == 0 { (r, q) } else { (q, r) };
            let (side, cut) = if a < i { (0, jl) } else { (1, jh) };
            side * 2 + usize::from(cut.is_some_and(|j| b >= j))
        };
        let mut leaves = vec![Leaf::new(k); 4];
        for r in 0..n1 {
            for q in 0..n2 {
                leaves[leaf_of(r, q)].add_bin(&self.hist, r * n2 + q);
            }
        }
        let values: Vec<Vec<f64>> = leaves.iter().map(|l| l.values(p, max_update)).collect();
        for r in 0..n1 {
            for q in 0..n2 {
                let c = r * n2 + q;
                update[c * k..(c + 1) * k].copy_from_slice(&values[leaf_of(r, q)]);
            }
        }
        let gain = (score - score_of(&tg, &th)).max(0.0);
        (update, gain)
    }

    /// [`pair_split`](Self::pair_split) for one score per row (regression,
    /// binary classification), on plain floats: the same arithmetic, in the
    /// same order, without the per-class loops (twice as fast).
    fn pair_split_1(&self, n1: usize, n2: usize, random: bool, rng: &mut Rng) -> (Vec<f64>, f64) {
        let p = self.params;
        let max_update = self.objective.max_update();
        let (g, h, count) = (&self.hist.g[..], &self.hist.h[..], &self.hist.count[..]);
        let min_hessian = p.min_leaf_hessian(random);
        let min_leaf = p.min_leaf(random);
        let gain_of = p.gain();
        let leaf_score = |g: f64, h: f64| gain_of.of(g, h);
        let n = n1 * n2;
        let (mut tg, mut th, mut tc) = (0.0, 0.0, 0usize);
        for c in 0..n {
            tg += g[c];
            th += h[c];
            tc += count[c] as usize;
        }
        let cell = |d: usize, a: usize, b: usize| if d == 0 { a * n2 + b } else { b * n2 + a };
        let dims = |d: usize| if d == 0 { (n1, n2) } else { (n2, n1) };
        let (mut row_g, mut row_h, mut row_c) = (vec![0.0; n1], vec![0.0; n1], vec![0usize; n1]);
        let (mut col_g, mut col_h, mut col_c) = (vec![0.0; n2], vec![0.0; n2], vec![0usize; n2]);
        for r in 0..n1 {
            for q in 0..n2 {
                let c = r * n2 + q;
                row_g[r] += g[c];
                row_h[r] += h[c];
                row_c[r] += count[c] as usize;
                col_g[q] += g[c];
                col_h[q] += h[c];
                col_c[q] += count[c] as usize;
            }
        }
        let m = n1.max(n2);
        let (mut low_g, mut low_h, mut low_c) = (vec![0.0; m], vec![0.0; m], vec![0usize; m]);
        let (mut high_g, mut high_h, mut high_c) = (vec![0.0; m], vec![0.0; m], vec![0usize; m]);
        let mut valid_sides: Vec<(usize, f64)> = Vec::new();
        let mut side_split = |lg: &[f64],
                              lh: &[f64],
                              lc: &[usize],
                              (sg, sh, sc): (f64, f64, usize),
                              rng: &mut Rng|
         -> Option<(usize, f64)> {
            valid_sides.clear();
            let (mut pg, mut ph, mut pc) = (0.0, 0.0, 0usize);
            let mut best: Option<(usize, f64)> = None;
            for j in 1..lc.len() {
                if !random && lc[j - 1] == 0 {
                    continue;
                }
                pg += lg[j - 1];
                ph += lh[j - 1];
                pc += lc[j - 1];
                if pc < min_leaf {
                    continue;
                }
                if sc - pc < min_leaf {
                    break;
                }
                let (rg, rh) = (sg - pg, sh - ph);
                if ph >= min_hessian && rh >= min_hessian {
                    let score = leaf_score(pg, ph) + leaf_score(rg, rh);
                    if random {
                        valid_sides.push((j, score));
                    } else if best.is_none_or(|(_, b)| score.total_cmp(&b) == Ordering::Greater) {
                        best = Some((j, score));
                    }
                }
            }
            if random && !valid_sides.is_empty() {
                Some(valid_sides[rng.below(valid_sides.len())])
            } else {
                best
            }
        };

        let mut best: Option<PairTree> = None;
        let mut valid: Vec<(usize, usize)> = Vec::new();
        for d in 0..2 {
            let (np, ns) = dims(d);
            let (lines_g, lines_h, lines_c) = if d == 0 {
                (&row_g, &row_h, &row_c)
            } else {
                (&col_g, &col_h, &col_c)
            };
            let (cols_g, cols_h, cols_c) = if d == 0 {
                (&col_g, &col_h, &col_c)
            } else {
                (&row_g, &row_h, &row_c)
            };
            low_g[..ns].fill(0.0);
            low_h[..ns].fill(0.0);
            low_c[..ns].fill(0);
            let (mut ltg, mut lth, mut ltc) = (0.0, 0.0, 0usize);
            for i in 1..np {
                if lines_c[i - 1] == 0 && !random {
                    continue;
                }
                if random {
                    ltg += lines_g[i - 1];
                    lth += lines_h[i - 1];
                    ltc += lines_c[i - 1];
                } else {
                    for b in 0..ns {
                        let c = cell(d, i - 1, b);
                        low_g[b] += g[c];
                        low_h[b] += h[c];
                        low_c[b] += count[c] as usize;
                        ltg += g[c];
                        lth += h[c];
                        ltc += count[c] as usize;
                    }
                }
                if ltc < min_leaf {
                    continue;
                }
                if tc - ltc < min_leaf {
                    break;
                }
                let (htg, hth, htc) = (tg - ltg, th - lth, tc - ltc);
                if lth < min_hessian || hth < min_hessian {
                    continue;
                }
                if random {
                    valid.push((d, i));
                    continue;
                }
                for b in 0..ns {
                    high_g[b] = cols_g[b] - low_g[b];
                    high_h[b] = cols_h[b] - low_h[b];
                    high_c[b] = cols_c[b] - low_c[b];
                }
                let low = side_split(
                    &low_g[..ns],
                    &low_h[..ns],
                    &low_c[..ns],
                    (ltg, lth, ltc),
                    rng,
                );
                let high = side_split(
                    &high_g[..ns],
                    &high_h[..ns],
                    &high_c[..ns],
                    (htg, hth, htc),
                    rng,
                );
                let tree = cut_one_side(low, high, leaf_score(ltg, lth), leaf_score(htg, hth));
                if let Some((jl, jh, score)) = tree
                    && best.is_none_or(|(.., s)| score.total_cmp(&s) == Ordering::Greater)
                {
                    best = Some((d, i, jl, jh, score));
                }
            }
        }
        if random && !valid.is_empty() {
            let (d, i) = valid[rng.below(valid.len())];
            let (np, ns) = dims(d);
            for v in [&mut low_g, &mut low_h, &mut high_g, &mut high_h] {
                v[..ns].fill(0.0);
            }
            low_c[..ns].fill(0);
            high_c[..ns].fill(0);
            let (mut lt, mut ht) = ((0.0, 0.0, 0usize), (0.0, 0.0, 0usize));
            for a in 0..np {
                for b in 0..ns {
                    let c = cell(d, a, b);
                    let (sg, sh, sc, t) = if a < i {
                        (&mut low_g, &mut low_h, &mut low_c, &mut lt)
                    } else {
                        (&mut high_g, &mut high_h, &mut high_c, &mut ht)
                    };
                    sg[b] += g[c];
                    sh[b] += h[c];
                    sc[b] += count[c] as usize;
                    t.0 += g[c];
                    t.1 += h[c];
                    t.2 += count[c] as usize;
                }
            }
            let low = side_split(&low_g[..ns], &low_h[..ns], &low_c[..ns], lt, rng);
            let high = side_split(&high_g[..ns], &high_h[..ns], &high_c[..ns], ht, rng);
            let score = low.map_or(leaf_score(lt.0, lt.1), |(_, s)| s)
                + high.map_or(leaf_score(ht.0, ht.1), |(_, s)| s);
            best = Some((d, i, low.map(|(j, _)| j), high.map(|(j, _)| j), score));
        }

        let one = |g: f64, h: f64, count: usize| Leaf {
            g: vec![g],
            h: vec![h],
            count,
        };
        let mut update = vec![0.0; n];
        let Some((d, i, jl, jh, score)) = best else {
            if tc > 0 && th >= min_hessian {
                update.fill(one(tg, th, tc).values(p, max_update)[0]);
            }
            return (update, 0.0);
        };
        // Leaf of each cell: low/high side, then below/above its cut.
        let leaf_of = |r: usize, q: usize| {
            let (a, b) = if d == 0 { (r, q) } else { (q, r) };
            let (side, cut) = if a < i { (0, jl) } else { (1, jh) };
            side * 2 + usize::from(cut.is_some_and(|j| b >= j))
        };
        let mut leaves = [(0.0, 0.0, 0usize); 4];
        for r in 0..n1 {
            for q in 0..n2 {
                let c = r * n2 + q;
                let leaf = &mut leaves[leaf_of(r, q)];
                leaf.0 += g[c];
                leaf.1 += h[c];
                leaf.2 += count[c] as usize;
            }
        }
        let values = leaves.map(|(g, h, c)| one(g, h, c).values(p, max_update)[0]);
        for r in 0..n1 {
            for q in 0..n2 {
                update[r * n2 + q] = values[leaf_of(r, q)];
            }
        }
        let gain = (score - leaf_score(tg, th)).max(0.0);
        (update, gain)
    }

    /// Add the update of term `fi` to every row's scores,
    /// refresh the training gradients, and return the validation loss sum.
    /// When the next step's term is known, pass it as `next`: its histogram
    /// is built in the same pass.
    fn apply(&mut self, fi: usize, update: &[f64], next: Option<usize>) -> f64 {
        let (objective, k) = (self.objective, self.k);
        if let Some(nf) = next {
            self.start_histogram(nf, true);
        }
        self.next_term = next;
        let t = &mut self.train;
        let (grad, hess, next_hist) = (&mut self.grad, &mut self.hess, &mut self.next_hist);
        let rows = (&t.y[..], &t.w[..], &mut t.scores[..]);
        match next {
            Some(nf) => {
                let by_bin = self.by_bin[nf].as_ref().map(|(o, s)| (&o[..], &s[..]));
                with_bins!(&t.bins[fi], bins => with_bins!(&t.bins[nf], next_bins => {
                    apply_train::<_, _, true>(
                        objective, bins, update, rows, grad, hess, k, next_bins, next_hist,
                        by_bin,
                    )
                }))
            }
            None => with_bins!(&t.bins[fi], bins => apply_train::<_, u8, false>(
                objective, bins, update, rows, grad, hess, k, &[], next_hist, None,
            )),
        }
        let (v, losses) = (&mut self.validation, &mut self.losses);
        with_bins!(&v.bins[fi], bins => {
            apply_validation(objective, bins, update, (&v.y, &v.w, &mut v.scores), k, losses)
        })
    }
}

/// The validation metrics of the last `len` steps, for early stopping. It
/// grows as steps are added, so that a huge `len` (a natural way to turn
/// early stopping off) costs nothing.
struct Window {
    len: usize,
    metrics: VecDeque<f64>,
    /// The metrics that are the smallest from their step on, with that step:
    /// the first is the window's minimum.
    minima: VecDeque<(usize, f64)>,
    step: usize,
}

impl Window {
    fn new(len: usize) -> Self {
        Window {
            len,
            metrics: VecDeque::new(),
            minima: VecDeque::new(),
            step: 0,
        }
    }

    /// Add a step's metric, and return the one that leaves the window: the
    /// metric `len` steps ago, infinite when there are fewer steps.
    fn push(&mut self, metric: f64) -> f64 {
        while self.minima.back().is_some_and(|&(_, m)| m >= metric) {
            self.minima.pop_back();
        }
        if !metric.is_nan() {
            self.minima.push_back((self.step, metric));
        }
        self.step += 1;
        if self
            .minima
            .front()
            .is_some_and(|&(s, _)| self.step - s > self.len)
        {
            self.minima.pop_front();
        }
        self.metrics.push_back(metric);
        if self.metrics.len() > self.len {
            self.metrics.pop_front().expect("just pushed")
        } else {
            f64::INFINITY
        }
    }

    /// The smallest metric in the window, NaN aside.
    fn min(&self) -> f64 {
        self.minima.front().map_or(f64::INFINITY, |&(_, m)| m)
    }
}

/// Boost `terms` on one bag from `init`, following `interpret`'s schedule,
/// and return each term's table (`n_bins * n_scores`, class axis innermost)
/// and the number of steps boosted. `watch` is told of every step.
pub(crate) fn boost_bag(
    data: &Data<'_>,
    params: &Params,
    roles: &[Role],
    terms: &[Vec<usize>],
    init: &Init<'_>,
    rng: &mut Rng,
    mut watch: Option<&mut BagWatch<'_>>,
) -> Result<(Vec<Vec<f64>>, usize)> {
    data.check_cancelled()?;
    let n_terms = terms.len();
    let k = data.objective.n_scores();
    let mut model: Vec<Vec<f64>> = terms
        .iter()
        .map(|t| vec![0.0; data.term_n_bins(t) * k])
        .collect();
    if n_terms == 0 {
        return Ok((model, 0));
    }
    let mut booster = Booster::new(data, params, roles, terms, init);

    let has_validation = booster.validation_weight > 0.0;
    let mut best_metric = if has_validation {
        booster.validation_metric()
    } else {
        f64::INFINITY
    };
    let mut best_model = model.clone();
    // Terms changed since `best_model` was taken: only these need copying.
    let mut changed = vec![false; n_terms];

    let mut min_metric = f64::INFINITY;
    let mut min_prev_metric = f64::INFINITY;
    let mut window = (has_validation && params.early_stopping_rounds > 0)
        .then(|| Window::new(params.early_stopping_rounds.saturating_mul(n_terms)));

    let max_steps = params.max_rounds.saturating_mul(n_terms);
    let greedy_ratio = params.greedy_ratio.min(params.max_rounds as f64);
    let greedy_steps = (greedy_ratio * n_terms as f64).ceil().max(0.0) as i64;
    let cyclic_progress = if greedy_steps <= 0 {
        1.0
    } else {
        params.cyclic_progress
    };
    let mut cyclic_state = cyclic_progress;
    let mut smoothing_rounds = params.smoothing_rounds;
    // For `watch`: early stopping needs a full window after the smoothing
    // rounds, and after the best step.
    let window_len = window.as_ref().map(|w| w.len);
    let mut best_step = smoothing_rounds.saturating_mul(n_terms);

    let mut order: Vec<usize> = (0..n_terms).collect();
    let mut heap: BinaryHeap<Key> = BinaryHeap::new();
    let mut best_key: Option<(Key, Vec<f64>)> = None;
    let mut state_idx: i64 = 0;
    let mut step_idx = 0;

    while step_idx < max_steps {
        data.check_cancelled()?;
        let term;
        let make_progress;
        if state_idx >= 0 {
            if state_idx == 0 {
                best_key = None;
                heap.clear();
                if step_idx == 0 || greedy_steps > 0 {
                    rng.shuffle(&mut order);
                }
            }
            term = order[state_idx as usize];
            make_progress = cyclic_state >= 1.0 || smoothing_rounds > 0;
        } else {
            make_progress = true;
            term = heap.pop().expect("the heap holds every term").term;
        }
        let cached = state_idx < 0 && best_key.is_some();
        let (update, key) = if cached {
            let (key, update) = best_key.take().expect("checked above");
            debug_assert_eq!(key.term, term, "the heap and the cached update agree");
            (update, key)
        } else {
            let (update, mut gain) = booster.term_update(term, smoothing_rounds > 0, rng);
            if let Shape::Main { nominal: true, .. } = booster.shapes[term] {
                gain *= params.gain_scale;
            }
            let key = Key {
                gain,
                seed: rng.next_u64(),
                term,
            };
            if !make_progress && best_key.as_ref().is_none_or(|(b, _)| key > *b) {
                best_key = Some((key, update.clone()));
            }
            (update, key)
        };
        heap.push(key);

        if make_progress {
            step_idx += 1;
            // The next step's term, when known now: the top of the heap in
            // the greedy phase, the next in order in a cyclic round.
            let next_state = state_idx + 1;
            let next_term = if next_state < 0 {
                heap.peek().map(|key| key.term)
            } else if state_idx >= 0 && (next_state as usize) < n_terms {
                Some(order[next_state as usize])
            } else {
                None
            };
            let loss = booster.apply(term, &update, next_term);
            for (m, u) in model[term].iter_mut().zip(&update) {
                *m += u;
            }
            changed[term] = true;
            let cur_metric = has_validation.then(|| booster.metric(loss));
            if let Some(cur_metric) = cur_metric {
                if cur_metric < best_metric {
                    best_metric = cur_metric;
                    best_step = best_step.max(step_idx);
                    for t in 0..n_terms {
                        if std::mem::take(&mut changed[t]) {
                            best_model[t].copy_from_slice(&model[t]);
                        }
                    }
                }
                let mut tolerance =
                    min_metric.abs().min(min_prev_metric.abs()) * params.early_stopping_tolerance;
                if !tolerance.is_finite() {
                    tolerance = 0.0;
                }
                min_metric = min_metric.min(cur_metric);
                // No early stopping while smoothing: random splits make the
                // metric too noisy.
                if smoothing_rounds == 0
                    && let Some(window) = &mut window
                {
                    min_prev_metric = min_prev_metric.min(window.push(cur_metric));
                    if min_prev_metric - tolerance <= window.min() {
                        break;
                    }
                }
            }
            if let Some(watch) = &mut watch {
                let expected = window_len.map_or(max_steps, |len| {
                    best_step.saturating_add(len).min(max_steps)
                });
                watch.boosted(step_idx, expected, cur_metric);
            }
        }

        state_idx += 1;
        if state_idx as usize >= n_terms {
            if smoothing_rounds > 0 {
                state_idx = 0;
                smoothing_rounds -= 1;
            } else {
                state_idx = -greedy_steps;
                if cyclic_state >= 1.0 {
                    cyclic_state -= 1.0;
                }
                cyclic_state += cyclic_progress;
            }
        }
    }

    Ok((if has_validation { best_model } else { model }, step_idx))
}

/// A pair whose table has more cells than this is not measured, and ranks after
/// every other: `interpret`'s limit.
const MAX_PAIR_CELLS: usize = 1 << 20;

/// FAST, `interpret`'s interaction detection: how strongly each pair
/// interacts on one bag, from the gradients of its training rows at
/// `init`'s scores (the main effects). A pair's strength is the gain of its
/// best cross split: one cut per feature, four leaves that each hold enough
/// rows and hessian. Pairs over [`MAX_PAIR_CELLS`] get minus infinity.
pub(crate) fn pair_strengths(
    data: &Data<'_>,
    params: &Params,
    roles: &[Role],
    pairs: &[[usize; 2]],
    init: &Init<'_>,
    mut watch: Option<&mut BagWatch<'_>>,
) -> Result<Vec<f64>> {
    data.check_cancelled()?;
    let k = data.objective.n_scores();
    let rows: Vec<usize> = (0..roles.len())
        .filter(|&r| roles[r] == Role::Train)
        .collect();
    let scores = data.row_scores(init, &rows);
    let mut grad = vec![0.0; rows.len() * k];
    let mut hess = vec![0.0; rows.len() * k];
    for (i, &r) in rows.iter().enumerate() {
        let span = i * k..(i + 1) * k;
        gradients(
            data.objective,
            data.labels.get(r),
            data.weights[r],
            &scores[span.clone()],
            &mut grad[span.clone()],
            &mut hess[span],
        );
    }
    drop(scores);
    // Each feature's interaction bins for the training rows, gathered once.
    let mut gathered: Vec<Option<Bins>> = data.features.iter().map(|_| None).collect();
    for pair in pairs {
        for &f in pair {
            gathered[f].get_or_insert_with(|| {
                let (bins, n_bins) = data.features[f].level(true);
                Bins::new(n_bins, rows.iter().map(|&r| bins.get(r)))
            });
        }
    }
    drop(rows);

    let p = params;
    let min_leaf = p.min_leaf(false);
    let gain_of = p.gain();
    let mut hist = Histogram::default();
    let mut prefix = Histogram::default();
    pairs
        .iter()
        .enumerate()
        .map(|(i, &[a, b])| {
            data.check_cancelled()?;
            if let Some(watch) = &mut watch {
                watch.ranked(i, pairs.len());
            }
            let n1 = data.features[a].level(true).1;
            let n2 = data.features[b].level(true).1;
            if n1.saturating_mul(n2) > MAX_PAIR_CELLS {
                let used = [a, b].map(|f| data.features[f].n_pair_bins_used());
                if used[0].saturating_mul(used[1]) > MAX_PAIR_CELLS {
                    return Ok(f64::NEG_INFINITY);
                }
            }
            let bins_a = gathered[a].as_ref().expect("gathered above");
            let bins_b = gathered[b].as_ref().expect("gathered above");
            hist.reset(n1 * n2, k);
            with_bins!(bins_a, bins_a => with_bins!(bins_b, bins_b => {
                for (i, (&x, &y)) in bins_a.iter().zip(bins_b).enumerate() {
                    let c = x.index() * n2 + y.index();
                    hist.count[c] += 1;
                    for j in 0..k {
                        hist.g[c * k + j] += grad[i * k + j];
                        hist.h[c * k + j] += hess[i * k + j];
                    }
                }
            }));
            // prefix[(i, j)]: the sums over cells (< i, < j), on an
            // (n1 + 1) x (n2 + 1) grid.
            let m = n2 + 1;
            prefix.reset((n1 + 1) * m, k);
            for i in 1..=n1 {
                for j in 1..=n2 {
                    let (at, up, left, diag) = (
                        i * m + j,
                        (i - 1) * m + j,
                        i * m + j - 1,
                        (i - 1) * m + j - 1,
                    );
                    let c = (i - 1) * n2 + (j - 1);
                    prefix.count[at] =
                        hist.count[c] + prefix.count[up] + prefix.count[left] - prefix.count[diag];
                    for x in 0..k {
                        prefix.g[at * k + x] =
                            hist.g[c * k + x] + prefix.g[up * k + x] + prefix.g[left * k + x]
                                - prefix.g[diag * k + x];
                        prefix.h[at * k + x] =
                            hist.h[c * k + x] + prefix.h[up * k + x] + prefix.h[left * k + x]
                                - prefix.h[diag * k + x];
                    }
                }
            }
            let sums = |at: usize, leaf: &mut Leaf| {
                leaf.g.copy_from_slice(&prefix.g[at * k..(at + 1) * k]);
                leaf.h.copy_from_slice(&prefix.h[at * k..(at + 1) * k]);
                leaf.count = prefix.count[at] as usize;
            };
            let mut total = Leaf::new(k);
            sums(n1 * m + n2, &mut total);
            let parent = total.score(gain_of);
            let (mut ll, mut low, mut left) = (Leaf::new(k), Leaf::new(k), Leaf::new(k));
            let (mut lh, mut hl, mut hh, mut tmp) =
                (Leaf::new(k), Leaf::new(k), Leaf::new(k), Leaf::new(k));
            let ok =
                |leaf: &Leaf| leaf.count >= min_leaf && leaf.smallest_hessian() >= p.min_hessian;
            let mut best = 0.0f64;
            for i in 1..n1 {
                sums(i * m + n2, &mut low);
                if low.count < min_leaf || total.count - low.count < min_leaf {
                    continue;
                }
                for j in 1..n2 {
                    sums(i * m + j, &mut ll);
                    sums(n1 * m + j, &mut left);
                    low.sub_into(&ll, &mut lh);
                    left.sub_into(&ll, &mut hl);
                    total.sub_into(&low, &mut tmp);
                    tmp.sub_into(&hl, &mut hh);
                    if ok(&ll) && ok(&lh) && ok(&hl) && ok(&hh) {
                        let score = ll.score(gain_of)
                            + lh.score(gain_of)
                            + hl.score(gain_of)
                            + hh.score(gain_of);
                        best = best.max(score - parent);
                    }
                }
            }
            Ok(best)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::Column;
    use crate::model::FeatureKind;

    /// The window agrees with scanning the last metrics at every step.
    #[test]
    fn window_keeps_the_last_metrics() {
        let mut rng = Rng::fork(5, 0);
        let mut metrics: Vec<f64> = (0..300).map(|_| rng.below(20) as f64).collect();
        metrics[40] = f64::NAN;
        metrics[41] = f64::INFINITY;
        for len in [1, 2, 7, 64, 299, 300, usize::MAX] {
            let mut window = Window::new(len);
            for (i, &metric) in metrics.iter().enumerate() {
                let left = window.push(metric);
                let expected = i.checked_sub(len).map_or(f64::INFINITY, |j| metrics[j]);
                assert_eq!(left.to_bits(), expected.to_bits(), "{len}, step {i}");
                let recent = &metrics[(i + 1).saturating_sub(len)..=i];
                let min = recent.iter().copied().fold(f64::INFINITY, f64::min);
                assert_eq!(window.min(), min, "{len}, step {i}");
            }
        }
    }

    const DEVIANCES: [Deviance; 4] = [
        Deviance::Poisson,
        Deviance::Gamma,
        Deviance::Tweedie(1.5),
        Deviance::Tweedie(1.1),
    ];

    /// The gradients and hessians are the derivatives of the loss, row by row
    /// and in the loop over all rows.
    #[test]
    fn deviance_gradients_match_the_loss() {
        for deviance in DEVIANCES {
            let objective = Objective::Deviance(deviance);
            for y in [0.0, 0.3, 1.0, 7.5] {
                if y == 0.0 && deviance == Deviance::Gamma {
                    continue;
                }
                for s in [-3.0, -0.4, 0.0, 0.7, 2.5] {
                    let w = 1.7;
                    let at = |s: f64| loss(objective, y, w, &[s]);
                    let slope = |s: f64| {
                        let (mut g, mut h) = ([0.0], [0.0]);
                        gradients(objective, y, w, &[s], &mut g, &mut h);
                        (g[0], h[0])
                    };
                    let d = 1e-5;
                    let (g, h) = slope(s);
                    let g_near = (at(s + d) - at(s - d)) / (2.0 * d);
                    let h_near = (slope(s + d).0 - slope(s - d).0) / (2.0 * d);
                    let case = format!("{deviance:?}, y {y}, s {s}");
                    assert!((g - g_near).abs() < 1e-7 * (1.0 + g.abs()), "{case}");
                    assert!((h - h_near).abs() < 1e-7 * (1.0 + h.abs()), "{case}");
                    assert!(h > 0.0, "{case}");
                    let (mut gs, mut hs) = ([0.0; 3], [0.0; 3]);
                    deviance_gradients(deviance, &[y; 3], &[w; 3], &[s; 3], &mut gs, &mut hs);
                    assert_eq!((gs, hs), ([g; 3], [h; 3]), "{case}");
                }
            }
        }
    }

    /// With its constant, a deviance is zero for an exact prediction and
    /// positive otherwise (Tweedie's is left out, as in `interpret`).
    #[test]
    fn exact_predictions_have_no_deviance() {
        for deviance in [Deviance::Poisson, Deviance::Gamma] {
            let objective = Objective::Deviance(deviance);
            for y in [0.2f64, 1.0, 30.0] {
                let at = |s: f64| loss(objective, y, 1.0, &[s]) + deviance.constant(y);
                assert!(at(y.ln()).abs() < 1e-12, "{deviance:?} {y}");
                assert!(at(y.ln() + 0.1) > 1e-4 && at(y.ln() - 0.1) > 1e-4);
            }
        }
        assert_eq!(Deviance::Poisson.constant(0.0), 0.0);
        // 2 (3 ln(3 / 2) - 1): the Poisson deviance of 3 when 2 is expected.
        let objective = Objective::Deviance(Deviance::Poisson);
        let half = loss(objective, 3.0, 1.0, &[2f64.ln()]) + Deviance::Poisson.constant(3.0);
        let expected = 2.0 * (3.0 * 1.5f64.ln() - 1.0);
        assert!((objective.metric(half, 1.0) - expected).abs() < 1e-12);
    }

    #[test]
    fn the_best_shift_balances_the_gradients() {
        let y = [0.0, 2.0, 0.5, 4.0];
        let w = [1.0, 0.5, 2.0, 0.0];
        for deviance in DEVIANCES {
            for (scale, shift) in [(1.0, 0.0), (1.0, 5000.0), (1.0, -5000.0), (0.0, 0.0)] {
                let init = [0.3, -1.0, 2.0, 9.0].map(|s| s * scale + shift);
                let rows = || (0..4).map(|r| (y[r], w[r], init[r]));
                let best = deviance.best_shift(rows()).unwrap();
                let (mut sum, mut size) = (0.0, 0.0);
                for (y, w, s) in rows() {
                    let (mut g, mut h) = ([0.0], [0.0]);
                    gradients(
                        Objective::Deviance(deviance),
                        y,
                        w,
                        &[s + best],
                        &mut g,
                        &mut h,
                    );
                    sum += g[0];
                    size += g[0].abs();
                }
                assert!(
                    sum.abs() < 1e-10 * size,
                    "{deviance:?} {shift}: {sum} of {size}"
                );
            }
            // Only rows without weight have a positive target.
            let none = deviance.best_shift([(0.0, 1.0, 0.0), (3.0, 0.0, 0.0)].into_iter());
            assert_eq!(none, None);
        }
    }

    fn params() -> Params {
        Params {
            learning_rate: 0.1,
            greedy_ratio: 0.0,
            cyclic_progress: 1.0,
            smoothing_rounds: 0,
            max_rounds: 1,
            early_stopping_rounds: 0,
            early_stopping_tolerance: 0.0,
            min_samples_leaf: 3,
            min_hessian: 1e-4,
            reg_lambda: 0.0,
            max_delta_step: 0.0,
            gain_scale: 1.0,
            min_cat_samples: 10,
            cat_smooth: 10.0,
        }
    }

    /// Two continuous features (5% missing) with 8 interaction bins, and
    /// labels: `n_classes` classes, or values when 0.
    fn pair_data(n: usize, n_classes: u32) -> (Vec<BinnedFeature>, Labels) {
        let mut rng = Rng::new(7);
        let mut column = || -> Vec<f64> {
            (0..n)
                .map(|_| {
                    if rng.below(20) == 0 {
                        f64::NAN
                    } else {
                        rng.below(1000) as f64
                    }
                })
                .collect()
        };
        let (a, b) = (column(), column());
        let features = [("a", &a), ("b", &b)]
            .map(|(name, values)| {
                let column = Column::Numbers(values);
                super::super::bin::bin_feature(
                    name,
                    &column,
                    &vec![1.0; n],
                    FeatureKind::Continuous,
                    32,
                    Some(8),
                    false,
                )
                .unwrap()
            })
            .to_vec();
        let mut rng = Rng::new(8);
        let labels = if n_classes == 0 {
            Labels::Values((0..n).map(|_| rng.below(100) as f64 / 10.0).collect())
        } else {
            Labels::Classes(
                (0..n)
                    .map(|_| rng.below(n_classes as usize) as u32)
                    .collect(),
            )
        };
        (features, labels)
    }

    /// The best three-leaf tree's score, by trying every one: a cut of one
    /// feature, then of one side on the other.
    fn brute_force(hist: &Histogram, k: usize, n1: usize, n2: usize, p: &Params) -> Option<f64> {
        let ok = |l: &Leaf| l.count >= p.min_samples_leaf && l.smallest_hessian() >= p.min_hessian;
        let mut best: Option<f64> = None;
        for d in 0..2 {
            let (np, ns) = if d == 0 { (n1, n2) } else { (n2, n1) };
            let one_side = (1..ns).flat_map(|j| [(Some(j), None), (None, Some(j))]);
            for i in 1..np {
                for (jl, jh) in one_side.clone() {
                    let mut leaves = vec![Leaf::new(k); 4];
                    for c in 0..n1 * n2 {
                        let (r, q) = (c / n2, c % n2);
                        let (a, b) = if d == 0 { (r, q) } else { (q, r) };
                        let (side, cut) = if a < i { (0, jl) } else { (1, jh) };
                        leaves[side * 2 + usize::from(cut.is_some_and(|j| b >= j))]
                            .add_bin(hist, c);
                    }
                    // A side without a cut is one leaf: the other is empty.
                    let used = |side: usize, cut: Option<usize>| {
                        if cut.is_some() {
                            ok(&leaves[side * 2]) && ok(&leaves[side * 2 + 1])
                        } else {
                            ok(&leaves[side * 2])
                        }
                    };
                    if used(0, jl) && used(1, jh) {
                        let score: f64 = leaves.iter().map(|l| l.score(p.gain())).sum();
                        best = Some(best.map_or(score, |b: f64| b.max(score)));
                    }
                }
            }
        }
        best
    }

    #[test]
    fn pair_splits_find_the_best_tree() {
        for n_classes in [0, 2, 3] {
            let (features, labels) = pair_data(400, n_classes);
            let objective = match n_classes {
                0 => Objective::Rmse,
                2 => Objective::Binary,
                k => Objective::Multiclass(k as usize),
            };
            let weights = vec![1.0; 400];
            let data = Data {
                features: &features,
                objective,
                labels: &labels,
                weights: &weights,
                init_scores: None,
                cancel: None,
            };
            let k = objective.n_scores();
            let p = params();
            let roles = vec![Role::Train; 400];
            let terms = vec![vec![0, 1]];
            let intercept = vec![0.0; k];
            let init = Init {
                intercept: &intercept,
                base: None,
            };
            let mut booster = Booster::new(&data, &p, &roles, &terms, &init);
            let mut rng = Rng::new(1);
            let (update, gain) = booster.term_update(0, false, &mut rng);
            let Shape::Pair { n1, n2 } = booster.shapes[0] else {
                panic!("a pair")
            };
            let parent = {
                let mut total = Leaf::new(k);
                for c in 0..n1 * n2 {
                    total.add_bin(&booster.hist, c);
                }
                total.score(p.gain())
            };
            let best = brute_force(&booster.hist, k, n1, n2, &p).expect("a valid tree");
            assert!(
                (gain * booster.train_weight - (best - parent)).abs() < 1e-9,
                "{n_classes} classes: {gain} vs {}",
                best - parent
            );
            // No valid tree: one leaf for every cell, the same in both
            // versions. 400 rows allow no cut at all; 150 allow the first cut
            // (150 of the 400 rows) but not a second one (300 on one side).
            let too_strict = [150, 400].map(|min_samples_leaf| Params {
                min_samples_leaf,
                max_delta_step: 0.01,
                ..p.clone()
            });
            for strict in &too_strict {
                booster.params = strict;
                let (flat, no_gain) = booster.pair_split(n1, n2, false, &mut rng);
                assert_eq!(no_gain, 0.0);
                assert!(flat.chunks(k).all(|c| c == &flat[..k]));
                assert!(flat.iter().any(|&v| v != 0.0));
                assert!(flat.iter().all(|&v| v.abs() <= 0.01 * strict.learning_rate));
                if k == 1 {
                    assert_eq!(booster.pair_split_1(n1, n2, false, &mut rng), (flat, 0.0));
                }
            }
            booster.params = &p;
            if k == 1 {
                // Both versions agree, exactly, with and without random cuts.
                assert_eq!(booster.pair_split(n1, n2, false, &mut rng).0, update);
                for seed in 0..5 {
                    let flat = booster.pair_split(n1, n2, true, &mut Rng::new(seed));
                    let one = booster.pair_split_1(n1, n2, true, &mut Rng::new(seed));
                    assert_eq!(flat, one);
                }
            }
        }
    }
}
