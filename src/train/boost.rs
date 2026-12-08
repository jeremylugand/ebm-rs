//! Boosting one outer bag: the schedule of `interpret`'s `boost()` (cyclic
//! smoothing rounds with random splits, then greedy steps that pick the
//! term with the largest gain, with early stopping on the validation rows),
//! growing one tree with two leaves per step, plus a separate leaf for the
//! missing bin.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::bin::BinnedFeature;
use super::fastmath;
use super::rng::Rng;

/// The loss being minimized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Objective {
    /// Squared error.
    Rmse,
    /// Log loss on two classes, one score per row.
    Binary,
    /// Log loss on this many classes (3 or more), one score per class.
    Multiclass(usize),
}

impl Objective {
    pub fn n_scores(self) -> usize {
        match self {
            Objective::Rmse | Objective::Binary => 1,
            Objective::Multiclass(k) => k,
        }
    }

    /// The validation metric from the summed losses: RMSE, or mean log loss.
    fn metric(self, loss_sum: f64, weight_sum: f64) -> f64 {
        let mean = loss_sum / weight_sum;
        match self {
            Objective::Rmse => mean.sqrt(),
            _ => mean,
        }
    }
}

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
    /// Feature indexes of each term (one feature per term for now).
    pub terms: &'a [Vec<usize>],
    pub objective: Objective,
    pub labels: &'a Labels,
    pub weights: &'a [f64],
}

impl Data<'_> {
    pub fn n_rows(&self) -> usize {
        self.weights.len()
    }

    /// The best constant scores for these rows: the mean, or the log odds
    /// of the class frequencies.
    pub fn base_scores(&self, rows: impl Iterator<Item = usize>) -> Vec<f64> {
        let k = self.objective.n_scores();
        match self.labels {
            Labels::Values(y) => {
                let (mut sum, mut total) = (0.0, 0.0);
                for r in rows {
                    sum += y[r] * self.weights[r];
                    total += self.weights[r];
                }
                vec![if total > 0.0 { sum / total } else { 0.0 }]
            }
            Labels::Classes(y) => {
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
        }
    }
}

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

/// Gradient and hessian of one row's loss at `s`, times its weight `w`.
#[inline(always)]
fn gradients(objective: Objective, y: f64, w: f64, s: &[f64], g: &mut [f64], h: &mut [f64]) {
    match objective {
        Objective::Rmse => {
            g[0] = (s[0] - y) * w;
            h[0] = w;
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

/// One row's loss at `s`, times its weight (squared error for RMSE).
#[inline(always)]
fn loss(objective: Objective, y: f64, w: f64, s: &[f64]) -> f64 {
    match objective {
        Objective::Rmse => {
            let d = s[0] - y;
            d * d * w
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

/// What one bag learned.
pub(crate) struct BagModel {
    pub intercept: Vec<f64>,
    /// One table per term: `n_bins * n_scores` values, class axis innermost.
    pub term_scores: Vec<Vec<f64>>,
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

/// A bin index type: one column's bins are stored in the narrowest that fits.
trait Bin: Copy + Send + Sync {
    fn index(self) -> usize;
}
impl Bin for u8 {
    #[inline(always)]
    fn index(self) -> usize {
        self as usize
    }
}
impl Bin for u16 {
    #[inline(always)]
    fn index(self) -> usize {
        self as usize
    }
}
impl Bin for u32 {
    #[inline(always)]
    fn index(self) -> usize {
        self as usize
    }
}

/// One feature's bins for the rows of one part of a bag. Narrow bins halve
/// to quarter the memory each step streams through.
enum BinColumn {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl BinColumn {
    fn gather(feature: &BinnedFeature, rows: &[usize]) -> Self {
        let bins = &feature.bins;
        if feature.n_bins <= 1 << 8 {
            BinColumn::U8(rows.iter().map(|&r| bins[r] as u8).collect())
        } else if feature.n_bins <= 1 << 16 {
            BinColumn::U16(rows.iter().map(|&r| bins[r] as u16).collect())
        } else {
            BinColumn::U32(rows.iter().map(|&r| bins[r]).collect())
        }
    }
}

/// Run `$body` with `$bins` bound to the column's slice, whatever its type.
macro_rules! with_bins {
    ($column:expr, $bins:ident => $body:expr) => {
        match $column {
            BinColumn::U8($bins) => $body,
            BinColumn::U16($bins) => $body,
            BinColumn::U32($bins) => $body,
        }
    };
}

/// The training or the validation rows of a bag, gathered together.
struct Part {
    /// Per feature.
    bins: Vec<BinColumn>,
    y: Vec<f64>,
    w: Vec<f64>,
    /// `n * k` scores, row-major.
    scores: Vec<f64>,
}

impl Part {
    fn new(data: &Data<'_>, rows: &[usize], intercept: &[f64]) -> Self {
        let mut scores = Vec::with_capacity(rows.len() * intercept.len());
        for _ in rows {
            scores.extend_from_slice(intercept);
        }
        Part {
            bins: data
                .features
                .iter()
                .map(|f| BinColumn::gather(f, rows))
                .collect(),
            y: rows.iter().map(|&r| data.labels.get(r)).collect(),
            w: rows.iter().map(|&r| data.weights[r]).collect(),
            scores,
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
    count: Vec<usize>,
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

#[inline(always)]
fn fill_histogram<B: Bin>(
    bins: &[B],
    grad: &[f64],
    hess: Option<&[f64]>,
    k: usize,
    hist: &mut Histogram,
) {
    match hess {
        None => {
            for (&b, &g) in bins.iter().zip(grad) {
                hist.g[b.index()] += g;
            }
        }
        Some(hess) if k == 1 => {
            for ((&b, &g), &h) in bins.iter().zip(grad).zip(hess) {
                let b = b.index();
                hist.g[b] += g;
                hist.h[b] += h;
            }
        }
        Some(hess) => {
            for (i, &b) in bins.iter().enumerate() {
                let b = b.index();
                for c in 0..k {
                    hist.g[b * k + c] += grad[i * k + c];
                    hist.h[b * k + c] += hess[i * k + c];
                }
            }
        }
    }
}

/// Add `update` to the training rows' scores and refresh their gradients.
/// With `FUSE`, also add the new gradients (and hessians, unless they are
/// fixed) to `next_hist`, the histogram of the term binned by `next`: the
/// next step's histogram, built without another pass over the rows. The
/// sums are added in the same order as [`fill_histogram`]'s.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_train<B: Bin, N: Bin, const FUSE: bool>(
    objective: Objective,
    bins: &[B],
    update: &[f64],
    (y, w, scores): (&[f64], &[f64], &mut [f64]),
    grad: &mut [f64],
    hess: &mut [f64],
    k: usize,
    next: &[N],
    next_hist: &mut Histogram,
) {
    match objective {
        Objective::Rmse => {
            for (i, &b) in bins.iter().enumerate() {
                let s = &mut scores[i];
                *s += update[b.index()];
                grad[i] = (*s - y[i]) * w[i];
                if FUSE {
                    next_hist.g[next[i].index()] += grad[i];
                }
            }
        }
        Objective::Binary => {
            for (i, &b) in bins.iter().enumerate() {
                let s = &mut scores[i];
                *s += update[b.index()];
                let p = sigmoid(*s);
                grad[i] = (p - y[i]) * w[i];
                hess[i] = p * (1.0 - p) * w[i];
                if FUSE {
                    let n = next[i].index();
                    next_hist.g[n] += grad[i];
                    next_hist.h[n] += hess[i];
                }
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
#[inline(always)]
fn apply_validation<B: Bin>(
    objective: Objective,
    bins: &[B],
    update: &[f64],
    (y, w, scores): (&[f64], &[f64], &mut [f64]),
    k: usize,
) -> f64 {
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

    fn add_bin(&mut self, hist: &Histogram, bin: usize) {
        let k = self.g.len();
        for c in 0..k {
            self.g[c] += hist.g[bin * k + c];
            self.h[c] += hist.h[bin * k + c];
        }
        self.count += hist.count[bin];
    }

    fn add(&mut self, other: &Leaf) {
        for c in 0..self.g.len() {
            self.g[c] += other.g[c];
            self.h[c] += other.h[c];
        }
        self.count += other.count;
    }

    fn sub_into(&self, other: &Leaf, out: &mut Leaf) {
        for c in 0..self.g.len() {
            out.g[c] = self.g[c] - other.g[c];
            out.h[c] = self.h[c] - other.h[c];
        }
        out.count = self.count - other.count;
    }

    fn hessian(&self) -> f64 {
        self.h.iter().sum()
    }

    /// The loss decrease this leaf would bring on its own: `sum G² / (H + λ)`.
    fn score(&self, lambda: f64) -> f64 {
        self.g
            .iter()
            .zip(&self.h)
            .map(|(&g, &h)| {
                if h + lambda > 0.0 {
                    g * g / (h + lambda)
                } else {
                    0.0
                }
            })
            .sum()
    }

    /// The leaf's update: a Newton step, times the learning rate.
    fn values(&self, p: &Params) -> Vec<f64> {
        self.g
            .iter()
            .zip(&self.h)
            .map(|(&g, &h)| {
                let d = h + p.reg_lambda;
                let mut v = if d > 0.0 { -g / d } else { 0.0 };
                if p.max_delta_step > 0.0 {
                    v = v.clamp(-p.max_delta_step, p.max_delta_step);
                }
                v * p.learning_rate
            })
            .collect()
    }
}

/// The boosting state of one bag.
struct Booster<'a> {
    params: &'a Params,
    objective: Objective,
    k: usize,
    train: Part,
    validation: Part,
    /// Gradients and hessians of the training rows, times their weights.
    grad: Vec<f64>,
    hess: Vec<f64>,
    train_weight: f64,
    validation_weight: f64,
    hist: Histogram,
    /// The histogram of feature `next_feature`, built by the last
    /// [`apply`](Self::apply) from the gradients as they are now.
    next_hist: Histogram,
    next_feature: Option<usize>,
    /// Per feature: the training rows in each bin, which never change.
    counts: Vec<Vec<usize>>,
    /// Per feature, for RMSE only: the hessian sum of each bin (its training
    /// weight), which never changes either.
    fixed_hessians: Option<Vec<Vec<f64>>>,
}

impl<'a> Booster<'a> {
    fn new(data: &Data<'_>, params: &'a Params, roles: &[Role], intercept: &[f64]) -> Self {
        let k = data.objective.n_scores();
        let rows =
            |role| -> Vec<usize> { (0..roles.len()).filter(|&r| roles[r] == role).collect() };
        let train = Part::new(data, &rows(Role::Train), intercept);
        let validation = Part::new(data, &rows(Role::Validation), intercept);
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
        let counts: Vec<Vec<usize>> = data
            .features
            .iter()
            .zip(&train.bins)
            .map(|(f, column)| {
                let mut counts = vec![0; f.n_bins];
                with_bins!(column, bins => for &b in bins {
                    counts[b.index()] += 1;
                });
                counts
            })
            .collect();
        let fixed_hessians = (data.objective == Objective::Rmse).then(|| {
            data.features
                .iter()
                .zip(&train.bins)
                .map(|(f, column)| {
                    let mut sums = vec![0.0; f.n_bins];
                    with_bins!(column, bins => for (&b, &h) in bins.iter().zip(&hess) {
                        sums[b.index()] += h;
                    });
                    sums
                })
                .collect()
        });
        Booster {
            params,
            objective: data.objective,
            k,
            train_weight: train.weight(),
            validation_weight: validation.weight(),
            train,
            validation,
            grad,
            hess,
            hist: Histogram::default(),
            next_hist: Histogram::default(),
            next_feature: None,
            counts,
            fixed_hessians,
        }
    }

    /// Reset `hist` (or `next_hist`) for feature `fi`, with what never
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
        if let Some(sums) = &self.fixed_hessians {
            hist.h.copy_from_slice(&sums[fi]);
        }
    }

    fn validation_metric(&self) -> f64 {
        let loss = self.validation.loss(self.objective, self.k);
        self.objective.metric(loss, self.validation_weight)
    }

    /// The update of the one-feature term on feature `fi`, and its gain per
    /// unit of training weight. With `random`, the split is picked at random
    /// among the valid ones (`interpret`'s smoothing rounds).
    fn main_update(
        &mut self,
        fi: usize,
        feature: &BinnedFeature,
        random: bool,
        rng: &mut Rng,
    ) -> (Vec<f64>, f64) {
        let p = self.params;
        let k = self.k;
        let n_bins = feature.n_bins;
        if self.next_feature == Some(fi) {
            // Built by the last update, from the same gradients.
            std::mem::swap(&mut self.hist, &mut self.next_hist);
            self.next_feature = None;
        } else {
            self.start_histogram(fi, false);
            let hess = self
                .fixed_hessians
                .is_none()
                .then_some(self.hess.as_slice());
            with_bins!(&self.train.bins[fi], bins => {
                fill_histogram(bins, &self.grad, hess, k, &mut self.hist)
            });
        }
        let hist = &self.hist;

        // The bins to split, as groups in split order: every interval for a
        // continuous feature; for a nominal one, the categories seen often
        // enough, ordered by their mean gradient, then the rare ones together.
        // A group is a range of `order`, which lists bins.
        let mut order: Vec<usize> = Vec::with_capacity(n_bins);
        let mut groups: Vec<(usize, usize)> = Vec::with_capacity(n_bins);
        let mut stats: Vec<Leaf> = Vec::new();
        if feature.is_nominal() {
            let mut frequent: Vec<usize> = Vec::new();
            let mut rare: Vec<usize> = Vec::new();
            for (b, &count) in hist.count.iter().enumerate().take(n_bins - 1).skip(1) {
                if count >= p.min_cat_samples.max(1) {
                    frequent.push(b);
                } else if count > 0 {
                    rare.push(b);
                }
            }
            if random {
                rng.shuffle(&mut frequent);
            } else {
                let ratio = |b: usize| {
                    let g: f64 = hist.g[b * k..(b + 1) * k].iter().sum();
                    let h: f64 = hist.h[b * k..(b + 1) * k].iter().sum();
                    g / (h + p.cat_smooth)
                };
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
                for &b in &rare {
                    leaf.add_bin(hist, b);
                }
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
        let min_leaf = p.min_samples_leaf.max(1);

        // Candidate splits: after group `i`, for each valid `i`. Random
        // splits pick among all of them; otherwise keep the best, the first
        // one on ties.
        let lambda = p.reg_lambda;
        let mut best: Option<(usize, f64)> = None;
        let mut valid: Vec<(usize, f64)> = Vec::new();
        let mut consider = |at: usize, score: f64| {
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
            let leaf_score = |g: f64, h: f64| {
                if h + lambda > 0.0 {
                    g * g / (h + lambda)
                } else {
                    0.0
                }
            };
            let (tg, th, tc) = (total.g[0], total.h[0], total.count);
            let (mut lg, mut lh, mut lc) = (0.0, 0.0, 0);
            for (i, &b) in order
                .iter()
                .enumerate()
                .take(groups.len().saturating_sub(1))
            {
                lg += hist.g[b];
                lh += hist.h[b];
                lc += hist.count[b];
                if lc < min_leaf {
                    continue;
                }
                if tc - lc < min_leaf {
                    break;
                }
                let (rg, rh) = (tg - lg, th - lh);
                if lh >= p.min_hessian && rh >= p.min_hessian {
                    consider(i + 1, leaf_score(lg, lh) + leaf_score(rg, rh));
                }
            }
        } else {
            let mut prefix = Leaf::new(k);
            for i in 0..groups.len().saturating_sub(1) {
                group_add(&mut prefix, i);
                if prefix.count < min_leaf {
                    continue;
                }
                if total.count - prefix.count < min_leaf {
                    break;
                }
                total.sub_into(&prefix, &mut right);
                if prefix.hessian() >= p.min_hessian && right.hessian() >= p.min_hessian {
                    consider(i + 1, prefix.score(lambda) + right.score(lambda));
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
            Some((at, score)) => {
                let mut left = Leaf::new(k);
                for i in 0..at {
                    group_add(&mut left, i);
                }
                total.sub_into(&left, &mut right);
                let mid = groups[at].0;
                set(0, mid, &left.values(p));
                set(mid, order.len(), &right.values(p));
                leaves_score += score;
            }
            None if total.count > 0 && total.hessian() >= p.min_hessian => {
                set(0, order.len(), &total.values(p));
                leaves_score += total.score(p.reg_lambda);
            }
            None => {}
        }
        // Empty continuous bins took their interval's value above; empty
        // nominal categories were left out of the groups and stay at zero.

        // The missing bin is its own leaf.
        let mut missing = Leaf::new(k);
        missing.add_bin(hist, 0);
        let mut parent = total;
        if missing.count > 0 && missing.hessian() >= p.min_hessian {
            update[..k].copy_from_slice(&missing.values(p));
            leaves_score += missing.score(p.reg_lambda);
            parent.add(&missing);
        }
        let gain = (leaves_score - parent.score(p.reg_lambda)).max(0.0);
        let gain = if self.train_weight > 0.0 {
            gain / self.train_weight
        } else {
            0.0
        };
        (update, gain)
    }

    /// Add the update of the term on feature `fi` to every row's scores,
    /// refresh the training gradients, and return the validation loss sum.
    /// When the next step's term is known, pass its feature as `next`: its
    /// histogram is built in the same pass.
    fn apply(&mut self, fi: usize, update: &[f64], next: Option<usize>) -> f64 {
        let (objective, k) = (self.objective, self.k);
        if let Some(nf) = next {
            self.start_histogram(nf, true);
        }
        self.next_feature = next;
        let t = &mut self.train;
        let (grad, hess, next_hist) = (&mut self.grad, &mut self.hess, &mut self.next_hist);
        let rows = (&t.y[..], &t.w[..], &mut t.scores[..]);
        match next {
            Some(nf) => with_bins!(&t.bins[fi], bins => with_bins!(&t.bins[nf], next_bins => {
                apply_train::<_, _, true>(
                    objective, bins, update, rows, grad, hess, k, next_bins, next_hist,
                )
            })),
            None => with_bins!(&t.bins[fi], bins => apply_train::<_, u8, false>(
                objective, bins, update, rows, grad, hess, k, &[], next_hist,
            )),
        }
        let v = &mut self.validation;
        with_bins!(&v.bins[fi], bins => {
            apply_validation(objective, bins, update, (&v.y, &v.w, &mut v.scores), k)
        })
    }
}

/// Boost one bag from `intercept`, following `interpret`'s schedule.
pub(crate) fn boost_bag(
    data: &Data<'_>,
    params: &Params,
    roles: &[Role],
    intercept: Vec<f64>,
    rng: &mut Rng,
) -> BagModel {
    let features = data.features;
    let terms = data.terms;
    let n_terms = terms.len();
    let k = data.objective.n_scores();
    let mut booster = Booster::new(data, params, roles, &intercept);
    let mut model: Vec<Vec<f64>> = terms
        .iter()
        .map(|t| vec![0.0; features[t[0]].n_bins * k])
        .collect();
    if n_terms == 0 {
        return BagModel {
            intercept,
            term_scores: model,
        };
    }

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
    let circular_len = if has_validation {
        params.early_stopping_rounds * n_terms
    } else {
        0
    };
    let mut circular = vec![f64::INFINITY; circular_len];
    let mut circular_idx = 0;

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

    let mut order: Vec<usize> = (0..n_terms).collect();
    let mut heap: BinaryHeap<Key> = BinaryHeap::new();
    let mut best_key: Option<(Key, Vec<f64>)> = None;
    let mut state_idx: i64 = 0;
    let mut step_idx = 0;

    while step_idx < max_steps {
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
        let fi = terms[term][0];
        let feature = &features[fi];

        let cached = state_idx < 0 && best_key.is_some();
        let (update, key) = if cached {
            let (key, update) = best_key.take().expect("checked above");
            debug_assert_eq!(key.term, term, "the heap and the cached update agree");
            (update, key)
        } else {
            let (update, mut gain) = booster.main_update(fi, feature, smoothing_rounds > 0, rng);
            if feature.is_nominal() {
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
            let next = next_term.map(|t| terms[t][0]);
            let loss = booster.apply(fi, &update, next);
            for (m, u) in model[term].iter_mut().zip(&update) {
                *m += u;
            }
            changed[term] = true;
            if has_validation {
                let cur_metric = data.objective.metric(loss, booster.validation_weight);
                if cur_metric < best_metric {
                    best_metric = cur_metric;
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
                if !circular.is_empty() && smoothing_rounds == 0 {
                    // No early stopping while smoothing: random splits make
                    // the metric too noisy.
                    let toss = std::mem::replace(&mut circular[circular_idx], cur_metric);
                    circular_idx = (circular_idx + 1) % circular.len();
                    min_prev_metric = min_prev_metric.min(toss);
                    let recent = circular.iter().copied().fold(f64::INFINITY, f64::min);
                    if min_prev_metric - tolerance <= recent {
                        break;
                    }
                }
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

    BagModel {
        intercept,
        term_scores: if has_validation { best_model } else { model },
    }
}
