//! Telling how far training is, while it runs (`EbmTrainer::on_progress`).
//!
//! Early stopping decides when each bag is over, so the fraction done is an
//! estimate: every bag's steps over the fewest it can stop at, given its best
//! step so far (or over the usual number, if that is more), with main effects
//! and pairs weighed by [`Costs`].

use std::fmt;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// What training is doing. Stages come in this order; those without anything
/// to do are skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Stage {
    /// Cutting the features into bins.
    Binning,
    /// Boosting the main effects of every bag.
    MainEffects,
    /// Measuring how strongly each pair of features interacts. Bags that are
    /// done with their main effects start while others are still boosting
    /// theirs: this stage is what is left once they all are.
    RankingPairs,
    /// Boosting the pairs of every bag.
    Pairs,
    /// Averaging the bags into the model.
    Finishing,
}

impl Stage {
    /// The stage's name, in snake case: `"main_effects"` for example.
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Binning => "binning",
            Stage::MainEffects => "main_effects",
            Stage::RankingPairs => "ranking_pairs",
            Stage::Pairs => "pairs",
            Stage::Finishing => "finishing",
        }
    }
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

/// How far training is, as told to the callback of
/// [`EbmTrainer::on_progress`](super::EbmTrainer::on_progress).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Progress {
    /// What training is doing.
    pub stage: Stage,
    /// How much of the whole training is done, from 0 to 1. It never goes
    /// down, and is 1 once the model is ready only. An estimate: early
    /// stopping decides when training ends.
    pub fraction: f64,
    /// The bag this report comes from; `None` when binning and finishing.
    /// Bags are trained at the same time, and each report is about one.
    pub bag: Option<BagProgress>,
}

/// How far one outer bag is.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BagProgress {
    /// Which bag, from 0.
    pub index: usize,
    /// Boosting steps done in this stage, each updating one term.
    pub step: usize,
    /// The metric on the bag's validation rows after that step: RMSE, mean
    /// deviance (without its constant part for Tweedie, as in `interpret`) or
    /// mean log loss. `None` without validation rows.
    pub metric: Option<f64>,
}

/// The function to call, shared by the trainer's clones.
#[derive(Clone)]
pub(super) struct Callback(Arc<dyn Fn(&Progress) + Send + Sync>);

impl Callback {
    pub fn new(f: impl Fn(&Progress) + Send + Sync + 'static) -> Self {
        Callback(Arc::new(f))
    }
}

// So that a trainer can still be used around `catch_unwind`, as it could
// before it had a callback: training keeps nothing in it that a panic could
// leave half done.
impl UnwindSafe for Callback {}
impl RefUnwindSafe for Callback {}

impl fmt::Debug for Callback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Callback")
    }
}

/// Reports are at least this far apart, except when a stage starts.
const REPORT_EVERY: Duration = Duration::from_millis(50);

/// The parts of training that are not boosting: about 1% each.
const BINNED: f64 = 0.01;
const BOOSTED: f64 = 0.99;

/// Calls the callback, one call at a time.
pub(super) struct Reporter<'a> {
    callback: &'a Callback,
    start: Instant,
    /// When the next report is due, in nanoseconds from `start`.
    due: AtomicU64,
    /// The last fraction reported. Locked during a call, and never waited
    /// for: a bag that finds it locked goes on boosting. (Waiting could also
    /// deadlock, if the callback used rayon: the thread could then take
    /// another bag in the middle of the call.)
    told: Mutex<f64>,
}

impl<'a> Reporter<'a> {
    pub fn new(callback: &'a Callback) -> Self {
        Reporter {
            callback,
            start: Instant::now(),
            due: AtomicU64::new(0),
            told: Mutex::new(0.0),
        }
    }

    fn now(&self) -> u64 {
        self.start.elapsed().as_nanos() as u64
    }

    fn is_due(&self) -> bool {
        self.now() >= self.due.load(Relaxed)
    }

    /// Call the callback, unless it is being called. `always`: even if the
    /// last report is recent.
    fn report(&self, always: bool, progress: impl FnOnce() -> Progress) {
        let Ok(mut told) = self.told.try_lock() else {
            return;
        };
        // Another bag may have reported since the caller checked.
        if !always && !self.is_due() {
            return;
        }
        let mut progress = progress();
        *told = told.max(progress.fraction);
        progress.fraction = *told;
        (self.callback.0)(&progress);
        let next = self.now() + REPORT_EVERY.as_nanos() as u64;
        self.due.store(next, Relaxed);
    }

    /// `done` of the `total` features are binned.
    pub fn binning(&self, done: usize, total: usize) {
        if done == 0 || self.is_due() {
            self.report(done == 0, || Progress {
                stage: Stage::Binning,
                fraction: BINNED * done as f64 / total as f64,
                bag: None,
            });
        }
    }

    /// Averaging the bags, or, if `done`, over.
    pub fn finishing(&self, done: bool) {
        self.report(true, || Progress {
            stage: Stage::Finishing,
            fraction: if done { 1.0 } else { BOOSTED },
            bag: None,
        });
    }

    /// Watch `n_bags` bags boost their main effects, then rank pairs.
    pub fn main_effects(&'a self, n_bags: usize, costs: &Costs) -> Pass<'a> {
        let first = costs.mains + costs.ranking;
        let end = BINNED + (BOOSTED - BINNED) * first / (first + costs.pairs);
        let mut pass = Pass::new(self, Stage::MainEffects, (BINNED, end), n_bags);
        pass.boosting = costs.mains / first;
        pass.usual_steps = costs.main_steps;
        pass
    }

    /// Watch `n_bags` bags boost pairs.
    pub fn pairs(&'a self, n_bags: usize, costs: &Costs) -> Pass<'a> {
        let start = self.main_effects(0, costs).span.1;
        Pass::new(self, Stage::Pairs, (start, BOOSTED), n_bags)
    }
}

/// What each part of a bag's work is expected to take.
#[derive(Debug, Clone, Copy)]
pub(super) struct Costs {
    /// The steps a bag usually boosts its main effects for.
    pub main_steps: f64,
    /// How long each part takes, in any unit.
    pub mains: f64,
    pub ranking: f64,
    pub pairs: f64,
}

/// One round over all the bags, which run in any order, in parallel or not.
pub(super) struct Pass<'a> {
    reporter: &'a Reporter<'a>,
    stage: Stage,
    /// The fractions of the whole training this pass starts and ends at.
    span: (f64, f64),
    /// The part of a bag's work that is boosting; the rest is ranking pairs.
    boosting: f64,
    /// The steps bags usually boost for, 0 if unknown.
    usual_steps: f64,
    /// The part of its work that each bag has done: the bits of an `f64`.
    done: Vec<AtomicU64>,
    /// How many bags are not done boosting.
    left: AtomicUsize,
}

impl<'a> Pass<'a> {
    fn new(reporter: &'a Reporter<'a>, stage: Stage, span: (f64, f64), n_bags: usize) -> Self {
        Pass {
            reporter,
            stage,
            span,
            boosting: 1.0,
            usual_steps: 0.0,
            done: (0..n_bags).map(|_| AtomicU64::new(0)).collect(),
            left: AtomicUsize::new(n_bags),
        }
    }

    /// The pass begins: always reported.
    pub fn start(&self) {
        self.reporter.report(true, || self.progress(None));
    }

    /// Watch one bag.
    pub fn bag(&'a self, index: usize) -> BagWatch<'a> {
        BagWatch {
            pass: self,
            progress: BagProgress {
                index,
                step: 0,
                metric: None,
            },
        }
    }

    fn progress(&self, bag: Option<BagProgress>) -> Progress {
        let done: f64 = self
            .done
            .iter()
            .map(|d| f64::from_bits(d.load(Relaxed)))
            .sum();
        let (start, end) = self.span;
        let ranking = self.boosting < 1.0 && self.left.load(Relaxed) == 0;
        Progress {
            stage: if ranking {
                Stage::RankingPairs
            } else {
                self.stage
            },
            fraction: start + (end - start) * done / self.done.len() as f64,
            bag,
        }
    }
}

/// Watches one bag, from its thread.
pub(super) struct BagWatch<'a> {
    pass: &'a Pass<'a>,
    progress: BagProgress,
}

impl BagWatch<'_> {
    /// `step` steps are boosted, of `expected` at least.
    pub fn boosted(&mut self, step: usize, expected: usize, metric: Option<f64>) {
        self.progress.step = step;
        self.progress.metric = metric;
        let expected = (expected as f64).max(self.pass.usual_steps);
        let part = (step as f64 / expected).min(1.0);
        self.update(self.pass.boosting * part);
    }

    /// Boosting is over.
    pub fn boosting_done(&mut self) {
        self.pass.left.fetch_sub(1, Relaxed);
        self.update(self.pass.boosting);
    }

    /// `done` of the `total` pairs are measured.
    pub fn ranked(&mut self, done: usize, total: usize) {
        let boosting = self.pass.boosting;
        self.update(boosting + (1.0 - boosting) * done as f64 / total as f64);
    }

    fn update(&self, done: f64) {
        self.pass.done[self.progress.index].store(done.to_bits(), Relaxed);
        if self.pass.reporter.is_due() {
            let bag = Some(self.progress);
            self.pass.reporter.report(false, || self.pass.progress(bag));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COSTS: Costs = Costs {
        main_steps: 100.0,
        mains: 3.0,
        ranking: 1.0,
        pairs: 4.0,
    };

    /// A callback that keeps every report, and the reports.
    fn recorder() -> (Callback, Arc<Mutex<Vec<Progress>>>) {
        let reports = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&reports);
        let callback = Callback::new(move |p| sink.lock().unwrap().push(*p));
        (callback, reports)
    }

    /// Make the next report due now.
    fn hurry(reporter: &Reporter<'_>) {
        reporter.due.store(0, Relaxed);
    }

    #[test]
    fn fractions_weigh_the_parts_by_their_costs() {
        let (callback, reports) = recorder();
        let reporter = Reporter::new(&callback);
        let expect = |stage: Stage, fraction: f64, step: Option<usize>| {
            let p = reports.lock().unwrap().pop().expect("a report");
            assert_eq!((p.stage, p.bag.map(|b| b.step)), (stage, step), "{p:?}");
            assert!((p.fraction - fraction).abs() < 1e-12, "{p:?} {fraction}");
            hurry(&reporter);
        };
        reporter.binning(1, 2);
        expect(Stage::Binning, 0.005, None);

        // Main effects and ranking are half of the 98% left to boosting.
        let pass = reporter.main_effects(2, &COSTS);
        pass.start();
        expect(Stage::MainEffects, 0.01, None);
        let (mut a, mut b) = (pass.bag(0), pass.bag(1));
        // Half of three quarters of one bag of two; at least the usual steps.
        a.boosted(50, 60, Some(0.5));
        expect(Stage::MainEffects, 0.01 + 0.49 * 0.375 / 2.0, Some(50));
        a.boosted(120, 160, None);
        expect(Stage::MainEffects, 0.01 + 0.49 * 0.5625 / 2.0, Some(120));
        a.boosting_done();
        expect(Stage::MainEffects, 0.01 + 0.49 * 0.75 / 2.0, Some(120));
        // Ranking is not told apart until every bag is there.
        a.ranked(1, 2);
        expect(Stage::MainEffects, 0.01 + 0.49 * 0.875 / 2.0, Some(120));
        b.boosting_done();
        expect(Stage::RankingPairs, 0.01 + 0.49 * 1.625 / 2.0, Some(0));

        let pass = reporter.pairs(1, &COSTS);
        pass.start();
        expect(Stage::Pairs, 0.5, None);
        pass.bag(0).boosted(3, 4, None);
        expect(Stage::Pairs, 0.5 + 0.49 * 0.75, Some(3));
        // More steps than expected, then a better estimate: never back.
        pass.bag(0).boosted(5, 4, None);
        expect(Stage::Pairs, 0.99, Some(5));
        pass.bag(0).boosted(6, 12, None);
        expect(Stage::Pairs, 0.99, Some(6));
        reporter.finishing(false);
        expect(Stage::Finishing, 0.99, None);
        reporter.finishing(true);
        expect(Stage::Finishing, 1.0, None);
    }

    #[test]
    fn reports_are_spaced_out() {
        let (callback, reports) = recorder();
        let reporter = Reporter::new(&callback);
        let count = || reports.lock().unwrap().len();
        let pass = reporter.pairs(1, &COSTS);
        pass.start();
        let mut bag = pass.bag(0);
        let start = Instant::now();
        while start.elapsed() < 3 * REPORT_EVERY {
            bag.boosted(1, 2, None);
        }
        // The start, then at most one per interval.
        assert!((2..=4).contains(&count()), "{}", count());
        // A stage that starts is told at once.
        let before = count();
        reporter.finishing(false);
        assert_eq!(count(), before + 1);
    }

    #[test]
    fn a_call_in_progress_is_not_waited_for() {
        let (callback, reports) = recorder();
        let reporter = Reporter::new(&callback);
        let calling = reporter.told.lock().unwrap();
        reporter.finishing(true);
        assert!(reports.lock().unwrap().is_empty());
        drop(calling);
        reporter.finishing(true);
        assert_eq!(reports.lock().unwrap().len(), 1);
    }

    #[test]
    fn names() {
        let all = [
            (Stage::Binning, "binning"),
            (Stage::MainEffects, "main_effects"),
            (Stage::RankingPairs, "ranking_pairs"),
            (Stage::Pairs, "pairs"),
            (Stage::Finishing, "finishing"),
        ];
        for (stage, name) in all {
            assert_eq!(stage.as_str(), name);
            assert_eq!(format!("{stage:>14}"), format!("{name:>14}"));
        }
        assert_eq!(format!("{:?}", recorder().0), "Callback");
    }
}
