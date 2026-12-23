# Training in Rust: status and roadmap

Goal: train EBMs entirely in ebm-rs, from Rust and Python, so that `interpret`
is needed neither to train nor to predict. The trainer lives in `src/train/`,
behind the `train` feature, and is experimental until it reaches the
milestones below.

To use it, see the guides [for Python](../python/README.md#training-experimental) and
[for Rust](../README.md#training-from-rust-experimental).

## How it follows interpret

The target is the same accuracy as `interpret` with the same settings, not
bit-identical models: `interpret`'s random streams, its native code's
floating-point order and a few internal details can't be reproduced exactly.
The algorithm mirrors `interpret` 0.7 (`_ebm.py`, `_boost.py` and libebm):

| Step | interpret | ebm-rs |
| --- | --- | --- |
| Continuous binning | quantile, `max_bins=1024`, the missing and unknown bins included | same count; cuts between distinct values; a value is never split |
| Feature types | numbers, and text when all of it spells numbers, are continuous; other text and categoricals nominal (ordered categoricals ordinal) | same, except that ordered categoricals are nominal; pandas categoricals keep their categories as they are, those without rows included, in their order, as in `interpret` (from Rust, `keep_category_order`). In a pair, those without rows get the scores of the closest one that has some, and share its bin above 1,024 categories (a filtered table can declare thousands): `merge_ebms` then fails, unless pandas' `remove_unused_categories` drops them first |
| Nominal binning | one bin per category | one bin per category, spelled as interpret spells them |
| Bags | 14 outer bags, 15% validation, stratified | same |
| Initial score | mean, or log of class frequencies | same |
| Schedule | cyclic smoothing rounds with random splits (75, or 500 for regression), then greedy steps (`greedy_ratio=10`) on the term of largest gain. Random splits ignore `min_samples_leaf`, `min_hessian` and `min_cat_samples` | same state machine, same heap ordering; random splits still need a hessian of 1e-4 on each side, or `min_hessian` if it is lower |
| Tree per step | 2 leaves, missing bin separate, `min_samples_leaf=4`, `min_hessian` (for each class), steps times (K − 1) / K with K classes (3 or more); `max_delta_step`, when set, counts in the gains too | same, but one step moves log odds by at most 10: interpret's scores can overflow with a learning rate near 1 and three classes or more |
| Nominal splits | categories ordered by gradient ratio (`cat_smooth=10`), or at random at each step with 3 classes or more; rare ones, those without rows included, grouped (`min_cat_samples=10`) at whichever end of the order is best, gain scaled by 5 | same, except that missing values are a leaf of their own instead of a category |
| Early stopping | window of `100 × n_terms` steps, relative tolerance 1e-5, best model kept | same |
| Pair ranking | FAST on each bag's training rows at its main effects' scores: best cross split (one cut per feature) of every pair; pairs ranked per bag, ranks averaged. A pair whose table would have over 2^20 cells (two features of more than 1,024 categories, for example) isn't measured and comes last | same |
| Pairs kept | `interactions="3x"` (classifiers) or `"5x"` (regressors) times the number of features | same |
| Pair binning | second level, `max_interaction_bins=64`; nominal features keep their categories | same; the second level is kept only for features in a pair |
| Pair boosting | from each bag's main effects, `interaction_smoothing_rounds` (75, or 100 for regression), same schedule and early stopping, trees of exactly 3 leaves (a cut on one feature, then a cut of one side on the other), or no tree when a leaf would be too small | same trees; the missing bin is an ordinary bin at the low end. The random cuts of the smoothing rounds differ: interpret draws one cut per feature (a 2 × 2 grid), ebm-rs a cut of one feature, then one of each side on the other |
| After boosting | center terms on bin weights, zero the missing and unknown bins without training weight, average bags, refit the intercept | same, with bounded steps for the intercept, which interpret's can send to 1e76 when a class has almost no weight (pairs are centered, not purified, as with interpret's default `purify_result=False`) |
| Term order | mains, then pairs sorted by feature index | same |

## Accuracy and speed against interpret

`scripts/compare_training.py`, interpret 0.7.8, default settings (14 outer
bags), every core (Apple M5, 10 cores: 4 performance and 6 efficiency). Each
dataset is split 80/20; both train on the same 80% and are scored on the same
20%. Times are training alone, one run. Those of synthetic data with main
effects only predate a speedup
([#18](https://github.com/jeremylugand/ebm-rs/pull/18)) of 1.3× to 1.5× at
100,000 rows.

### With pairs (the defaults: `interactions="3x"` or `"5x"`)

| dataset | metric | interpret | ebm-rs |
|---|---|---:|---:|
| breast_cancer (455 rows, 30 features) | AUC | 0.9931 | 0.9921 |
| wine (142 rows, 13 features) | accuracy | 1.0 | 1.0 |
| diabetes (353 rows, 10 features) | RMSE | 59.26 | 58.54 |
| california (16,512 rows, 8 features) | RMSE | 0.4508 | 0.4513 |
| adult (39,073 rows, 14 features) | AUC | 0.9288 | 0.9289 |

| dataset | interpret | ebm-rs | ebm-rs vs interpret |
|---|---:|---:|---|
| breast_cancer | 6.88 s | 2.17 s | 3.2× faster |
| wine | 2.74 s | 2.26 s | 1.2× faster |
| diabetes | 3.27 s | 1.38 s | 2.4× faster |
| california | 22.9 s | 12.7 s | 1.8× faster |
| adult | 157 s | 64 s | 2.5× faster |

When the classes are almost separable, tiny gains can go on up to
`max_rounds`, in interpret too: a few splits of wine take several times longer
to train than this one, because one bag is slow to stop early.

The pairs' 2D split search tries every tree of three leaves on tables
of up to 64 × 64 bins, at every step; it skips cuts that repeat the previous
one (empty rows of the table) and has a scalar version for one score per
row, both checked against a brute-force search.

### Main effects only (`--interactions 0`)

| dataset | metric | interpret | ebm-rs |
|---|---|---:|---:|
| breast_cancer (455 rows, 30 features) | AUC | 0.9917 | 0.9904 |
| wine (142 rows, 13 features) | log loss | 0.0043 | 0.0043 |
| diabetes (353 rows, 10 features) | RMSE | 59.09 | 58.29 |
| california (16,512 rows, 8 features) | RMSE | 0.5511 | 0.5510 |
| adult (39,073 rows, 14 features) | AUC | 0.9279 | 0.9279 |

Times: the median of 3 runs (`--repeat 3`), one run for adult.

| dataset | interpret | ebm-rs | ebm-rs vs interpret |
|---|---:|---:|---|
| breast_cancer | 0.56 s | 0.13 s | 4.3× faster |
| wine | 0.20 s | 0.08 s | 2.5× faster |
| diabetes | 0.20 s | 0.06 s | 3.4× faster |
| california | 4.51 s | 4.86 s | 1.1× slower |
| adult | 166 s | 68 s | 2.4× faster |

### Synthetic data

Binary target, 10 continuous and 2 nominal features (`--scaling`), one run:

| rows | interpret, mains only | ebm-rs, mains only | interpret, with pairs | ebm-rs, with pairs |
|---:|---:|---:|---:|---:|
| 10,000 | 2.98 s | 1.04 s (2.9× faster) | 7.95 s | 3.84 s (2.1× faster) |
| 30,000 | 4.28 s | 3.40 s (1.3× faster) | 13.1 s | 7.08 s (1.9× faster) |
| 100,000 | 18.0 s | 15.3 s (1.2× faster) | 39.3 s | 23.5 s (1.7× faster) |

Both take about the same number of boosting steps before early stopping.
ebm-rs wins most on small data, where interpret's fixed costs dominate, and
on log loss with nominal features (adult). On large continuous data the
time per step is about the same as libebm's. On california (regression) the
CPU time per bag matches interpret's; what's left is how 14 bags share 10
uneven cores (4 performance, 6 efficiency), which also makes single runs
vary by up to 2×.

## Done

- Main effects for regression (RMSE), binary and multiclass classification.
- Regression with a log link: Poisson, Gamma and Tweedie deviances
  (`objective`), with `interpret`'s names, gradients, hessians and metrics. Two
  differences: the intercepts are exact rather than reached by damped Newton
  steps, and one update multiplies a prediction by e at most, because where
  predictions are far off, a Newton step is exponentially too long.
- Initial scores for each row, such as an offset (`init_score`,
  `EbmTrainer::fit_from_scores`), for every objective.
- Pairs: FAST ranking over the bags, a second binning level, boosting with
  2D trees from each bag's main effects (`interactions`,
  `interactions_per_feature`, `max_interaction_bins`,
  `interaction_smoothing_rounds`).
- Continuous and nominal features from every `Column` type; missing values.
- Sample weights; a seed (`random_state`) that makes training reproducible.
- Output: an `Ebm` with standard deviations, bagged scores, bagged
  intercepts and bin weights, written in `interpret`'s JSON with the fields
  of `detail="all"` (except its settings), so that `interpret` 0.7.8 can load
  it back with its private `_from_json`, for its plots. The model is built
  from the tables, without going through the JSON, and holds them as plain
  arrays: 8 bytes per number. `WriteOptions::keep_all_fields(false)`
  (`save(path, keep_all_fields=False)` in Python) writes only what scoring
  needs, a file several times smaller.
- Bags trained in parallel with the `parallel` feature.
- Training can be stopped: `EbmTrainer::cancel_flag` in Rust, Ctrl-C in
  Python. The flag is read at every boosting step, for no measurable cost.
- Training can be followed: `EbmTrainer::on_progress` in Rust,
  `fit(..., callback=...)` in Python, for no measurable cost either. Early
  stopping decides how many steps a bag takes, so the fraction done is an
  estimate: each bag's steps over its best step so far plus a full window
  (`src/train/progress.rs`), main effects and pairs being weighed by rough
  costs per row and per cell. On synthetic data of 500 to 100,000 rows, it was
  mostly ahead of the time really spent, by up to about 30 points.
- Python: `ebm_rs.ExplainableBoostingClassifier` / `Regressor`, with
  scikit-learn's API and interpret's parameter names and defaults, taking
  pandas, polars, Arrow, numpy, dicts and rows as prediction does; checked to
  give the same model from every input type.
- `scripts/compare_training.py`: accuracy and time against `interpret` on
  public datasets.

## Next

1. **Speed**: faster than interpret on large data too, by a margin. Done
   so far, each checked to give the same models as before (except the
   math functions, accurate to 3e-14): rows of each bag gathered in narrow
   (`u8`/`u16`) bin columns; bin counts and RMSE hessians computed once per
   bag; a scalar split search; copying only the changed terms of the best
   model; inline `exp` and `log1p` instead of the system's; the next step's
   histogram built while updating the gradients; with one score per row,
   gradients and validation losses computed in loops on plain arrays,
   which the compiler vectorizes, and histograms summed bin by bin from
   each term's rows sorted by bin, so that consecutive rows in the same bin
   don't wait on each other (the same sums, in the same order), for terms
   whose rows are concentrated in few bins. Tried and
   dropped: several histogram accumulators (they change the order of the
   sums, and the bin-by-bin sums are faster); parallelism inside a bag,
   blocks of rows on the idle cores when bags don't divide evenly over them
   (a step is 30 to 150 µs: waking the other cores costs as much, and a
   step waits for its slowest block, so it was slower on 4 performance and
   6 efficiency cores). Ideas left: `f32` gradients, a cheaper `exp` (both
   change the models' last bits), and the multiclass loops.
2. **Features**: ordinal features with a given order, `exclude`, monotone
   constraints, `inner_bags`, `reg_alpha`, `missing="low"/"high"/"gain"`,
   explicit bags, chosen pairs (a list instead of a count),
   triples, purification of pairs into the mains.
3. **Objectives**: pseudo-Huber, squared error with a log link, and others
   interpret supports.
4. **Parity tests**: a random-model suite like `test_random_models.py` that
   checks ebm-rs is never meaningfully less accurate than interpret.
