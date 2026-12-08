# Training in Rust: status and roadmap

Goal: train EBMs entirely in ebm-rs, from Rust and Python, so that `interpret`
is needed neither to train nor to predict. The trainer lives in `src/train/`,
behind the `train` feature, and is experimental until it reaches the
milestones below.

## How it follows interpret

The target is the same accuracy as `interpret` with the same settings, not
bit-identical models: `interpret`'s random streams, its native code's
floating-point order and a few internal details can't be reproduced exactly.
The algorithm mirrors `interpret` 0.7 (`_ebm.py`, `_boost.py` and libebm):

| Step | interpret | ebm-rs |
| --- | --- | --- |
| Continuous binning | quantile, `max_bins=1024` | quantile, cuts between distinct values; a value is never split |
| Nominal binning | one bin per category | one bin per category, spelled as interpret spells them |
| Bags | 14 outer bags, 15% validation, stratified | same |
| Initial score | mean, or log of class frequencies | same |
| Schedule | cyclic smoothing rounds with random splits (75, or 500 for regression), then greedy steps (`greedy_ratio=10`) on the term of largest gain | same state machine, same heap ordering |
| Tree per step | 2 leaves, missing bin separate, `min_samples_leaf=4`, `min_hessian` | same |
| Nominal splits | categories ordered by gradient ratio (`cat_smooth=10`), rare ones grouped (`min_cat_samples=10`), gain scaled by 5 | same idea; grouping of rare categories differs in detail |
| Early stopping | window of `100 × n_terms` steps, relative tolerance 1e-5, best model kept | same |
| After boosting | center terms on bin weights, average bags, refit the intercept | same |

## Accuracy and speed against interpret

`scripts/compare_training.py`, interpret 0.7.8, main effects only for both,
default settings (14 outer bags), every core (Apple M5, 10 cores: 4
performance and 6 efficiency). Each dataset is split 80/20; both train on the
same 80% and are scored on the same 20%. Times are training alone, one run.

| dataset | metric | interpret | ebm-rs |
|---|---|---:|---:|
| breast_cancer (455 rows, 30 features) | AUC | 0.9917 | 0.9904 |
| wine (142 rows, 13 features) | log loss | 0.0043 | 0.0025 |
| diabetes (353 rows, 10 features) | RMSE | 59.09 | 58.20 |
| california (16,512 rows, 8 features) | RMSE | 0.5511 | 0.5512 |
| adult (39,073 rows, 14 features) | AUC | 0.9279 | 0.9279 |

| dataset | interpret | ebm-rs | ebm-rs vs interpret |
|---|---:|---:|---|
| breast_cancer | 1.97 s | 0.18 s | 10.9× faster |
| wine | 0.17 s | 0.07 s | 2.5× faster |
| diabetes | 0.17 s | 0.05 s | 3.5× faster |
| california | 3.65 s | 3.81 s | the same (4% slower) |
| adult | 145 s | 83 s | 1.7× faster |

Synthetic binary data, 10 continuous and 2 nominal features (`--scaling`):

| rows | interpret | ebm-rs | ebm-rs vs interpret |
|---:|---:|---:|---|
| 10,000 | 3.2 s | 1.3 s | 2.6× faster |
| 30,000 | 4.6 s | 4.0 s | 1.1× faster |
| 100,000 | 18.7 s | 18.0 s | 1.04× faster |
| 300,000 | 69.6 s | 65.2 s | 1.07× faster |

Both take about the same number of boosting steps before early stopping.
ebm-rs wins most on small data, where interpret's fixed costs dominate, and
on log loss with nominal features (adult). On large continuous data the
time per step is about the same as libebm's. On california (regression) the
CPU time per bag matches interpret's; what's left is how 14 bags share 10
uneven cores (4 performance, 6 efficiency), which also makes single runs
vary by up to 2×.

## Done

- Main effects for regression (RMSE), binary and multiclass classification.
- Continuous and nominal features from every `Column` type; missing values.
- Sample weights; a seed (`random_state`) that makes training reproducible.
- Output: an `Ebm` with standard deviations, bagged scores, bagged
  intercepts and bin weights, written in `interpret`'s JSON.
- Bags trained in parallel with the `parallel` feature.
- `scripts/compare_training.py`: accuracy and time against `interpret` on
  public datasets.

## Next

1. **Interactions** (the largest gap): FAST pair ranking on the residuals of
   the mains (`interactions="3x"` for classifiers, `"5x"` for regressors),
   second binning level (`max_interaction_bins=64`), boosting of the pairs
   with 2D trees, `interaction_smoothing_rounds`, and purification of the
   pairs into the mains.
2. **Python bindings**: `ebm_rs.ExplainableBoostingClassifier` /
   `Regressor` with scikit-learn's `fit` / `predict` API and interpret's
   parameter names, taking pandas, polars, Arrow and numpy as prediction
   does.
3. **Speed**: faster than interpret on large data too, by a margin. Done
   so far, each checked to give the same models as before (except the
   math functions, accurate to 3e-14): rows of each bag gathered in narrow
   (`u8`/`u16`) bin columns; bin counts and RMSE hessians computed once per
   bag; a scalar split search; copying only the changed terms of the best
   model; inline `exp` and `log1p` instead of the system's; the next step's
   histogram built while updating the gradients. Tried and dropped: several
   histogram accumulators (slower at the same number of steps). Ideas left:
   `f32` gradients, SIMD for the validation loss, and parallelism inside a
   bag when bags don't divide evenly over the cores.
4. **Features**: ordinal features with a given order, `exclude`, monotone
   constraints, `inner_bags`, `reg_alpha`, `missing="low"/"high"/"gain"`,
   `init_score`, explicit bags.
5. **Objectives**: Poisson, Tweedie, Gamma (log link), quantile, and others
   interpret supports.
6. **Parity tests**: a random-model suite like `test_random_models.py` that
   checks ebm-rs is never meaningfully less accurate than interpret.
