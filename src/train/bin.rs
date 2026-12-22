//! Turning raw feature columns into bin indexes, the way `interpret` lays
//! them out: bin 0 holds missing values, then the intervals between cuts (or
//! the categories), and the last bin is for unknown values, which never
//! occur in training data.

use std::collections::HashMap;

use crate::batch::Column;
use crate::error::{Error, Result};
use crate::model::{FeatureKind, Value, interpret_float_str, parse_float};

/// A bin index type: one column's bins are stored in the narrowest that fits.
pub(crate) trait Bin: Copy + Send + Sync {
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

/// Run `$body` with `$bins` bound to the column's slice, whatever its type.
macro_rules! with_bins {
    ($column:expr, $bins:ident => $body:expr) => {
        match $column {
            $crate::train::bin::BinColumn::U8($bins) => $body,
            $crate::train::bin::BinColumn::U16($bins) => $body,
            $crate::train::bin::BinColumn::U32($bins) => $body,
        }
    };
}
pub(crate) use with_bins;

/// A term's bin for each row, in the narrowest type that fits: a half to a
/// quarter of the memory each boosting step streams through.
#[derive(Debug, Clone)]
pub(crate) enum BinColumn {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl BinColumn {
    /// Bins below `n_bins`, row by row.
    pub fn new(n_bins: usize, bins: impl Iterator<Item = usize>) -> Self {
        if n_bins <= 1 << 8 {
            BinColumn::U8(bins.map(|b| b as u8).collect())
        } else if n_bins <= 1 << 16 {
            BinColumn::U16(bins.map(|b| b as u16).collect())
        } else {
            BinColumn::U32(bins.map(|b| b as u32).collect())
        }
    }

    /// Row `r`'s bin.
    #[inline]
    pub fn get(&self, r: usize) -> usize {
        with_bins!(self, bins => bins[r].index())
    }
}

/// How one feature was binned.
#[derive(Debug, Clone)]
pub(crate) enum Binning {
    /// Cut points, sorted and strictly increasing.
    Continuous(Vec<f64>),
    /// Category names, in bin order (`categories[i]` is bin `i + 1`).
    Nominal(Vec<String>),
}

/// One feature of the training data, binned.
#[derive(Debug, Clone)]
pub(crate) struct BinnedFeature {
    pub name: String,
    pub binning: Binning,
    /// Bins including the missing and unknown bins.
    pub n_bins: usize,
    /// One bin index per row.
    pub bins: BinColumn,
    /// The coarser binning of interaction terms, when they are trained: for a
    /// continuous feature (`max_interaction_bins`), and for a nominal one
    /// with categories no row has. Other nominal features keep their
    /// categories in interactions.
    pub pair: Option<PairLevel>,
    /// What `interpret` keeps of the values, for its plots.
    pub summary: Summary,
}

/// What `interpret` keeps of a feature's values besides its bins.
#[derive(Debug, Clone)]
pub(crate) struct Summary {
    /// Distinct values, missing ones aside.
    pub n_unique: usize,
    /// The smallest and largest values (NaN when all are missing), and their
    /// histogram, for a continuous feature.
    pub range: Option<(f64, f64, Vec<f64>)>,
}

/// A feature's binning in interaction terms.
#[derive(Debug, Clone)]
pub(crate) struct PairLevel {
    pub binning: PairBinning,
    pub n_bins: usize,
    pub bins: BinColumn,
}

/// How [`PairLevel`] bins the values.
#[derive(Debug, Clone)]
pub(crate) enum PairBinning {
    /// Cut points, as in [`Binning::Continuous`].
    Cuts(Vec<f64>),
    /// The bin of each category (of bin `i + 1` in one-feature terms), in
    /// increasing order from 1. Several can share one.
    Groups(Vec<usize>),
}

impl BinnedFeature {
    /// The bins of every row and their number, in one-feature terms or
    /// (with `pair`) in interactions.
    pub fn level(&self, pair: bool) -> (&BinColumn, usize) {
        match (&self.pair, pair) {
            (Some(level), true) => (&level.bins, level.n_bins),
            _ => (&self.bins, self.n_bins),
        }
    }

    /// The number of bins in interactions, leaving out the missing and unknown
    /// bins (the first and the last) when no row is in them.
    pub fn n_pair_bins_used(&self) -> usize {
        let (bins, n_bins) = self.level(true);
        let unused = [0, n_bins - 1]
            .into_iter()
            .filter(|&edge| with_bins!(bins, bins => bins.iter().all(|b| b.index() != edge)));
        n_bins - unused.count()
    }

    pub fn is_nominal(&self) -> bool {
        matches!(self.binning, Binning::Nominal(_))
    }
}

/// The kind of feature [`EbmTrainer::fit`](super::EbmTrainer::fit) makes of
/// a column when [`feature_kinds`](super::EbmTrainer::feature_kinds) doesn't
/// say, as `interpret` picks it: continuous when every value is a number or
/// text that spells one (`"12.50"`, as decimals are often stored), else
/// nominal. [`Column::Codes`] are categories, so nominal whatever they spell.
pub fn default_kind(column: &Column<'_>) -> FeatureKind {
    let spells_number = |s: &str| parse_float(s).is_some();
    let continuous = match column {
        Column::Numbers(_) | Column::Integers { .. } => true,
        Column::Codes { .. } => false,
        Column::Texts(texts) => texts.iter().flatten().all(|s| spells_number(s)),
        Column::Values(values) => values.iter().all(|v| match v {
            Value::Text(s) => spells_number(s),
            Value::Missing | Value::Number(_) | Value::Integer(_) => true,
        }),
    };
    if continuous {
        FeatureKind::Continuous
    } else {
        FeatureKind::Nominal
    }
}

/// The bins every feature has besides those of its values: missing and
/// unknown. `max_bins` and `max_interaction_bins` count them.
const EDGE_BINS: usize = 2;

/// Bin one column; with `max_interaction_bins`, a continuous feature also
/// gets the coarser binning of interactions. With `keep_order`, a nominal
/// feature given as [`Column::Codes`] keeps its categories as they are: in
/// their order, with those no row has.
pub(crate) fn bin_feature(
    name: &str,
    column: &Column<'_>,
    weights: &[f64],
    kind: FeatureKind,
    max_bins: usize,
    max_interaction_bins: Option<usize>,
    keep_order: bool,
) -> Result<BinnedFeature> {
    match kind {
        FeatureKind::Continuous => {
            let values = numbers(name, column)?;
            let bin_all = |cuts: &[f64]| {
                let bins = values.iter().map(|&x| continuous_bin(cuts, x));
                BinColumn::new(cuts.len() + 3, bins)
            };
            let cuts = quantile_cuts(&values, max_bins - EDGE_BINS);
            let bins = bin_all(&cuts);
            let pair = max_interaction_bins.map(|max| {
                let cuts = quantile_cuts(&values, max - EDGE_BINS);
                PairLevel {
                    n_bins: cuts.len() + 3,
                    bins: bin_all(&cuts),
                    binning: PairBinning::Cuts(cuts),
                }
            });
            Ok(BinnedFeature {
                name: name.to_owned(),
                n_bins: cuts.len() + 3,
                binning: Binning::Continuous(cuts),
                bins,
                pair,
                summary: summarize(&values, weights),
            })
        }
        FeatureKind::Nominal => {
            let keep_order = keep_order && matches!(column, Column::Codes { .. });
            let (codes, names) = categories(column, keep_order);
            // Bin order: the given one, else by numeric value when every
            // category spells a number, else alphabetical. The smoothing
            // rounds cut the categories in this order.
            let mut order: Vec<usize> = (0..names.len()).collect();
            if !keep_order {
                match names.iter().map(|n| parse_float(n)).collect() {
                    Some::<Vec<f64>>(xs) => order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b])),
                    None => order.sort_by(|&a, &b| names[a].cmp(&names[b])),
                }
            }
            let mut bin_of = vec![0; names.len()];
            for (pos, &code) in order.iter().enumerate() {
                bin_of[code] = pos + 1;
            }
            let bins = codes.iter().map(|&c| match c {
                u32::MAX => 0,
                c => bin_of[c as usize],
            });
            let bins = BinColumn::new(names.len() + 2, bins);
            let pair = max_interaction_bins.and_then(|_| group_unused(&bins, names.len()));
            let categories: Vec<String> = order.into_iter().map(|i| names[i].clone()).collect();
            Ok(BinnedFeature {
                name: name.to_owned(),
                n_bins: categories.len() + 2,
                summary: Summary {
                    n_unique: categories.len(),
                    range: None,
                },
                binning: Binning::Nominal(categories),
                bins,
                pair,
            })
        }
        FeatureKind::Ordinal => Err(Error::Training(format!(
            "feature '{name}': ordinal features are not supported yet; use nominal"
        ))),
    }
}

/// The pair level of a nominal feature with categories no row has: each
/// shares the bin of the closest one that has rows, the first on ties. A table
/// filtered from a larger one can declare many thousands, and a bin for each
/// would make a pair's table huge. `None` when every category has rows.
fn group_unused(bins: &BinColumn, n_categories: usize) -> Option<PairLevel> {
    let n_rows = with_bins!(bins, bins => bins.len());
    let mut has_rows = vec![false; n_categories + 2];
    for r in 0..n_rows {
        has_rows[bins.get(r)] = true;
    }
    let used: Vec<usize> = (1..=n_categories).filter(|&b| has_rows[b]).collect();
    if used.len() == n_categories {
        return None;
    }
    // Without any row, all the categories share one bin.
    let n_groups = used.len().max(1);
    let mut group = 0;
    let groups: Vec<usize> = (1..=n_categories)
        .map(|b| {
            while group + 1 < used.len() && used[group + 1].abs_diff(b) < used[group].abs_diff(b) {
                group += 1;
            }
            group + 1
        })
        .collect();
    let n_bins = n_groups + 2;
    let pair_bins = (0..n_rows).map(|r| match bins.get(r) {
        0 => 0,
        b => groups[b - 1],
    });
    Some(PairLevel {
        n_bins,
        bins: BinColumn::new(n_bins, pair_bins),
        binning: PairBinning::Groups(groups),
    })
}

/// A column's values as numbers (NaN for missing). Text must parse as a number.
fn numbers(name: &str, column: &Column<'_>) -> Result<Vec<f64>> {
    let not_a_number = |s: &str| {
        Error::Training(format!(
            "feature '{name}' is continuous but has the value '{s}', which is not a number"
        ))
    };
    let value = |v: &Value<'_>| -> Result<f64> {
        Ok(match *v {
            Value::Missing => f64::NAN,
            Value::Number(x) => x,
            Value::Integer(n) => n as f64,
            Value::Text(s) => parse_float(s).ok_or_else(|| not_a_number(s))?,
        })
    };
    Ok(match column {
        Column::Numbers(xs) => xs.to_vec(),
        Column::Integers { values, missing } => values
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                if missing.is_some_and(|m| m[i]) {
                    f64::NAN
                } else {
                    n as f64
                }
            })
            .collect(),
        Column::Texts(texts) => texts
            .iter()
            .map(|t| match t {
                None => Ok(f64::NAN),
                Some(s) => parse_float(s).ok_or_else(|| not_a_number(s)),
            })
            .collect::<Result<_>>()?,
        Column::Values(values) => values.iter().map(value).collect::<Result<_>>()?,
        Column::Codes { codes, categories } => {
            let table = categories.iter().map(value).collect::<Result<Vec<_>>>()?;
            codes
                .iter()
                .map(|&c| {
                    usize::try_from(c)
                        .ok()
                        .and_then(|c| table.get(c).copied())
                        .unwrap_or(f64::NAN)
                })
                .collect()
        }
    })
}

/// A category's name, spelled as `interpret` spells it; `None` if missing.
fn category_name(v: &Value<'_>) -> Option<String> {
    match *v {
        Value::Missing => None,
        Value::Number(x) if x.is_nan() => None,
        Value::Number(x) => Some(interpret_float_str(x)),
        Value::Integer(n) => Some(n.to_string()),
        Value::Text(s) => Some(s.trim_end_matches('\0').to_owned()),
    }
}

/// A column's values as category codes (`u32::MAX` for missing), and the
/// name of each code, in order of first appearance; or, with `declared`, in
/// the order of a [`Column::Codes`]'s categories, those no row has included.
fn categories(column: &Column<'_>, declared: bool) -> (Vec<u32>, Vec<String>) {
    let mut ids: HashMap<String, u32> = HashMap::new();
    let mut names = Vec::new();
    let mut code = |name: Option<String>| -> u32 {
        match name {
            None => u32::MAX,
            Some(name) => *ids.entry(name).or_insert_with_key(|k| {
                names.push(k.clone());
                names.len() as u32 - 1
            }),
        }
    };
    let codes = match column {
        Column::Numbers(xs) => xs
            .iter()
            .map(|&x| code(category_name(&Value::Number(x))))
            .collect(),
        Column::Integers { values, missing } => values
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                if missing.is_some_and(|m| m[i]) {
                    u32::MAX
                } else {
                    code(Some(n.to_string()))
                }
            })
            .collect(),
        Column::Texts(texts) => texts
            .iter()
            .map(|t| code(t.map(|s| s.trim_end_matches('\0').to_owned())))
            .collect(),
        Column::Values(values) => values.iter().map(|v| code(category_name(v))).collect(),
        Column::Codes {
            codes: raw,
            categories,
        } if declared => {
            let table: Vec<u32> = categories.iter().map(|c| code(category_name(c))).collect();
            raw.iter()
                .map(|&c| {
                    usize::try_from(c)
                        .ok()
                        .and_then(|c| table.get(c).copied())
                        .unwrap_or(u32::MAX)
                })
                .collect()
        }
        Column::Codes {
            codes: raw,
            categories,
        } => {
            let table: Vec<Option<String>> = categories.iter().map(category_name).collect();
            raw.iter()
                .map(|&c| {
                    let name = usize::try_from(c)
                        .ok()
                        .and_then(|c| table.get(c).cloned())
                        .flatten();
                    code(name)
                })
                .collect()
        }
    };
    (codes, names)
}

/// The distinct values, range and weighted histogram of a continuous
/// feature. The histogram is laid out like a term: missing values, equal
/// steps from the smallest value to the largest, then an empty unknown bin.
fn summarize(values: &[f64], weights: &[f64]) -> Summary {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|x| !x.is_nan()).collect();
    sorted.sort_by(f64::total_cmp);
    let low = sorted.first().copied().unwrap_or(f64::NAN);
    let high = sorted.last().copied().unwrap_or(f64::NAN);
    let cuts = histogram_cuts(&sorted, low, high);
    let mut histogram = vec![0.0; cuts.len() + 3];
    for (&x, &w) in values.iter().zip(weights) {
        histogram[continuous_bin(&cuts, x)] += w;
    }
    sorted.dedup(); // -0.0 and 0.0 are the same value
    Summary {
        n_unique: sorted.len(),
        range: Some((low, high, histogram)),
    }
}

/// Evenly spaced cuts between `low` and `high`, as many as `interpret`
/// makes: Doane's rule, which adds bins for skewed values. `interpret`
/// computes the cuts again from the bounds when it loads a model, and fails
/// if it finds fewer: none when they would be too close to tell apart.
fn histogram_cuts(values: &[f64], low: f64, high: f64) -> Vec<f64> {
    let range = high - low;
    if values.len() < 3 || !range.is_finite() || range <= 0.0 {
        return Vec::new();
    }
    let n = values.len() as f64;
    // Scaled to 0..=1, so that the moments can't overflow.
    let scaled = || values.iter().map(|&x| (x - low) / range);
    let mean = scaled().sum::<f64>() / n;
    let moment = |p: i32| scaled().map(|x| (x - mean).powi(p)).sum::<f64>() / n;
    let skew = moment(3) / moment(2).powf(1.5);
    let skew_error = (6.0 * (n - 2.0) / ((n + 1.0) * (n + 3.0))).sqrt();
    let n_cuts = (1.0 + n.log2() + (1.0 + skew.abs() / skew_error).log2()) as usize;
    let step = range / (n_cuts + 1) as f64;
    let spacing = low.abs().max(high.abs()) * f64::EPSILON;
    if step < 16.0 * spacing.max(f64::MIN_POSITIVE) {
        return Vec::new();
    }
    (1..=n_cuts).map(|i| low + step * i as f64).collect()
}

/// The bin of `x` given sorted cuts: 0 for NaN, else 1 + the number of cuts
/// `<= x` (a value equal to a cut belongs to the upper bin).
pub(crate) fn continuous_bin(cuts: &[f64], x: f64) -> usize {
    if x.is_nan() {
        0
    } else {
        cuts.partition_point(|&c| c <= x) + 1
    }
}

/// A cut between two consecutive distinct values `lo < hi`, such that `lo`
/// falls below it and `hi` at or above it.
fn cut_between(lo: f64, hi: f64) -> f64 {
    let mid = lo / 2.0 + hi / 2.0;
    if mid.is_finite() && lo < mid && mid <= hi {
        mid
    } else if hi.is_finite() {
        hi
    } else {
        lo.next_up()
    }
}

/// Cut points that split the values into at most `max_bins` bins holding
/// about the same number of rows. Values that occur often get a bin of
/// their own; a value is never split across bins.
pub(crate) fn quantile_cuts(values: &[f64], max_bins: usize) -> Vec<f64> {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|x| !x.is_nan()).collect();
    sorted.sort_by(f64::total_cmp);
    // Distinct values and the number of rows below each.
    let mut uniques: Vec<f64> = Vec::new();
    let mut starts: Vec<usize> = Vec::new();
    for (i, &x) in sorted.iter().enumerate() {
        // -0.0 and 0.0 are the same value to the cuts.
        if uniques.last() != Some(&x) {
            uniques.push(x);
            starts.push(i);
        }
    }
    if uniques.len() <= 1 || max_bins <= 1 {
        return Vec::new();
    }
    if uniques.len() <= max_bins {
        return uniques
            .windows(2)
            .map(|w| cut_between(w[0], w[1]))
            .collect();
    }
    let n = sorted.len();
    let mut cuts = Vec::with_capacity(max_bins - 1);
    let mut last_unique = 0;
    for b in 1..max_bins {
        // The row at this quantile, and the distinct value it holds.
        let rank = b * n / max_bins;
        let u = starts.partition_point(|&s| s <= rank) - 1;
        // Start the next bin at whichever end of that value's run of rows
        // is nearer the quantile.
        let end = starts.get(u + 1).copied().unwrap_or(n);
        let u = if rank - starts[u] > (end - starts[u]) / 2 && u + 1 < uniques.len() {
            u + 1
        } else {
            u
        };
        if u > last_unique {
            cuts.push(cut_between(uniques[u - 1], uniques[u]));
            last_unique = u;
        }
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_of_a_continuous_feature() {
        // Weighted, laid out as missing, 8 equal steps of 0..=1, unknown.
        let mut values = [0.0, 1.0].repeat(50);
        values.push(f64::NAN);
        let s = summarize(&values, &vec![2.0; 101]);
        assert_eq!(s.n_unique, 2);
        let (low, high, histogram) = s.range.unwrap();
        assert_eq!((low, high), (0.0, 1.0));
        let expected = [2.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0];
        assert_eq!(histogram, expected); // 7 cuts, like interpret
    }

    #[test]
    fn no_histogram_cuts_where_interpret_could_not_remake_them() {
        let flat = |low: f64, high: f64| {
            let values = [low, high].repeat(20);
            let (.., histogram) = summarize(&values, &[1.0; 40]).range.unwrap();
            assert_eq!(histogram, [0.0, 40.0, 0.0], "{low} {high}");
        };
        flat(1.0, 1.0);
        flat(-0.0, 0.0);
        flat(1.0, 1.0f64.next_up());
        flat(1e-310, 2e-310);
        flat(0.0, f64::INFINITY);
        flat(f64::MIN, f64::MAX);
        let (low, high, histogram) = summarize(&[f64::NAN; 4], &[1.0; 4]).range.unwrap();
        assert!(low.is_nan() && high.is_nan());
        assert_eq!(histogram, [4.0, 0.0, 0.0]);
    }

    #[test]
    fn few_values_get_a_bin_each() {
        let cuts = quantile_cuts(&[3.0, 1.0, 2.0, 2.0, f64::NAN, 1.0], 10);
        assert_eq!(cuts, vec![1.5, 2.5]);
        assert_eq!(continuous_bin(&cuts, 1.0), 1);
        assert_eq!(continuous_bin(&cuts, 1.5), 2);
        assert_eq!(continuous_bin(&cuts, 3.0), 3);
        assert_eq!(continuous_bin(&cuts, f64::NAN), 0);
    }

    #[test]
    fn many_values_are_split_evenly() {
        let values: Vec<f64> = (0..1000).map(f64::from).collect();
        let cuts = quantile_cuts(&values, 10);
        assert_eq!(cuts.len(), 9);
        let mut counts = [0usize; 12];
        for &x in &values {
            counts[continuous_bin(&cuts, x)] += 1;
        }
        assert!(counts[1..11].iter().all(|&c| c == 100), "{counts:?}");
    }

    #[test]
    fn a_frequent_value_is_not_split() {
        let mut values = vec![5.0; 500];
        values.extend((0..500).map(f64::from));
        let cuts = quantile_cuts(&values, 8);
        assert!(cuts.windows(2).all(|w| w[0] < w[1]));
        let fives = continuous_bin(&cuts, 5.0);
        assert!(
            values
                .iter()
                .filter(|&&x| continuous_bin(&cuts, x) == fives)
                .count()
                >= 500
        );
    }

    #[test]
    fn cuts_separate_extreme_values() {
        for (lo, hi) in [
            (f64::NEG_INFINITY, 0.0),
            (0.0, f64::INFINITY),
            (f64::MAX, f64::INFINITY),
            (-f64::MAX, f64::MAX),
            (1.0, 1.0f64.next_up()),
        ] {
            let c = cut_between(lo, hi);
            assert!(lo < c && c <= hi, "{lo} {hi} -> {c}");
        }
    }

    #[test]
    fn nominal_categories_spell_like_interpret() {
        let values = [
            Value::Number(2.0),
            Value::Integer(10),
            Value::Missing,
            Value::Text("a"),
        ];
        let f = bin_feature(
            "x",
            &Column::Values(&values),
            &vec![1.0; values.len()],
            FeatureKind::Nominal,
            10,
            None,
            false,
        )
        .unwrap();
        assert!(matches!(&f.binning, Binning::Nominal(c) if c == &["10", "2", "a"]));
        let bins: Vec<usize> = (0..4).map(|r| f.bins.get(r)).collect();
        assert_eq!(bins, [2, 1, 0, 3]);
        assert_eq!(f.n_bins, 5);
    }

    #[test]
    fn categories_without_rows_share_a_bin_in_pairs() {
        let names: Vec<String> = (0..7).map(|i| format!("c{i}")).collect();
        let names: Vec<Value<'_>> = names.iter().map(|n| Value::Text(n)).collect();
        let pair = |codes: &[i32], keep_order: bool| {
            let column = Column::Codes {
                codes,
                categories: &names,
            };
            let weights = vec![1.0; codes.len()];
            let kind = FeatureKind::Nominal;
            let f = bin_feature("x", &column, &weights, kind, 10, Some(10), keep_order).unwrap();
            f.pair.map(|pair| {
                let PairBinning::Groups(groups) = pair.binning else {
                    panic!("nominal features have groups");
                };
                let bins: Vec<usize> = (0..codes.len()).map(|r| pair.bins.get(r)).collect();
                (groups, bins, pair.n_bins)
            })
        };
        // Each goes with the closest category that has rows, the first on ties.
        let grouped = (vec![1, 1, 1, 2, 2, 3, 3], vec![3, 0, 1, 2], 5);
        assert_eq!(pair(&[5, -1, 1, 3], true), Some(grouped));
        let one_bin = (vec![1; 7], vec![0, 0], 3);
        assert_eq!(pair(&[-1, -1], true), Some(one_bin), "no category has rows");
        assert_eq!(pair(&[0, 1, 2, 3, 4, 5, 6], true), None);
        assert_eq!(pair(&[5, -1, 1, 3], false), None, "not kept at all");
    }

    #[test]
    fn every_column_type_reads_the_same() {
        let nan = f64::NAN;
        let expected = [nan, 1.0, 2.5, 2.0];
        let values = [
            Value::Missing,
            Value::Integer(1),
            Value::Text("2.5"),
            Value::Number(2.0),
        ];
        let codes = [-1, 0, 1, 2];
        let integers = [7, 1, 2, 2];
        let missing = [true, false, false, false];
        let texts = [None, Some("1"), Some("2.5"), Some("2")];
        let same = |got: Vec<f64>, want: &[f64]| {
            assert_eq!(got.len(), want.len());
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(a, b)| a == b || a.is_nan() && b.is_nan())
            );
        };
        same(numbers("x", &Column::Values(&values)).unwrap(), &expected);
        same(numbers("x", &Column::Texts(&texts)).unwrap(), &expected);
        let table = [Value::Integer(1), Value::Text("2.5"), Value::Number(2.0)];
        let column = Column::Codes {
            codes: &codes,
            categories: &table,
        };
        same(numbers("x", &column).unwrap(), &expected);
        let past_the_end = Column::Codes {
            codes: &[3],
            categories: &table,
        };
        same(numbers("x", &past_the_end).unwrap(), &[nan]);
        let column = Column::Integers {
            values: &integers,
            missing: Some(&missing),
        };
        same(numbers("x", &column).unwrap(), &[nan, 1.0, 2.0, 2.0]);
        let (codes, names) = categories(&column, false);
        assert_eq!(
            (codes, names),
            (vec![u32::MAX, 0, 1, 1], vec!["1".into(), "2".into()])
        );
        let (codes, names) = categories(&Column::Numbers(&expected), false);
        assert_eq!(codes, vec![u32::MAX, 0, 1, 2]);
        assert_eq!(names, ["1", "2.5", "2"]);
        let bad = numbers("x", &Column::Values(&[Value::Text("red")])).unwrap_err();
        assert!(bad.to_string().contains("not a number"), "{bad}");
        assert!(numbers("x", &Column::Texts(&[Some("red")])).is_err());
    }
}
