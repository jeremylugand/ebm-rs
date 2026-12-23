use std::collections::HashMap;
use std::io::{self, Read};
use std::path::Path;

use serde::Deserialize;
use unicode_general_category::{GeneralCategory, get_general_category};

use crate::error::{Error, Result, format_err};
use crate::json::{
    CategoryEntry, ClassLabel, JsonF64, Others, RawFeature, RawFile, RawTerm, Skipped,
};
use crate::kept::Fields;
use crate::write::Extra;

/// One input value for one feature.
///
/// Values are binned the same way `interpret` bins them:
/// * `Missing` (or a NaN number) goes to the missing bin.
/// * For a continuous feature, a `Text` value is parsed as a float; if it
///   doesn't parse, it goes to the unknown bin. An `Integer` is converted to
///   the nearest float.
/// * For a categorical feature, a `Number` is looked up by the text
///   `interpret` would turn it into (`2.0` becomes `"2"`, `1e16` becomes
///   `"1e+16"`), and an `Integer` by its exact digits (`10000000000000000`).
///   Use `Integer` for integer data such as IDs and codes: integers of 10^16
///   and more are spelled differently as floats, and would miss their category.
///   Categories the model never saw go to the unknown bin.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Value<'a> {
    /// A missing value (`None`, `NaN`, null).
    Missing,
    /// A floating-point number.
    Number(f64),
    /// An integer, kept exact (wide enough for any `i64` or `u64`).
    Integer(i128),
    /// A string.
    Text(&'a str),
}

impl From<f64> for Value<'_> {
    fn from(v: f64) -> Self {
        Value::Number(v)
    }
}

macro_rules! integer_values {
    ($($t:ty),*) => {$(
        impl From<$t> for Value<'_> {
            fn from(v: $t) -> Self {
                Value::Integer(v.into())
            }
        }
    )*};
}
integer_values!(i8, i16, i32, i64, i128, u8, u16, u32, u64);

impl<'a> From<&'a str> for Value<'a> {
    fn from(v: &'a str) -> Self {
        Value::Text(v)
    }
}

impl<'a, T: Into<Value<'a>>> From<Option<T>> for Value<'a> {
    fn from(v: Option<T>) -> Self {
        v.map_or(Value::Missing, Into::into)
    }
}

/// How a feature is binned, as set when the model was trained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureKind {
    /// Numeric, binned by cut points.
    Continuous,
    /// Unordered categories.
    Nominal,
    /// Ordered categories.
    Ordinal,
}

/// The link function that maps an additive score to a prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Link {
    /// Regression; the prediction is the score.
    Identity,
    /// Regression with a log link (for example Poisson); the prediction is `exp(score)`.
    Log,
    /// Single-class classification; the probability is one for scores of negative infinity.
    Monoclassification,
    /// Binary classification; the probability is `sigmoid(score)`.
    Logit,
    /// Multiclass classification; the probabilities are `softmax(scores)`.
    Mlogit,
}

impl Link {
    /// The link's name in `interpret`'s JSON (`"logit"`, `"identity"`, ...).
    pub fn name(self) -> &'static str {
        match self {
            Link::Identity => "identity",
            Link::Log => "log",
            Link::Monoclassification => "monoclassification",
            Link::Logit => "logit",
            Link::Mlogit => "mlogit",
        }
    }

    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "identity" => Link::Identity,
            "log" => Link::Log,
            "monoclassification" => Link::Monoclassification,
            "logit" => Link::Logit,
            "mlogit" => Link::Mlogit,
            other => return Err(Error::UnsupportedLink(other.to_string())),
        })
    }
}

/// What the model predicts.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Task {
    /// Classification over these classes, in the model's order.
    Classification {
        /// The class labels, in the order of `predict_proba`'s columns.
        classes: Vec<ClassLabel>,
    },
    /// Regression.
    Regression,
}

/// The result of [`Ebm::predict`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Prediction<'m> {
    /// The most likely class, for a classifier.
    Class(&'m ClassLabel),
    /// The predicted value, for a regressor.
    Value(f64),
}

/// A per-term breakdown of a row's score, from [`Ebm::explain`]: the
/// intercept plus every term's contribution equals
/// [`Ebm::decision_function`].
///
/// Each term contributes [`Ebm::n_scores`] values (1 for regression and
/// binary classification, one per class for multiclass).
#[derive(Debug, Clone, PartialEq)]
pub struct Explanation {
    intercept: Vec<f64>,
    /// Term-major: term `t` holds `contributions[t * n_scores..(t + 1) * n_scores]`.
    contributions: Vec<f64>,
}

impl Explanation {
    /// The model's intercept: one value per score.
    pub fn intercept(&self) -> &[f64] {
        &self.intercept
    }

    /// Number of scores per term (and in the intercept).
    pub fn n_scores(&self) -> usize {
        self.intercept.len()
    }

    /// Number of terms.
    pub fn n_terms(&self) -> usize {
        self.contributions.len() / self.n_scores()
    }

    /// The contribution of term `index`: [`n_scores`](Self::n_scores) values.
    pub fn term(&self, index: usize) -> Option<&[f64]> {
        let k = self.n_scores();
        self.contributions.get(index * k..(index + 1) * k)
    }

    /// Every term's contribution, in model order, as in
    /// [`Ebm::term_names`].
    pub fn terms(&self) -> std::slice::ChunksExact<'_, f64> {
        self.contributions.chunks_exact(self.n_scores())
    }

    /// Every contribution in one slice, term by term (`n_terms * n_scores`
    /// values): the layout of one row of [`Ebm::explain_batch`].
    pub fn contributions(&self) -> &[f64] {
        &self.contributions
    }
}

/// The maps categories are looked up in, once per value scored. foldhash is
/// several times faster than the default SipHash here (measured on 2M lookups:
/// text 19 → 8 ms, integers 15 → 3 ms, floats 13 → 2.5 ms). SipHash's
/// resistance to collision attacks isn't needed: the keys come from the model
/// file, and the data being scored only looks keys up.
pub(crate) type FastMap<K, V> = HashMap<K, V, foldhash::fast::FixedState>;

#[derive(Debug, Clone)]
pub(crate) enum Binning {
    Continuous {
        cuts: Cuts,
    },
    Categorical {
        lookup: FastMap<String, usize>,
        /// Categories spelled the way interpret writes a float, keyed by that
        /// float's bits, so numeric input needs no string formatting.
        numeric: FastMap<u64, usize>,
        /// Categories spelled the way interpret writes an integer (its exact
        /// digits), keyed by that integer.
        integers: FastMap<i128, usize>,
        /// The category labels of each bin, in bin order: `categories[i]`
        /// holds the labels of bin `i + 1`, as listed in the model file.
        /// Boxed: only read for display and writing, so `Binning`, which
        /// the scoring loops walk, stays about as small as before.
        categories: Box<[Vec<String>]>,
        n_bins: usize,
    },
}

impl Binning {
    pub(crate) fn n_bins(&self) -> usize {
        match self {
            // missing + (cuts + 1) intervals + unknown
            Binning::Continuous { cuts } => cuts.len() + 3,
            Binning::Categorical { n_bins, .. } => *n_bins,
        }
    }

    /// A hash of what decides a value's bin, the number of bins aside: the
    /// same for two binnings that put every value in the same bin, and, but
    /// for a chance in 2^64, only for them.
    pub(crate) fn fingerprint(&self) -> u64 {
        use std::hash::BuildHasher;
        let state = foldhash::quality::FixedState::default();
        match self {
            // -0.0 and 0.0 cut at the same place.
            Binning::Continuous { cuts } => cuts
                .as_slice()
                .iter()
                .fold(0, |hash, &cut| state.hash_one((hash, number_key(cut)))),
            // The numeric maps come from the same names. A sum: the names of
            // one bin may be listed in any order.
            Binning::Categorical { lookup, .. } => lookup
                .iter()
                .fold(1, |sum: u64, entry| sum.wrapping_add(state.hash_one(entry))),
        }
    }

    pub(crate) fn bin(&self, value: Value<'_>) -> usize {
        match self {
            Binning::Continuous { cuts } => {
                let x = match value {
                    Value::Missing => return 0,
                    Value::Number(x) => x,
                    Value::Integer(n) => n as f64,
                    Value::Text(s) => match parse_float(s) {
                        Some(x) => x,
                        None => return self.n_bins() - 1,
                    },
                };
                Self::bin_continuous(cuts, x)
            }
            Binning::Categorical {
                lookup,
                numeric,
                integers,
                n_bins,
                ..
            } => {
                let unknown = n_bins - 1;
                match value {
                    Value::Missing => 0,
                    Value::Text(s) => categorical_text_bin(lookup, s, unknown),
                    Value::Number(x) if x.is_nan() => 0,
                    Value::Number(x) => numeric.get(&number_key(x)).copied().unwrap_or(unknown),
                    Value::Integer(n) => integers.get(&n).copied().unwrap_or(unknown),
                }
            }
        }
    }

    /// Continuous binning of a number (NaN -> missing bin).
    #[inline(always)]
    pub(crate) fn bin_continuous(cuts: &Cuts, x: f64) -> usize {
        if x.is_nan() {
            0
        } else {
            // A value equal to a cut point belongs to the upper bin.
            cuts.count_le(x) + 1
        }
    }
}

/// Sorted cut points plus a uniform grid over `[first cut, last cut]` that
/// narrows the search for a value to the few cuts in its grid bucket.
///
/// The search is exact, with no tolerance involved. `bucket` is monotonic
/// in `x`, so every cut in an earlier bucket is below `x` and every cut in a
/// later bucket is above it; only the cuts in `x`'s own bucket are compared.
#[derive(Debug, Clone)]
pub(crate) struct Cuts {
    cuts: Vec<f64>,
    lo: f64,
    hi: f64,
    scale: f64,
    /// `grid[b]` = number of cuts in buckets before `b`; `len = buckets + 1`.
    grid: Vec<u32>,
}

impl Cuts {
    /// Buckets per cut: more means fewer cuts to scan per lookup. Cuts are
    /// quantiles, so they bunch up where the data is dense; 8 per cut keeps
    /// those buckets small (measured: 2 → 4 → 8 cut a 30-feature batch from
    /// 10.7 → 8.8 → 7.7 ms).
    const BUCKETS_PER_CUT: usize = 8;
    /// Grid size cap (32 KB per feature) so wide models stay small.
    const MAX_BUCKETS: usize = 8192;
    /// Buckets holding more cuts than this are binary-searched instead.
    const MAX_SCAN: u32 = 8;

    fn new(cuts: Vec<f64>) -> Self {
        let n = cuts.len();
        let (lo, hi) = match (cuts.first(), cuts.last()) {
            (Some(&lo), Some(&hi)) => (lo, hi),
            _ => (0.0, 0.0),
        };
        let mut this = Cuts {
            cuts,
            lo,
            hi,
            scale: 0.0,
            grid: Vec::new(),
        };
        let span = hi - lo;
        if n >= 2 && span.is_finite() && span > 0.0 {
            let buckets = (n * Self::BUCKETS_PER_CUT).min(Self::MAX_BUCKETS);
            this.scale = buckets as f64 / span;
            let mut counts = vec![0u32; buckets];
            for &c in &this.cuts {
                counts[this.bucket(c, buckets)] += 1;
            }
            this.grid.reserve(buckets + 1);
            this.grid.push(0);
            let mut total = 0;
            for c in counts {
                total += c;
                this.grid.push(total);
            }
        }
        this
    }

    /// Grid bucket for `lo <= x`, clamped to the last bucket. Only affects
    /// speed: the grid is built with the same function, so any monotonic
    /// bucketing gives the same counts.
    #[inline(always)]
    fn bucket(&self, x: f64, buckets: usize) -> usize {
        // `as usize` saturates, and the clamp keeps it monotonic.
        (((x - self.lo) * self.scale) as usize).min(buckets - 1)
    }

    pub(crate) fn len(&self) -> usize {
        self.cuts.len()
    }

    pub(crate) fn as_slice(&self) -> &[f64] {
        &self.cuts
    }

    /// Number of cuts `<= x`, for `x` that is not NaN.
    #[inline(always)]
    pub(crate) fn count_le(&self, x: f64) -> usize {
        if self.grid.is_empty() {
            return self.cuts.partition_point(|&c| c <= x);
        }
        if x < self.lo {
            return 0;
        }
        if x >= self.hi {
            return self.cuts.len();
        }
        let b = self.bucket(x, self.grid.len() - 1);
        let (start, end) = (self.grid[b], self.grid[b + 1]);
        let window = &self.cuts[start as usize..end as usize];
        let within = if Self::scan_linearly(window) {
            window.iter().filter(|&&c| c <= x).count()
        } else {
            window.partition_point(|&c| c <= x)
        };
        start as usize + within
    }

    /// Whether to scan a bucket's cuts one by one rather than binary-search
    /// them. Only affects speed: both give the same count.
    #[inline(always)]
    fn scan_linearly(window: &[f64]) -> bool {
        window.len() <= Self::MAX_SCAN as usize
    }
}

#[inline]
pub(crate) fn categorical_text_bin(
    lookup: &FastMap<String, usize>,
    text: &str,
    unknown: usize,
) -> usize {
    lookup
        .get(text)
        .or_else(|| {
            // NumPy strips trailing NUL padding when reading text categories.
            if text.ends_with('\0') {
                lookup.get(text.trim_end_matches('\0'))
            } else {
                None
            }
        })
        .copied()
        .unwrap_or(unknown)
}

/// Key for looking a number up among numeric categories; `-0.0` matches "0".
#[inline]
pub(crate) fn number_key(x: f64) -> u64 {
    if x == 0.0 { 0 } else { x.to_bits() }
}

/// A float as interpret turns it into a category name: Python's `str(x)`
/// (shortest round-trip digits; scientific notation below 1e-4 and from 1e16),
/// with `-0.0` written as `0` and a trailing `.0` removed, so `2.0` gives "2",
/// `1e16` gives "1e+16" and `inf` gives "inf".
pub(crate) fn interpret_float_str(x: f64) -> String {
    if x == f64::INFINITY {
        return "inf".into();
    }
    if x == f64::NEG_INFINITY {
        return "-inf".into();
    }
    let x = x + 0.0; // -0.0 -> 0.0
    let shortest = format!("{x:e}");
    let (mantissa, _) = shortest.split_once('e').expect("LowerExp has an exponent");
    let precision = mantissa.bytes().filter(u8::is_ascii_digit).count() - 1;
    // Shortest formatting can choose the upper decimal on ties. Python rounds
    // these ties to even, as Rust's formatter does with an explicit precision.
    let sci = format!("{x:.precision$e}");
    let (mantissa, exp) = sci.split_once('e').expect("LowerExp has an exponent");
    let exp: i32 = exp.parse().expect("LowerExp exponent is an integer");
    if (-4..16).contains(&exp) {
        let decimals = (precision as i32 - exp).max(0) as usize;
        let fixed = format!("{x:.decimals$}");
        if fixed.contains('.') {
            fixed.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            fixed
        }
    } else {
        let sign = if exp >= 16 { '+' } else { '-' };
        format!("{mantissa}e{sign}{:02}", exp.abs())
    }
}

pub(crate) fn parse_float(s: &str) -> Option<f64> {
    let t = s.trim_end_matches('\0').trim();
    if let Ok(value) = t.parse::<f64>() {
        return Some(value);
    }
    if t.is_ascii() && !t.contains('_') {
        return None;
    }

    let mut normalized = String::with_capacity(t.len());
    let mut chars = t.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '_' {
            if !normalized.as_bytes().last().is_some_and(u8::is_ascii_digit)
                || chars.peek().copied().and_then(decimal_digit).is_none()
            {
                return None;
            }
        } else {
            normalized.push(decimal_digit(c).unwrap_or(c));
        }
    }
    normalized.parse().ok()
}

fn decimal_digit(c: char) -> Option<char> {
    if c.is_ascii() {
        return c.is_ascii_digit().then_some(c);
    }
    // Unicode decimal digits occur in consecutive sets of ten. Adjacent sets
    // (such as mathematical styles) can be treated as one run modulo ten.
    let codepoint = u32::from(c);
    let start = (0..=codepoint)
        .rev()
        .take_while(|&code| {
            char::from_u32(code)
                .is_some_and(|c| get_general_category(c) == GeneralCategory::DecimalNumber)
        })
        .last()?;
    char::from_u32(u32::from(b'0') + (codepoint - start) % 10)
}

#[derive(Debug, Clone)]
pub(crate) struct Feature {
    pub(crate) name: String,
    pub(crate) kind: FeatureKind,
    /// Binning levels: index 0 for single-feature terms, index 1 for pairs, ...
    /// A term with more features than levels uses the last level.
    pub(crate) levels: Vec<Binning>,
}

/// How the values of a slot are binned; the default when no term reads it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SlotLayout {
    pub(crate) n_bins: usize,
    /// [`Binning::fingerprint`]: bins of other cuts mean other values.
    pub(crate) fingerprint: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct Term {
    pub(crate) name: String,
    /// `(bin slot, stride into scores)` per dimension. See [`Ebm::slots`].
    pub(crate) dims: Vec<(usize, usize)>,
    /// Flattened row-major table; the class axis (if any) is innermost.
    pub(crate) scores: Vec<f64>,
}

/// What a term's table describes, kept apart from [`Term`] so the scoring
/// loops, which walk the terms for every row, don't load it.
#[derive(Debug, Clone)]
pub(crate) struct TermMeta {
    /// Feature index of each axis.
    pub(crate) features: Vec<usize>,
    /// Binning level of each axis's feature.
    pub(crate) levels: Vec<usize>,
    /// Bins per axis, plus the class axis when `n_scores > 1`.
    pub(crate) shape: Vec<usize>,
}

/// Rows with at most this many bin slots are binned into a stack buffer.
const STACK_SLOTS: usize = 256;

/// Pass `fill`'s `n` bin indexes to `f`, in the smallest stack buffer that
/// holds them (zeroing the buffer is a good part of a small model's time per
/// row: 80 → 63 ns for a 5-feature model with 32 entries instead of 256),
/// or on the heap past [`STACK_SLOTS`]. Only affects speed.
#[inline(always)]
fn with_row_buffer<T>(
    n: usize,
    fill: impl FnOnce(&mut [usize]),
    f: impl FnOnce(&[usize]) -> T,
) -> T {
    #[inline(always)]
    fn on_stack<const N: usize, T>(
        n: usize,
        fill: impl FnOnce(&mut [usize]),
        f: impl FnOnce(&[usize]) -> T,
    ) -> T {
        let mut buf = [0usize; N];
        fill(&mut buf[..n]);
        f(&buf[..n])
    }
    if n <= 32 {
        on_stack::<32, T>(n, fill, f)
    } else if n <= 64 {
        on_stack::<64, T>(n, fill, f)
    } else if n <= STACK_SLOTS {
        on_stack::<STACK_SLOTS, T>(n, fill, f)
    } else {
        let mut buf = vec![0usize; n];
        fill(&mut buf);
        f(&buf)
    }
}

/// An Explainable Boosting Machine loaded from `interpret`'s JSON export.
#[derive(Debug, Clone)]
pub struct Ebm {
    pub(crate) features: Vec<Feature>,
    /// One slot per (feature index, binning level): the unit a row is binned
    /// into. Slots are numbered feature by feature, level by level.
    pub(crate) slots: Vec<(usize, usize)>,
    /// The slots some term reads; only these need binning.
    pub(crate) used_slots: Vec<usize>,
    /// Per feature: whether some term reads it.
    pub(crate) used_features: Vec<bool>,
    /// Per slot: what [`Binned`](crate::Binned) data must agree on.
    pub(crate) binned_layout: Vec<SlotLayout>,
    pub(crate) terms: Vec<Term>,
    /// One entry per term.
    pub(crate) term_meta: Vec<TermMeta>,
    pub(crate) intercept: Vec<f64>,
    pub(crate) link: Link,
    pub(crate) task: Task,
    /// The model file's format version, written back as is.
    pub(crate) version: String,
    /// The output's `link_param`, written back as is.
    pub(crate) link_param: Option<f64>,
    /// Terms changed through [`Ebm::term_scores_mut`] since loading.
    pub(crate) edited_terms: Vec<bool>,
    /// Whether the intercept was changed through [`Ebm::intercept_mut`].
    pub(crate) intercept_edited: bool,
    /// Fields scoring doesn't need, kept only with
    /// [`LoadOptions::keep_all_fields`].
    pub(crate) extra: Option<Box<Extra<Fields>>>,
}

/// Input up to this size is read whole before it is parsed, which is faster.
/// More is parsed as it is read: the text of a large model takes more memory
/// than the model.
const READ_WHOLE: u64 = 16 << 20;

/// How to load a model. The default reads only what scoring needs.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct LoadOptions {
    /// Also keep every field that scoring doesn't need (standard deviations,
    /// bagged scores, histograms, bin weights, ...), so that
    /// [`TermRef::standard_deviations`](crate::TermRef::standard_deviations)
    /// is available and writing the model preserves them. Costs memory (the
    /// bagged scores alone are one more score table per bag) and load time;
    /// off by default.
    pub keep_all_fields: bool,
}

impl LoadOptions {
    /// The default options: keep only what scoring needs.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`keep_all_fields`](Self::keep_all_fields).
    pub fn keep_all_fields(mut self, keep: bool) -> Self {
        self.keep_all_fields = keep;
        self
    }
}

impl Ebm {
    /// Load a model from the JSON written by `ebm.to_json(path)`.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_path_with(path, &LoadOptions::new())
    }

    /// Load a model from a reader yielding the JSON written by `ebm.to_json()`.
    pub fn from_reader(reader: impl Read) -> Result<Self> {
        Self::from_reader_with(reader, &LoadOptions::new())
    }

    /// Load a model from a string holding the JSON written by `ebm.to_json()`.
    pub fn from_json_str(s: &str) -> Result<Self> {
        Self::from_json_str_with(s, &LoadOptions::new())
    }

    /// Like [`from_path`](Self::from_path), with [`LoadOptions`].
    pub fn from_path_with(path: impl AsRef<Path>, options: &LoadOptions) -> Result<Self> {
        Self::from_reader_with(std::fs::File::open(path)?, options)
    }

    /// Like [`from_reader`](Self::from_reader), with [`LoadOptions`].
    pub fn from_reader_with(mut reader: impl Read, options: &LoadOptions) -> Result<Self> {
        let mut start = Vec::new();
        let read = reader.by_ref().take(READ_WHOLE).read_to_end(&mut start)?;
        if (read as u64) < READ_WHOLE {
            let text = String::from_utf8(start)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.utf8_error()))?;
            return Self::from_json_str_with(&text, options);
        }
        // `BufReader` outside: reading byte by byte is several times slower
        // through `chain`.
        let text = io::BufReader::with_capacity(1 << 16, start.as_slice().chain(reader));
        let json = &mut serde_json::Deserializer::from_reader(text);
        let model = Self::read(json, options).and_then(|model| {
            json.end()?;
            Ok(model)
        });
        model.map_err(|e| match e {
            Error::Json(e) if e.is_io() => Error::Io(e.into()),
            e => e,
        })
    }

    /// Like [`from_json_str`](Self::from_json_str), with [`LoadOptions`].
    pub fn from_json_str_with(s: &str, options: &LoadOptions) -> Result<Self> {
        let json = &mut serde_json::Deserializer::from_str(s);
        let model = Self::read(json, options)?;
        json.end()?;
        Ok(model)
    }

    fn read<'de, R: serde_json::de::Read<'de>>(
        json: &mut serde_json::Deserializer<R>,
        options: &LoadOptions,
    ) -> Result<Self> {
        if options.keep_all_fields {
            Self::from_raw_keeping_all(RawFile::deserialize(json)?)
        } else {
            let (model, _) = Self::from_raw(RawFile::<Skipped>::deserialize(json)?)?;
            Ok(model)
        }
    }

    /// The model of a file read (or built) with every field.
    pub(crate) fn from_raw_keeping_all(raw: RawFile<Fields>) -> Result<Self> {
        let (mut model, extra) = Self::from_raw(raw)?;
        model.extra = Some(Box::new(extra));
        Ok(model)
    }

    /// The model, and the fields scoring doesn't need.
    fn from_raw<O: Others>(raw: RawFile<O>) -> Result<(Self, Extra<O>)> {
        if !raw.version.starts_with("1.") {
            return format_err(format!("unsupported JSON version '{}'", raw.version));
        }
        let ebm = raw.ebm;
        let [output] = <[_; 1]>::try_from(ebm.outputs)
            .map_err(|o| Error::Format(format!("expected 1 output, found {}", o.len())))?;
        let link = Link::parse(&output.link)?;
        let link_param = output.link_param.map(|JsonF64(x)| x);
        let intercept: Vec<f64> = ebm.intercept.iter().map(|v| v.0).collect();
        let n_scores = intercept.len();

        let task = match output.task.as_str() {
            "classification" => {
                let classes = output
                    .classes
                    .0
                    .ok_or_else(|| Error::Format("classification model has no classes".into()))?;
                let expected = match link {
                    Link::Logit if classes.len() == 2 => 1,
                    Link::Logit => {
                        return format_err(format!(
                            "logit requires exactly 2 classes, found {}",
                            classes.len()
                        ));
                    }
                    Link::Monoclassification if classes.len() == 1 => 1,
                    Link::Mlogit if classes.len() >= 2 => classes.len(),
                    _ => {
                        return format_err(format!(
                            "link '{}' is not valid for a {}-class model",
                            output.link,
                            classes.len()
                        ));
                    }
                };
                if n_scores != expected {
                    return format_err(format!(
                        "{} classes but {n_scores} intercept values",
                        classes.len()
                    ));
                }
                Task::Classification { classes }
            }
            "regression" => {
                if n_scores != 1 || !matches!(link, Link::Identity | Link::Log) {
                    return format_err("invalid regression model");
                }
                Task::Regression
            }
            other => return format_err(format!("unsupported task '{other}'")),
        };

        let (features, feature_extras): (Vec<_>, Vec<_>) = ebm
            .features
            .into_iter()
            .map(build_feature)
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let mut by_name = HashMap::with_capacity(features.len());
        for (i, f) in features.iter().enumerate() {
            if by_name.insert(f.name.as_str(), i).is_some() {
                return format_err(format!("duplicate feature name '{}'", f.name));
            }
        }
        let mut slots = Vec::new();
        let mut first_slot = Vec::with_capacity(features.len());
        for (fi, f) in features.iter().enumerate() {
            first_slot.push(slots.len());
            slots.extend((0..f.levels.len()).map(|level| (fi, level)));
        }
        let n_terms = ebm.terms.len();
        let mut terms = Vec::with_capacity(n_terms);
        let mut term_meta = Vec::with_capacity(n_terms);
        let mut term_extras = Vec::with_capacity(n_terms);
        for raw in ebm.terms {
            let (term, meta, extra) = build_term(raw, &features, &first_slot, &by_name, n_scores)?;
            terms.push(term);
            term_meta.push(meta);
            term_extras.push(extra);
        }

        let mut used = vec![false; slots.len()];
        for term in &terms {
            for &(slot, _) in &term.dims {
                used[slot] = true;
            }
        }
        let used_slots: Vec<usize> = (0..slots.len()).filter(|&s| used[s]).collect();
        let mut used_features = vec![false; features.len()];
        let mut binned_layout = vec![SlotLayout::default(); slots.len()];
        for &s in &used_slots {
            let (fi, level) = slots[s];
            used_features[fi] = true;
            let binning: &Binning = &features[fi].levels[level];
            binned_layout[s] = SlotLayout {
                n_bins: binning.n_bins(),
                fingerprint: binning.fingerprint(),
            };
        }
        let edited_terms = vec![false; terms.len()];

        let extra = Extra {
            file: raw.others,
            ebm: ebm.others,
            output: output.others,
            features: feature_extras,
            terms: term_extras,
        };
        let model = Ebm {
            features,
            slots,
            used_slots,
            used_features,
            binned_layout,
            terms,
            term_meta,
            intercept,
            link,
            task,
            version: raw.version,
            link_param,
            edited_terms,
            intercept_edited: false,
            extra: None,
        };
        Ok((model, extra))
    }

    /// Whether the model is a classifier (and its classes) or a regressor.
    pub fn task(&self) -> &Task {
        &self.task
    }

    /// The link function that turns scores into predictions.
    pub fn link(&self) -> Link {
        self.link
    }

    /// Number of raw scores per row: 1, or the number of classes for multiclass.
    pub fn n_scores(&self) -> usize {
        self.intercept.len()
    }

    /// The intercept: one value per score.
    pub fn intercept(&self) -> &[f64] {
        &self.intercept
    }

    /// Number of features each row must have.
    pub fn n_features(&self) -> usize {
        self.features.len()
    }

    /// Feature names, in the order rows and batches must use.
    pub fn feature_names(&self) -> impl Iterator<Item = &str> {
        self.features.iter().map(|f| f.name.as_str())
    }

    /// How feature `index` is binned, or `None` if there is no such feature.
    pub fn feature_kind(&self, index: usize) -> Option<FeatureKind> {
        self.features.get(index).map(|f| f.kind)
    }

    /// Position of the feature called `name`, if any.
    pub fn feature_index(&self, name: &str) -> Option<usize> {
        self.features.iter().position(|f| f.name == name)
    }

    /// Term names in model order, e.g. `"age"` or `"age & income"`.
    pub fn term_names(&self) -> impl Iterator<Item = &str> {
        self.terms.iter().map(|t| t.name.as_str())
    }

    pub(crate) fn check_row(&self, row: &[Value<'_>]) -> Result<()> {
        if row.len() != self.features.len() {
            return Err(Error::RowLength {
                expected: self.features.len(),
                got: row.len(),
            });
        }
        Ok(())
    }

    /// Bin the row into every slot and pass the bin indexes to `f`, using a
    /// stack buffer for typical models so scoring a row doesn't allocate.
    pub(crate) fn with_bins<T>(&self, row: &[Value<'_>], f: impl FnOnce(&[usize]) -> T) -> T {
        let fill = |bins: &mut [usize]| {
            for &slot in &self.used_slots {
                let (fi, level) = self.slots[slot];
                bins[slot] = self.features[fi].levels[level].bin(row[fi]);
            }
        };
        with_row_buffer(self.slots.len(), fill, f)
    }

    pub(crate) fn term_offset(term: &Term, bins: &[usize]) -> usize {
        term.dims
            .iter()
            .map(|&(slot, stride)| bins[slot] * stride)
            .sum()
    }

    /// The additive score before the link function (`decision_function` in
    /// `interpret`). Has [`n_scores`](Self::n_scores) values.
    pub fn decision_function(&self, row: &[Value<'_>]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.n_scores()];
        self.decision_function_into(row, &mut out)?;
        Ok(out)
    }

    /// Like [`decision_function`](Self::decision_function), writing into `out`.
    ///
    /// Fails with [`Error::OutputLength`] if `out` doesn't hold exactly
    /// [`n_scores`](Self::n_scores) values, leaving it unchanged.
    pub fn decision_function_into(&self, row: &[Value<'_>], out: &mut [f64]) -> Result<()> {
        self.check_row(row)?;
        if out.len() != self.n_scores() {
            return Err(Error::OutputLength {
                expected: self.n_scores(),
                got: out.len(),
            });
        }
        out.copy_from_slice(&self.intercept);
        let k = self.n_scores();
        self.with_bins(row, |bins| {
            for term in &self.terms {
                let base = Self::term_offset(term, bins);
                for (o, s) in out.iter_mut().zip(&term.scores[base..base + k]) {
                    *o += s;
                }
            }
        });
        Ok(())
    }

    /// Each term's contribution to the score for this row.
    pub fn explain(&self, row: &[Value<'_>]) -> Result<Explanation> {
        self.check_row(row)?;
        let k = self.n_scores();
        let contributions = self.with_bins(row, |bins| {
            let mut out = Vec::with_capacity(self.terms.len() * k);
            for term in &self.terms {
                let base = Self::term_offset(term, bins);
                out.extend_from_slice(&term.scores[base..base + k]);
            }
            out
        });
        Ok(Explanation {
            intercept: self.intercept.clone(),
            contributions,
        })
    }

    /// Class probabilities, in the order of the model's classes.
    pub fn predict_proba(&self, row: &[Value<'_>]) -> Result<Vec<f64>> {
        if !matches!(self.task, Task::Classification { .. }) {
            return Err(Error::NotClassifier);
        }
        let mut scores = self.decision_function(row)?;
        Ok(match self.link {
            Link::Monoclassification => vec![monoclass_probability(scores[0])?],
            Link::Logit => {
                let p = sigmoid(scores[0]);
                vec![1.0 - p, p]
            }
            _ => {
                softmax_in_place(&mut scores);
                scores
            }
        })
    }

    /// The predicted class, or the predicted value for regression (after the
    /// inverse link, e.g. `exp(score)` for a log link).
    pub fn predict(&self, row: &[Value<'_>]) -> Result<Prediction<'_>> {
        let scores = self.decision_function(row)?;
        Ok(self.prediction_from_scores(&scores))
    }

    pub(crate) fn prediction_from_scores(&self, scores: &[f64]) -> Prediction<'_> {
        match &self.task {
            Task::Classification { classes } => {
                let best = if self.link == Link::Logit {
                    usize::from(scores[0] > 0.0)
                } else {
                    argmax(scores)
                };
                Prediction::Class(&classes[best])
            }
            Task::Regression => Prediction::Value(match self.link {
                Link::Log => interpret_exp(scores[0]),
                _ => scores[0],
            }),
        }
    }
}

fn build_feature<O>(raw: RawFeature<O>) -> Result<(Feature, O)> {
    let kind = match raw.kind.as_str() {
        "continuous" => FeatureKind::Continuous,
        "nominal" => FeatureKind::Nominal,
        "ordinal" => FeatureKind::Ordinal,
        other => {
            return format_err(format!(
                "feature '{}': unsupported type '{other}'",
                raw.name
            ));
        }
    };
    let levels: Vec<Binning> = if kind == FeatureKind::Continuous {
        let cuts = raw
            .cuts
            .ok_or_else(|| Error::Format(format!("feature '{}' has no cuts", raw.name)))?;
        cuts.into_iter()
            .map(|level| {
                let cuts: Vec<f64> = level.into_iter().map(|JsonF64(c)| c).collect();
                if cuts.iter().any(|c| c.is_nan())
                    || cuts
                        .windows(2)
                        .any(|w| w[0].partial_cmp(&w[1]) != Some(std::cmp::Ordering::Less))
                {
                    return format_err(format!("feature '{}': cuts are not increasing", raw.name));
                }
                Ok(Binning::Continuous {
                    cuts: Cuts::new(cuts),
                })
            })
            .collect::<Result<_>>()?
    } else {
        let cats = raw
            .categories
            .ok_or_else(|| Error::Format(format!("feature '{}' has no categories", raw.name)))?;
        cats.into_iter()
            .map(|level| {
                let mut lookup = FastMap::default();
                for (i, entry) in level.iter().enumerate() {
                    let names = match entry {
                        CategoryEntry::One(s) => std::slice::from_ref(s),
                        CategoryEntry::Many(v) => v.as_slice(),
                    };
                    for name in names {
                        if lookup
                            .insert(name.clone(), i + 1)
                            .is_some_and(|bin| bin != i + 1)
                        {
                            return format_err(format!(
                                "feature '{}': category '{name}' is in multiple bins",
                                raw.name
                            ));
                        }
                    }
                }
                // A number matches the category spelled the way interpret
                // writes it (see `interpret_float_str`).
                let numeric = lookup
                    .iter()
                    .filter_map(|(name, &bin)| {
                        let x: f64 = name.parse().ok()?;
                        (!x.is_nan() && interpret_float_str(x) == *name)
                            .then(|| (number_key(x), bin))
                    })
                    .collect();
                // An integer matches the category spelled as its exact digits.
                let integers = lookup
                    .iter()
                    .filter_map(|(name, &bin)| {
                        let n: i128 = name.parse().ok()?;
                        (n.to_string() == *name).then_some((n, bin))
                    })
                    .collect();
                // missing + categories + unknown
                let categories = level
                    .into_iter()
                    .map(|entry| match entry {
                        CategoryEntry::One(s) => vec![s],
                        CategoryEntry::Many(v) => v,
                    })
                    .collect::<Box<[_]>>();
                Ok(Binning::Categorical {
                    lookup,
                    numeric,
                    integers,
                    n_bins: categories.len() + 2,
                    categories,
                })
            })
            .collect::<Result<_>>()?
    };
    if levels.is_empty() {
        return format_err(format!("feature '{}' has no binning levels", raw.name));
    }
    let feature = Feature {
        name: raw.name,
        kind,
        levels,
    };
    Ok((feature, raw.others))
}

fn build_term<O>(
    raw: RawTerm<O>,
    features: &[Feature],
    first_slot: &[usize],
    by_name: &HashMap<&str, usize>,
    n_scores: usize,
) -> Result<(Term, TermMeta, O)> {
    let name = raw.term_features.join(" & ");
    let n_dims = raw.term_features.len();
    if n_dims == 0 {
        return format_err("term with no features");
    }

    let mut shape = Vec::with_capacity(n_dims + 1);
    let mut picked = Vec::with_capacity(n_dims);
    let mut term_features = Vec::with_capacity(n_dims);
    let mut term_levels = Vec::with_capacity(n_dims);
    for fname in &raw.term_features {
        let &fi = by_name.get(fname.as_str()).ok_or_else(|| {
            Error::Format(format!("term '{name}' uses unknown feature '{fname}'"))
        })?;
        let levels = &features[fi].levels;
        let level = levels.len().min(n_dims) - 1;
        shape.push(levels[level].n_bins());
        picked.push(first_slot[fi] + level);
        term_features.push(fi);
        term_levels.push(level);
    }
    if n_scores > 1 {
        shape.push(n_scores);
    }

    // Row-major strides, with each step along the last feature axis moving
    // past the n_scores values of one cell.
    let mut dims = vec![(0, 0); n_dims];
    let mut stride = n_scores;
    for d in (0..n_dims).rev() {
        dims[d] = (picked[d], stride);
        stride = stride.checked_mul(shape[d]).ok_or_else(|| {
            Error::Format(format!("term '{name}': score dimensions are too large"))
        })?;
    }
    let scores = raw
        .scores
        .into_table(&shape)
        .map_err(|e| Error::Format(format!("term '{name}': {e}")))?;
    let term = Term { name, dims, scores };
    let meta = TermMeta {
        features: term_features,
        levels: term_levels,
        shape,
    };
    Ok((term, meta, raw.others))
}

pub(crate) fn sigmoid(x: f64) -> f64 {
    let e = interpret_exp(-x.abs());
    if x.is_sign_negative() {
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + e)
    }
}

/// InterpretML's CPU float64 `SafeExp` flushes underflows and saturates
/// overflows beyond the exactly representable thresholds in `Exp64`.
fn interpret_exp(x: f64) -> f64 {
    const LIMIT: f64 = 708.25;
    if x < -LIMIT {
        0.0
    } else if x > LIMIT {
        f64::INFINITY
    } else {
        x.exp()
    }
}

pub(crate) fn monoclass_probability(score: f64) -> Result<f64> {
    if score == f64::NEG_INFINITY {
        Ok(1.0)
    } else if score.is_nan() {
        Ok(f64::NAN)
    } else {
        format_err("monoclassification scores must be negative infinity or NaN")
    }
}

pub(crate) fn softmax_in_place(xs: &mut [f64]) {
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max.is_infinite() {
        if xs.iter().any(|x| x.is_nan()) {
            xs.fill(f64::NAN);
        } else {
            let probability = 1.0 / xs.iter().filter(|&&x| x == max).count() as f64;
            for x in xs {
                *x = if *x == max { probability } else { 0.0 };
            }
        }
        return;
    }
    let mut sum = 0.0;
    for x in xs.iter_mut() {
        *x = interpret_exp(*x - max);
        sum += *x;
    }
    for x in xs.iter_mut() {
        *x /= sum;
    }
}

fn argmax(xs: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if x.is_nan() {
            return i;
        }
        if x > xs[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    /// Expected strings from numpy: `(np.array(v) + 0.0).astype(str)`, with a
    /// trailing ".0" stripped, as interpret does.
    #[test]
    fn floats_spelled_like_interpret() {
        let cases: &[(f64, &str)] = &[
            (2.0, "2"),
            (-2.0, "-2"),
            (1.5, "1.5"),
            (0.0, "0"),
            (-0.0, "0"),
            (0.1 + 0.2, "0.30000000000000004"),
            (123456789012.0, "123456789012"),
            (1e15, "1000000000000000"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (-2.5e300, "-2.5e+300"),
            (0.0001, "0.0001"),
            (0.00012, "0.00012"),
            (1e-5, "1e-05"),
            (1.25e-7, "1.25e-07"),
            (5e-324, "5e-324"),
            (f64::MAX, "1.7976931348623157e+308"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ];
        for &(x, want) in cases {
            assert_eq!(super::interpret_float_str(x), want, "{x:e}");
        }
    }

    use super::{Cuts, Link, decimal_digit, interpret_exp};

    #[test]
    fn link_names_round_trip() {
        for link in [
            Link::Identity,
            Link::Log,
            Link::Monoclassification,
            Link::Logit,
            Link::Mlogit,
        ] {
            assert_eq!(Link::parse(link.name()).unwrap(), link);
        }
    }

    #[test]
    fn exp_uses_interpretml_cutoffs_exclusively() {
        let lower = -708.25_f64;
        let upper = 708.25_f64;
        assert_eq!(interpret_exp(lower.next_down()), 0.0);
        assert_eq!(interpret_exp(upper.next_up()), f64::INFINITY);
        for score in [lower, lower.next_up(), 0.0, upper.next_down(), upper] {
            assert_eq!(interpret_exp(score), score.exp());
        }
        assert!(interpret_exp(f64::NAN).is_nan());
    }

    #[test]
    fn decimal_digits_include_adjacent_unicode_digit_sets() {
        for (c, expected) in [('0', '0'), ('9', '9'), ('٠', '0'), ('𝟢', '0'), ('𝟡', '9')] {
            assert_eq!(decimal_digit(c), Some(expected), "{c}");
        }
        for c in ['x', '²', 'Ⅳ'] {
            assert_eq!(decimal_digit(c), None, "{c}");
        }
    }

    /// Small deterministic generator, so the test needs no dependencies.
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

    fn check(cuts: Vec<f64>, probes: &[f64]) {
        let index = Cuts::new(cuts.clone());
        for &x in probes {
            let want = cuts.partition_point(|&c| c <= x);
            assert_eq!(index.count_le(x), want, "x = {x:e}, cuts = {cuts:?}");
        }
    }

    /// Every cut, its neighbouring floats, and random values in and around the range.
    fn probes(cuts: &[f64], rng: &mut Lcg) -> Vec<f64> {
        let mut p = vec![
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::MIN,
            0.0,
            -0.0,
        ];
        for &c in cuts {
            p.extend([c, c.next_down(), c.next_up()]);
        }
        if let (Some(&lo), Some(&hi)) = (cuts.first(), cuts.last()) {
            let span = (hi - lo).max(1.0);
            p.extend((0..2000).map(|_| lo - span + 3.0 * span * rng.next()));
        }
        p
    }

    #[test]
    fn grid_lookup_matches_binary_search() {
        let mut rng = Lcg(42);
        let mut cases: Vec<Vec<f64>> = vec![
            vec![],
            vec![1.5],
            vec![0.5, 1.5, 2.5, 3.5],
            // Clustered cuts: many land in one bucket (binary-search path).
            (0..200)
                .map(|i| 1.0 + i as f64 * 1e-12)
                .chain([5.0, 1e6])
                .collect(),
            // Huge and tiny magnitudes.
            vec![-1e300, -1.0, 1e-300, 1.0, 1e300],
            // Spans that overflow to infinity fall back to a plain search.
            vec![-f64::MAX, 0.0, f64::MAX],
        ];
        for _ in 0..50 {
            let n = 1 + (rng.next() * 600.0) as usize;
            let scale = 10f64.powf(rng.next() * 8.0 - 4.0);
            let mut c: Vec<f64> = (0..n).map(|_| (rng.next() - 0.3) * scale).collect();
            c.sort_by(f64::total_cmp);
            c.dedup();
            cases.push(c);
        }
        for cuts in cases {
            let p = probes(&cuts, &mut rng);
            check(cuts, &p);
        }
    }
}
