use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use crate::error::{Error, Result, format_err};
use crate::json::{CategoryEntry, ClassLabel, JsonF64, RawFeature, RawFile, RawTerm};

/// One input value for one feature.
///
/// Values are binned the same way `interpret` bins them:
/// * `Missing` (or a NaN number) goes to the missing bin.
/// * For a continuous feature, a `Text` value is parsed as a float; if it
///   doesn't parse, it goes to the unknown bin.
/// * For a categorical feature, a `Number` is turned into its shortest string
///   form (`2.0` becomes `"2"`, `2.5` stays `"2.5"`) and looked up like text.
///   Categories the model never saw go to the unknown bin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value<'a> {
    Missing,
    Number(f64),
    Text(&'a str),
}

impl From<f64> for Value<'_> {
    fn from(v: f64) -> Self {
        Value::Number(v)
    }
}

impl From<i64> for Value<'_> {
    fn from(v: i64) -> Self {
        Value::Number(v as f64)
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureKind {
    Continuous,
    Nominal,
    Ordinal,
}

/// The link function that maps an additive score to a prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Link {
    Identity,
    Log,
    Logit,
    Mlogit,
}

impl Link {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "identity" => Link::Identity,
            "log" => Link::Log,
            "logit" => Link::Logit,
            "mlogit" => Link::Mlogit,
            other => return Err(Error::UnsupportedLink(other.to_string())),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Task {
    Classification { classes: Vec<ClassLabel> },
    Regression,
}

/// The result of [`Ebm::predict`].
#[derive(Debug, Clone, PartialEq)]
pub enum Prediction<'m> {
    Class(&'m ClassLabel),
    Value(f64),
}

/// A per-term breakdown of a row's score. `intercept + sum(contributions)`
/// equals [`Ebm::decision_function`].
#[derive(Debug, Clone, PartialEq)]
pub struct Explanation {
    pub intercept: Vec<f64>,
    /// `contributions[term][score]`: one entry per term, each holding
    /// `n_scores` values (1 for regression and binary classification).
    pub contributions: Vec<Vec<f64>>,
}

#[derive(Debug, Clone)]
enum Binning {
    Continuous {
        cuts: Vec<f64>,
    },
    Categorical {
        lookup: HashMap<String, usize>,
        n_bins: usize,
    },
}

impl Binning {
    fn n_bins(&self) -> usize {
        match self {
            // missing + (cuts + 1) intervals + unknown
            Binning::Continuous { cuts } => cuts.len() + 3,
            Binning::Categorical { n_bins, .. } => *n_bins,
        }
    }

    fn bin(&self, value: Value<'_>) -> usize {
        match self {
            Binning::Continuous { cuts } => {
                let x = match value {
                    Value::Missing => return 0,
                    Value::Number(x) => x,
                    Value::Text(s) => match parse_float(s) {
                        Some(x) => x,
                        None => return self.n_bins() - 1,
                    },
                };
                if x.is_nan() {
                    return 0;
                }
                // A value equal to a cut point belongs to the upper bin.
                cuts.partition_point(|&c| c <= x) + 1
            }
            Binning::Categorical { lookup, n_bins } => {
                let unknown = n_bins - 1;
                match value {
                    Value::Missing => 0,
                    Value::Text(s) => lookup.get(s).copied().unwrap_or(unknown),
                    Value::Number(x) if x.is_nan() => 0,
                    Value::Number(x) => {
                        let x = if x == 0.0 { 0.0 } else { x }; // "-0" -> "0"
                        lookup.get(&x.to_string()).copied().unwrap_or(unknown)
                    }
                }
            }
        }
    }
}

fn parse_float(s: &str) -> Option<f64> {
    let t = s.trim();
    t.parse::<f64>()
        .ok()
        .or_else(|| crate::json::special_float(&t.to_ascii_lowercase()))
}

#[derive(Debug, Clone)]
struct Feature {
    name: String,
    kind: FeatureKind,
    /// Binning levels: index 0 for single-feature terms, index 1 for pairs, ...
    /// A term with more features than levels uses the last level.
    levels: Vec<Binning>,
}

#[derive(Debug, Clone)]
struct Term {
    name: String,
    /// `(feature index, binning level, stride into scores)` per dimension.
    dims: Vec<(usize, usize, usize)>,
    /// Flattened row-major table; the class axis (if any) is innermost.
    scores: Vec<f64>,
}

/// An Explainable Boosting Machine loaded from `interpret`'s JSON export.
#[derive(Debug, Clone)]
pub struct Ebm {
    features: Vec<Feature>,
    terms: Vec<Term>,
    intercept: Vec<f64>,
    link: Link,
    task: Task,
}

impl Ebm {
    /// Load a model from the JSON written by `ebm.to_json(path)`.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        Self::from_reader(std::io::BufReader::new(file))
    }

    pub fn from_reader(mut reader: impl Read) -> Result<Self> {
        let mut s = String::new();
        reader.read_to_string(&mut s)?;
        Self::from_json_str(&s)
    }

    pub fn from_json_str(s: &str) -> Result<Self> {
        let raw: RawFile = serde_json::from_str(s)?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: RawFile) -> Result<Self> {
        if !raw.version.starts_with("1.") {
            return format_err(format!("unsupported JSON version '{}'", raw.version));
        }
        let ebm = raw.ebm;
        let [output] = <[_; 1]>::try_from(ebm.outputs)
            .map_err(|o| Error::Format(format!("expected 1 output, found {}", o.len())))?;
        let link = Link::parse(&output.link)?;
        let intercept: Vec<f64> = ebm.intercept.iter().map(|v| v.0).collect();
        let n_scores = intercept.len();

        let task = match output.task.as_str() {
            "classification" => {
                let classes = output
                    .classes
                    .ok_or_else(|| Error::Format("classification model has no classes".into()))?;
                let expected = if classes.len() <= 2 { 1 } else { classes.len() };
                if n_scores != expected {
                    return format_err(format!(
                        "{} classes but {n_scores} intercept values",
                        classes.len()
                    ));
                }
                if !matches!((link, n_scores), (Link::Logit, 1) | (Link::Mlogit, 2..)) {
                    return format_err(format!(
                        "link '{}' is not valid for a {}-class model",
                        output.link,
                        classes.len()
                    ));
                }
                Task::Classification { classes }
            }
            "regression" => {
                if n_scores != 1 || matches!(link, Link::Logit | Link::Mlogit) {
                    return format_err("invalid regression model");
                }
                Task::Regression
            }
            other => return format_err(format!("unsupported task '{other}'")),
        };

        let features = ebm
            .features
            .into_iter()
            .map(build_feature)
            .collect::<Result<Vec<_>>>()?;
        let by_name: HashMap<&str, usize> = features
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.as_str(), i))
            .collect();
        let terms = ebm
            .terms
            .into_iter()
            .map(|t| build_term(t, &features, &by_name, n_scores))
            .collect::<Result<Vec<_>>>()?;

        Ok(Ebm {
            features,
            terms,
            intercept,
            link,
            task,
        })
    }

    pub fn task(&self) -> &Task {
        &self.task
    }

    pub fn link(&self) -> Link {
        self.link
    }

    /// Number of raw scores per row: 1, or the number of classes for multiclass.
    pub fn n_scores(&self) -> usize {
        self.intercept.len()
    }

    pub fn intercept(&self) -> &[f64] {
        &self.intercept
    }

    pub fn n_features(&self) -> usize {
        self.features.len()
    }

    pub fn feature_names(&self) -> impl Iterator<Item = &str> {
        self.features.iter().map(|f| f.name.as_str())
    }

    pub fn feature_kind(&self, index: usize) -> Option<FeatureKind> {
        self.features.get(index).map(|f| f.kind)
    }

    pub fn feature_index(&self, name: &str) -> Option<usize> {
        self.features.iter().position(|f| f.name == name)
    }

    /// Term names in model order, e.g. `"age"` or `"age & income"`.
    pub fn term_names(&self) -> impl Iterator<Item = &str> {
        self.terms.iter().map(|t| t.name.as_str())
    }

    fn check_row(&self, row: &[Value<'_>]) -> Result<()> {
        if row.len() != self.features.len() {
            return Err(Error::RowLength {
                expected: self.features.len(),
                got: row.len(),
            });
        }
        Ok(())
    }

    /// Bin the row for every feature once per binning level it has.
    fn bins(&self, row: &[Value<'_>]) -> Vec<Vec<usize>> {
        self.features
            .iter()
            .zip(row)
            .map(|(f, &v)| f.levels.iter().map(|b| b.bin(v)).collect())
            .collect()
    }

    fn term_offset(term: &Term, bins: &[Vec<usize>]) -> usize {
        term.dims
            .iter()
            .map(|&(feature, level, stride)| bins[feature][level] * stride)
            .sum()
    }

    /// The additive score before the link function (`decision_function` in
    /// `interpret`). Has [`n_scores`](Self::n_scores) values.
    pub fn decision_function(&self, row: &[Value<'_>]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.n_scores()];
        self.decision_function_into(row, &mut out)?;
        Ok(out)
    }

    /// Like [`decision_function`](Self::decision_function), writing into `out`
    /// (which must hold [`n_scores`](Self::n_scores) values).
    pub fn decision_function_into(&self, row: &[Value<'_>], out: &mut [f64]) -> Result<()> {
        self.check_row(row)?;
        assert_eq!(
            out.len(),
            self.n_scores(),
            "output buffer has the wrong length"
        );
        out.copy_from_slice(&self.intercept);
        let bins = self.bins(row);
        let k = self.n_scores();
        for term in &self.terms {
            let base = Self::term_offset(term, &bins);
            for (o, s) in out.iter_mut().zip(&term.scores[base..base + k]) {
                *o += s;
            }
        }
        Ok(())
    }

    /// Each term's contribution to the score for this row.
    pub fn explain(&self, row: &[Value<'_>]) -> Result<Explanation> {
        self.check_row(row)?;
        let bins = self.bins(row);
        let k = self.n_scores();
        let contributions = self
            .terms
            .iter()
            .map(|term| {
                let base = Self::term_offset(term, &bins);
                term.scores[base..base + k].to_vec()
            })
            .collect();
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
        let scores = self.decision_function(row)?;
        Ok(match self.link {
            Link::Logit => {
                let p = sigmoid(scores[0]);
                vec![1.0 - p, p]
            }
            _ => softmax(&scores),
        })
    }

    /// The predicted class, or the predicted value for regression (after the
    /// inverse link, e.g. `exp(score)` for a log link).
    pub fn predict(&self, row: &[Value<'_>]) -> Result<Prediction<'_>> {
        match &self.task {
            Task::Classification { classes } => {
                let scores = self.decision_function(row)?;
                let best = if self.link == Link::Logit {
                    usize::from(scores[0] > 0.0)
                } else {
                    argmax(&scores)
                };
                Ok(Prediction::Class(&classes[best]))
            }
            Task::Regression => {
                let s = self.decision_function(row)?[0];
                Ok(Prediction::Value(match self.link {
                    Link::Log => s.exp(),
                    _ => s,
                }))
            }
        }
    }
}

fn build_feature(raw: RawFeature) -> Result<Feature> {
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
                if cuts
                    .windows(2)
                    .any(|w| w[0].partial_cmp(&w[1]) != Some(std::cmp::Ordering::Less))
                {
                    return format_err(format!("feature '{}': cuts are not increasing", raw.name));
                }
                Ok(Binning::Continuous { cuts })
            })
            .collect::<Result<_>>()?
    } else {
        let cats = raw
            .categories
            .ok_or_else(|| Error::Format(format!("feature '{}' has no categories", raw.name)))?;
        cats.into_iter()
            .map(|level| {
                let mut lookup = HashMap::new();
                for (i, entry) in level.iter().enumerate() {
                    let names = match entry {
                        CategoryEntry::One(s) => std::slice::from_ref(s),
                        CategoryEntry::Many(v) => v.as_slice(),
                    };
                    for name in names {
                        lookup.insert(name.clone(), i + 1);
                    }
                }
                // missing + categories + unknown
                Binning::Categorical {
                    lookup,
                    n_bins: level.len() + 2,
                }
            })
            .collect()
    };
    if levels.is_empty() {
        return format_err(format!("feature '{}' has no binning levels", raw.name));
    }
    Ok(Feature {
        name: raw.name,
        kind,
        levels,
    })
}

fn build_term(
    raw: RawTerm,
    features: &[Feature],
    by_name: &HashMap<&str, usize>,
    n_scores: usize,
) -> Result<Term> {
    let name = raw.term_features.join(" & ");
    let n_dims = raw.term_features.len();
    if n_dims == 0 {
        return format_err("term with no features");
    }

    let mut shape = Vec::with_capacity(n_dims + 1);
    let mut picked = Vec::with_capacity(n_dims);
    for fname in &raw.term_features {
        let &fi = by_name.get(fname.as_str()).ok_or_else(|| {
            Error::Format(format!("term '{name}' uses unknown feature '{fname}'"))
        })?;
        let levels = &features[fi].levels;
        let level = levels.len().min(n_dims) - 1;
        shape.push(levels[level].n_bins());
        picked.push((fi, level));
    }
    if n_scores > 1 {
        shape.push(n_scores);
    }

    let mut scores = Vec::with_capacity(shape.iter().product());
    flatten_scores(&raw.scores, &shape, &mut scores)
        .map_err(|e| Error::Format(format!("term '{name}': {e}")))?;

    // Row-major strides, with each step along the last feature axis moving
    // past the n_scores values of one cell.
    let mut dims = vec![(0, 0, 0); n_dims];
    let mut stride = n_scores;
    for d in (0..n_dims).rev() {
        dims[d] = (picked[d].0, picked[d].1, stride);
        stride *= shape[d];
    }
    Ok(Term { name, dims, scores })
}

fn flatten_scores(
    v: &serde_json::Value,
    shape: &[usize],
    out: &mut Vec<f64>,
) -> std::result::Result<(), String> {
    match shape.split_first() {
        None => {
            let x = match v {
                serde_json::Value::Number(n) => n.as_f64(),
                serde_json::Value::String(s) => crate::json::special_float(s),
                _ => None,
            };
            out.push(x.ok_or_else(|| format!("expected a score, found {v}"))?);
            Ok(())
        }
        Some((&n, rest)) => {
            let arr = v
                .as_array()
                .ok_or_else(|| "scores are nested too shallowly".to_string())?;
            if arr.len() != n {
                return Err(format!(
                    "expected {n} entries along an axis, found {}",
                    arr.len()
                ));
            }
            arr.iter().try_for_each(|x| flatten_scores(x, rest, out))
        }
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn softmax(xs: &[f64]) -> Vec<f64> {
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = xs.iter().map(|x| (x - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

fn argmax(xs: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if x > xs[best] {
            best = i;
        }
    }
    best
}
