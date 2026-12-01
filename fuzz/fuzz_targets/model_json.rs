//! Structure-aware fuzzing of the model loader.
//!
//! `load_json` mutates raw bytes, so most of its inputs are not JSON, or not
//! shaped like a model, and stop at the parser. This target builds model files
//! field by field, as `interpret`'s `to_json` writes them, and breaks them on
//! purpose: wrong score shapes and depths, huge dimensions, unknown links,
//! tasks, feature types and names, duplicate or empty names, NaN and unsorted
//! cuts, odd class labels, wrong value types, missing and extra fields, and
//! finally arbitrary values swapped in anywhere in the tree.
//!
//! Every file must either load or fail with an error (never panic, never
//! allocate without bound), and a model that loads must score every kind of
//! value consistently.

#![no_main]

use arbitrary::Arbitrary;
use ebm_fuzz::{check_loaded_model, json_float};
use libfuzzer_sys::fuzz_target;
use serde_json::{Map, Value as Json, json};

/// Cap on the number of score cells actually written, so inputs stay fast.
const MAX_CELLS: usize = 4096;

#[derive(Debug, Arbitrary)]
enum Version {
    V1,
    V1Minor,
    V2,
    Empty,
    Number,
}

#[derive(Debug, Arbitrary)]
enum Task {
    Classification,
    Regression,
    Other,
}

#[derive(Debug, Arbitrary)]
enum Link {
    Logit,
    Mlogit,
    Identity,
    Log,
    Monoclassification,
    Probit,
    Empty,
}

#[derive(Debug, Arbitrary)]
enum Label {
    Int(i64),
    BigInt(u64),
    Float(f64),
    Bool(bool),
    Str(u8),
    Null,
}

#[derive(Debug, Arbitrary)]
enum Classes {
    Absent,
    Empty,
    Labels(Vec<Label>),
    /// `n` distinct integer labels: the usual case.
    Range(u8),
    NotAList,
}

#[derive(Debug, Arbitrary)]
struct Output {
    task: Task,
    link: Link,
    classes: Classes,
}

#[derive(Debug, Arbitrary)]
enum Float {
    Value(f64),
    Small(i8),
    Nan,
    Inf,
    NegInf,
    BadText,
    Null,
}

#[derive(Debug, Arbitrary)]
enum Name {
    /// `f{i}`: unique.
    Own,
    /// The name of another feature (a duplicate when it exists).
    Other(u8),
    Empty,
}

#[derive(Debug, Arbitrary)]
enum Kind {
    Continuous,
    Nominal,
    Ordinal,
    Other,
}

#[derive(Debug, Arbitrary)]
enum Category {
    One(u8),
    Many(Vec<u8>),
    Number,
}

#[derive(Debug, Arbitrary)]
struct Feature {
    name: Name,
    kind: Kind,
    /// Cut points per binning level; `None` leaves the field out.
    cuts: Option<Vec<Vec<Float>>>,
    /// Categories per binning level; `None` leaves the field out.
    categories: Option<Vec<Vec<Category>>>,
}

#[derive(Debug, Arbitrary)]
enum FeatureRef {
    /// A feature by index (modulo the feature count).
    Index(u8),
    /// The same feature many times: claims a huge number of score cells.
    Repeat(u8, u8),
    Unknown,
}

#[derive(Debug, Arbitrary)]
enum Shape {
    /// The shape the loader expects for these features and output.
    Expected,
    /// One axis one bin longer or shorter.
    OffByOne(u8, bool),
    /// The class axis added or dropped.
    ClassAxis,
    /// One axis too many or too few.
    Depth(bool),
    EmptyList,
    Scalar,
    Text,
    Object,
}

#[derive(Debug, Arbitrary)]
struct Term {
    features: Vec<FeatureRef>,
    shape: Shape,
}

#[derive(Debug, Arbitrary)]
enum Leaf {
    Null,
    Bool(bool),
    Int(i64),
    Float(Float),
    Text(u8),
    EmptyList,
    EmptyObject,
    Remove,
}

#[derive(Debug, Arbitrary)]
struct Input {
    version: Version,
    outputs: Vec<Output>,
    intercept: Vec<Float>,
    features: Vec<Feature>,
    terms: Vec<Term>,
    /// Source of score values, cycled through.
    scores: Vec<Float>,
    /// Unknown fields added to the model object.
    extra_fields: u8,
    /// Arbitrary values swapped in at arbitrary nodes of the finished tree.
    replacements: Vec<(u16, Leaf)>,
}

const TEXTS: [&str; 8] = ["", "a", "b", "1", "1.0", "nan", "+inf", "x y"];

fn float(f: &Float) -> Json {
    match f {
        Float::Value(x) => json_float(*x),
        Float::Small(i) => json!(*i as f64 / 8.0),
        Float::Nan => json!("nan"),
        Float::Inf => json!("+inf"),
        Float::NegInf => json!("-inf"),
        Float::BadText => json!("infinity?"),
        Float::Null => Json::Null,
    }
}

fn leaf(l: &Leaf) -> Option<Json> {
    Some(match l {
        Leaf::Null => Json::Null,
        Leaf::Bool(b) => json!(b),
        Leaf::Int(i) => json!(i),
        Leaf::Float(f) => float(f),
        Leaf::Text(i) => json!(TEXTS[*i as usize % TEXTS.len()]),
        Leaf::EmptyList => json!([]),
        Leaf::EmptyObject => json!({}),
        Leaf::Remove => return None,
    })
}

/// Nested scores of the given shape, drawn from `src`; `None` if too large.
fn nested(shape: &[usize], src: &mut impl Iterator<Item = Json>) -> Option<Json> {
    let cells = shape
        .iter()
        .try_fold(1usize, |acc, &n| acc.checked_mul(n))?;
    (cells <= MAX_CELLS).then(|| build(shape, src))
}

fn build(shape: &[usize], src: &mut impl Iterator<Item = Json>) -> Json {
    match shape.split_first() {
        None => src.next().unwrap_or(json!(0.0)),
        Some((&n, rest)) => Json::Array((0..n).map(|_| build(rest, src)).collect()),
    }
}

/// Every node of the tree, as JSON pointers, in a fixed order.
fn pointers(v: &Json, at: String, out: &mut Vec<String>) {
    match v {
        Json::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                pointers(item, format!("{at}/{i}"), out);
            }
        }
        Json::Object(fields) => {
            for (k, item) in fields {
                let key = k.replace('~', "~0").replace('/', "~1");
                pointers(item, format!("{at}/{key}"), out);
            }
        }
        _ => {}
    }
    out.push(at);
}

fn replace(root: &mut Json, pointer: &str, with: Option<Json>) {
    if pointer.is_empty() {
        if let Some(w) = with {
            *root = w;
        }
        return;
    }
    let (parent, last) = pointer.rsplit_once('/').unwrap();
    let Some(parent) = root.pointer_mut(parent) else {
        return;
    };
    let key = last.replace("~1", "/").replace("~0", "~");
    match (parent, with) {
        (Json::Object(m), Some(w)) => {
            m.insert(key, w);
        }
        (Json::Object(m), None) => {
            m.remove(&key);
        }
        (Json::Array(a), with) => {
            let Ok(i) = key.parse::<usize>() else { return };
            if i < a.len() {
                match with {
                    Some(w) => a[i] = w,
                    None => {
                        a.remove(i);
                    }
                }
            }
        }
        _ => {}
    }
}

fuzz_target!(|input: Input| {
    let version = match input.version {
        Version::V1 => json!("1.0"),
        Version::V1Minor => json!("1.7"),
        Version::V2 => json!("2.0"),
        Version::Empty => json!(""),
        Version::Number => json!(1.0),
    };

    // Outputs, and the number of scores per bin the first one implies.
    let mut k = 1;
    let mut outputs = Vec::new();
    for (i, o) in input.outputs.iter().take(3).enumerate() {
        let mut out = Map::new();
        out.insert(
            "task".into(),
            json!(match o.task {
                Task::Classification => "classification",
                Task::Regression => "regression",
                Task::Other => "ranking",
            }),
        );
        out.insert(
            "link".into(),
            json!(match o.link {
                Link::Logit => "logit",
                Link::Mlogit => "mlogit",
                Link::Identity => "identity",
                Link::Log => "log",
                Link::Monoclassification => "monoclassification",
                Link::Probit => "probit",
                Link::Empty => "",
            }),
        );
        let classes = match &o.classes {
            Classes::Absent => None,
            Classes::Empty => Some(json!([])),
            Classes::NotAList => Some(json!("0,1")),
            Classes::Range(n) => Some(json!((0..(*n % 6) as i64).collect::<Vec<_>>())),
            Classes::Labels(labels) => Some(Json::Array(
                labels
                    .iter()
                    .take(6)
                    .map(|l| match l {
                        Label::Int(i) => json!(i),
                        Label::BigInt(u) => json!(u),
                        Label::Float(x) => json_float(*x),
                        Label::Bool(b) => json!(b),
                        Label::Str(i) => json!(TEXTS[*i as usize % TEXTS.len()]),
                        Label::Null => Json::Null,
                    })
                    .collect(),
            )),
        };
        if let (0, Some(Json::Array(c)), Link::Mlogit) = (i, &classes, &o.link) {
            k = c.len().max(1);
        }
        if let Some(c) = classes {
            out.insert("classes".into(), c);
        }
        outputs.push(Json::Object(out));
    }

    // Features, and the bins per binning level each one implies.
    let n = input.features.len().min(6);
    let mut features = Vec::new();
    let mut names = Vec::new();
    let mut bins: Vec<Vec<usize>> = Vec::new();
    for (i, f) in input.features.iter().take(n).enumerate() {
        let name = match f.name {
            Name::Own => format!("f{i}"),
            Name::Other(j) => format!("f{}", j as usize % n),
            Name::Empty => String::new(),
        };
        let kind = match f.kind {
            Kind::Continuous => "continuous",
            Kind::Nominal => "nominal",
            Kind::Ordinal => "ordinal",
            Kind::Other => "interval",
        };
        let mut feature = Map::new();
        feature.insert("name".into(), json!(name));
        feature.insert("type".into(), json!(kind));
        let mut levels = Vec::new();
        if let Some(cuts) = &f.cuts {
            let c: Vec<Json> = cuts
                .iter()
                .take(3)
                .map(|level| Json::Array(level.iter().take(70).map(float).collect()))
                .collect();
            if kind == "continuous" {
                levels = cuts.iter().take(3).map(|l| l.len().min(70) + 3).collect();
            }
            feature.insert("cuts".into(), Json::Array(c));
        }
        if let Some(categories) = &f.categories {
            let c: Vec<Json> = categories
                .iter()
                .take(3)
                .map(|level| {
                    Json::Array(
                        level
                            .iter()
                            .take(16)
                            .map(|e| match e {
                                Category::One(t) => json!(TEXTS[*t as usize % TEXTS.len()]),
                                Category::Many(ts) => Json::Array(
                                    ts.iter()
                                        .take(4)
                                        .map(|t| json!(TEXTS[*t as usize % TEXTS.len()]))
                                        .collect(),
                                ),
                                Category::Number => json!(3),
                            })
                            .collect(),
                    )
                })
                .collect();
            if kind != "continuous" {
                levels = categories
                    .iter()
                    .take(3)
                    .map(|l| l.len().min(16) + 2)
                    .collect();
            }
            feature.insert("categories".into(), Json::Array(c));
        }
        names.push(name);
        bins.push(levels);
        features.push(Json::Object(feature));
    }

    // Terms.
    let mut src = input.scores.iter().map(float).cycle();
    let mut terms = Vec::new();
    for t in input.terms.iter().take(8) {
        // Up to 64 features per term: enough to claim more cells than memory holds.
        let refs: Vec<Option<usize>> = t
            .features
            .iter()
            .take(8)
            .flat_map(|r| match r {
                FeatureRef::Index(j) if n > 0 => vec![Some(*j as usize % n)],
                FeatureRef::Repeat(j, times) if n > 0 => {
                    vec![Some(*j as usize % n); *times as usize % 48]
                }
                _ => vec![None],
            })
            .take(64)
            .collect();
        let term_features: Vec<Json> = refs
            .iter()
            .map(|r| r.map_or(json!("no such feature"), |j| json!(names[j])))
            .collect();
        let mut shape: Vec<usize> = refs
            .iter()
            .map(|r| {
                r.and_then(|j| {
                    let levels = &bins[j];
                    levels
                        .get(levels.len().min(refs.len()).saturating_sub(1))
                        .copied()
                })
                .unwrap_or(3)
            })
            .collect();
        if k > 1 {
            shape.push(k);
        }
        let scores = match t.shape {
            Shape::Expected => nested(&shape, &mut src),
            Shape::OffByOne(axis, longer) => {
                if !shape.is_empty() {
                    let a = axis as usize % shape.len();
                    shape[a] = if longer {
                        shape[a] + 1
                    } else {
                        shape[a].saturating_sub(1)
                    };
                }
                nested(&shape, &mut src)
            }
            Shape::ClassAxis => {
                if k > 1 {
                    shape.pop();
                } else {
                    shape.push(2);
                }
                nested(&shape, &mut src)
            }
            Shape::Depth(deeper) => {
                if deeper {
                    shape.push(1);
                } else {
                    shape.pop();
                }
                nested(&shape, &mut src)
            }
            Shape::EmptyList => Some(json!([])),
            Shape::Scalar => Some(json!(0.5)),
            Shape::Text => Some(json!("0.5")),
            Shape::Object => Some(json!({})),
        }
        // Shapes too large to write still go in, with no scores: the loader must
        // reject them without trying to allocate the claimed size.
        .unwrap_or(json!([]));
        terms.push(json!({"term_features": term_features, "scores": scores}));
    }

    let mut ebm = Map::new();
    ebm.insert("outputs".into(), Json::Array(outputs));
    ebm.insert(
        "intercept".into(),
        Json::Array(input.intercept.iter().take(8).map(float).collect()),
    );
    ebm.insert("features".into(), Json::Array(features));
    ebm.insert("terms".into(), Json::Array(terms));
    for i in 0..input.extra_fields % 3 {
        ebm.insert(format!("unknown_{i}"), json!([1, "x", null]));
    }
    let mut root = json!({"version": version, "ebm": ebm});

    for (at, with) in input.replacements.iter().take(4) {
        let mut all = Vec::new();
        pointers(&root, String::new(), &mut all);
        let pointer = all[*at as usize % all.len()].clone();
        replace(&mut root, &pointer, leaf(with));
    }

    if let Ok(m) = ebm::Ebm::from_json_str(&root.to_string()) {
        check_loaded_model(&m);
    }
});
