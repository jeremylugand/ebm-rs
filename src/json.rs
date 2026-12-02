//! Raw serde mirror of the JSON written by `interpret`'s `EBMModel.to_json()`.
//!
//! Only the fields needed for inference are read; everything else (bagged
//! scores, standard deviations, histograms, ...) is ignored here, and read
//! by `write::Extra` only when the caller asks to keep it.

use serde::Deserialize;
use serde::de::{self, Deserializer, Visitor};
use std::fmt;

#[derive(Debug, Deserialize)]
pub(crate) struct RawFile {
    pub version: String,
    pub ebm: RawEbm,
}

#[derive(Debug, Deserialize)]
pub(crate) struct RawEbm {
    pub outputs: Vec<RawOutput>,
    pub intercept: Vec<JsonF64>,
    pub features: Vec<RawFeature>,
    pub terms: Vec<RawTerm>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct RawOutput {
    pub task: String,
    #[serde(default, deserialize_with = "deserialize_classes")]
    pub classes: Option<Vec<ClassLabel>>,
    pub link: String,
    #[serde(default)]
    pub link_param: Option<JsonF64>,
}

fn deserialize_classes<'de, D>(d: D) -> Result<Option<Vec<ClassLabel>>, D::Error>
where
    D: Deserializer<'de>,
{
    // Keep integer tokens distinct from float tokens even outside the i64 range.
    // Deserializing the untagged enum directly would round those tokens to f64.
    let labels = Option::<Vec<&serde_json::value::RawValue>>::deserialize(d)?;
    labels
        .map(|labels| {
            labels
                .into_iter()
                .map(|label| {
                    let text = label.get();
                    if (text.as_bytes()[0].is_ascii_digit() || text.starts_with('-'))
                        && !text.contains(['.', 'e', 'E'])
                    {
                        return text.parse().map(ClassLabel::Int).map_err(|_| {
                            de::Error::custom("integer class label is outside the int64 range")
                        });
                    }
                    serde_json::from_str(text).map_err(de::Error::custom)
                })
                .collect()
        })
        .transpose()
}

#[derive(Debug, Deserialize)]
pub(crate) struct RawFeature {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    /// One entry per binning level. Each level lists the categories in bin
    /// order (position `i` is bin `i + 1`); an entry that is itself a list means
    /// several categories share one bin.
    #[serde(default)]
    pub categories: Option<Vec<Vec<CategoryEntry>>>,
    /// One list of cut points per binning level.
    #[serde(default)]
    pub cuts: Option<Vec<Vec<JsonF64>>>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum CategoryEntry {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
pub(crate) struct RawTerm {
    pub term_features: Vec<String>,
    /// Nested arrays: one axis per feature, plus a trailing class axis for
    /// multiclass models.
    pub scores: serde_json::Value,
}

/// A class label as stored by `interpret` (ints, strings, floats or bools).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum ClassLabel {
    /// A boolean label.
    Bool(bool),
    /// An integer label.
    Int(i64),
    /// A floating-point label.
    Float(f64),
    /// A string label.
    Str(String),
}

impl fmt::Display for ClassLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ClassLabel::Bool(b) => write!(f, "{b}"),
            ClassLabel::Int(i) => write!(f, "{i}"),
            ClassLabel::Float(x) => write!(f, "{x}"),
            ClassLabel::Str(s) => f.write_str(s),
        }
    }
}

/// A float that may be written as a JSON number or as one of the strings
/// `"nan"`, `"+inf"`, `"-inf"` (JSON has no literals for those).
#[derive(Debug, Clone, Copy)]
pub(crate) struct JsonF64(pub f64);

pub(crate) fn special_float(s: &str) -> Option<f64> {
    match s {
        "nan" => Some(f64::NAN),
        "+inf" | "inf" => Some(f64::INFINITY),
        "-inf" => Some(f64::NEG_INFINITY),
        _ => None,
    }
}

impl<'de> Deserialize<'de> for JsonF64 {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl Visitor<'_> for V {
            type Value = JsonF64;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a number or one of \"nan\", \"+inf\", \"-inf\"")
            }
            fn visit_f64<E>(self, v: f64) -> Result<JsonF64, E> {
                Ok(JsonF64(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<JsonF64, E> {
                Ok(JsonF64(v as f64))
            }
            fn visit_u64<E>(self, v: u64) -> Result<JsonF64, E> {
                Ok(JsonF64(v as f64))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<JsonF64, E> {
                special_float(v)
                    .map(JsonF64)
                    .ok_or_else(|| E::custom(format!("unexpected float string '{v}'")))
            }
        }
        d.deserialize_any(V)
    }
}
