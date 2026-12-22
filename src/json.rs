//! Raw serde mirror of the JSON written by `interpret`'s `EBMModel.to_json()`.
//!
//! Only the fields needed for inference are named here. The others (bagged
//! scores, standard deviations, histograms, ...) are skipped, or kept when the
//! caller asks for it: that is the type parameter of each struct.

use serde::de::{self, Deserialize, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde::ser::{Serialize, Serializer};
use std::fmt;
use std::marker::PhantomData;

use crate::kept::{Fields, Kept};

/// What to do with the fields of an object that scoring doesn't need.
pub(crate) trait Others: Default {
    fn read<'de, A: MapAccess<'de>>(&mut self, key: String, map: &mut A) -> Result<(), A::Error>;
}

/// Skip them.
#[derive(Debug, Default)]
pub(crate) struct Skipped;

impl Others for Skipped {
    fn read<'de, A: MapAccess<'de>>(&mut self, _: String, map: &mut A) -> Result<(), A::Error> {
        map.next_value::<IgnoredAny>().map(|_| ())
    }
}

impl Others for Fields {
    fn read<'de, A: MapAccess<'de>>(&mut self, key: String, map: &mut A) -> Result<(), A::Error> {
        let value = map.next_value()?;
        self.insert(key, value);
        Ok(())
    }
}

/// A struct read from a JSON object, with the fields it doesn't name in
/// `others`. (`#[serde(flatten)]` would do the same through a copy of every
/// field in memory.) A field is `required`, or `optional` with a default.
macro_rules! object {
    (@take $name:literal $value:ident required) => {
        $value.ok_or_else(|| de::Error::missing_field($name))?
    };
    (@take $name:literal $value:ident optional) => {
        $value.unwrap_or_default()
    };
    ($(#[$doc:meta])* $type:ident {
        $($(#[$field_doc:meta])* $field:ident: $t:ty = $name:literal $need:ident,)*
    }) => {
        $(#[$doc])*
        #[derive(Debug)]
        pub(crate) struct $type<O> {
            $($(#[$field_doc])* pub $field: $t,)*
            pub others: O,
        }

        impl<'de, O: Others> Deserialize<'de> for $type<O> {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct V<O>(PhantomData<O>);
                impl<'de, O: Others> Visitor<'de> for V<O> {
                    type Value = $type<O>;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("an object")
                    }
                    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<$type<O>, A::Error> {
                        $(let mut $field: Option<$t> = None;)*
                        let mut others = O::default();
                        while let Some(key) = map.next_key::<String>()? {
                            match key.as_str() {
                                $($name => {
                                    if $field.is_some() {
                                        return Err(de::Error::duplicate_field($name));
                                    }
                                    $field = Some(map.next_value()?);
                                })*
                                _ => others.read(key, &mut map)?,
                            }
                        }
                        Ok($type {
                            $($field: object!(@take $name $field $need),)*
                            others,
                        })
                    }
                }
                d.deserialize_map(V(PhantomData))
            }
        }
    };
}

object! {
    RawFile {
        version: String = "version" required,
        ebm: RawEbm<O> = "ebm" required,
    }
}

object! {
    RawEbm {
        outputs: Vec<RawOutput<O>> = "outputs" required,
        intercept: Vec<JsonF64> = "intercept" required,
        features: Vec<RawFeature<O>> = "features" required,
        terms: Vec<RawTerm<O>> = "terms" required,
    }
}

object! {
    RawOutput {
        task: String = "task" required,
        classes: Classes = "classes" optional,
        link: String = "link" required,
        link_param: Option<JsonF64> = "link_param" optional,
    }
}

object! {
    RawFeature {
        name: String = "name" required,
        kind: String = "type" required,
        /// One entry per binning level. Each level lists the categories in bin
        /// order (position `i` is bin `i + 1`); an entry that is itself a list
        /// means several categories share one bin.
        categories: Option<Vec<Vec<CategoryEntry>>> = "categories" optional,
        /// One list of cut points per binning level.
        cuts: Option<Vec<Vec<JsonF64>>> = "cuts" optional,
    }
}

object! {
    RawTerm {
        term_features: Vec<String> = "term_features" required,
        /// Nested arrays: one axis per feature, plus a trailing class axis for
        /// multiclass models.
        scores: Kept = "scores" required,
    }
}

/// The class labels of a classifier, if any.
#[derive(Debug, Default)]
pub(crate) struct Classes(pub Option<Vec<ClassLabel>>);

impl<'de> Deserialize<'de> for Classes {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        // Keep integer tokens distinct from float tokens even outside the i64 range.
        // Deserializing the untagged enum directly would round those tokens to f64.
        let labels = Option::<Vec<Box<serde_json::value::RawValue>>>::deserialize(d)?;
        let label = |label: Box<serde_json::value::RawValue>| {
            let text = label.get();
            if (text.as_bytes()[0].is_ascii_digit() || text.starts_with('-'))
                && !text.contains(['.', 'e', 'E'])
            {
                return text.parse().map(ClassLabel::Int).map_err(|_| {
                    de::Error::custom("integer class label is outside the int64 range")
                });
            }
            serde_json::from_str(text).map_err(de::Error::custom)
        };
        labels
            .map(|labels| labels.into_iter().map(label).collect())
            .transpose()
            .map(Classes)
    }
}

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
pub(crate) enum CategoryEntry {
    One(String),
    Many(Vec<String>),
}

/// A class label as stored by `interpret` (ints, strings, floats or bools).
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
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

impl Serialize for JsonF64 {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            x if x.is_finite() => s.serialize_f64(x),
            x if x.is_nan() => s.serialize_str("nan"),
            f64::INFINITY => s.serialize_str("+inf"),
            _ => s.serialize_str("-inf"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_floats_round_trip() {
        for (x, text) in [
            (f64::NAN, "\"nan\""),
            (f64::INFINITY, "\"+inf\""),
            (f64::NEG_INFINITY, "\"-inf\""),
            (-0.0, "-0.0"),
        ] {
            assert_eq!(serde_json::to_string(&JsonF64(x)).unwrap(), text);
            let JsonF64(back) = serde_json::from_str(text).unwrap();
            assert!(back.to_bits() == x.to_bits() || (x.is_nan() && back.is_nan()));
        }
    }
}
