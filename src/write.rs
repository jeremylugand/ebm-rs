//! Writing a model back to `interpret`'s JSON format, and the optional
//! fields kept for that with [`LoadOptions::keep_all_fields`].
//!
//! The JSON is rebuilt from the model, like `interpret`'s `to_json()`, so a
//! model loaded with the default options costs nothing extra. Floats are
//! written in their shortest exact form, so loading the written file gives
//! bit-identical scores.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Map, Value as Json, json};

use crate::error::{Error, Result};
use crate::json::ClassLabel;
use crate::model::{Binning, Ebm, FeatureKind, Task, flatten_scores};

/// Fields of the model file that scoring doesn't need, kept so that writing
/// the model preserves them.
#[derive(Debug, Clone)]
pub(crate) struct Extra {
    file: Map<String, Json>,
    ebm: Map<String, Json>,
    output: Map<String, Json>,
    features: Vec<Map<String, Json>>,
    terms: Vec<Map<String, Json>>,
    /// Parsed `standard_deviations` of each term, when present and well formed.
    std_devs: Vec<Option<Vec<f64>>>,
    /// Parsed `bin_weights` of each term, when present and well formed.
    bin_weights: Vec<Option<Vec<f64>>>,
}

impl Extra {
    /// Read the extra fields of the file `s` that `model` was loaded from.
    pub(crate) fn read(s: &str, model: &Ebm) -> Result<Self> {
        let doc: Json = serde_json::from_str(s)?;
        Ok(Self::from_doc(doc, model))
    }

    /// The extra fields of the parsed file. Fields are moved out of `doc`,
    /// not copied: a large model's file holds over 100 MB of bagged
    /// scores, and copying them made loading 20% slower.
    fn from_doc(mut doc: Json, model: &Ebm) -> Self {
        /// Remove the keys the model itself writes, keeping the rest.
        fn take_others(v: Json, known: &[&str]) -> Map<String, Json> {
            let mut map = match v {
                Json::Object(map) => map,
                _ => Map::new(),
            };
            for k in known {
                map.remove(*k);
            }
            map
        }
        fn take_list(v: &mut Json, key: &str) -> Vec<Json> {
            match v.get_mut(key).map(Json::take) {
                Some(Json::Array(a)) => a,
                _ => Vec::new(),
            }
        }
        let mut ebm = doc.get_mut("ebm").map(Json::take).unwrap_or_default();
        let features: Vec<_> = take_list(&mut ebm, "features")
            .into_iter()
            .map(|f| take_others(f, &["name", "type", "cuts", "categories"]))
            .collect();
        let terms: Vec<_> = take_list(&mut ebm, "terms")
            .into_iter()
            .map(|t| take_others(t, &["term_features", "scores"]))
            .collect();
        // A table of `key` with this shape in each term, when well formed.
        let tables = |key: &str, without_class_axis: bool| {
            terms
                .iter()
                .zip(&model.term_meta)
                .map(|(extra, meta)| {
                    let mut shape = meta.shape.as_slice();
                    if without_class_axis && model.n_scores() > 1 {
                        shape = &shape[..shape.len() - 1];
                    }
                    let mut out = Vec::new();
                    flatten_scores(extra.get(key)?, shape, &mut out).ok()?;
                    Some(out)
                })
                .collect()
        };
        let std_devs = tables("standard_deviations", false);
        // One weight per cell: multiclass models have no class axis here.
        let bin_weights = tables("bin_weights", true);
        let output = take_list(&mut ebm, "outputs")
            .into_iter()
            .next()
            .map(|o| take_others(o, &["task", "classes", "link", "link_param"]))
            .unwrap_or_default();
        Extra {
            file: take_others(doc, &["version", "ebm"]),
            ebm: take_others(ebm, &["outputs", "intercept", "features", "terms"]),
            output,
            features,
            terms,
            std_devs,
            bin_weights,
        }
    }

    pub(crate) fn standard_deviations(&self, term: usize) -> Option<&[f64]> {
        self.std_devs.get(term)?.as_deref()
    }

    pub(crate) fn bin_weights(&self, term: usize) -> Option<&[f64]> {
        self.bin_weights.get(term)?.as_deref()
    }
}

/// A float as `interpret` writes it: a number, or `"nan"`, `"+inf"`, `"-inf"`.
pub(crate) fn float(x: f64) -> Json {
    match serde_json::Number::from_f64(x) {
        Some(n) => Json::Number(n),
        None if x.is_nan() => json!("nan"),
        None if x == f64::INFINITY => json!("+inf"),
        None => json!("-inf"),
    }
}

pub(crate) fn floats(xs: &[f64]) -> Json {
    Json::Array(xs.iter().copied().map(float).collect())
}

/// Nest a row-major table back into arrays, one level per axis.
pub(crate) fn nest(values: &[f64], shape: &[usize]) -> Json {
    match shape {
        [] | [_] => floats(values),
        [n, rest @ ..] => {
            let n = *n;
            let step = values.len() / n.max(1);
            Json::Array(
                (0..n)
                    .map(|i| nest(&values[i * step..(i + 1) * step], rest))
                    .collect(),
            )
        }
    }
}

pub(crate) fn class_label(label: &ClassLabel) -> Json {
    match label {
        ClassLabel::Bool(b) => json!(b),
        ClassLabel::Int(i) => json!(i),
        ClassLabel::Float(x) => float(*x),
        ClassLabel::Str(s) => json!(s),
    }
}

/// Number of entries of the array `key` in `extra`, if there is one.
fn n_bags(extra: Option<&Map<String, Json>>, key: &str) -> Option<usize> {
    extra?.get(key)?.as_array().map(Vec::len)
}

/// Merge `extra` into `obj`, without overwriting what the model wrote.
fn with_extra(mut obj: Map<String, Json>, extra: Option<&Map<String, Json>>) -> Json {
    for (k, v) in extra.into_iter().flatten() {
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
    Json::Object(obj)
}

fn object(pairs: impl IntoIterator<Item = (&'static str, Json)>) -> Map<String, Json> {
    pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

/// Create a new file next to `path`. Its name is short, whatever `path`'s.
fn temporary_file(path: &Path) -> io::Result<(PathBuf, File)> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    loop {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let temporary = path.with_file_name(format!(".ebm-{}-{n}.tmp", std::process::id()));
        match File::create_new(&temporary) {
            // Left by a process that was killed while writing.
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            created => return created.map(|file| (temporary, file)),
        }
    }
}

impl Ebm {
    fn to_json_value(&self) -> Json {
        let extra = self.extra.as_deref();

        let mut output = object([]);
        match &self.task {
            Task::Classification { classes } => {
                output.insert("task".into(), json!("classification"));
                output.insert(
                    "classes".into(),
                    Json::Array(classes.iter().map(class_label).collect()),
                );
            }
            Task::Regression => {
                output.insert("task".into(), json!("regression"));
            }
        }
        output.insert("link".into(), json!(self.link.name()));
        if let Some(p) = self.link_param {
            output.insert("link_param".into(), float(p));
        }
        let output = with_extra(output, extra.map(|e| &e.output));

        let features = self.features.iter().enumerate().map(|(i, f)| {
            let kind = match f.kind {
                FeatureKind::Continuous => "continuous",
                FeatureKind::Nominal => "nominal",
                FeatureKind::Ordinal => "ordinal",
            };
            let mut obj = object([("name", json!(f.name)), ("type", json!(kind))]);
            let levels = f.levels.iter().map(|level| match level {
                Binning::Continuous { cuts } => floats(cuts.as_slice()),
                Binning::Categorical { categories, .. } => Json::Array(
                    categories
                        .iter()
                        .map(|bin| match bin.as_slice() {
                            [one] => json!(one),
                            many => json!(many),
                        })
                        .collect(),
                ),
            });
            let key = if f.kind == FeatureKind::Continuous {
                "cuts"
            } else {
                "categories"
            };
            obj.insert(key.into(), Json::Array(levels.collect()));
            with_extra(obj, extra.and_then(|e| e.features.get(i)))
        });

        let terms = self
            .terms
            .iter()
            .zip(&self.term_meta)
            .enumerate()
            .map(|(i, (t, meta))| {
                let names = meta
                    .features
                    .iter()
                    .map(|&fi| json!(self.features[fi].name))
                    .collect();
                let scores = nest(&t.scores, &meta.shape);
                let mut obj = object([
                    ("term_features", Json::Array(names)),
                    ("scores", scores.clone()),
                ]);
                let term_extra = extra.and_then(|e| e.terms.get(i));
                if self.edited_terms[i] {
                    // The bags no longer match an edited term: write every bag
                    // as the edited scores, with no spread between them, so
                    // the file stays consistent and `interpret` can read it.
                    if let Some(n) = n_bags(term_extra, "bagged_scores") {
                        obj.insert("bagged_scores".into(), Json::Array(vec![scores; n]));
                    }
                    if n_bags(term_extra, "standard_deviations").is_some() {
                        let zeros = vec![0.0; t.scores.len()];
                        obj.insert("standard_deviations".into(), nest(&zeros, &meta.shape));
                    }
                }
                with_extra(obj, term_extra)
            });

        let mut ebm = object([
            ("outputs", json!([output])),
            ("intercept", floats(&self.intercept)),
            ("features", Json::Array(features.collect())),
            ("terms", Json::Array(terms.collect())),
        ]);
        let ebm_extra = extra.map(|e| &e.ebm);
        if self.intercept_edited
            && let Some(n) = n_bags(ebm_extra, "bagged_intercept")
        {
            // Same as for edited terms: every bag gets the edited intercept.
            let one = match self.intercept.as_slice() {
                [x] => float(*x),
                xs => floats(xs),
            };
            ebm.insert("bagged_intercept".into(), Json::Array(vec![one; n]));
        }
        let ebm = with_extra(ebm, ebm_extra);

        let file = object([("version", json!(self.version)), ("ebm", ebm)]);
        with_extra(file, extra.map(|e| &e.file))
    }

    /// Write the model as `interpret`'s JSON (the format of `ebm.to_json()`).
    ///
    /// Loading the result gives bit-identical scores. A model loaded with the
    /// default options is written with the fields scoring needs, like
    /// `interpret`'s `to_json(detail="minimal")`; with
    /// [`LoadOptions::keep_all_fields`](crate::LoadOptions::keep_all_fields)
    /// the other fields are kept too, so that `interpret` can also read the
    /// file back. Fields an edit made stale are rewritten to match the edit
    /// (see [`term_scores_mut`](Self::term_scores_mut)).
    pub fn to_json_string(&self) -> Result<String> {
        Ok(serde_json::to_string(&self.to_json_value())?)
    }

    /// Like [`to_json_string`](Self::to_json_string), into a writer.
    pub fn to_writer(&self, writer: impl Write) -> Result<()> {
        let mut writer = std::io::BufWriter::new(writer);
        serde_json::to_writer(&mut writer, &self.to_json_value()).map_err(|e| {
            if e.is_io() {
                Error::Io(e.into())
            } else {
                Error::Json(e)
            }
        })?;
        writer.flush()?;
        Ok(())
    }

    /// Like [`to_json_string`](Self::to_json_string), into a file.
    ///
    /// An existing file is replaced only once the new one is complete: if
    /// writing fails (a full disk, for example), it is left as it was. The
    /// new file is first written next to it, under a temporary name; where
    /// that isn't allowed, the existing file is written over directly.
    pub fn to_path(&self, path: impl AsRef<Path>) -> Result<()> {
        // Through symbolic links, so that they aren't what is replaced.
        let path = match fs::canonicalize(&path) {
            Ok(target) => target,
            Err(_) => path.as_ref().to_path_buf(),
        };
        let existing = fs::metadata(&path).ok();
        if let Some(existing) = &existing {
            if !existing.is_file() {
                // A device or a pipe (a directory fails).
                return self.to_writer(File::create(&path)?);
            }
            // A file that can't be written to can't be replaced either, though
            // moving another onto it would work.
            File::options().write(true).open(&path)?;
        }
        let (temporary, file) = match temporary_file(&path) {
            Ok(created) => created,
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied && existing.is_some() => {
                return self.to_writer(File::create(&path)?);
            }
            Err(e) => return Err(e.into()),
        };
        let written = self.replace_with(file, &temporary, &path, existing);
        if written.is_err() {
            // The error to report is why writing failed, not this one's.
            let _ = fs::remove_file(&temporary);
        }
        written
    }

    /// Write the model into `file`, at `temporary`, then move it to `path`.
    fn replace_with(
        &self,
        file: File,
        temporary: &Path,
        path: &Path,
        existing: Option<fs::Metadata>,
    ) -> Result<()> {
        if let Some(existing) = existing {
            file.set_permissions(existing.permissions())?;
        }
        self.to_writer(&file)?;
        // On disk before it takes the old file's place, even if the power fails.
        file.sync_all()?;
        drop(file);
        fs::rename(temporary, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // The reader's counterpart of `float`: the two must agree.
    use crate::json::special_float;

    #[test]
    fn special_floats_round_trip() {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let back = special_float(float(x).as_str().unwrap()).unwrap();
            assert!(back.to_bits() == x.to_bits() || (x.is_nan() && back.is_nan()));
        }
        assert_eq!(float(-0.0), json!(-0.0));
    }
}
