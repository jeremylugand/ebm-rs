//! Writing a model back to `interpret`'s JSON format, and the optional
//! fields kept for that with [`LoadOptions::keep_all_fields`].
//!
//! The JSON is rebuilt from the model, like `interpret`'s `to_json()`, so a
//! model loaded with the default options costs nothing extra. It is written
//! as it is built: a large model's text never is in memory, unless asked for. Floats are
//! written in their shortest exact form, so loading the written file gives
//! bit-identical scores.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::ser::{Serialize, SerializeMap, SerializeSeq, Serializer};

use crate::error::{Error, Result};
use crate::json::{ClassLabel, JsonF64};
use crate::kept::{Fields, Kept, nested};
use crate::model::{Binning, Ebm, FeatureKind, Task};

/// The fields of a model file that scoring doesn't need, kept so that writing
/// the model preserves them: those of each object the model is read from.
#[derive(Debug, Clone)]
pub(crate) struct Extra<O> {
    pub file: O,
    pub ebm: O,
    pub output: O,
    pub features: Vec<O>,
    pub terms: Vec<O>,
}

/// How to write a model. The default writes everything the model holds.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct WriteOptions {
    /// Also write the fields that scoring doesn't need (standard deviations,
    /// bagged scores, histograms, bin weights, ...), when the model has them:
    /// it was trained by this crate, or loaded with
    /// [`LoadOptions::keep_all_fields`](crate::LoadOptions::keep_all_fields).
    /// On by default. Without them, the file is several times smaller and
    /// gives the same scores, but `interpret` can't read it back.
    pub keep_all_fields: bool,
}

impl Default for WriteOptions {
    fn default() -> Self {
        WriteOptions {
            keep_all_fields: true,
        }
    }
}

impl WriteOptions {
    /// The default options: write everything the model holds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`keep_all_fields`](Self::keep_all_fields).
    pub fn keep_all_fields(mut self, keep: bool) -> Self {
        self.keep_all_fields = keep;
        self
    }
}

/// A part of the JSON to write. It borrows the model's tables, so that only
/// their text goes through memory, a piece at a time.
enum Node<'a> {
    Text(&'a str),
    Float(f64),
    Floats(&'a [f64]),
    /// A row-major table and its shape.
    Table(&'a [f64], &'a [usize]),
    /// This many zeros in place of a table's scores, with its shape.
    Zeros(&'a [usize]),
    /// The categories of each bin.
    Categories(&'a [Vec<String>]),
    Classes(&'a [ClassLabel]),
    Kept(&'a Kept),
    List(Vec<Node<'a>>),
    /// The same entry, this many times.
    Repeat(usize, Box<Node<'a>>),
    /// Written in the order of the keys.
    Object(BTreeMap<&'a str, Node<'a>>),
}

impl Serialize for Node<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Node::Text(text) => s.serialize_str(text),
            Node::Float(x) => JsonF64(*x).serialize(s),
            Node::Floats(xs) => s.collect_seq(xs.iter().copied().map(JsonF64)),
            Node::Table(values, shape) => nested(values, shape).serialize(s),
            Node::Zeros(shape) => match shape {
                [] => JsonF64(0.0).serialize(s),
                [n, rest @ ..] => repeat(s, *n, &Node::Zeros(rest)),
            },
            Node::Categories(bins) => {
                let mut seq = s.serialize_seq(Some(bins.len()))?;
                for bin in *bins {
                    match bin.as_slice() {
                        [one] => seq.serialize_element(one)?,
                        many => seq.serialize_element(many)?,
                    }
                }
                seq.end()
            }
            Node::Classes(classes) => s.collect_seq(classes.iter().map(Label)),
            Node::Kept(kept) => kept.serialize(s),
            Node::List(entries) => s.collect_seq(entries),
            Node::Repeat(n, entry) => repeat(s, *n, entry),
            Node::Object(fields) => {
                let mut map = s.serialize_map(Some(fields.len()))?;
                for (key, value) in fields {
                    map.serialize_entry(key, value)?;
                }
                map.end()
            }
        }
    }
}

fn repeat<S: Serializer>(s: S, n: usize, entry: &Node<'_>) -> std::result::Result<S::Ok, S::Error> {
    s.collect_seq(std::iter::repeat_n(entry, n))
}

struct Label<'a>(&'a ClassLabel);

impl Serialize for Label<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        match self.0 {
            ClassLabel::Bool(b) => s.serialize_bool(*b),
            ClassLabel::Int(i) => s.serialize_i64(*i),
            ClassLabel::Float(x) => JsonF64(*x).serialize(s),
            ClassLabel::Str(text) => s.serialize_str(text),
        }
    }
}

/// An object with these fields and the `extra` ones, which don't overwrite
/// what the model writes.
fn object<'a>(
    fields: impl IntoIterator<Item = (&'a str, Node<'a>)>,
    extra: Option<&'a Fields>,
) -> Node<'a> {
    let extra = extra.into_iter().flatten();
    let mut all: BTreeMap<&str, Node<'_>> =
        extra.map(|(k, v)| (k.as_str(), Node::Kept(v))).collect();
    all.extend(fields);
    Node::Object(all)
}

/// The number of entries of the array `key` in `extra`, if there is one.
fn n_bags(extra: Option<&Fields>, key: &str) -> Option<usize> {
    extra?.get(key)?.len()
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
    /// The JSON to write.
    fn to_node(&self, options: &WriteOptions) -> Node<'_> {
        let extra = self.extra.as_deref().filter(|_| options.keep_all_fields);

        let mut output = vec![("link", Node::Text(self.link.name()))];
        match &self.task {
            Task::Classification { classes } => {
                output.push(("task", Node::Text("classification")));
                output.push(("classes", Node::Classes(classes)));
            }
            Task::Regression => output.push(("task", Node::Text("regression"))),
        }
        if let Some(p) = self.link_param {
            output.push(("link_param", Node::Float(p)));
        }
        let output = object(output, extra.map(|e| &e.output));

        let features = self.features.iter().enumerate().map(|(i, f)| {
            let kind = match f.kind {
                FeatureKind::Continuous => "continuous",
                FeatureKind::Nominal => "nominal",
                FeatureKind::Ordinal => "ordinal",
            };
            let levels = f.levels.iter().map(|level| match level {
                Binning::Continuous { cuts } => Node::Floats(cuts.as_slice()),
                Binning::Categorical { categories, .. } => Node::Categories(categories),
            });
            let key = if f.kind == FeatureKind::Continuous {
                "cuts"
            } else {
                "categories"
            };
            object(
                [
                    ("name", Node::Text(&f.name)),
                    ("type", Node::Text(kind)),
                    (key, Node::List(levels.collect())),
                ],
                extra.and_then(|e| e.features.get(i)),
            )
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
                    .map(|&fi| Node::Text(&self.features[fi].name))
                    .collect();
                let scores = || Node::Table(&t.scores, &meta.shape);
                let mut fields = vec![("term_features", Node::List(names)), ("scores", scores())];
                let term_extra = extra.and_then(|e| e.terms.get(i));
                if self.edited_terms[i] {
                    // The bags no longer match an edited term: write every bag
                    // as the edited scores, with no spread between them, so
                    // the file stays consistent and `interpret` can read it.
                    if let Some(n) = n_bags(term_extra, "bagged_scores") {
                        fields.push(("bagged_scores", Node::Repeat(n, Box::new(scores()))));
                    }
                    if n_bags(term_extra, "standard_deviations").is_some() {
                        fields.push(("standard_deviations", Node::Zeros(&meta.shape)));
                    }
                }
                object(fields, term_extra)
            });

        let mut ebm = vec![
            ("outputs", Node::List(vec![output])),
            ("intercept", Node::Floats(&self.intercept)),
            ("features", Node::List(features.collect())),
            ("terms", Node::List(terms.collect())),
        ];
        let ebm_extra = extra.map(|e| &e.ebm);
        if self.intercept_edited
            && let Some(n) = n_bags(ebm_extra, "bagged_intercept")
        {
            // Same as for edited terms: every bag gets the edited intercept.
            let one = match self.intercept.as_slice() {
                [x] => Node::Float(*x),
                xs => Node::Floats(xs),
            };
            ebm.push(("bagged_intercept", Node::Repeat(n, Box::new(one))));
        }
        object(
            [
                ("version", Node::Text(&self.version)),
                ("ebm", object(ebm, ebm_extra)),
            ],
            extra.map(|e| &e.file),
        )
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
        self.to_json_string_with(&WriteOptions::new())
    }

    /// Like [`to_json_string`](Self::to_json_string), with [`WriteOptions`].
    pub fn to_json_string_with(&self, options: &WriteOptions) -> Result<String> {
        Ok(serde_json::to_string(&self.to_node(options))?)
    }

    /// Like [`to_json_string`](Self::to_json_string), into a writer.
    pub fn to_writer(&self, writer: impl Write) -> Result<()> {
        self.to_writer_with(writer, &WriteOptions::new())
    }

    /// Like [`to_writer`](Self::to_writer), with [`WriteOptions`].
    pub fn to_writer_with(&self, writer: impl Write, options: &WriteOptions) -> Result<()> {
        let mut writer = std::io::BufWriter::new(writer);
        serde_json::to_writer(&mut writer, &self.to_node(options)).map_err(|e| {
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
        self.to_path_with(path, &WriteOptions::new())
    }

    /// Like [`to_path`](Self::to_path), with [`WriteOptions`].
    pub fn to_path_with(&self, path: impl AsRef<Path>, options: &WriteOptions) -> Result<()> {
        // Through symbolic links, so that they aren't what is replaced.
        let path = match fs::canonicalize(&path) {
            Ok(target) => target,
            Err(_) => path.as_ref().to_path_buf(),
        };
        let existing = fs::metadata(&path).ok();
        if let Some(existing) = &existing {
            if !existing.is_file() {
                // A device or a pipe (a directory fails).
                return self.to_writer_with(File::create(&path)?, options);
            }
            // A file that can't be written to can't be replaced either, though
            // moving another onto it would work.
            File::options().write(true).open(&path)?;
        }
        let (temporary, file) = match temporary_file(&path) {
            Ok(created) => created,
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied && existing.is_some() => {
                return self.to_writer_with(File::create(&path)?, options);
            }
            Err(e) => return Err(e.into()),
        };
        let written = self.replace_with(file, &temporary, &path, existing, options);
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
        options: &WriteOptions,
    ) -> Result<()> {
        if let Some(existing) = existing {
            file.set_permissions(existing.permissions())?;
        }
        self.to_writer_with(&file, options)?;
        // On disk before it takes the old file's place, even if the power fails.
        file.sync_all()?;
        drop(file);
        fs::rename(temporary, path)?;
        Ok(())
    }
}
