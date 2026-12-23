//! Column-oriented batch scoring.
//!
//! Rows are processed in chunks small enough to keep their bin indexes in
//! cache. For each chunk, every column is binned once into a reused buffer,
//! then each term adds its scores to the whole chunk, using tight loops for
//! one- and two-feature terms.

use crate::access::BinIndex;
use crate::error::{Error, Result};
use crate::model::{Binning, Ebm, Link, Prediction, Task, Value, number_key};

/// Rows per chunk.
const CHUNK: usize = 512;

/// The `_par` methods stay on the calling thread below this much work,
/// counted as rows × (columns binned + terms, more for multiclass models: see
/// [`terms_work`]), because handing work to other
/// threads would cost more than it saves. Measured on Apple M5: 1,000 rows of
/// a 5-feature, 9-term model (14k units) ran faster single-threaded, while
/// 1,000 rows of a 30-feature, 40-term model (70k units) gained from threads.
#[cfg(feature = "parallel")]
pub(crate) const PAR_MIN_WORK: usize = 50_000;

/// The work of adding `terms` terms of `k` scores each to one row, in the units
/// of [`PAR_MIN_WORK`]. Past the first, scores are added several at a time:
/// about 8 cost as much as the lookup (measured on Apple M5, 100 classes).
#[cfg(feature = "parallel")]
pub(crate) fn terms_work(terms: usize, k: usize) -> usize {
    terms.saturating_add(terms.saturating_mul(k - 1) / 8)
}

/// One feature's values for every row of a batch.
///
/// Use the most specific variant you can: `Numbers` and `Texts` are binned
/// with tighter loops than `Values`.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum Column<'a> {
    /// Numbers; NaN means missing.
    Numbers(&'a [f64]),
    /// Text; `None` means missing.
    Texts(&'a [Option<&'a str>]),
    /// Integers, kept exact: binned like [`Value::Integer`]. Row `i` is
    /// missing when `missing` is given and `missing[i]` is true, as for a
    /// nullable integer column (pandas `Int64`, Arrow with nulls).
    Integers {
        /// One integer per row (ignored where the row is missing).
        values: &'a [i64],
        /// Optional per-row missing flags, the same length as `values`.
        missing: Option<&'a [bool]>,
    },
    /// Any mix of values, binned exactly like the single-row API.
    Values(&'a [Value<'a>]),
    /// Dictionary-encoded values, as in pandas `Categorical`, polars
    /// `Categorical`/`Enum` or Arrow dictionary arrays: row `i` has value
    /// `categories[codes[i]]`, and a negative code means missing. Each
    /// category is binned once per batch, then rows are a table lookup.
    /// A code past the end of `categories` goes to the unknown bin.
    Codes {
        /// One code per row: an index into `categories`, or negative for missing.
        codes: &'a [i32],
        /// The distinct values the codes refer to.
        categories: &'a [Value<'a>],
    },
    /// This many missing values: for a feature there is no data for, or that
    /// no term reads (see [`FeatureRef::is_used`](crate::FeatureRef::is_used)).
    ///
    /// A model without features takes one, alone, to say how many rows to
    /// score; without it, a batch for such a model has no rows.
    Missing(usize),
}

impl Column<'_> {
    /// Number of rows in the column.
    pub fn len(&self) -> usize {
        match self {
            Column::Numbers(v) => v.len(),
            Column::Texts(v) => v.len(),
            Column::Integers { values, .. } => values.len(),
            Column::Values(v) => v.len(),
            Column::Codes { codes, .. } => codes.len(),
            Column::Missing(n) => *n,
        }
    }

    /// Whether the column has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fails if the missing flags of an integer column have a different
    /// length than its values. `column` is its index, for the error.
    pub(crate) fn check_mask(&self, column: usize) -> Result<()> {
        match self {
            Column::Integers {
                values,
                missing: Some(mask),
            } if mask.len() != values.len() => Err(Error::MaskLength {
                column,
                values: values.len(),
                mask: mask.len(),
            }),
            _ => Ok(()),
        }
    }
}

impl<'a> From<&'a [f64]> for Column<'a> {
    fn from(v: &'a [f64]) -> Self {
        Column::Numbers(v)
    }
}

impl<'a> From<&'a [i64]> for Column<'a> {
    fn from(values: &'a [i64]) -> Self {
        Column::Integers {
            values,
            missing: None,
        }
    }
}

impl<'a> From<&'a [Option<&'a str>]> for Column<'a> {
    fn from(v: &'a [Option<&'a str>]) -> Self {
        Column::Texts(v)
    }
}

impl<'a> From<&'a [Value<'a>]> for Column<'a> {
    fn from(v: &'a [Value<'a>]) -> Self {
        Column::Values(v)
    }
}

pub(crate) fn output_len(rows: usize, width: usize) -> Result<usize> {
    rows.checked_mul(width).ok_or(Error::OutputTooLarge)
}

/// Fails unless `out` holds exactly `expected` values.
pub(crate) fn check_output<T>(out: &[T], expected: usize) -> Result<()> {
    if out.len() == expected {
        Ok(())
    } else {
        Err(Error::OutputLength {
            expected,
            got: out.len(),
        })
    }
}

pub(crate) fn output_buffer<T: Clone>(rows: usize, width: usize, value: T) -> Result<Vec<T>> {
    let len = output_len(rows, width)?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| Error::OutputTooLarge)?;
    out.resize(len, value);
    Ok(out)
}

/// Bin a slice of an integer column (`missing`, if given, is the same slice
/// of its missing flags). Kept out of `bin_column` so its hot float loop
/// optimizes as before.
#[inline(never)]
fn bin_integers(binning: &Binning, values: &[i64], missing: Option<&[bool]>, out: &mut [u32]) {
    let is_missing = |i: usize| missing.is_some_and(|m| m[i]);
    match binning {
        Binning::Continuous { cuts } => {
            for (i, (o, &n)) in out.iter_mut().zip(values).enumerate() {
                *o = if is_missing(i) {
                    0
                } else {
                    Binning::bin_continuous(cuts, n as f64) as u32
                };
            }
        }
        Binning::Categorical {
            integers, n_bins, ..
        } => {
            let unknown = (n_bins - 1) as u32;
            for (i, (o, &n)) in out.iter_mut().zip(values).enumerate() {
                *o = if is_missing(i) {
                    0
                } else {
                    integers.get(&i128::from(n)).map_or(unknown, |&b| b as u32)
                };
            }
        }
    }
}

/// Bin rows `start..start + out.len()` of `col` with `binning`.
/// `code_bins` holds the bin of each category when `col` is `Codes`.
fn bin_column(
    binning: &Binning,
    col: &Column<'_>,
    code_bins: &[u32],
    start: usize,
    out: &mut [u32],
) {
    let end = start + out.len();
    match (binning, col) {
        (_, Column::Missing(_)) => out.fill(0),
        (b, Column::Codes { codes, .. }) => {
            let unknown = (b.n_bins() - 1) as u32;
            for (o, &c) in out.iter_mut().zip(&codes[start..end]) {
                *o = if c < 0 {
                    0
                } else {
                    code_bins.get(c as usize).copied().unwrap_or(unknown)
                };
            }
        }
        (Binning::Continuous { cuts }, Column::Numbers(xs)) => {
            for (o, &x) in out.iter_mut().zip(&xs[start..end]) {
                *o = Binning::bin_continuous(cuts, x) as u32;
            }
        }
        (
            Binning::Categorical {
                numeric, n_bins, ..
            },
            Column::Numbers(xs),
        ) => {
            let unknown = (n_bins - 1) as u32;
            for (o, &x) in out.iter_mut().zip(&xs[start..end]) {
                *o = if x.is_nan() {
                    0
                } else {
                    numeric.get(&number_key(x)).map_or(unknown, |&b| b as u32)
                };
            }
        }
        (Binning::Categorical { lookup, n_bins, .. }, Column::Texts(ss)) => {
            let unknown = (n_bins - 1) as u32;
            for (o, s) in out.iter_mut().zip(&ss[start..end]) {
                *o = match s {
                    None => 0,
                    Some(s) => {
                        crate::model::categorical_text_bin(lookup, s, unknown as usize) as u32
                    }
                };
            }
        }
        (b, Column::Integers { values, missing }) => {
            bin_integers(b, &values[start..end], missing.map(|m| &m[start..end]), out);
        }
        (b, Column::Texts(ss)) => {
            for (o, s) in out.iter_mut().zip(&ss[start..end]) {
                let v = s.map_or(Value::Missing, Value::Text);
                *o = b.bin(v) as u32;
            }
        }
        (b, Column::Values(vs)) => {
            for (o, &v) in out.iter_mut().zip(&vs[start..end]) {
                *o = b.bin(v) as u32;
            }
        }
    }
}

/// Bin a whole column with `binning` into `out`, which the caller has
/// checked: same length as `col`, and every bin fits in `B`.
/// Uses threads for many rows, if `parallel`.
pub(crate) fn bin_column_into<B: BinIndex>(
    binning: &Binning,
    col: &Column<'_>,
    out: &mut [B],
    parallel: bool,
) {
    let code_bins: Vec<u32> = match col {
        Column::Codes { categories, .. } => {
            categories.iter().map(|&v| binning.bin(v) as u32).collect()
        }
        _ => Vec::new(),
    };
    let chunk = |start: usize, out: &mut [B], buf: &mut [u32; CHUNK]| {
        let buf = &mut buf[..out.len()];
        bin_column(binning, col, &code_bins, start, buf);
        for (o, &b) in out.iter_mut().zip(buf.iter()) {
            *o = B::from_bin(b);
        }
    };
    #[cfg(feature = "parallel")]
    if column_uses_threads(parallel, out.len()) {
        use rayon::prelude::*;
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each_init(|| [0u32; CHUNK], |buf, (i, o)| chunk(i * CHUNK, o, buf));
        return;
    }
    let _ = parallel;
    let mut buf = [0u32; CHUNK];
    for (i, o) in out.chunks_mut(CHUNK).enumerate() {
        chunk(i * CHUNK, o, &mut buf);
    }
}

/// Whether binning a column of `rows` values is worth spreading over threads.
/// Only affects speed: both paths give identical results.
#[cfg(feature = "parallel")]
fn column_uses_threads(parallel: bool, rows: usize) -> bool {
    parallel && rows >= PAR_MIN_WORK
}

/// Add a term's scores for one chunk, given its `dims` and table. `bins` holds `CHUNK` entries per slot
/// and `out` holds `n_scores` values per row. Mains and pairs, which are
/// nearly every term, get dedicated loops; others go through the generic one.
pub(crate) fn add_term(
    dims: &[(usize, usize)],
    scores: &[f64],
    bins: &[u32],
    rows: usize,
    k: usize,
    out: &mut [f64],
) {
    let slot = |s: usize| &bins[s * CHUNK..s * CHUNK + rows];
    match (dims, k) {
        (&[(s0, _)], 1) => {
            for (o, &b0) in out.iter_mut().zip(slot(s0)) {
                *o += scores[b0 as usize];
            }
        }
        (&[(s0, st0), (s1, _)], 1) => {
            for ((o, &b0), &b1) in out.iter_mut().zip(slot(s0)).zip(slot(s1)) {
                *o += scores[b0 as usize * st0 + b1 as usize];
            }
        }
        (&[(s0, st0)], k) => {
            for (o, &b0) in out.chunks_exact_mut(k).zip(slot(s0)) {
                let base = b0 as usize * st0;
                for (o, s) in o.iter_mut().zip(&scores[base..base + k]) {
                    *o += s;
                }
            }
        }
        (&[(s0, st0), (s1, st1)], k) => {
            for ((o, &b0), &b1) in out.chunks_exact_mut(k).zip(slot(s0)).zip(slot(s1)) {
                let base = b0 as usize * st0 + b1 as usize * st1;
                for (o, s) in o.iter_mut().zip(&scores[base..base + k]) {
                    *o += s;
                }
            }
        }
        (dims, _) => {
            for (r, o) in out.chunks_exact_mut(k).enumerate() {
                let base: usize = dims
                    .iter()
                    .map(|&(s, stride)| bins[s * CHUNK + r] as usize * stride)
                    .sum();
                for (o, s) in o.iter_mut().zip(&scores[base..base + k]) {
                    *o += s;
                }
            }
        }
    }
}

impl Ebm {
    pub(crate) fn check_columns(&self, columns: &[Column<'_>]) -> Result<usize> {
        if let (true, &[Column::Missing(n)]) = (self.features.is_empty(), columns) {
            return Ok(n);
        }
        if columns.len() != self.features.len() {
            return Err(Error::RowLength {
                expected: self.features.len(),
                got: columns.len(),
            });
        }
        let n = columns.first().map_or(0, Column::len);
        if let Some(bad) = columns.iter().position(|c| c.len() != n) {
            return Err(Error::ColumnLength {
                column: bad,
                expected: n,
                got: columns[bad].len(),
            });
        }
        for (column, c) in columns.iter().enumerate() {
            c.check_mask(column)?;
        }
        Ok(n)
    }

    /// Check the columns and bin the categories of any `Codes` columns once.
    pub(crate) fn prepare<'c>(&self, columns: &'c [Column<'c>]) -> Result<(usize, Batch<'c>)> {
        let n = self.check_columns(columns)?;
        let code_bins = self
            .slots
            .iter()
            .map(|&(fi, level)| match columns[fi] {
                Column::Codes { categories, .. } => {
                    let binning = &self.features[fi].levels[level];
                    categories.iter().map(|&v| binning.bin(v) as u32).collect()
                }
                _ => Vec::new(),
            })
            .collect();
        Ok((n, Batch { columns, code_bins }))
    }

    /// Bin rows `start..start + rows` into every used slot of `bins`.
    pub(crate) fn bin_chunk(&self, batch: &Batch<'_>, start: usize, rows: usize, bins: &mut [u32]) {
        for &s in &self.used_slots {
            let (fi, level) = self.slots[s];
            let binning = &self.features[fi].levels[level];
            let dst = &mut bins[s * CHUNK..s * CHUNK + rows];
            bin_column(binning, &batch.columns[fi], &batch.code_bins[s], start, dst);
        }
    }

    /// Score rows `start..start + rows` into `scores` (`rows * n_scores`).
    fn score_chunk(&self, batch: &Batch<'_>, start: usize, bins: &mut [u32], scores: &mut [f64]) {
        let k = self.n_scores();
        let rows = scores.len() / k;
        self.bin_chunk(batch, start, rows, bins);
        for row in scores.chunks_exact_mut(k) {
            row.copy_from_slice(&self.intercept);
        }
        for term in &self.terms {
            add_term(&term.dims, &term.scores, bins, rows, k, scores);
        }
    }

    /// Run `f(first_row, scratch, out_chunk)` for each chunk of rows, where
    /// `out` holds `width` values per row. With `parallel`, chunks are spread
    /// over rayon's thread pool, each worker reusing its own scratch space.
    /// `passes` is how many times `f` scores each row, to tell whether threads
    /// are worth it.
    pub(crate) fn for_each_chunk<T: Send>(
        &self,
        out: &mut [T],
        rows: usize,
        width: usize,
        passes: usize,
        parallel: bool,
        f: impl Fn(usize, &mut Scratch, &mut [T]) + Sync,
    ) {
        if out.is_empty() {
            return;
        }
        let rows_per_chunk = CHUNK.min(rows);
        let new_scratch = || Scratch {
            bins: vec![0u32; self.slots.len() * CHUNK],
            scores: vec![0.0; CHUNK * self.n_scores()],
        };
        let step = rows_per_chunk * width;
        #[cfg(feature = "parallel")]
        if self.use_threads(parallel, rows.saturating_mul(passes)) {
            use rayon::prelude::*;
            out.par_chunks_mut(step)
                .enumerate()
                .for_each_init(new_scratch, |scratch, (i, chunk)| {
                    f(i * rows_per_chunk, scratch, chunk)
                });
            return;
        }
        let _ = (parallel, passes);
        let mut scratch = new_scratch();
        for (i, chunk) in out.chunks_mut(step).enumerate() {
            f(i * rows_per_chunk, &mut scratch, chunk);
        }
    }

    /// Whether a parallel batch is big enough to benefit from threads.
    /// Only affects speed: both paths give identical results.
    #[cfg(feature = "parallel")]
    fn use_threads(&self, parallel: bool, rows: usize) -> bool {
        let k = self.n_scores();
        // `k - 1`: the softmax or the search for the best class, which take
        // about one unit per class.
        let work_per_row = (self.used_slots.len())
            .saturating_add(terms_work(self.terms.len(), k))
            .saturating_add(k - 1);
        parallel && rows.saturating_mul(work_per_row) >= PAR_MIN_WORK
    }

    fn decision_function_impl(
        &self,
        columns: &[Column<'_>],
        out: &mut [f64],
        parallel: bool,
    ) -> Result<()> {
        let (n, batch) = self.prepare(columns)?;
        let k = self.n_scores();
        check_output(out, output_len(n, k)?)?;
        self.for_each_chunk(out, n, k, 1, parallel, |start, scratch, chunk| {
            self.score_chunk(&batch, start, &mut scratch.bins, chunk);
        });
        Ok(())
    }

    fn explain_impl(&self, columns: &[Column<'_>], parallel: bool) -> Result<Vec<f64>> {
        let (n, batch) = self.prepare(columns)?;
        let k = self.n_scores();
        let width = output_len(self.terms.len(), k)?;
        let mut out = output_buffer(n, width, 0.0)?;
        self.for_each_chunk(&mut out, n, width, 1, parallel, |start, scratch, chunk| {
            let rows = chunk.len() / width;
            self.bin_chunk(&batch, start, rows, &mut scratch.bins);
            let bins = &scratch.bins;
            let slot = |s: usize| &bins[s * CHUNK..s * CHUNK + rows];
            // Term by term, with the same dedicated loops as `add_term` for
            // mains and pairs (measured: 14.3 → 8.6 ms for 100k rows of a
            // 40-term model, against row by row through the generic loop).
            for (t, term) in self.terms.iter().enumerate() {
                let scores = term.scores.as_slice();
                let rows_out = chunk
                    .chunks_exact_mut(width)
                    .map(|row| &mut row[t * k..t * k + k]);
                match (term.dims.as_slice(), k) {
                    (&[(s0, _)], 1) => {
                        for (dst, &b0) in rows_out.zip(slot(s0)) {
                            dst[0] = scores[b0 as usize];
                        }
                    }
                    (&[(s0, st0), (s1, _)], 1) => {
                        for ((dst, &b0), &b1) in rows_out.zip(slot(s0)).zip(slot(s1)) {
                            dst[0] = scores[b0 as usize * st0 + b1 as usize];
                        }
                    }
                    (&[(s0, st0)], k) => {
                        for (dst, &b0) in rows_out.zip(slot(s0)) {
                            let base = b0 as usize * st0;
                            dst.copy_from_slice(&scores[base..base + k]);
                        }
                    }
                    (&[(s0, st0), (s1, st1)], k) => {
                        for ((dst, &b0), &b1) in rows_out.zip(slot(s0)).zip(slot(s1)) {
                            let base = b0 as usize * st0 + b1 as usize * st1;
                            dst.copy_from_slice(&scores[base..base + k]);
                        }
                    }
                    (dims, k) => {
                        for (r, dst) in rows_out.enumerate() {
                            let base: usize = dims
                                .iter()
                                .map(|&(s, stride)| bins[s * CHUNK + r] as usize * stride)
                                .sum();
                            dst.copy_from_slice(&scores[base..base + k]);
                        }
                    }
                }
            }
        });
        Ok(out)
    }

    fn predict_proba_impl(&self, columns: &[Column<'_>], parallel: bool) -> Result<Vec<f64>> {
        if !matches!(self.task, Task::Classification { .. }) {
            return Err(Error::NotClassifier);
        }
        if self.link == Link::Monoclassification {
            let n = self.check_columns(columns)?;
            let mut out = output_buffer(n, 1, 0.0)?;
            self.decision_function_impl(columns, &mut out, parallel)?;
            for score in &mut out {
                *score = crate::model::monoclass_probability(*score)?;
            }
            return Ok(out);
        }
        let (n, batch) = self.prepare(columns)?;
        let k = self.n_scores();
        // Binary models report both classes, like interpret.
        let width = if self.link == Link::Logit { 2 } else { k };
        let mut out = output_buffer(n, width, 0.0)?;
        self.for_each_chunk(&mut out, n, width, 1, parallel, |start, scratch, chunk| {
            let rows = chunk.len() / width;
            if self.link == Link::Logit {
                let scores = &mut scratch.scores[..rows];
                self.score_chunk(&batch, start, &mut scratch.bins, scores);
                binary_probabilities(scores, chunk);
            } else {
                self.score_chunk(&batch, start, &mut scratch.bins, chunk);
                for row in chunk.chunks_exact_mut(k) {
                    crate::model::softmax_in_place(row);
                }
            }
        });
        Ok(out)
    }

    fn predict_impl(&self, columns: &[Column<'_>], parallel: bool) -> Result<Vec<Prediction<'_>>> {
        let (n, batch) = self.prepare(columns)?;
        let k = self.n_scores();
        let mut out = output_buffer(n, 1, Prediction::Value(0.0))?;
        self.for_each_chunk(&mut out, n, 1, 1, parallel, |start, scratch, chunk| {
            let scores = &mut scratch.scores[..chunk.len() * k];
            self.score_chunk(&batch, start, &mut scratch.bins, scores);
            for (o, s) in chunk.iter_mut().zip(scores.chunks_exact(k)) {
                *o = self.prediction_from_scores(s);
            }
        });
        Ok(out)
    }

    /// The number of rows `scores` holds.
    fn score_rows(&self, scores: &[f64]) -> Result<usize> {
        let n_scores = self.n_scores();
        if scores.len().is_multiple_of(n_scores) {
            Ok(scores.len() / n_scores)
        } else {
            Err(Error::ScoresLength {
                n_scores,
                got: scores.len(),
            })
        }
    }

    fn predict_proba_from_scores_impl(&self, scores: &[f64], parallel: bool) -> Result<Vec<f64>> {
        if !matches!(self.task, Task::Classification { .. }) {
            return Err(Error::NotClassifier);
        }
        let n = self.score_rows(scores)?;
        if self.link == Link::Monoclassification {
            let probabilities = scores
                .iter()
                .map(|&s| crate::model::monoclass_probability(s));
            return probabilities.collect();
        }
        let k = self.n_scores();
        let width = if self.link == Link::Logit { 2 } else { k };
        let mut out = output_buffer(n, width, 0.0)?;
        for_score_chunks(scores, k, &mut out, width, parallel, |scores, out| {
            if self.link == Link::Logit {
                binary_probabilities(scores, out);
            } else {
                out.copy_from_slice(scores);
                for row in out.chunks_exact_mut(k) {
                    crate::model::softmax_in_place(row);
                }
            }
        });
        Ok(out)
    }

    fn predict_from_scores_impl(
        &self,
        scores: &[f64],
        parallel: bool,
    ) -> Result<Vec<Prediction<'_>>> {
        let n = self.score_rows(scores)?;
        let k = self.n_scores();
        let mut out = output_buffer(n, 1, Prediction::Value(0.0))?;
        for_score_chunks(scores, k, &mut out, 1, parallel, |scores, out| {
            for (o, s) in out.iter_mut().zip(scores.chunks_exact(k)) {
                *o = self.prediction_from_scores(s);
            }
        });
        Ok(out)
    }

    /// Class probabilities from raw scores (`n_rows * n_scores` values,
    /// row-major), laid out as in
    /// [`predict_proba_batch`](Self::predict_proba_batch): what that method
    /// does once a batch is scored.
    ///
    /// Use it to change scores before they become probabilities, such as to
    /// add an offset known for each row (`init_score` in `interpret`), or with
    /// [`decision_function_binned`](Self::decision_function_binned):
    ///
    /// ```no_run
    /// # fn run(model: &ebm::Ebm, columns: &[ebm::Column<'_>], offsets: &[f64]) -> ebm::Result<()> {
    /// let mut scores = model.decision_function_batch(columns)?;
    /// for (score, offset) in scores.iter_mut().zip(offsets) {
    ///     *score += offset;
    /// }
    /// let proba = model.predict_proba_from_scores(&scores)?;
    /// # Ok(()) }
    /// ```
    ///
    /// Fails with [`Error::ScoresLength`] if `scores` isn't a whole number of
    /// rows.
    pub fn predict_proba_from_scores(&self, scores: &[f64]) -> Result<Vec<f64>> {
        self.predict_proba_from_scores_impl(scores, false)
    }

    /// Predictions from raw scores, one per row, as in
    /// [`predict_batch`](Self::predict_batch). See
    /// [`predict_proba_from_scores`](Self::predict_proba_from_scores).
    pub fn predict_from_scores(&self, scores: &[f64]) -> Result<Vec<Prediction<'_>>> {
        self.predict_from_scores_impl(scores, false)
    }

    /// Raw scores for a batch given as one [`Column`] per feature, written
    /// row-major into `out` (`n_rows * n_scores` values).
    /// Returns [`Error::OutputTooLarge`] if the required length overflows.
    pub fn decision_function_batch_into(
        &self,
        columns: &[Column<'_>],
        out: &mut [f64],
    ) -> Result<()> {
        self.decision_function_impl(columns, out, false)
    }

    /// Raw scores for a batch: `n_rows * n_scores` values, row-major.
    pub fn decision_function_batch(&self, columns: &[Column<'_>]) -> Result<Vec<f64>> {
        let n = self.check_columns(columns)?;
        let mut out = output_buffer(n, self.n_scores(), 0.0)?;
        self.decision_function_impl(columns, &mut out, false)?;
        Ok(out)
    }

    /// Class probabilities for a batch: `n_rows * n_classes` values,
    /// row-major (binary models give 2 columns, like `interpret`).
    pub fn predict_proba_batch(&self, columns: &[Column<'_>]) -> Result<Vec<f64>> {
        self.predict_proba_impl(columns, false)
    }

    /// Predictions for a batch: one per row, as in [`Ebm::predict`].
    pub fn predict_batch(&self, columns: &[Column<'_>]) -> Result<Vec<Prediction<'_>>> {
        self.predict_impl(columns, false)
    }

    /// Each term's contribution for every row, as in [`Ebm::explain`]:
    /// `n_rows * n_terms * n_scores` values, row-major (row, then term,
    /// then score).
    pub fn explain_batch(&self, columns: &[Column<'_>]) -> Result<Vec<f64>> {
        self.explain_impl(columns, false)
    }
}

/// Multi-core versions of the batch methods (feature `parallel`, on by
/// default). They give exactly the same results as the single-threaded ones.
///
/// Work is spread over rayon's global thread pool, which uses every core
/// unless configured otherwise (`RAYON_NUM_THREADS`, or
/// `rayon::ThreadPoolBuilder`; call inside `ThreadPool::install` to use a
/// pool of your own). Batches too small to gain from threads (a few
/// thousand rows for a small model, a few hundred for a large one) are
/// scored on the calling thread.
#[cfg(feature = "parallel")]
impl Ebm {
    /// Multi-core [`decision_function_batch_into`](Self::decision_function_batch_into).
    pub fn decision_function_batch_par_into(
        &self,
        columns: &[Column<'_>],
        out: &mut [f64],
    ) -> Result<()> {
        self.decision_function_impl(columns, out, true)
    }

    /// Multi-core [`decision_function_batch`](Self::decision_function_batch).
    pub fn decision_function_batch_par(&self, columns: &[Column<'_>]) -> Result<Vec<f64>> {
        let n = self.check_columns(columns)?;
        let mut out = output_buffer(n, self.n_scores(), 0.0)?;
        self.decision_function_impl(columns, &mut out, true)?;
        Ok(out)
    }

    /// Multi-core [`predict_proba_batch`](Self::predict_proba_batch).
    pub fn predict_proba_batch_par(&self, columns: &[Column<'_>]) -> Result<Vec<f64>> {
        self.predict_proba_impl(columns, true)
    }

    /// Multi-core [`predict_batch`](Self::predict_batch).
    pub fn predict_batch_par(&self, columns: &[Column<'_>]) -> Result<Vec<Prediction<'_>>> {
        self.predict_impl(columns, true)
    }

    /// Multi-core [`explain_batch`](Self::explain_batch).
    pub fn explain_batch_par(&self, columns: &[Column<'_>]) -> Result<Vec<f64>> {
        self.explain_impl(columns, true)
    }
}

/// Multi-core versions of the methods that start from scores: same results.
#[cfg(feature = "parallel")]
impl Ebm {
    /// Multi-core [`predict_proba_from_scores`](Self::predict_proba_from_scores).
    pub fn predict_proba_from_scores_par(&self, scores: &[f64]) -> Result<Vec<f64>> {
        self.predict_proba_from_scores_impl(scores, true)
    }

    /// Multi-core [`predict_from_scores`](Self::predict_from_scores).
    pub fn predict_from_scores_par(&self, scores: &[f64]) -> Result<Vec<Prediction<'_>>> {
        self.predict_from_scores_impl(scores, true)
    }
}

/// Both classes' probabilities for each score of a binary model.
fn binary_probabilities(scores: &[f64], out: &mut [f64]) {
    for (pair, &s) in out.as_chunks_mut::<2>().0.iter_mut().zip(scores) {
        let p = crate::model::sigmoid(s);
        pair[0] = 1.0 - p;
        pair[1] = p;
    }
}

/// Run `f(scores, out)` on chunks of the same rows: `k` scores and `width`
/// outputs per row. With `parallel`, large batches use rayon's thread pool.
fn for_score_chunks<T: Send>(
    scores: &[f64],
    k: usize,
    out: &mut [T],
    width: usize,
    parallel: bool,
    f: impl Fn(&[f64], &mut [T]) + Sync,
) {
    #[cfg(feature = "parallel")]
    if scores_use_threads(parallel, scores.len()) {
        use rayon::prelude::*;
        out.par_chunks_mut(CHUNK * width)
            .zip(scores.par_chunks(CHUNK * k))
            .for_each(|(out, scores)| f(scores, out));
        return;
    }
    let _ = parallel;
    for (out, scores) in out.chunks_mut(CHUNK * width).zip(scores.chunks(CHUNK * k)) {
        f(scores, out);
    }
}

/// Whether turning this many scores into predictions is worth spreading over
/// threads. Only affects speed: both paths give identical results.
#[cfg(feature = "parallel")]
fn scores_use_threads(parallel: bool, n_scores: usize) -> bool {
    parallel && n_scores >= PAR_MIN_WORK
}

/// A checked batch, with the categories of `Codes` columns already binned.
pub(crate) struct Batch<'c> {
    columns: &'c [Column<'c>],
    /// Per slot: the bin of each category, for `Codes` columns (else empty).
    code_bins: Vec<Vec<u32>>,
}

/// Per-worker buffers reused across chunks.
pub(crate) struct Scratch {
    pub(crate) bins: Vec<u32>,
    scores: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Multiclass models reach the threshold with fewer rows; models with one
    /// score per row count one unit per term.
    #[cfg(feature = "parallel")]
    #[test]
    fn work_grows_with_the_number_of_classes() {
        assert_eq!(terms_work(40, 1), 40);
        assert_eq!(terms_work(40, 3), 50);
        assert_eq!(terms_work(10, 1001), 1260);
        assert_eq!(terms_work(0, 5), 0);
        assert_eq!(terms_work(usize::MAX, 9), usize::MAX);
    }

    #[test]
    fn output_size_errors_are_returned_before_allocation() {
        assert!(matches!(
            output_len(usize::MAX, 2),
            Err(Error::OutputTooLarge)
        ));
        assert!(matches!(
            output_buffer(usize::MAX, 1, 0.0_f64),
            Err(Error::OutputTooLarge)
        ));
        assert_eq!(output_len(usize::MAX, 0).unwrap(), 0);
        assert_eq!(output_buffer(2, 3, 0.0).unwrap(), [0.0; 6]);
    }
}
