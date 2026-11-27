//! Column-oriented batch scoring.
//!
//! Rows are processed in chunks small enough to keep their bin indexes in
//! cache. For each chunk, every column is binned once into a reused buffer,
//! then each term adds its scores to the whole chunk, using tight loops for
//! one- and two-feature terms.

use crate::error::{Error, Result};
use crate::model::{Binning, Ebm, Link, Prediction, Task, Term, Value, number_key};

/// Rows per chunk.
const CHUNK: usize = 512;

/// One feature's values for every row of a batch.
///
/// Use the most specific variant you can: `Numbers` and `Texts` are binned
/// with tighter loops than `Values`.
#[derive(Debug, Clone, Copy)]
pub enum Column<'a> {
    /// Numbers; NaN means missing.
    Numbers(&'a [f64]),
    /// Text; `None` means missing.
    Texts(&'a [Option<&'a str>]),
    /// Any mix of values, binned exactly like the single-row API.
    Values(&'a [Value<'a>]),
}

impl Column<'_> {
    pub fn len(&self) -> usize {
        match self {
            Column::Numbers(v) => v.len(),
            Column::Texts(v) => v.len(),
            Column::Values(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<'a> From<&'a [f64]> for Column<'a> {
    fn from(v: &'a [f64]) -> Self {
        Column::Numbers(v)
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

/// Bin rows `start..start + out.len()` of `col` with `binning`.
fn bin_column(binning: &Binning, col: &Column<'_>, start: usize, out: &mut [u32]) {
    let end = start + out.len();
    match (binning, col) {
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
                    Some(s) => lookup.get(*s).map_or(unknown, |&b| b as u32),
                };
            }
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

/// Add `term`'s scores for one chunk. `bins` holds `CHUNK` entries per slot
/// and `out` holds `n_scores` values per row.
fn add_term(term: &Term, bins: &[u32], rows: usize, k: usize, out: &mut [f64]) {
    let slot = |s: usize| &bins[s * CHUNK..s * CHUNK + rows];
    let scores = term.scores.as_slice();
    match (term.dims.as_slice(), k) {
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
    fn check_columns(&self, columns: &[Column<'_>]) -> Result<usize> {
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
        Ok(n)
    }

    /// Raw scores for a batch given as one [`Column`] per feature, written
    /// row-major into `out` (`n_rows * n_scores` values).
    pub fn decision_function_batch_into(
        &self,
        columns: &[Column<'_>],
        out: &mut [f64],
    ) -> Result<()> {
        let n = self.check_columns(columns)?;
        let k = self.n_scores();
        assert_eq!(out.len(), n * k, "output buffer has the wrong length");

        let mut bins = vec![0u32; self.slots.len() * CHUNK];
        for start in (0..n).step_by(CHUNK) {
            let rows = CHUNK.min(n - start);
            for &s in &self.used_slots {
                let (fi, level) = self.slots[s];
                let binning = &self.features[fi].levels[level];
                let dst = &mut bins[s * CHUNK..s * CHUNK + rows];
                bin_column(binning, &columns[fi], start, dst);
            }
            let chunk_out = &mut out[start * k..(start + rows) * k];
            for row in chunk_out.chunks_exact_mut(k) {
                row.copy_from_slice(&self.intercept);
            }
            for term in &self.terms {
                add_term(term, &bins, rows, k, chunk_out);
            }
        }
        Ok(())
    }

    /// Raw scores for a batch: `n_rows * n_scores` values, row-major.
    pub fn decision_function_batch(&self, columns: &[Column<'_>]) -> Result<Vec<f64>> {
        let n = self.check_columns(columns)?;
        let mut out = vec![0.0; n * self.n_scores()];
        self.decision_function_batch_into(columns, &mut out)?;
        Ok(out)
    }

    /// Class probabilities for a batch: `n_rows * n_classes` values,
    /// row-major (binary models give 2 columns, like `interpret`).
    pub fn predict_proba_batch(&self, columns: &[Column<'_>]) -> Result<Vec<f64>> {
        if !matches!(self.task, Task::Classification { .. }) {
            return Err(Error::NotClassifier);
        }
        let mut scores = self.decision_function_batch(columns)?;
        Ok(match self.link {
            Link::Logit => {
                let mut out = Vec::with_capacity(scores.len() * 2);
                for s in scores {
                    let p = crate::model::sigmoid(s);
                    out.extend([1.0 - p, p]);
                }
                out
            }
            _ => {
                for row in scores.chunks_exact_mut(self.n_scores()) {
                    crate::model::softmax_in_place(row);
                }
                scores
            }
        })
    }

    /// Predictions for a batch: one per row, as in [`Ebm::predict`].
    pub fn predict_batch(&self, columns: &[Column<'_>]) -> Result<Vec<Prediction<'_>>> {
        let scores = self.decision_function_batch(columns)?;
        Ok(scores
            .chunks_exact(self.n_scores())
            .map(|s| self.prediction_from_scores(s))
            .collect())
    }
}
