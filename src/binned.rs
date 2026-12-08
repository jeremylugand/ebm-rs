//! Scoring from binned data.
//!
//! [`Ebm::bin_columns`] bins a batch once, into compact bin indexes. The
//! result can then be scored, or broken down term by term, as many times as
//! needed without binning again: after editing a term's scores with
//! [`Ebm::term_scores_mut`], for example. Results are identical, bit for
//! bit, to the batch methods on the original columns.

use crate::access::BinIndex;
use crate::batch::{Column, bin_column_into, output_buffer, output_len};
use crate::error::{Error, Result};
use crate::model::{Ebm, Term};

/// Rows per task when scoring binned data.
const CHUNK: usize = 2048;

/// A batch binned by [`Ebm::bin_columns`]: one column of bin indexes per
/// binning a term of the model reads.
///
/// It can be scored by the model that binned it, or by any model with the
/// same features, binning levels and number of bins (the same model after
/// edits to its scores, typically). For a model with other cuts or
/// categories but the same numbers of bins, the bins mean different things:
/// bin with the model you score with.
#[derive(Debug, Clone)]
pub struct Binned<B> {
    n_rows: usize,
    /// Per slot of the model: its number of bins, or 0 when no term reads
    /// it. Scoring checks that the model's layout is the same, so every bin
    /// is within its term's table.
    layout: Vec<usize>,
    /// Per slot: the bins of every row, or `None` when no term reads it.
    columns: Vec<Option<Vec<B>>>,
    /// Per slot: its feature index and binning level.
    slots: Vec<(usize, usize)>,
}

impl<B: BinIndex> Binned<B> {
    /// Number of rows.
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The bins of feature `feature` at binning `level` (see
    /// [`TermRef::binning_levels`](crate::TermRef::binning_levels)), one per
    /// row, or `None` if no term of the model reads that binning.
    pub fn column(&self, feature: usize, level: usize) -> Option<&[B]> {
        let slot = self.slots.iter().position(|&s| s == (feature, level))?;
        self.columns[slot].as_deref()
    }

    /// The bins of rows `start..start + rows` of a slot a term reads.
    fn slot(&self, slot: usize, start: usize, rows: usize) -> &[B] {
        let column = self.columns[slot]
            .as_deref()
            .expect("the layout check guarantees every slot a term reads is binned");
        &column[start..start + rows]
    }
}

/// Add (or, without `ADD`, write) `term`'s scores for rows
/// `start..start + rows` into `out`, which holds `k` values per row.
fn term_scores<const ADD: bool, B: BinIndex>(
    term: &Term,
    binned: &Binned<B>,
    start: usize,
    k: usize,
    out: &mut [f64],
) {
    let rows = out.len() / k;
    let scores = term.scores.as_slice();
    let put = |o: &mut f64, s: f64| {
        if ADD {
            *o += s;
        } else {
            *o = s;
        }
    };
    match (term.dims.as_slice(), k) {
        (&[(s0, _)], 1) => {
            for (o, &b0) in out.iter_mut().zip(binned.slot(s0, start, rows)) {
                put(o, scores[b0.index()]);
            }
        }
        (&[(s0, st0), (s1, _)], 1) => {
            let (c0, c1) = (binned.slot(s0, start, rows), binned.slot(s1, start, rows));
            for ((o, &b0), &b1) in out.iter_mut().zip(c0).zip(c1) {
                put(o, scores[b0.index() * st0 + b1.index()]);
            }
        }
        (dims, _) => {
            let columns: Vec<(&[B], usize)> = dims
                .iter()
                .map(|&(s, stride)| (binned.slot(s, start, rows), stride))
                .collect();
            for (r, o) in out.chunks_exact_mut(k).enumerate() {
                let base: usize = columns
                    .iter()
                    .map(|&(column, stride)| column[r].index() * stride)
                    .sum();
                for (o, &s) in o.iter_mut().zip(&scores[base..base + k]) {
                    put(o, s);
                }
            }
        }
    }
}

/// Run `f(first_row, out_chunk)` over chunks of `out`, which holds `width`
/// values per row, on rayon's thread pool when the work is large enough.
fn for_row_chunks(
    out: &mut [f64],
    width: usize,
    work_per_row: usize,
    f: impl Fn(usize, &mut [f64]) + Sync,
) {
    let step = CHUNK * width;
    if step == 0 {
        return;
    }
    #[cfg(feature = "parallel")]
    if binned_uses_threads(out.len(), width, work_per_row) {
        use rayon::prelude::*;
        out.par_chunks_mut(step)
            .enumerate()
            .for_each(|(i, chunk)| f(i * CHUNK, chunk));
        return;
    }
    let _ = work_per_row;
    for (i, chunk) in out.chunks_mut(step).enumerate() {
        f(i * CHUNK, chunk);
    }
}

/// Whether filling `values` outputs, `width` per row and `work_per_row`
/// table lookups per row, is worth spreading over threads. Only affects
/// speed: both paths give identical results.
#[cfg(feature = "parallel")]
fn binned_uses_threads(values: usize, width: usize, work_per_row: usize) -> bool {
    (values / width).saturating_mul(work_per_row) >= crate::batch::PAR_MIN_WORK
}

impl Ebm {
    /// Per slot: its number of bins, or 0 when no term reads it.
    fn binned_layout(&self) -> Vec<usize> {
        let mut layout = vec![0; self.slots.len()];
        for &s in &self.used_slots {
            let (fi, level) = self.slots[s];
            layout[s] = self.features[fi].levels[level].n_bins();
        }
        layout
    }

    fn check_binned<B>(&self, binned: &Binned<B>) -> Result<()> {
        if binned.layout == self.binned_layout() {
            Ok(())
        } else {
            Err(Error::BinnedMismatch)
        }
    }

    /// Bin a batch, given as one [`Column`] per feature, once: every
    /// binning some term reads, exactly as scoring bins it, into bin indexes
    /// of type `B` (`u8`, `u16` or `u32`). Score the result with
    /// [`decision_function_binned`](Self::decision_function_binned) and
    /// [`term_contributions_binned`](Self::term_contributions_binned).
    ///
    /// Uses rayon's thread pool for large columns when the `parallel`
    /// feature is on (the default). Fails like the batch methods on
    /// malformed columns, and with [`Error::BinIndexTooSmall`] if a binning
    /// has more bins than `B` holds.
    pub fn bin_columns<B: BinIndex>(&self, columns: &[Column<'_>]) -> Result<Binned<B>> {
        let n_rows = self.check_columns(columns)?;
        let layout = self.binned_layout();
        if let Some(&n_bins) = layout.iter().find(|&&n| n > B::MAX + 1) {
            return Err(Error::BinIndexTooSmall {
                n_bins,
                max_bins: B::MAX + 1,
            });
        }
        let mut binned = vec![None; self.slots.len()];
        for &s in &self.used_slots {
            let (fi, level) = self.slots[s];
            let mut out = output_buffer(n_rows, 1, B::from_bin(0))?;
            bin_column_into(&self.features[fi].levels[level], &columns[fi], &mut out);
            binned[s] = Some(out);
        }
        Ok(Binned {
            n_rows,
            layout,
            columns: binned,
            slots: self.slots.clone(),
        })
    }

    /// Raw scores of binned rows: `n_rows * n_scores` values, row-major,
    /// identical to [`decision_function_batch`](Self::decision_function_batch)
    /// on the columns that were binned. Uses rayon's thread pool for large
    /// batches when the `parallel` feature is on.
    ///
    /// Fails with [`Error::BinnedMismatch`] if `binned` comes from a model
    /// with a different binning.
    pub fn decision_function_binned<B: BinIndex>(&self, binned: &Binned<B>) -> Result<Vec<f64>> {
        self.check_binned(binned)?;
        let mut out = output_buffer(binned.n_rows, self.n_scores(), 0.0)?;
        self.decision_function_binned_into(binned, &mut out)?;
        Ok(out)
    }

    /// Like [`decision_function_binned`](Self::decision_function_binned),
    /// writing into `out`, which must hold `n_rows * n_scores` values.
    pub fn decision_function_binned_into<B: BinIndex>(
        &self,
        binned: &Binned<B>,
        out: &mut [f64],
    ) -> Result<()> {
        self.check_binned(binned)?;
        let k = self.n_scores();
        let expected = output_len(binned.n_rows, k)?;
        if out.len() != expected {
            return Err(Error::OutputLength {
                expected,
                got: out.len(),
            });
        }
        for_row_chunks(out, k, self.terms.len(), |start, chunk| {
            for row in chunk.chunks_exact_mut(k) {
                row.copy_from_slice(&self.intercept);
            }
            for term in &self.terms {
                term_scores::<true, B>(term, binned, start, k, chunk);
            }
        });
        Ok(())
    }

    /// Term `term`'s contribution to each binned row: `n_rows * n_scores`
    /// values, row-major, identical to that term's values in
    /// [`explain_batch`](Self::explain_batch). Uses rayon's thread pool for
    /// large batches when the `parallel` feature is on.
    ///
    /// Fails with [`Error::NoSuchTerm`] for a term index past the end, and
    /// [`Error::BinnedMismatch`] if `binned` comes from a model with a
    /// different binning.
    pub fn term_contributions_binned<B: BinIndex>(
        &self,
        term: usize,
        binned: &Binned<B>,
    ) -> Result<Vec<f64>> {
        self.check_binned(binned)?;
        let mut out = output_buffer(binned.n_rows, self.n_scores(), 0.0)?;
        self.term_contributions_binned_into(term, binned, &mut out)?;
        Ok(out)
    }

    /// Like [`term_contributions_binned`](Self::term_contributions_binned),
    /// writing into `out`, which must hold `n_rows * n_scores` values.
    pub fn term_contributions_binned_into<B: BinIndex>(
        &self,
        term: usize,
        binned: &Binned<B>,
        out: &mut [f64],
    ) -> Result<()> {
        let t = self.terms.get(term).ok_or(Error::NoSuchTerm {
            index: term,
            n_terms: self.terms.len(),
        })?;
        self.check_binned(binned)?;
        let k = self.n_scores();
        let expected = output_len(binned.n_rows, k)?;
        if out.len() != expected {
            return Err(Error::OutputLength {
                expected,
                got: out.len(),
            });
        }
        for_row_chunks(out, k, 1, |start, chunk| {
            term_scores::<false, B>(t, binned, start, k, chunk);
        });
        Ok(())
    }
}
