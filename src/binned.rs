//! Scoring from binned data.
//!
//! [`Ebm::bin_columns`] bins a batch once, into compact bin indexes. The
//! result can then be scored, or broken down term by term, as many times as
//! needed without binning again: after editing a term's scores with
//! [`Ebm::term_scores_mut`], for example. Results are identical, bit for
//! bit, to the batch methods on the original columns.
//!
//! Data read in batches (Arrow record batches, Parquet row groups, ...) can
//! be binned into one [`Binned`] batch after batch, with [`Ebm::new_binned`]
//! and [`Ebm::bin_columns_into`], without first joining the raw columns.

use crate::access::BinIndex;
use crate::batch::{Column, bin_column_into, output_buffer, output_len};
use crate::error::{Error, Result};
use crate::model::{Ebm, Term};

/// Rows per task when scoring binned data.
const CHUNK: usize = 2048;

/// The bins of one binning, one per row, in the smallest integer type that
/// holds its number of bins: from [`Binned::column`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinColumn<'a> {
    /// Up to 256 bins.
    U8(&'a [u8]),
    /// Up to 65,536 bins.
    U16(&'a [u16]),
    /// More bins.
    U32(&'a [u32]),
}

impl BinColumn<'_> {
    /// Number of rows.
    pub fn len(&self) -> usize {
        match self {
            BinColumn::U8(v) => v.len(),
            BinColumn::U16(v) => v.len(),
            BinColumn::U32(v) => v.len(),
        }
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bin of row `row`, or `None` past the last row.
    pub fn get(&self, row: usize) -> Option<usize> {
        match self {
            BinColumn::U8(v) => v.get(row).map(|&b| b.index()),
            BinColumn::U16(v) => v.get(row).map(|&b| b.index()),
            BinColumn::U32(v) => v.get(row).map(|&b| b.index()),
        }
    }
}

/// One binned column, owned.
#[derive(Debug, Clone)]
enum Bins {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl Bins {
    /// `n_rows` zeros (the missing-value bin) in the smallest type that
    /// holds `n_bins` bins.
    fn zeros(n_bins: usize, n_rows: usize) -> Result<Self> {
        Ok(if n_bins <= u8::MAX as usize + 1 {
            Bins::U8(output_buffer(n_rows, 1, 0)?)
        } else if n_bins <= u16::MAX as usize + 1 {
            Bins::U16(output_buffer(n_rows, 1, 0)?)
        } else {
            Bins::U32(output_buffer(n_rows, 1, 0)?)
        })
    }

    fn as_column(&self) -> BinColumn<'_> {
        match self {
            Bins::U8(v) => BinColumn::U8(v),
            Bins::U16(v) => BinColumn::U16(v),
            Bins::U32(v) => BinColumn::U32(v),
        }
    }

    /// Bin `column` into rows `first_row..first_row + column.len()`.
    fn fill(&mut self, binning: &crate::model::Binning, column: &Column<'_>, first_row: usize) {
        let rows = first_row..first_row + column.len();
        match self {
            Bins::U8(v) => bin_column_into(binning, column, &mut v[rows]),
            Bins::U16(v) => bin_column_into(binning, column, &mut v[rows]),
            Bins::U32(v) => bin_column_into(binning, column, &mut v[rows]),
        }
    }
}

/// A batch binned by [`Ebm::bin_columns`] (or [`Ebm::new_binned`] and
/// [`Ebm::bin_columns_into`]): one column of bin indexes per binning a term
/// of the model reads, each in the smallest integer type that holds its
/// number of bins (`u8` up to 256 bins, as interactions usually have).
///
/// It can be scored by the model that binned it, or by any model with the
/// same features, binning levels and number of bins (the same model after
/// edits to its scores, typically). For a model with other cuts or
/// categories but the same numbers of bins, the bins mean different things:
/// bin with the model you score with.
#[derive(Debug, Clone)]
pub struct Binned {
    n_rows: usize,
    /// Per slot of the model: its number of bins, or 0 when no term reads
    /// it. Scoring checks that the model's layout is the same, so every bin
    /// is within its term's table.
    layout: Vec<usize>,
    /// Per slot: the bins of every row, or `None` when no term reads it.
    columns: Vec<Option<Bins>>,
    /// Per slot: its feature index and binning level.
    slots: Vec<(usize, usize)>,
}

impl Binned {
    /// Number of rows.
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The bins of feature `feature` at binning `level` (see
    /// [`TermRef::binning_levels`](crate::TermRef::binning_levels)), one per
    /// row, or `None` if no term of the model reads that binning.
    pub fn column(&self, feature: usize, level: usize) -> Option<BinColumn<'_>> {
        let slot = self.slots.iter().position(|&s| s == (feature, level))?;
        self.columns[slot].as_ref().map(Bins::as_column)
    }

    /// Number of bytes the bin indexes take.
    pub fn memory_size(&self) -> usize {
        self.columns
            .iter()
            .flatten()
            .map(|c| match c {
                Bins::U8(v) => v.len(),
                Bins::U16(v) => v.len() * 2,
                Bins::U32(v) => v.len() * 4,
            })
            .sum()
    }

    /// The bins of rows `start..start + rows` of a slot a term reads.
    fn slot(&self, slot: usize, start: usize, rows: usize) -> BinColumn<'_> {
        let column = self.columns[slot]
            .as_ref()
            .expect("the layout check guarantees every slot a term reads is binned");
        match column {
            Bins::U8(v) => BinColumn::U8(&v[start..start + rows]),
            Bins::U16(v) => BinColumn::U16(&v[start..start + rows]),
            Bins::U32(v) => BinColumn::U32(&v[start..start + rows]),
        }
    }
}

/// Run `$body` with `$name` bound to the slice inside a [`BinColumn`],
/// monomorphized for each index type.
macro_rules! with_bins {
    ($column:expr, |$name:ident| $body:expr) => {
        match $column {
            BinColumn::U8($name) => $body,
            BinColumn::U16($name) => $body,
            BinColumn::U32($name) => $body,
        }
    };
}

/// Add (or, without `ADD`, write) `term`'s scores for rows
/// `start..start + rows` into `out`, which holds `k` values per row.
fn term_scores<const ADD: bool>(
    term: &Term,
    binned: &Binned,
    start: usize,
    k: usize,
    out: &mut [f64],
) {
    let rows = out.len() / k;
    let scores = term.scores.as_slice();
    match (term.dims.as_slice(), k) {
        (&[(s0, _)], 1) => with_bins!(binned.slot(s0, start, rows), |c0| {
            main_scores::<ADD, _>(scores, c0, out)
        }),
        (&[(s0, st0), (s1, _)], 1) => {
            let (c0, c1) = (binned.slot(s0, start, rows), binned.slot(s1, start, rows));
            with_bins!(c0, |c0| with_bins!(c1, |c1| pair_scores::<ADD, _, _>(
                scores, c0, st0, c1, out
            )))
        }
        (dims, _) => {
            let columns: Vec<(BinColumn<'_>, usize)> = dims
                .iter()
                .map(|&(s, stride)| (binned.slot(s, start, rows), stride))
                .collect();
            for (r, o) in out.chunks_exact_mut(k).enumerate() {
                let base: usize = columns
                    .iter()
                    .map(|&(column, stride)| with_bins!(column, |c| c[r].index()) * stride)
                    .sum();
                for (o, &s) in o.iter_mut().zip(&scores[base..base + k]) {
                    put::<ADD>(o, s);
                }
            }
        }
    }
}

#[inline(always)]
fn put<const ADD: bool>(o: &mut f64, s: f64) {
    if ADD {
        *o += s;
    } else {
        *o = s;
    }
}

/// A main effect's scores, one per row.
fn main_scores<const ADD: bool, B: BinIndex>(scores: &[f64], bins: &[B], out: &mut [f64]) {
    for (o, &b) in out.iter_mut().zip(bins) {
        put::<ADD>(o, scores[b.index()]);
    }
}

/// A pair's scores, one per row; `stride0` is the first axis's stride.
fn pair_scores<const ADD: bool, B0: BinIndex, B1: BinIndex>(
    scores: &[f64],
    bins0: &[B0],
    stride0: usize,
    bins1: &[B1],
    out: &mut [f64],
) {
    for ((o, &b0), &b1) in out.iter_mut().zip(bins0).zip(bins1) {
        put::<ADD>(o, scores[b0.index() * stride0 + b1.index()]);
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

    fn check_binned(&self, binned: &Binned) -> Result<()> {
        if binned.layout == self.binned_layout() {
            Ok(())
        } else {
            Err(Error::BinnedMismatch)
        }
    }

    /// Bin a batch, given as one [`Column`] per feature, once: every
    /// binning some term reads, exactly as scoring bins it, into bin indexes
    /// of the smallest type that holds each binning's bins. Score the result
    /// with [`decision_function_binned`](Self::decision_function_binned) and
    /// [`term_contributions_binned`](Self::term_contributions_binned).
    ///
    /// Uses rayon's thread pool for large batches when the `parallel`
    /// feature is on (the default). Fails like the batch methods on
    /// malformed columns.
    pub fn bin_columns(&self, columns: &[Column<'_>]) -> Result<Binned> {
        let n_rows = self.check_columns(columns)?;
        let mut binned = self.new_binned(n_rows)?;
        self.bin_columns_into(&mut binned, 0, columns)?;
        Ok(binned)
    }

    /// An empty [`Binned`] of `n_rows` rows, every row in the missing-value
    /// bin, to fill batch by batch with
    /// [`bin_columns_into`](Self::bin_columns_into):
    ///
    /// ```no_run
    /// # fn run(model: &ebm::Ebm, batches: &[Vec<ebm::Column<'_>>]) -> ebm::Result<()> {
    /// let n_rows = batches.iter().map(|b| b.first().map_or(0, |c| c.len())).sum();
    /// let mut binned = model.new_binned(n_rows)?;
    /// let mut first_row = 0;
    /// for batch in batches {
    ///     model.bin_columns_into(&mut binned, first_row, batch)?;
    ///     first_row += batch.first().map_or(0, |c| c.len());
    /// }
    /// let scores = model.decision_function_binned(&binned)?;
    /// # Ok(()) }
    /// ```
    ///
    /// Fails with [`Error::OutputTooLarge`] if the bins can't be allocated.
    pub fn new_binned(&self, n_rows: usize) -> Result<Binned> {
        let layout = self.binned_layout();
        let columns = layout
            .iter()
            .map(|&n_bins| {
                (n_bins > 0)
                    .then(|| Bins::zeros(n_bins, n_rows))
                    .transpose()
            })
            .collect::<Result<_>>()?;
        Ok(Binned {
            n_rows,
            layout,
            columns,
            slots: self.slots.clone(),
        })
    }

    /// Bin a batch, given as one [`Column`] per feature, into rows
    /// `first_row..first_row + n` of `binned`, where `n` is the batch's
    /// number of rows. The other rows are left as they are, so batches can
    /// be binned one after another, in any order. Uses rayon's thread pool
    /// for large batches when the `parallel` feature is on.
    ///
    /// Fails like the batch methods on malformed columns, with
    /// [`Error::BinnedMismatch`] if `binned` comes from a model with a
    /// different binning, and with [`Error::BinnedRows`] if the rows don't
    /// fit; `binned` is then unchanged.
    pub fn bin_columns_into(
        &self,
        binned: &mut Binned,
        first_row: usize,
        columns: &[Column<'_>],
    ) -> Result<()> {
        let rows = self.check_columns(columns)?;
        self.check_binned(binned)?;
        if first_row
            .checked_add(rows)
            .is_none_or(|end| end > binned.n_rows)
        {
            return Err(Error::BinnedRows {
                first_row,
                rows,
                n_rows: binned.n_rows,
            });
        }
        let bin = |(slot, bins): (usize, &mut Option<Bins>)| {
            if let Some(bins) = bins {
                let (fi, level) = self.slots[slot];
                bins.fill(&self.features[fi].levels[level], &columns[fi], first_row);
            }
        };
        #[cfg(feature = "parallel")]
        if binned_uses_threads(rows, 1, self.used_slots.len()) {
            use rayon::prelude::*;
            binned.columns.par_iter_mut().enumerate().for_each(bin);
            return Ok(());
        }
        binned.columns.iter_mut().enumerate().for_each(bin);
        Ok(())
    }

    /// Raw scores of binned rows: `n_rows * n_scores` values, row-major,
    /// identical to [`decision_function_batch`](Self::decision_function_batch)
    /// on the columns that were binned. Uses rayon's thread pool for large
    /// batches when the `parallel` feature is on.
    ///
    /// Fails with [`Error::BinnedMismatch`] if `binned` comes from a model
    /// with a different binning.
    pub fn decision_function_binned(&self, binned: &Binned) -> Result<Vec<f64>> {
        self.check_binned(binned)?;
        let mut out = output_buffer(binned.n_rows, self.n_scores(), 0.0)?;
        self.decision_function_binned_into(binned, &mut out)?;
        Ok(out)
    }

    /// Like [`decision_function_binned`](Self::decision_function_binned),
    /// writing into `out`, which must hold `n_rows * n_scores` values.
    pub fn decision_function_binned_into(&self, binned: &Binned, out: &mut [f64]) -> Result<()> {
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
                term_scores::<true>(term, binned, start, k, chunk);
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
    pub fn term_contributions_binned(&self, term: usize, binned: &Binned) -> Result<Vec<f64>> {
        self.check_binned(binned)?;
        let mut out = output_buffer(binned.n_rows, self.n_scores(), 0.0)?;
        self.term_contributions_binned_into(term, binned, &mut out)?;
        Ok(out)
    }

    /// Like [`term_contributions_binned`](Self::term_contributions_binned),
    /// writing into `out`, which must hold `n_rows * n_scores` values.
    pub fn term_contributions_binned_into(
        &self,
        term: usize,
        binned: &Binned,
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
            term_scores::<false>(t, binned, start, k, chunk);
        });
        Ok(())
    }
}
