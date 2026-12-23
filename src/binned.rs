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
use crate::batch::{Column, bin_column_into, check_output, output_buffer, output_len};
use crate::error::{Error, Result};
use crate::model::{Ebm, SlotLayout, Term};

/// Run `$body` with `$bins` bound to the slice inside a [`Bins`], or with
/// `BinColumn:` first inside a [`BinColumn`], monomorphized for each index
/// type. The enum must be in scope.
macro_rules! with_bins {
    ($column:expr, $bins:ident => $body:expr) => {
        with_bins!(Bins: $column, $bins => $body)
    };
    ($kind:ident: $column:expr, $bins:ident => $body:expr) => {
        match $column {
            $kind::U8($bins) => $body,
            $kind::U16($bins) => $body,
            $kind::U32($bins) => $body,
        }
    };
}
#[cfg(feature = "train")]
pub(crate) use with_bins;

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
        with_bins!(BinColumn: self, v => v.len())
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bin of row `row`, or `None` past the last row.
    pub fn get(&self, row: usize) -> Option<usize> {
        with_bins!(BinColumn: self, v => v.get(row).map(|&b| b.index()))
    }
}

/// One binned column, owned, in the narrowest type that fits: a half to a
/// quarter of the memory that training and scoring stream through.
#[derive(Debug, Clone)]
pub(crate) enum Bins {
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

    fn as_mut(&mut self) -> BinsMut<'_> {
        match self {
            Bins::U8(v) => BinsMut::U8(v),
            Bins::U16(v) => BinsMut::U16(v),
            Bins::U32(v) => BinsMut::U32(v),
        }
    }
}

/// The bins of some rows of a column, to fill.
enum BinsMut<'a> {
    U8(&'a mut [u8]),
    U16(&'a mut [u16]),
    U32(&'a mut [u32]),
}

impl<'a> BinsMut<'a> {
    /// The first `rows` rows, and the others.
    fn split_at(self, rows: usize) -> (Self, Self) {
        macro_rules! split {
            ($kind:ident, $bins:ident) => {{
                let (first, others) = $bins.split_at_mut(rows);
                (BinsMut::$kind(first), BinsMut::$kind(others))
            }};
        }
        match self {
            BinsMut::U8(v) => split!(U8, v),
            BinsMut::U16(v) => split!(U16, v),
            BinsMut::U32(v) => split!(U32, v),
        }
    }
}

/// Some rows of a [`Binned`], to fill: per slot of the model, their bins, or
/// `None` when no term reads it. Separate rows can be filled on separate
/// threads.
pub(crate) struct RowsMut<'a>(Vec<Option<BinsMut<'a>>>);

impl RowsMut<'_> {
    /// The first `rows` rows, and the others.
    pub(crate) fn split_at(self, rows: usize) -> (Self, Self) {
        let columns = self.0.into_iter();
        let (first, others) = columns
            .map(|column| column.map(|bins| bins.split_at(rows)).unzip())
            .unzip();
        (RowsMut(first), RowsMut(others))
    }
}

/// A batch binned by [`Ebm::bin_columns`] (or [`Ebm::new_binned`] and
/// [`Ebm::bin_columns_into`]): one column of bin indexes per binning a term
/// of the model reads, each in the smallest integer type that holds its
/// number of bins (`u8` up to 256 bins, as interactions usually have).
///
/// It can be scored by the model that binned it, or by any model with the
/// same cuts and categories, feature by feature (the same model after edits
/// to its scores, typically). Any other model refuses it with
/// [`Error::BinnedMismatch`]: its bins stand for other values. Features are
/// told apart by their position, not their name, as in the batch methods.
#[derive(Debug, Clone)]
pub struct Binned {
    n_rows: usize,
    /// Per slot of the model: how it is binned. Scoring checks that the
    /// model's layout is the same, so every bin is within its term's table
    /// and stands for the same values.
    layout: Vec<SlotLayout>,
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

    /// Every row, to fill.
    pub(crate) fn rows_mut(&mut self) -> RowsMut<'_> {
        let columns = self.columns.iter_mut();
        RowsMut(columns.map(|c| c.as_mut().map(Bins::as_mut)).collect())
    }

    /// Number of bytes the bin indexes take.
    pub fn memory_size(&self) -> usize {
        self.columns
            .iter()
            .flatten()
            .map(|c| with_bins!(c, v => size_of_val(v.as_slice())))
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
        (&[(s0, _)], 1) => with_bins!(BinColumn: binned.slot(s0, start, rows), c0 => {
            main_scores::<ADD, _>(scores, c0, out)
        }),
        (&[(s0, st0), (s1, _)], 1) => {
            let (c0, c1) = (binned.slot(s0, start, rows), binned.slot(s1, start, rows));
            with_bins!(BinColumn: c0, c0 => with_bins!(BinColumn: c1, c1 => {
                pair_scores::<ADD, _, _>(scores, c0, st0, c1, out)
            }))
        }
        (dims, _) => {
            let columns: Vec<(BinColumn<'_>, usize)> = dims
                .iter()
                .map(|&(s, stride)| (binned.slot(s, start, rows), stride))
                .collect();
            for (r, o) in out.chunks_exact_mut(k).enumerate() {
                let base: usize = columns
                    .iter()
                    .map(|&(column, stride)| {
                        with_bins!(BinColumn: column, c => c[r].index()) * stride
                    })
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
/// values per row, on rayon's thread pool if `threads`.
fn for_row_chunks(
    out: &mut [f64],
    width: usize,
    threads: bool,
    f: impl Fn(usize, &mut [f64]) + Sync,
) {
    let step = CHUNK * width;
    if step == 0 {
        return;
    }
    #[cfg(feature = "parallel")]
    if threads {
        use rayon::prelude::*;
        out.par_chunks_mut(step)
            .enumerate()
            .for_each(|(i, chunk)| f(i * CHUNK, chunk));
        return;
    }
    let _ = threads;
    for (i, chunk) in out.chunks_mut(step).enumerate() {
        f(i * CHUNK, chunk);
    }
}

/// Whether `terms` table lookups of `k` scores each, for each of `rows` rows,
/// are worth spreading over threads. Only affects speed: both paths give
/// identical results.
#[cfg(feature = "parallel")]
pub(crate) fn binned_uses_threads(parallel: bool, rows: usize, k: usize, terms: usize) -> bool {
    parallel
        && rows.saturating_mul(crate::batch::terms_work(terms, k)) >= crate::batch::PAR_MIN_WORK
}

#[cfg(not(feature = "parallel"))]
pub(crate) fn binned_uses_threads(_: bool, _: usize, _: usize, _: usize) -> bool {
    false
}

impl Ebm {
    fn check_binned(&self, binned: &Binned) -> Result<()> {
        if binned.layout == self.binned_layout {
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
        let columns = self
            .binned_layout
            .iter()
            .map(|&SlotLayout { n_bins, .. }| {
                (n_bins > 0)
                    .then(|| Bins::zeros(n_bins, n_rows))
                    .transpose()
            })
            .collect::<Result<_>>()?;
        Ok(Binned {
            n_rows,
            layout: self.binned_layout.clone(),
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
        self.bin_columns_into_with(binned, first_row, columns, true)
    }

    /// [`bin_columns_into`](Self::bin_columns_into), on the calling thread
    /// unless `parallel`. For the Python bindings, as the other `_with`.
    #[doc(hidden)]
    pub fn bin_columns_into_with(
        &self,
        binned: &mut Binned,
        first_row: usize,
        columns: &[Column<'_>],
        parallel: bool,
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
        let (_, from_first) = binned.rows_mut().split_at(first_row);
        let (out, _) = from_first.split_at(rows);
        self.bin_rows(columns, out, rows, parallel);
        Ok(())
    }

    /// Bin `columns`, checked and of `rows` rows, into `out`, as many rows of
    /// a [`Binned`] of this model's layout.
    pub(crate) fn bin_rows(
        &self,
        columns: &[Column<'_>],
        out: RowsMut<'_>,
        rows: usize,
        parallel: bool,
    ) {
        let bin = |(slot, bins): (usize, Option<BinsMut<'_>>)| {
            if let Some(bins) = bins {
                let (fi, level) = self.slots[slot];
                let binning = &self.features[fi].levels[level];
                with_bins!(BinsMut: bins, v => bin_column_into(binning, &columns[fi], v, parallel));
            }
        };
        #[cfg(feature = "parallel")]
        if binned_uses_threads(parallel, rows, 1, self.used_slots.len()) {
            use rayon::prelude::*;
            out.0.into_par_iter().enumerate().for_each(bin);
            return;
        }
        let _ = rows;
        out.0.into_iter().enumerate().for_each(bin);
    }

    /// Raw scores of binned rows: `n_rows * n_scores` values, row-major,
    /// identical to [`decision_function_batch`](Self::decision_function_batch)
    /// on the columns that were binned. Uses rayon's thread pool for large
    /// batches when the `parallel` feature is on.
    ///
    /// Fails with [`Error::BinnedMismatch`] if `binned` comes from a model
    /// with a different binning.
    pub fn decision_function_binned(&self, binned: &Binned) -> Result<Vec<f64>> {
        self.decision_function_binned_with(binned, true)
    }

    #[doc(hidden)]
    pub fn decision_function_binned_with(
        &self,
        binned: &Binned,
        parallel: bool,
    ) -> Result<Vec<f64>> {
        self.check_binned(binned)?;
        let mut out = output_buffer(binned.n_rows, self.n_scores(), 0.0)?;
        self.score_binned_into(binned, &mut out, parallel)?;
        Ok(out)
    }

    /// Like [`decision_function_binned`](Self::decision_function_binned),
    /// writing into `out`, which must hold `n_rows * n_scores` values.
    pub fn decision_function_binned_into(&self, binned: &Binned, out: &mut [f64]) -> Result<()> {
        self.score_binned_into(binned, out, true)
    }

    fn score_binned_into(&self, binned: &Binned, out: &mut [f64], parallel: bool) -> Result<()> {
        self.check_binned(binned)?;
        let k = self.n_scores();
        check_output(out, output_len(binned.n_rows, k)?)?;
        let threads = binned_uses_threads(parallel, binned.n_rows, k, self.terms.len());
        for_row_chunks(out, k, threads, |start, chunk| {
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
        self.term_contributions_binned_with(term, binned, true)
    }

    #[doc(hidden)]
    pub fn term_contributions_binned_with(
        &self,
        term: usize,
        binned: &Binned,
        parallel: bool,
    ) -> Result<Vec<f64>> {
        self.check_binned(binned)?;
        let mut out = output_buffer(binned.n_rows, self.n_scores(), 0.0)?;
        self.term_binned_into(term, binned, &mut out, parallel)?;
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
        self.term_binned_into(term, binned, out, true)
    }

    fn term_binned_into(
        &self,
        term: usize,
        binned: &Binned,
        out: &mut [f64],
        parallel: bool,
    ) -> Result<()> {
        let t = self.terms.get(term).ok_or(Error::NoSuchTerm {
            index: term,
            n_terms: self.terms.len(),
        })?;
        self.check_binned(binned)?;
        let k = self.n_scores();
        check_output(out, output_len(binned.n_rows, k)?)?;
        let threads = binned_uses_threads(parallel, binned.n_rows, k, 1);
        for_row_chunks(out, k, threads, |start, chunk| {
            term_scores::<false>(t, binned, start, k, chunk);
        });
        Ok(())
    }

    /// Every term's contribution to each binned row: `n_rows * n_terms *
    /// n_scores` values, row-major, identical to
    /// [`explain_batch`](Self::explain_batch) on the columns that were
    /// binned. Uses rayon's thread pool for large batches when the
    /// `parallel` feature is on.
    ///
    /// Fails with [`Error::BinnedMismatch`] if `binned` comes from a model
    /// with a different binning.
    pub fn explain_binned(&self, binned: &Binned) -> Result<Vec<f64>> {
        self.explain_binned_with(binned, true)
    }

    #[doc(hidden)]
    pub fn explain_binned_with(&self, binned: &Binned, parallel: bool) -> Result<Vec<f64>> {
        self.check_binned(binned)?;
        let k = self.n_scores();
        let width = output_len(self.terms.len(), k)?;
        let mut out = output_buffer(binned.n_rows, width, 0.0)?;
        let threads = binned_uses_threads(parallel, binned.n_rows, k, self.terms.len());
        for_row_chunks(&mut out, width, threads, |start, chunk| {
            // One term's scores for the chunk, then each to its row.
            let mut scores = vec![0.0; chunk.len() / width * k];
            for (t, term) in self.terms.iter().enumerate() {
                term_scores::<false>(term, binned, start, k, &mut scores);
                for (row, scores) in chunk.chunks_exact_mut(width).zip(scores.chunks_exact(k)) {
                    row[t * k..][..k].copy_from_slice(scores);
                }
            }
        });
        Ok(out)
    }
}
