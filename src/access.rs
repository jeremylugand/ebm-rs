//! Read access to a model's features, binning and terms, and in-place edits
//! of its scores: what `interpret` exposes as `bins_`, `term_features_`,
//! `term_scores_`, `standard_deviations_` and `intercept_`.

use crate::batch::{Column, bin_column_into, check_output};
use crate::error::{Error, Result};
use crate::model::{Binning, Ebm, Feature, FeatureKind, Term, TermMeta, Value};

/// A feature of a model, from [`Ebm::feature`] or [`Ebm::features`].
#[derive(Debug, Clone, Copy)]
pub struct FeatureRef<'m> {
    index: usize,
    feature: &'m Feature,
    used: bool,
}

impl<'m> FeatureRef<'m> {
    /// The feature's position in the model (and in a row).
    pub fn index(&self) -> usize {
        self.index
    }

    /// The feature's name.
    pub fn name(&self) -> &'m str {
        &self.feature.name
    }

    /// How the feature is binned.
    pub fn kind(&self) -> FeatureKind {
        self.feature.kind
    }

    /// Whether some term reads the feature. If not, its values change
    /// nothing: batches can have [`Column::Missing`] in their place.
    pub fn is_used(&self) -> bool {
        self.used
    }

    /// Number of binning levels. `interpret` bins a feature once per level:
    /// level 0 for single-feature terms, level 1 for pairs, and so on. A
    /// term reads the level given by [`TermRef::binning_levels`].
    pub fn n_levels(&self) -> usize {
        self.feature.levels.len()
    }

    /// The binning of one level.
    pub fn binning(&self, level: usize) -> Option<BinningRef<'m>> {
        self.feature
            .levels
            .get(level)
            .map(|binning| BinningRef { binning })
    }
}

/// One binning level of a feature.
///
/// Bins follow the same layout for every binning: bin 0 holds missing
/// values, bins `1..=n_bins - 2` the values the model knows, and the last
/// bin, [`unknown_bin`](Self::unknown_bin), values it doesn't (text that
/// isn't a number, for a continuous feature; categories it never saw, for a
/// categorical one).
#[derive(Debug, Clone, Copy)]
pub struct BinningRef<'m> {
    binning: &'m Binning,
}

impl<'m> BinningRef<'m> {
    /// The bin of missing values.
    pub const MISSING_BIN: usize = 0;

    /// Number of bins, including the missing and unknown bins.
    pub fn n_bins(&self) -> usize {
        self.binning.n_bins()
    }

    /// The bin of values the model doesn't know: `n_bins() - 1`.
    pub fn unknown_bin(&self) -> usize {
        self.binning.n_bins() - 1
    }

    /// Where the bins' boundaries are, or which categories they hold.
    pub fn layout(&self) -> BinLayout<'m> {
        match self.binning {
            Binning::Continuous { cuts } => BinLayout::Continuous {
                cuts: cuts.as_slice(),
            },
            Binning::Categorical { categories, .. } => BinLayout::Categorical {
                categories: categories
                    .iter()
                    .map(|bin| bin.iter().map(String::as_str).collect())
                    .collect(),
            },
        }
    }

    /// The bin of one value, exactly as scoring bins it.
    pub fn bin(&self, value: Value<'_>) -> usize {
        self.binning.bin(value)
    }

    /// Bin a whole column into `out`, exactly as scoring bins it. Uses
    /// rayon's thread pool for large columns when the `parallel` feature is
    /// on (the default).
    ///
    /// Fails if `out` has a different length than the column, if a
    /// [`Column::Integers`] mask has a different length than its values, or
    /// if the bins don't fit in `B` (more than 256 bins for `u8`).
    pub fn bin_column<B: BinIndex>(&self, column: Column<'_>, out: &mut [B]) -> Result<()> {
        check_output(out, column.len())?;
        column.check_mask(0)?;
        let max_bin = self.unknown_bin();
        if max_bin > B::MAX {
            return Err(Error::BinIndexTooSmall {
                n_bins: self.n_bins(),
                max_bins: B::MAX + 1,
            });
        }
        bin_column_into(self.binning, &column, out, true);
        Ok(())
    }
}

/// The boundaries or categories of a binning, from [`BinningRef::layout`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum BinLayout<'m> {
    /// Sorted cut points. Bin 1 holds values below `cuts[0]`, bin `i + 1`
    /// values in `[cuts[i - 1], cuts[i])`, and bin `cuts.len() + 1` values
    /// from the last cut up: a value equal to a cut belongs to the upper bin.
    Continuous {
        /// The cut points, increasing.
        cuts: &'m [f64],
    },
    /// Categories: `categories[i]` holds the labels of bin `i + 1` (several
    /// labels may share a bin), as written in the model file.
    Categorical {
        /// The labels of each bin, in bin order.
        categories: Vec<Vec<&'m str>>,
    },
}

/// An integer type bin indexes can be stored in: `u8`, `u16` or `u32`.
/// Smaller types use less memory for large binned datasets.
pub trait BinIndex: Copy + Send + Sync + sealed::Sealed {
    /// The largest bin index this type holds.
    const MAX: usize;
    #[doc(hidden)]
    fn from_bin(bin: u32) -> Self;
    #[doc(hidden)]
    fn index(self) -> usize;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
}

macro_rules! bin_index {
    ($($t:ty),*) => {$(
        impl BinIndex for $t {
            const MAX: usize = <$t>::MAX as usize;
            #[inline(always)]
            fn from_bin(bin: u32) -> Self {
                // Callers check that every bin fits first.
                bin as $t
            }
            #[inline(always)]
            fn index(self) -> usize {
                self as usize
            }
        }
    )*};
}
bin_index!(u8, u16, u32);

/// A term of a model, from [`Ebm::term`] or [`Ebm::terms`].
#[derive(Debug, Clone, Copy)]
pub struct TermRef<'m> {
    term: &'m Term,
    meta: &'m TermMeta,
    std_devs: Option<&'m [f64]>,
    bin_weights: Option<&'m [f64]>,
}

impl<'m> TermRef<'m> {
    /// The term's name: its features' names joined by `" & "`.
    pub fn name(&self) -> &'m str {
        &self.term.name
    }

    /// The feature index of each axis of the score table.
    pub fn features(&self) -> &'m [usize] {
        &self.meta.features
    }

    /// The binning level each axis's feature uses (see
    /// [`FeatureRef::n_levels`]).
    pub fn binning_levels(&self) -> &'m [usize] {
        &self.meta.levels
    }

    /// The score table's shape: the number of bins of each axis, plus a last
    /// axis of [`Ebm::n_scores`] values for multiclass models.
    pub fn shape(&self) -> &'m [usize] {
        &self.meta.shape
    }

    /// The score table, flattened in row-major order (the last axis varies
    /// fastest).
    pub fn scores(&self) -> &'m [f64] {
        &self.term.scores
    }

    /// The standard deviation of each score across bags, with the same
    /// shape as [`scores`](Self::scores), as they were in the model file.
    /// `None` unless the model was loaded with
    /// [`LoadOptions::keep_all_fields`](crate::LoadOptions::keep_all_fields)
    /// and the file has them.
    pub fn standard_deviations(&self) -> Option<&'m [f64]> {
        self.std_devs
    }

    /// The total weight of the training samples in each bin (each cell of a
    /// pair), as `interpret` records it in `bin_weights`: the shape of
    /// [`scores`](Self::scores) without the class axis of multiclass models.
    /// Edits don't change it. `None` unless the model was loaded with
    /// [`LoadOptions::keep_all_fields`](crate::LoadOptions::keep_all_fields)
    /// and the file has them.
    pub fn bin_weights(&self) -> Option<&'m [f64]> {
        self.bin_weights
    }
}

impl Ebm {
    /// One feature, by index.
    pub fn feature(&self, index: usize) -> Option<FeatureRef<'_>> {
        self.features
            .get(index)
            .map(|feature| self.feature_ref(index, feature))
    }

    /// Every feature, in model order.
    pub fn features(&self) -> impl ExactSizeIterator<Item = FeatureRef<'_>> {
        self.features
            .iter()
            .enumerate()
            .map(|(index, feature)| self.feature_ref(index, feature))
    }

    fn feature_ref<'m>(&'m self, index: usize, feature: &'m Feature) -> FeatureRef<'m> {
        FeatureRef {
            index,
            feature,
            used: self.used_features[index],
        }
    }

    /// Number of terms.
    pub fn n_terms(&self) -> usize {
        self.terms.len()
    }

    /// One term, by index.
    pub fn term(&self, index: usize) -> Option<TermRef<'_>> {
        self.terms.get(index).map(|term| self.term_ref(index, term))
    }

    /// Every term, in model order.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = TermRef<'_>> {
        self.terms
            .iter()
            .enumerate()
            .map(|(i, term)| self.term_ref(i, term))
    }

    fn term_ref<'m>(&'m self, index: usize, term: &'m Term) -> TermRef<'m> {
        let meta = &self.term_meta[index];
        let extra = self.extra.as_deref().and_then(|e| e.terms.get(index));
        let table = |key: &str, shape: &[usize]| extra?.get(key)?.table(shape);
        TermRef {
            term,
            meta,
            std_devs: table("standard_deviations", &meta.shape),
            // One weight per cell: multiclass models have no class axis here.
            bin_weights: table("bin_weights", &meta.shape[..meta.features.len()]),
        }
    }

    /// A term's score table, to change in place (the shape is fixed: see
    /// [`TermRef::shape`]). Setting every score to zero removes the term's
    /// effect.
    ///
    /// The term is then marked as edited. Its bagged scores and standard
    /// deviations no longer match, so when the model is written (with
    /// [`LoadOptions::keep_all_fields`](crate::LoadOptions::keep_all_fields))
    /// every bag is written as the edited scores and the standard deviations
    /// as zeros: the file stays consistent and `interpret` can read it.
    pub fn term_scores_mut(&mut self, index: usize) -> Option<&mut [f64]> {
        let term = self.terms.get_mut(index)?;
        self.edited_terms[index] = true;
        Some(&mut term.scores)
    }

    /// The intercept, to change in place: one value per score. When the
    /// model is written, every bag's intercept is written as the edited one.
    pub fn intercept_mut(&mut self) -> &mut [f64] {
        self.intercept_edited = true;
        &mut self.intercept
    }
}
