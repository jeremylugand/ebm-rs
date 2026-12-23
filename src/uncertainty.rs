//! Scores with their uncertainty: how much they vary between the bags the
//! model averages, each trained on other rows.

use crate::batch::{Column, add_term, output_buffer};
use crate::error::{Error, Result};
use crate::kept::Kept;
use crate::model::{Ebm, Value};

/// A table of each bag, one after another. An edited table is the same for
/// every bag, as in the file written after an edit: it is then here once, and
/// `step` is 0.
struct Bagged<'m> {
    values: &'m [f64],
    step: usize,
}

impl<'m> Bagged<'m> {
    /// The tables `kept` holds for `n_bags` bags, or `edited`. `shape` is
    /// that of one bag's.
    fn new(
        kept: Option<&'m Kept>,
        n_bags: usize,
        shape: &[usize],
        edited: Option<&'m [f64]>,
    ) -> Result<Self> {
        let values = kept.and_then(|kept| kept.table(&[&[n_bags], shape].concat()));
        let values = values.ok_or(Error::NoBaggedScores)?;
        Ok(match edited {
            Some(edited) => Bagged {
                values: edited,
                step: 0,
            },
            None => Bagged {
                values,
                step: values.len() / n_bags,
            },
        })
    }

    fn bag(&self, bag: usize) -> &'m [f64] {
        &self.values[bag * self.step..]
    }
}

/// The scores of every bag of a model with one score per row.
struct Bags<'m> {
    n_bags: usize,
    intercept: Bagged<'m>,
    /// One entry per term.
    terms: Vec<Bagged<'m>>,
}

/// The mean and the standard deviation (of the population, as `interpret`'s)
/// of a row's score in each bag.
fn mean_and_deviation(scores: impl Iterator<Item = f64> + Clone, n_bags: usize) -> [f64; 2] {
    let n = n_bags as f64;
    let mean = scores.clone().sum::<f64>() / n;
    let variance = scores.map(|s| (s - mean) * (s - mean)).sum::<f64>() / n;
    [mean, variance.sqrt()]
}

impl Ebm {
    fn bags(&self) -> Result<Bags<'_>> {
        if self.n_scores() != 1 {
            return Err(Error::SeveralScores(self.n_scores()));
        }
        let extra = self.extra.as_deref().ok_or(Error::NoBaggedScores)?;
        let intercepts = extra.ebm.get("bagged_intercept");
        let n_bags = intercepts.and_then(Kept::len).unwrap_or(0);
        if n_bags == 0 {
            return Err(Error::NoBaggedScores);
        }
        let edited = self.intercept_edited.then_some(self.intercept.as_slice());
        let intercept = Bagged::new(intercepts, n_bags, &[], edited)?;
        let terms = self
            .terms
            .iter()
            .enumerate()
            .map(|(t, term)| {
                let kept = extra.terms[t].get("bagged_scores");
                let edited = self.edited_terms[t].then_some(term.scores.as_slice());
                Bagged::new(kept, n_bags, &self.term_meta[t].shape, edited)
            })
            .collect::<Result<_>>()?;
        Ok(Bags {
            n_bags,
            intercept,
            terms,
        })
    }

    fn predict_with_uncertainty_impl(
        &self,
        columns: &[Column<'_>],
        parallel: bool,
    ) -> Result<Vec<f64>> {
        let bags = self.bags()?;
        let (n, batch) = self.prepare(columns)?;
        let n_bags = bags.n_bags;
        let mut out = output_buffer(n, 2, 0.0)?;
        self.for_each_chunk(&mut out, n, 2, n_bags, parallel, |start, scratch, chunk| {
            let rows = chunk.len() / 2;
            self.bin_chunk(&batch, start, rows, &mut scratch.bins);
            // Bag by bag: the rows' scores in the first, then in the second...
            let mut scores = vec![0.0; rows * n_bags];
            for (bag, scores) in scores.chunks_exact_mut(rows).enumerate() {
                scores.fill(bags.intercept.bag(bag)[0]);
                for (term, bagged) in self.terms.iter().zip(&bags.terms) {
                    add_term(&term.dims, bagged.bag(bag), &scratch.bins, rows, 1, scores);
                }
            }
            for (row, out) in chunk.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let scores = scores[row..].iter().step_by(rows).copied();
                *out = mean_and_deviation(scores, n_bags);
            }
        });
        Ok(out)
    }

    /// The row's raw score and its uncertainty, as `interpret`'s
    /// `predict_with_uncertainty`: the mean and the standard deviation of the
    /// scores of the model's bags, each trained on other rows. These are
    /// scores before the link function (log-odds for a binary classifier).
    ///
    /// The mean is the score of
    /// [`decision_function`](Self::decision_function), to rounding, when the
    /// model is the plain average of its bags: not if they have different
    /// weights, or were left as they were by an edit in `interpret`. Terms edited with [`term_scores_mut`](Self::term_scores_mut) have the
    /// edited scores in every bag, so they add no uncertainty.
    ///
    /// Fails with [`Error::NoBaggedScores`] unless the model was trained by
    /// this crate, or loaded with
    /// [`LoadOptions::keep_all_fields`](crate::LoadOptions::keep_all_fields)
    /// from a file that has the scores of each bag, and with
    /// [`Error::SeveralScores`] for a multiclass model.
    pub fn predict_with_uncertainty(&self, row: &[Value<'_>]) -> Result<[f64; 2]> {
        let bags = self.bags()?;
        self.check_row(row)?;
        Ok(self.with_bins(row, |bins| {
            let scores = (0..bags.n_bags).map(|bag| {
                let terms = self.terms.iter().zip(&bags.terms);
                terms.fold(bags.intercept.bag(bag)[0], |score, (term, bagged)| {
                    score + bagged.bag(bag)[Self::term_offset(term, bins)]
                })
            });
            mean_and_deviation(scores, bags.n_bags)
        }))
    }

    /// [`predict_with_uncertainty`](Self::predict_with_uncertainty) for a
    /// batch: `n_rows * 2` values, row-major, each row's score then its
    /// uncertainty.
    pub fn predict_with_uncertainty_batch(&self, columns: &[Column<'_>]) -> Result<Vec<f64>> {
        self.predict_with_uncertainty_impl(columns, false)
    }

    /// Multi-core
    /// [`predict_with_uncertainty_batch`](Self::predict_with_uncertainty_batch):
    /// same results.
    #[cfg(feature = "parallel")]
    pub fn predict_with_uncertainty_batch_par(&self, columns: &[Column<'_>]) -> Result<Vec<f64>> {
        self.predict_with_uncertainty_impl(columns, true)
    }
}
