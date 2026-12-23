use thiserror::Error;

/// Errors raised while loading a model or scoring a row.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// The model file could not be read.
    #[error("failed to read model file: {0}")]
    Io(#[from] std::io::Error),

    /// The input is not valid JSON.
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),

    /// The JSON parsed, but does not describe a model this crate understands.
    #[error("invalid model: {0}")]
    Format(String),

    /// The model uses a link function this crate does not implement
    /// (for example `probit` or `cloglog`).
    #[error("unsupported link function '{0}'")]
    UnsupportedLink(String),

    #[error("got {got} values (or columns) but the model expects {expected} features")]
    /// A row or batch has a different number of features than the model.
    RowLength {
        /// Number of features the model has.
        expected: usize,
        /// Number of values or columns given.
        got: usize,
    },

    /// The columns of a batch have different lengths.
    #[error("column {column} has {got} rows but column 0 has {expected}")]
    ColumnLength {
        /// Index of the column whose length differs.
        column: usize,
        /// Length of column 0.
        expected: usize,
        /// Length of this column.
        got: usize,
    },

    /// The `missing` mask of a [`Column::Integers`](crate::Column::Integers)
    /// has a different length than its values.
    #[error("column {column} has {values} values but a missing mask of length {mask}")]
    MaskLength {
        /// Index of the column.
        column: usize,
        /// Number of values.
        values: usize,
        /// Length of the mask.
        mask: usize,
    },

    /// The caller-provided output buffer has the wrong number of scores.
    #[error("output buffer has length {got}, expected {expected}")]
    OutputLength {
        /// Number of scores in the batch.
        expected: usize,
        /// Length of the caller's output buffer.
        got: usize,
    },

    /// Scores to turn into predictions aren't a whole number of rows (see
    /// [`Ebm::predict_from_scores`](crate::Ebm::predict_from_scores)).
    #[error("got {got} scores, not a multiple of the model's {n_scores} scores per row")]
    ScoresLength {
        /// Number of scores per row.
        n_scores: usize,
        /// Number of scores given.
        got: usize,
    },

    /// The bin indexes of a binning don't fit in the integer type asked for
    /// (see [`BinningRef::bin_column`](crate::BinningRef::bin_column)).
    #[error("the binning has {n_bins} bins, more than this index type holds ({max_bins})")]
    BinIndexTooSmall {
        /// Number of bins of the binning.
        n_bins: usize,
        /// Number of bins the index type can hold.
        max_bins: usize,
    },

    /// Binned data was scored with a model whose binning differs from the
    /// model that binned it (see [`Ebm::bin_columns`](crate::Ebm::bin_columns)).
    #[error("the data was binned by a model with a different binning")]
    BinnedMismatch,

    /// A batch doesn't fit in the rows of a [`Binned`](crate::Binned) (see
    /// [`Ebm::bin_columns_into`](crate::Ebm::bin_columns_into)).
    #[error("{rows} rows from row {first_row} don't fit in binned data of {n_rows} rows")]
    BinnedRows {
        /// The first row the batch was to fill.
        first_row: usize,
        /// The batch's number of rows.
        rows: usize,
        /// The binned data's number of rows.
        n_rows: usize,
    },

    /// There is no term at this index.
    #[error("no term {index}: the model has {n_terms} terms")]
    NoSuchTerm {
        /// The index asked for.
        index: usize,
        /// Number of terms of the model.
        n_terms: usize,
    },

    /// An Arrow record batch has no column for one of the model's features
    /// (see `Ebm::with_arrow_columns`, feature `arrow`).
    #[error("input has no column named '{0}'")]
    MissingColumn(String),

    /// An Arrow record batch has several columns with a feature's name.
    #[error("input has more than one column named '{0}'")]
    DuplicateColumn(String),

    /// An Arrow column's type or values can't be read as feature values.
    #[error("column '{name}': {reason}")]
    UnsupportedColumn {
        /// The column's name.
        name: String,
        /// Why it can't be read.
        reason: String,
    },

    /// Training was stopped by its cancel flag (see
    /// `EbmTrainer::cancel_flag`, feature `train`).
    #[error("training was cancelled")]
    Cancelled,

    /// The model doesn't have the scores of each of its bags, which
    /// [`Ebm::predict_with_uncertainty`](crate::Ebm::predict_with_uncertainty)
    /// needs.
    #[error(
        "the model has no bagged scores, which uncertainties come from: load it with \
         keep_all_fields, from a file that has them (detail=\"all\" in interpret)"
    )]
    NoBaggedScores,

    /// Uncertainties were asked of a multiclass model: they are those of one
    /// score per row.
    #[error("uncertainties need a model with one score per row, and this one has {0}")]
    SeveralScores(usize),

    /// The batch output is too large to allocate.
    #[error("prediction output is too large to allocate")]
    OutputTooLarge,

    /// A classification-only method (such as `predict_proba`) was called
    /// on a regression model.
    #[error(
        "predict_proba needs a classification model, and this is a regression model: \
         use predict for its predictions"
    )]
    NotClassifier,

    /// The data or settings given to the trainer can't train a model
    /// (feature `train`).
    #[error("cannot train: {0}")]
    Training(String),
}

/// Shorthand for `Result<T, ebm::Error>`.
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn format_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Format(msg.into()))
}
