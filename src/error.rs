use thiserror::Error;

/// Errors raised while loading a model or scoring a row.
#[derive(Debug, Error)]
pub enum Error {
    #[error("failed to read model file: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),

    /// The JSON parsed, but does not describe a model this crate understands.
    #[error("invalid model: {0}")]
    Format(String),

    #[error("unsupported link function '{0}'")]
    UnsupportedLink(String),

    #[error("got {got} values (or columns) but the model expects {expected} features")]
    RowLength { expected: usize, got: usize },

    #[error("column {column} has {got} rows but column 0 has {expected}")]
    ColumnLength {
        column: usize,
        expected: usize,
        got: usize,
    },

    #[error("this operation needs a classification model")]
    NotClassifier,
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn format_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Format(msg.into()))
}
