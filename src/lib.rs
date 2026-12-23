//! Inference for Explainable Boosting Machines trained with
//! [InterpretML](https://github.com/interpretml/interpret).
//!
//! Train in Python, export with `ebm.to_json("model.json")`, then load and
//! score in Rust:
//!
//! ```no_run
//! use ebm::{Ebm, Value};
//!
//! let model = Ebm::from_path("model.json")?;
//! let row = [Value::Number(42.0), Value::Text("blue"), Value::Missing];
//! let proba = model.predict_proba(&row)?;
//! let why = model.explain(&row)?; // per-term contributions
//! # Ok::<(), ebm::Error>(())
//! ```
//!
//! For many rows, pass one [`Column`] per feature to the `*_batch` methods:
//!
//! ```no_run
//! use ebm::{Column, Ebm};
//!
//! let model = Ebm::from_path("model.json")?;
//! let age = [42.0, f64::NAN, 37.5]; // NaN = missing
//! let color = [Some("blue"), None, Some("red")];
//! let visits = [1.0, 3.0, 0.0];
//! let columns = [Column::Numbers(&age), Column::Texts(&color), Column::Numbers(&visits)];
//! let proba = model.predict_proba_batch(&columns)?; // n_rows * n_classes, row-major
//! # Ok::<(), ebm::Error>(())
//! ```
//!
//! With the `train` feature (experimental), the `train` module trains models
//! in Rust, without InterpretML.

#![warn(missing_docs)]

mod access;
#[cfg(feature = "arrow")]
mod arrow;
mod batch;
mod binned;
mod error;
mod json;
mod kept;
mod model;
#[cfg(feature = "train")]
pub mod train;
mod uncertainty;
mod write;

pub use access::{BinIndex, BinLayout, BinningRef, FeatureRef, TermRef};
#[cfg(feature = "arrow")]
pub use arrow::arrow_columns;
#[cfg(all(feature = "arrow", feature = "parallel"))]
pub use arrow::arrow_columns_par;
pub use batch::Column;
pub use binned::{BinColumn, Binned};
pub use error::{Error, Result};
pub use json::ClassLabel;
pub use model::{Ebm, Explanation, FeatureKind, Link, LoadOptions, Prediction, Task, Value};
pub use write::WriteOptions;
