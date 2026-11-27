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

mod error;
mod json;
mod model;

pub use error::{Error, Result};
pub use json::ClassLabel;
pub use model::{Ebm, Explanation, FeatureKind, Link, Prediction, Task, Value};
