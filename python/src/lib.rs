//! Python bindings for the `ebm` crate.
//!
//! This module is the low-level layer. The public Python API, which detects
//! numpy / pandas / polars / pyarrow inputs and shapes the results, lives in
//! `ebm_rs/__init__.py` and calls into the functions here.
//!
//! Inputs arrive in one of three forms:
//! * a single row: a dict (feature name -> value) or a sequence in feature order;
//! * a list of column specs, one per feature (built by the Python layer from
//!   numpy arrays and pandas DataFrames);
//! * any object implementing the Arrow PyCapsule stream interface
//!   (`__arrow_c_stream__`): polars and pyarrow tables, DuckDB results, ...
//!
//! Batch scoring releases the GIL.

use std::borrow::Cow;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type, DecimalType, Float64Type,
    Int32Type, Int64Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Schema};
use ebm::{ClassLabel, Column, Ebm, FeatureKind, Link, Prediction, Task, Value};
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PyMapping, PySequence, PySet, PyString,
    PyTuple,
};
use pyo3_arrow::{PyRecordBatch, PyTable};

fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// What a batch call computes.
#[derive(Clone, Copy)]
enum Op {
    DecisionFunction,
    PredictProba,
    Predict,
    Explain,
}

impl Op {
    fn parse(s: &str) -> PyResult<Self> {
        Ok(match s {
            "decision_function" => Op::DecisionFunction,
            "predict_proba" => Op::PredictProba,
            "predict" => Op::Predict,
            "explain" => Op::Explain,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown operation '{other}'"
                )));
            }
        })
    }
}

/// Batch results before they become a numpy array.
enum Output {
    Floats(Vec<f64>),
    /// Class indexes, for `predict` on a classifier.
    Classes(Vec<i64>),
}

/// A Python value read for one feature: a plain value (borrowing the Python
/// string, if any), or text made from an object, owned.
enum Read<'a> {
    Value(Value<'a>),
    Text(String),
}

impl Read<'_> {
    fn value(&self) -> Value<'_> {
        match self {
            Read::Value(v) => *v,
            Read::Text(s) => Value::Text(s),
        }
    }
}

/// Read one Python value for a feature the way interpret does:
/// * `None`, `pd.NA`, `pd.NaT` are missing; strings are text; Python and numpy
///   floats are numbers; Python and numpy ints (and bools) are exact integers.
/// * bytes are ASCII text, as numpy's conversion to str requires.
/// * Any other object is, for a categorical feature, its `str()` (interpret
///   refuses containers and objects without their own `__str__`), and for a
///   continuous feature `float(obj)`, or else its `str()` parsed as a number.
///   So `Decimal("2.50")` is the category "2.50" but the number 2.5.
/// * Containers (lists, tuples, dicts, sets, ...) are refused for any feature.
fn read_value<'a>(obj: &'a Bound<'_, PyAny>, categorical: bool) -> PyResult<Read<'a>> {
    let plain = |v| Ok(Read::Value(v));
    if obj.is_none() {
        return plain(Value::Missing);
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return plain(Value::Text(s.to_str()?));
    }
    if let Ok(f) = obj.cast::<PyFloat>() {
        return plain(Value::Number(f.value()));
    }
    // Integers stay exact (bool is an int: True is 1). Beyond i128: their
    // digits for a categorical feature, else a float (OverflowError past ~1e308,
    // as in interpret).
    if obj.cast::<PyInt>().is_ok() {
        return match obj.extract::<i128>() {
            Ok(n) => plain(Value::Integer(n)),
            Err(_) if categorical => Ok(Read::Text(obj.str()?.to_str()?.to_owned())),
            Err(_) => plain(Value::Number(obj.extract::<f64>()?)),
        };
    }
    let ty = obj.get_type();
    let name = ty.name()?;
    let name = name.to_str()?;
    if name == "MaskedConstant" && ty.module()?.to_str()? == "numpy.ma.core" {
        return plain(Value::Missing);
    }
    let numpy = ty
        .module()
        .is_ok_and(|m| m.to_str().is_ok_and(|m| m == "numpy"));
    if numpy
        && (name.starts_with("int")
            || name.starts_with("uint")
            || matches!(name, "longlong" | "ulonglong"))
    {
        // On older CPython versions the abi3 i128 extractor only accepts
        // Python ints. NumPy's __index__ provides one without losing bits.
        let n = obj.call_method0("__index__")?.extract::<i128>()?;
        return plain(Value::Integer(n));
    }
    if numpy
        && ["float", "half", "single", "double", "longdouble", "bool"]
            .iter()
            .any(|p| name.starts_with(p))
    {
        return plain(Value::Number(obj.extract::<f64>()?));
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        return match std::str::from_utf8(b.as_bytes()) {
            Ok(text) if text.is_ascii() => Ok(Read::Text(text.to_owned())),
            _ => Err(PyValueError::new_err(
                "bytes values must be ASCII (as in interpret, which converts them with numpy)",
            )),
        };
    }
    if name == "NAType" || name == "NaTType" {
        return plain(Value::Missing);
    }
    if obj.is_instance_of::<PyList>()
        || obj.is_instance_of::<PyTuple>()
        || obj.is_instance_of::<PyDict>()
        || obj.is_instance_of::<PySet>()
        || obj.is_instance_of::<PyFrozenSet>()
        || ["range", "bytearray", "memoryview"].contains(&name)
    {
        return Err(PyTypeError::new_err(format!(
            "unsupported value of type '{name}': expected a number, a string or None \
             (each column must be 1-D, and each row a flat sequence)"
        )));
    }
    if categorical {
        // interpret converts these numpy scalars with str() before refusing
        // containers (numpy scalars define __getitem__).
        if numpy && (name == "datetime64" || name == "timedelta64") {
            return Ok(Read::Text(obj.str()?.to_str()?.to_owned()));
        }
        let refused = name == "complex"
            || name == "ellipsis"
            || ty.hasattr("__iter__")?
            || ty.hasattr("__getitem__")?
            || ty.hasattr("__contains__")?
            || ty
                .getattr("__str__")?
                .is(&obj.py().get_type::<PyAny>().getattr("__str__")?);
        if refused {
            return Err(PyTypeError::new_err(format!(
                "unsupported value of type '{name}' for a categorical feature: \
                 interpret refuses containers and objects without their own __str__"
            )));
        }
        return Ok(Read::Text(obj.str()?.to_str()?.to_owned()));
    }
    if numpy && name == "timedelta64" {
        return Err(PyTypeError::new_err(
            "a numpy timedelta64 can't be a continuous value (interpret refuses it too)",
        ));
    }
    if let Ok(x) = obj.extract::<f64>() {
        return plain(Value::Number(x));
    }
    Ok(Read::Text(obj.str()?.to_str()?.to_owned()))
}

fn not_rows() -> PyErr {
    PyValueError::new_err(
        "expected a list of rows (rows x features); use the *_one methods for a single row",
    )
}

/// The scored model, shared by every Python thread.
#[pyclass(frozen, module = "ebm_rs._ebm_rs", name = "Model")]
struct Model {
    inner: Arc<Ebm>,
    /// Reused Python keys for single-row dictionary lookups.
    feature_keys: Vec<Py<PyString>>,
    /// Class labels as Python objects (empty for regression).
    classes: Vec<Py<PyAny>>,
}

fn class_to_py(py: Python<'_>, c: &ClassLabel) -> PyResult<Py<PyAny>> {
    Ok(match c {
        ClassLabel::Bool(b) => b.into_pyobject(py)?.to_owned().into_any().unbind(),
        ClassLabel::Int(i) => i.into_pyobject(py)?.into_any().unbind(),
        ClassLabel::Float(x) => x.into_pyobject(py)?.into_any().unbind(),
        ClassLabel::Str(s) => s.into_pyobject(py)?.into_any().unbind(),
        other => return Err(value_error(format!("unsupported class label {other:?}"))),
    })
}

fn repeat_output<T: Copy>(row: &[T], n: usize) -> ebm::Result<Vec<T>> {
    let len = row.len().checked_mul(n).ok_or(ebm::Error::OutputTooLarge)?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| ebm::Error::OutputTooLarge)?;
    if let [value] = row {
        out.resize(n, *value);
    } else {
        for _ in 0..n {
            out.extend_from_slice(row);
        }
    }
    Ok(out)
}

impl Model {
    /// Score prepared columns without the GIL and shape the result.
    fn score_prepared(
        &self,
        py: Python<'_>,
        op: Op,
        prepared: &[Prepared<'_>],
        parallel: bool,
        n_rows: usize,
    ) -> PyResult<Py<PyAny>> {
        // Values borrow the text owned by their Read, so collect them first.
        let values: Vec<Vec<Value<'_>>> = prepared
            .iter()
            .map(|p| match p {
                Prepared::Codes(_, reads) | Prepared::Objects(ObjectColumn::Values(reads)) => {
                    reads.iter().map(Read::value).collect()
                }
                _ => Vec::new(),
            })
            .collect();
        let columns: Vec<Column> = prepared
            .iter()
            .zip(&values)
            .map(|(p, values)| match p {
                Prepared::Numbers(v) => Column::Numbers(v),
                Prepared::Integers(v, missing) => Column::Integers {
                    values: v,
                    missing: *missing,
                },
                Prepared::Codes(codes, _) => Column::Codes {
                    codes,
                    categories: values,
                },
                Prepared::Objects(ObjectColumn::Numbers(v)) => Column::Numbers(v),
                Prepared::Objects(ObjectColumn::Integers(v, missing)) => Column::Integers {
                    values: v,
                    missing: missing.as_deref(),
                },
                Prepared::Objects(ObjectColumn::Values(_)) => Column::Values(values),
            })
            .collect();
        let n = columns.first().map_or(n_rows, Column::len);
        let out = py
            .detach(|| self.run(op, &columns, parallel, n))
            .map_err(value_error)?;
        self.to_numpy(py, op, out, n)
    }

    fn new(py: Python<'_>, ebm: Ebm) -> PyResult<Self> {
        let feature_keys = ebm
            .feature_names()
            .map(|name| PyString::new(py, name).unbind())
            .collect();
        let classes = match ebm.task() {
            Task::Classification { classes } => classes
                .iter()
                .map(|c| class_to_py(py, c))
                .collect::<PyResult<_>>()?,
            Task::Regression => Vec::new(),
            other => return Err(value_error(format!("unsupported task {other:?}"))),
        };
        Ok(Model {
            inner: Arc::new(ebm),
            feature_keys,
            classes,
        })
    }

    /// The row's values in feature order, from a mapping or a sequence.
    fn row<'py>(&self, row: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let n = self.inner.n_features();
        if let Ok(d) = row.cast::<PyDict>() {
            let mut items = Vec::with_capacity(n);
            for key in &self.feature_keys {
                let key = key.bind(row.py());
                let value = d.get_item(key)?.ok_or_else(|| {
                    PyKeyError::new_err(format!(
                        "row has no value for feature '{}'",
                        key.to_string_lossy()
                    ))
                })?;
                items.push(value);
            }
            return Ok(items);
        }
        let check_len = |len| {
            if len == n {
                Ok(())
            } else {
                Err(PyValueError::new_err(format!(
                    "row has {len} values but the model has {n} features"
                )))
            }
        };
        if let Ok(list) = row.cast_exact::<PyList>() {
            check_len(list.len())?;
            return Ok(list.iter().collect());
        }
        if let Ok(tuple) = row.cast_exact::<PyTuple>() {
            check_len(tuple.len())?;
            return Ok(tuple.iter().collect());
        }
        if let Ok(mapping) = row.cast::<PyMapping>() {
            return self
                .inner
                .feature_names()
                .map(|name| mapping.get_item(name))
                .collect();
        }
        if row.is_instance_of::<PyString>() || row.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(
                "expected a row of feature values, got text",
            ));
        }
        let ty = row.get_type();
        if ty.name()?.to_str()? == "Series" {
            let module = ty.module()?;
            let module = module.to_str()?;
            if module == "pandas" || module.starts_with("pandas.") {
                return Err(PyValueError::new_err(
                    "a pandas Series is unsupported as input; pass a list or dict",
                ));
            }
        }
        check_len(row.len()?)?;
        (0..n).map(|i| row.get_item(i)).collect()
    }

    /// Run `f` on the row converted to `Value`s.
    fn with_row<T>(
        &self,
        row: &Bound<'_, PyAny>,
        f: impl FnOnce(&[Value<'_>]) -> PyResult<T>,
    ) -> PyResult<T> {
        let items = self.row(row)?;
        let mut values = Vec::with_capacity(items.len());
        let mut owned_text = Vec::new();
        for (j, item) in items.iter().enumerate() {
            let value = match read_value(item, self.categorical(j))? {
                Read::Value(value) => value,
                Read::Text(text) => {
                    // Set the reference once the strings are in their final storage.
                    owned_text.push((j, text));
                    Value::Missing
                }
            };
            values.push(value);
        }
        for (j, text) in &owned_text {
            values[*j] = Value::Text(text);
        }
        f(&values)
    }

    /// Whether feature `j` is nominal or ordinal.
    fn categorical(&self, j: usize) -> bool {
        self.inner
            .feature_kind(j)
            .is_some_and(|k| k != FeatureKind::Continuous)
    }

    fn scores_to_py(&self, py: Python<'_>, scores: &[f64]) -> PyResult<Py<PyAny>> {
        Ok(if scores.len() == 1 {
            scores[0].into_pyobject(py)?.into_any().unbind()
        } else {
            PyList::new(py, scores)?.into_any().unbind()
        })
    }

    /// Score prepared columns; called without the GIL.
    fn run(
        &self,
        op: Op,
        columns: &[Column<'_>],
        parallel: bool,
        n_rows: usize,
    ) -> ebm::Result<Output> {
        if columns.is_empty() && n_rows > 0 {
            return self.run_without_features(op, n_rows);
        }
        let m = &*self.inner;
        Ok(match (op, parallel) {
            (Op::DecisionFunction, true) => Output::Floats(m.decision_function_batch_par(columns)?),
            (Op::DecisionFunction, false) => Output::Floats(m.decision_function_batch(columns)?),
            (Op::PredictProba, true) => Output::Floats(m.predict_proba_batch_par(columns)?),
            (Op::PredictProba, false) => Output::Floats(m.predict_proba_batch(columns)?),
            (Op::Explain, true) => Output::Floats(m.explain_batch_par(columns)?),
            (Op::Explain, false) => Output::Floats(m.explain_batch(columns)?),
            (Op::Predict, par) => {
                let preds = if par {
                    m.predict_batch_par(columns)?
                } else {
                    m.predict_batch(columns)?
                };
                match m.task() {
                    Task::Classification { classes } => Output::Classes(
                        preds
                            .iter()
                            .map(|p| match p {
                                Prediction::Class(c) => {
                                    classes.iter().position(|x| std::ptr::eq(x, *c)).unwrap() as i64
                                }
                                _ => unreachable!("a classifier predicts classes"),
                            })
                            .collect(),
                    ),
                    Task::Regression => Output::Floats(
                        preds
                            .iter()
                            .map(|p| match p {
                                Prediction::Value(v) => *v,
                                _ => unreachable!("a regressor predicts values"),
                            })
                            .collect(),
                    ),
                    _ => unreachable!("the bindings rejected this task when loading the model"),
                }
            }
        })
    }

    fn run_without_features(&self, op: Op, n: usize) -> ebm::Result<Output> {
        Ok(match op {
            Op::DecisionFunction => Output::Floats(repeat_output(self.inner.intercept(), n)?),
            Op::PredictProba => Output::Floats(repeat_output(&self.inner.predict_proba(&[])?, n)?),
            Op::Predict => match self.inner.predict(&[])? {
                Prediction::Value(value) => Output::Floats(repeat_output(&[value], n)?),
                Prediction::Class(class) => {
                    let Task::Classification { classes } = self.inner.task() else {
                        unreachable!()
                    };
                    let index = classes.iter().position(|c| std::ptr::eq(c, class)).unwrap();
                    Output::Classes(repeat_output(&[index as i64], n)?)
                }
                _ => unreachable!("predictions are classes or values"),
            },
            Op::Explain => Output::Floats(Vec::new()),
        })
    }

    /// Values per row of the result of `op`.
    fn width(&self, op: Op) -> usize {
        let k = self.inner.n_scores();
        match op {
            Op::DecisionFunction => k,
            Op::PredictProba => {
                if self.inner.link() == Link::Logit {
                    2
                } else {
                    k
                }
            }
            Op::Predict => 1,
            Op::Explain => self.inner.term_names().count() * k,
        }
    }

    /// Shape results as interpret does: (n,) when there is one value per row,
    /// (n, k) for multiclass scores and probabilities, (n, terms[, k]) for
    /// explanations.
    fn to_numpy(&self, py: Python<'_>, op: Op, out: Output, n: usize) -> PyResult<Py<PyAny>> {
        let k = self.inner.n_scores();
        let shape: Vec<usize> = match op {
            Op::Predict => vec![n],
            Op::PredictProba => vec![n, self.width(op)],
            Op::Explain if k == 1 => vec![n, self.inner.term_names().count()],
            Op::Explain => vec![n, self.inner.term_names().count(), k],
            _ if self.width(op) == 1 => vec![n],
            _ => vec![n, self.width(op)],
        };
        Ok(match out {
            Output::Floats(v) => v.into_pyarray(py).reshape(shape)?.into_any().unbind(),
            Output::Classes(v) => v.into_pyarray(py).reshape(shape)?.into_any().unbind(),
        })
    }
}

/// A column borrowed as plain Rust data, so scoring can run without the GIL.
enum Prepared<'a> {
    Numbers(&'a [f64]),
    Integers(&'a [i64], Option<&'a [bool]>),
    Codes(&'a [i32], Vec<Read<'a>>),
    Objects(ObjectColumn<'a>),
}

/// A column of Python objects, converted value by value. When every value is
/// a float (or every value an int that fits i64), missing values aside, it
/// becomes a typed column so it bins with the fast loops; each value keeps its
/// own type either way, so the result is the same as binning value by value.
enum ObjectColumn<'a> {
    Numbers(Vec<f64>),
    Integers(Vec<i64>, Option<Vec<bool>>),
    Values(Vec<Read<'a>>),
}

fn object_column<'a>(
    items: &'a [Bound<'_, PyAny>],
    categorical: bool,
) -> PyResult<ObjectColumn<'a>> {
    if items
        .iter()
        .all(|o| o.is_none() || o.cast::<PyFloat>().is_ok())
    {
        let floats = items
            .iter()
            .map(|o| o.cast::<PyFloat>().map_or(f64::NAN, |f| f.value()))
            .collect();
        return Ok(ObjectColumn::Numbers(floats));
    }
    if items
        .iter()
        .all(|o| o.is_none() || o.cast::<PyInt>().is_ok())
    {
        let ints: Option<Vec<i64>> = items
            .iter()
            .map(|o| {
                if o.is_none() {
                    Some(0)
                } else {
                    o.extract::<i64>().ok()
                }
            })
            .collect();
        if let Some(ints) = ints {
            let missing = items
                .iter()
                .any(|o| o.is_none())
                .then(|| items.iter().map(|o| o.is_none()).collect());
            return Ok(ObjectColumn::Integers(ints, missing));
        }
    }
    Ok(ObjectColumn::Values(
        items
            .iter()
            .map(|o| read_value(o, categorical))
            .collect::<PyResult<_>>()?,
    ))
}

/// A column spec from the Python layer, before borrowing it as a `Column`.
enum Spec<'py> {
    Numbers(PyReadonlyArray1<'py, f64>),
    /// Values, and optional missing flags.
    Integers(
        PyReadonlyArray1<'py, i64>,
        Option<PyReadonlyArray1<'py, bool>>,
    ),
    Codes(PyReadonlyArray1<'py, i32>, Vec<Bound<'py, PyAny>>),
    Values(Vec<Bound<'py, PyAny>>),
}

fn parse_spec<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Spec<'py>> {
    if let Ok(t) = obj.cast::<PyTuple>() {
        let kind: String = t.get_item(0)?.extract()?;
        return match kind.as_str() {
            "numbers" => Ok(Spec::Numbers(t.get_item(1)?.extract()?)),
            "integers" => {
                let mask = t.get_item(2)?;
                let mask = if mask.is_none() {
                    None
                } else {
                    Some(mask.extract()?)
                };
                Ok(Spec::Integers(t.get_item(1)?.extract()?, mask))
            }
            "codes" => {
                let codes = t.get_item(1)?.extract()?;
                let cats = t.get_item(2)?.cast::<PyList>()?.iter().collect();
                Ok(Spec::Codes(codes, cats))
            }
            "values" => Ok(Spec::Values(
                t.get_item(1)?.cast::<PyList>()?.iter().collect(),
            )),
            other => Err(PyValueError::new_err(format!(
                "unknown column kind '{other}'"
            ))),
        };
    }
    Err(PyTypeError::new_err("column spec must be a tuple"))
}

/// An Arrow column converted to something a `Column` can borrow.
enum ArrowCol<'a> {
    Numbers(Cow<'a, [f64]>),
    Integers(Cow<'a, [i64]>, Option<Vec<bool>>),
    Values(Vec<Value<'a>>),
    Texts(Vec<Option<&'a str>>),
    Codes(Vec<i32>, Vec<Value<'a>>),
}

impl ArrowCol<'_> {
    fn as_column(&self) -> Column<'_> {
        match self {
            ArrowCol::Numbers(v) => Column::Numbers(v),
            ArrowCol::Integers(values, missing) => Column::Integers {
                values,
                missing: missing.as_deref(),
            },
            ArrowCol::Values(v) => Column::Values(v),
            ArrowCol::Texts(v) => Column::Texts(v),
            ArrowCol::Codes(codes, categories) => Column::Codes { codes, categories },
        }
    }
}

/// Text and binary Arrow arrays as text; binary values must be ASCII, as for
/// Python bytes. `None` if the array holds neither.
fn arrow_strings(arr: &dyn Array) -> Option<Result<Vec<Option<&str>>, String>> {
    fn ascii(b: Option<&[u8]>) -> Result<Option<&str>, String> {
        b.map(|b| match std::str::from_utf8(b) {
            Ok(s) if s.is_ascii() => Ok(s),
            _ => Err("binary values must be ASCII, as for Python bytes".to_string()),
        })
        .transpose()
    }
    Some(match arr.data_type() {
        DataType::Utf8 => Ok(arr.as_string::<i32>().iter().collect()),
        DataType::LargeUtf8 => Ok(arr.as_string::<i64>().iter().collect()),
        DataType::Utf8View => Ok(arr.as_string_view().iter().collect()),
        DataType::Binary => arr.as_binary::<i32>().iter().map(ascii).collect(),
        DataType::LargeBinary => arr.as_binary::<i64>().iter().map(ascii).collect(),
        DataType::BinaryView => arr.as_binary_view().iter().map(ascii).collect(),
        _ => return None,
    })
}

fn arrow_numbers(arr: &dyn Array) -> Result<Cow<'_, [f64]>, String> {
    if let DataType::Float64 = arr.data_type() {
        let a = arr.as_primitive::<Float64Type>();
        if a.null_count() == 0 {
            return Ok(Cow::Borrowed(a.values()));
        }
    }
    let cast = arrow_cast::cast(arr, &DataType::Float64).map_err(|e| e.to_string())?;
    let a = cast.as_primitive::<Float64Type>();
    Ok(Cow::Owned(
        (0..a.len())
            .map(|i| if a.is_null(i) { f64::NAN } else { a.value(i) })
            .collect(),
    ))
}

/// An integer Arrow array as an i64 column, with missing flags if it has nulls.
fn arrow_integers(arr: &dyn Array) -> Result<ArrowCol<'_>, String> {
    let missing = (arr.null_count() > 0).then(|| (0..arr.len()).map(|i| arr.is_null(i)).collect());
    if let DataType::Int64 = arr.data_type() {
        return Ok(ArrowCol::Integers(
            Cow::Borrowed(arr.as_primitive::<Int64Type>().values()),
            missing,
        ));
    }
    let cast = arrow_cast::cast(arr, &DataType::Int64).map_err(|e| e.to_string())?;
    let values = cast.as_primitive::<Int64Type>().values().to_vec();
    Ok(ArrowCol::Integers(Cow::Owned(values), missing))
}

/// An integer Arrow array (any width, signed or not) as exact values.
fn arrow_integer_values(arr: &dyn Array) -> Result<Vec<Value<'static>>, String> {
    let exact = |v: Option<i128>| v.map_or(Value::Missing, Value::Integer);
    if let DataType::UInt64 = arr.data_type() {
        let a = arr.as_primitive::<UInt64Type>();
        return Ok(a.iter().map(|v| exact(v.map(i128::from))).collect());
    }
    let cast = arrow_cast::cast(arr, &DataType::Int64).map_err(|e| e.to_string())?;
    let a = cast.as_primitive::<Int64Type>();
    Ok(a.iter().map(|v| exact(v.map(i128::from))).collect())
}

/// Preserve the scale and exact digits that Python's Decimal exposes to the scorer.
fn arrow_decimal_strings<T: DecimalType>(arr: &dyn Array, scale: i8) -> ArrayRef {
    let array = arr.as_primitive::<T>();
    let strings: LargeStringArray = array
        .iter()
        .map(|value| {
            value.map(|value| {
                if (0..=6).contains(&scale) {
                    return T::format_decimal(value, 0, scale);
                }
                let unscaled = T::format_decimal(value, 0, 0);
                let (sign, digits) = unscaled
                    .strip_prefix('-')
                    .map_or(("", unscaled.as_str()), |text| ("-", text));
                let exponent = digits.len() as i32 - 1 - i32::from(scale);
                if scale >= 0 && exponent >= -6 {
                    T::format_decimal(value, 0, scale)
                } else {
                    let (first, rest) = digits.split_at(1);
                    let dot = if rest.is_empty() { "" } else { "." };
                    format!("{sign}{first}{dot}{rest}E{exponent:+}")
                }
            })
        })
        .collect();
    Arc::new(strings)
}

fn normalize_arrow_decimals(arr: &dyn Array) -> Option<ArrayRef> {
    Some(match arr.data_type() {
        DataType::Decimal32(_, scale) => arrow_decimal_strings::<Decimal32Type>(arr, *scale),
        DataType::Decimal64(_, scale) => arrow_decimal_strings::<Decimal64Type>(arr, *scale),
        DataType::Decimal128(_, scale) => arrow_decimal_strings::<Decimal128Type>(arr, *scale),
        DataType::Decimal256(_, scale) => arrow_decimal_strings::<Decimal256Type>(arr, *scale),
        DataType::Dictionary(_, value_type) if value_type.is_decimal() => {
            let dict = arr.as_any_dictionary();
            dict.with_values(normalize_arrow_decimals(dict.values().as_ref())?)
        }
        _ => return None,
    })
}

fn convert_arrow<'a>(name: &str, arr: &'a ArrayRef) -> Result<ArrowCol<'a>, String> {
    let arr = arr.as_ref();
    if let Some(texts) = arrow_strings(arr) {
        return Ok(ArrowCol::Texts(
            texts.map_err(|e| format!("column '{name}': {e}"))?,
        ));
    }
    match arr.data_type() {
        DataType::Dictionary(_, value_type) => {
            let dict = arr.as_any_dictionary();
            let keys =
                arrow_cast::cast(dict.keys(), &DataType::Int32).map_err(|e| e.to_string())?;
            let keys = keys.as_primitive::<Int32Type>();
            let codes = (0..keys.len())
                .map(|i| if keys.is_null(i) { -1 } else { keys.value(i) })
                .collect();
            let values = dict.values().as_ref();
            let categories = if let Some(texts) = arrow_strings(values) {
                texts
                    .map_err(|e| format!("column '{name}': {e}"))?
                    .into_iter()
                    .map(|t| t.map_or(Value::Missing, Value::Text))
                    .collect()
            } else if value_type.is_integer() {
                arrow_integer_values(values)?
            } else if matches!(value_type.as_ref(), DataType::Null) {
                vec![Value::Missing; values.len()]
            } else if value_type.is_numeric() || matches!(value_type.as_ref(), DataType::Boolean) {
                arrow_numbers(values)?
                    .iter()
                    .map(|&x| Value::Number(x))
                    .collect()
            } else {
                return Err(format!(
                    "column '{name}': unsupported dictionary values of type {value_type}"
                ));
            };
            Ok(ArrowCol::Codes(codes, categories))
        }
        DataType::Null => Ok(ArrowCol::Numbers(Cow::Owned(vec![f64::NAN; arr.len()]))),
        DataType::UInt64 => {
            // Values past i64::MAX can't go in an i64 column: keep them exact as values.
            let a = arr.as_primitive::<UInt64Type>();
            if a.iter().flatten().all(|v| i64::try_from(v).is_ok()) {
                arrow_integers(arr)
            } else {
                Ok(ArrowCol::Values(arrow_integer_values(arr)?))
            }
        }
        dt if dt.is_integer() => arrow_integers(arr),
        dt if dt.is_numeric() || matches!(dt, DataType::Boolean) => {
            Ok(ArrowCol::Numbers(arrow_numbers(arr)?))
        }
        dt => Err(format!("column '{name}': unsupported type {dt}")),
    }
}

fn arrow_feature_indexes<'a>(
    schema: &Schema,
    names: impl Iterator<Item = &'a str>,
) -> Result<Vec<usize>, String> {
    names
        .map(|name| {
            let mut matches = schema
                .fields()
                .iter()
                .enumerate()
                .filter(|(_, f)| f.name() == name);
            let (index, _) = matches
                .next()
                .ok_or_else(|| format!("input has no column named '{name}'"))?;
            if matches.next().is_some() {
                return Err(format!("input has more than one column named '{name}'"));
            }
            Ok(index)
        })
        .collect()
}

/// Score one record batch with feature columns selected by the stream schema.
fn score_record_batch(
    model: &Model,
    op: Op,
    batch: &RecordBatch,
    indexes: &[usize],
    parallel: bool,
) -> Result<Output, String> {
    let normalized: Vec<_> = indexes
        .iter()
        .map(|&idx| normalize_arrow_decimals(batch.column(idx).as_ref()))
        .collect();
    let cols = indexes
        .iter()
        .zip(&normalized)
        .zip(model.inner.feature_names())
        .map(|((&idx, normalized), name)| {
            convert_arrow(
                name,
                normalized.as_ref().unwrap_or_else(|| batch.column(idx)),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let columns: Vec<Column> = cols.iter().map(ArrowCol::as_column).collect();
    model
        .run(op, &columns, parallel, batch.num_rows())
        .map_err(|e| e.to_string())
}

#[pymethods]
impl Model {
    /// Load a model from the JSON written by interpret's `ebm.to_json(path)`.
    #[staticmethod]
    fn from_json_path(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let ebm = py.detach(|| Ebm::from_path(&path)).map_err(value_error)?;
        Model::new(py, ebm)
    }

    /// Load a model from a JSON string in interpret's `to_json` format.
    #[staticmethod]
    fn from_json_str(py: Python<'_>, json: &str) -> PyResult<Self> {
        let ebm = Ebm::from_json_str(json).map_err(value_error)?;
        Model::new(py, ebm)
    }

    #[getter]
    fn feature_names(&self) -> Vec<String> {
        self.inner.feature_names().map(String::from).collect()
    }

    #[getter]
    fn feature_types(&self) -> Vec<&'static str> {
        (0..self.inner.n_features())
            .map(|i| match self.inner.feature_kind(i).unwrap() {
                FeatureKind::Continuous => "continuous",
                FeatureKind::Nominal => "nominal",
                FeatureKind::Ordinal => "ordinal",
            })
            .collect()
    }

    #[getter]
    fn term_names(&self) -> Vec<String> {
        self.inner.term_names().map(String::from).collect()
    }

    #[getter]
    fn classes(&self, py: Python<'_>) -> Option<Vec<Py<PyAny>>> {
        match self.inner.task() {
            Task::Classification { .. } => {
                Some(self.classes.iter().map(|c| c.clone_ref(py)).collect())
            }
            _ => None,
        }
    }

    #[getter]
    fn task(&self) -> &'static str {
        match self.inner.task() {
            Task::Classification { .. } => "classification",
            Task::Regression => "regression",
            _ => unreachable!("the bindings rejected this task when loading the model"),
        }
    }

    #[getter]
    fn link(&self) -> &'static str {
        self.inner.link().name()
    }

    #[getter]
    fn intercept(&self) -> Vec<f64> {
        self.inner.intercept().to_vec()
    }

    #[getter]
    fn n_scores(&self) -> usize {
        self.inner.n_scores()
    }

    // ---- single rows --------------------------------------------------

    fn decision_function_one(&self, py: Python<'_>, row: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let scores = self.with_row(row, |v| {
            self.inner.decision_function(v).map_err(value_error)
        })?;
        self.scores_to_py(py, &scores)
    }

    fn predict_proba_one(&self, row: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        self.with_row(row, |v| self.inner.predict_proba(v).map_err(value_error))
    }

    fn predict_one(&self, py: Python<'_>, row: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.with_row(row, |v| {
            match self.inner.predict(v).map_err(value_error)? {
                Prediction::Value(x) => Ok(x.into_pyobject(py)?.into_any().unbind()),
                Prediction::Class(c) => {
                    let Task::Classification { classes } = self.inner.task() else {
                        unreachable!()
                    };
                    let i = classes.iter().position(|x| std::ptr::eq(x, c)).unwrap();
                    Ok(self.classes[i].clone_ref(py))
                }
                _ => unreachable!("predictions are classes or values"),
            }
        })
    }

    fn explain_one<'py>(
        &self,
        py: Python<'py>,
        row: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let exp = self.with_row(row, |v| self.inner.explain(v).map_err(value_error))?;
        let out = PyDict::new(py);
        for (name, c) in self.inner.term_names().zip(&exp.contributions) {
            if out.contains(name)? {
                return Err(PyValueError::new_err(format!(
                    "more than one term is named '{name}'; use explain for contributions by position"
                )));
            }
            out.set_item(name, self.scores_to_py(py, c)?)?;
        }
        Ok(out)
    }

    // ---- batches ------------------------------------------------------

    /// Score a batch given as one column spec per feature, in feature order:
    /// `("numbers", float64 array)`, `("integers", int64 array, bool mask or
    /// None)`, `("codes", int32 array, [categories])` or `("values", [python values])`.
    #[pyo3(signature = (op, specs, parallel = true, n_rows = 0))]
    fn score_columns(
        &self,
        py: Python<'_>,
        op: &str,
        specs: &Bound<'_, PyList>,
        parallel: bool,
        n_rows: usize,
    ) -> PyResult<Py<PyAny>> {
        let op = Op::parse(op)?;
        let n_features = self.inner.n_features();
        if specs.len() != n_features {
            return Err(PyValueError::new_err(format!(
                "got {} columns but the model has {n_features} features",
                specs.len()
            )));
        }
        let specs = specs
            .iter()
            .map(|s| parse_spec(&s))
            .collect::<PyResult<Vec<_>>>()?;

        let prepared = specs
            .iter()
            .enumerate()
            .map(|(j, s)| {
                let categorical = self.categorical(j);
                Ok(match s {
                    Spec::Numbers(a) => Prepared::Numbers(a.as_slice().map_err(value_error)?),
                    Spec::Integers(a, mask) => Prepared::Integers(
                        a.as_slice().map_err(value_error)?,
                        mask.as_ref()
                            .map(|m| m.as_slice().map_err(value_error))
                            .transpose()?,
                    ),
                    Spec::Codes(codes, cats) => Prepared::Codes(
                        codes.as_slice().map_err(value_error)?,
                        cats.iter()
                            .map(|o| read_value(o, categorical))
                            .collect::<PyResult<_>>()?,
                    ),
                    Spec::Values(items) => Prepared::Objects(object_column(items, categorical)?),
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.score_prepared(py, op, &prepared, parallel, n_rows)
    }

    /// Score a list (or tuple) of rows, each a sequence of values in feature
    /// order. Values are read straight into columns and binned value by value,
    /// exactly as single rows are: no type is inferred from other rows.
    #[pyo3(signature = (op, rows, parallel = true))]
    fn score_rows(
        &self,
        py: Python<'_>,
        op: &str,
        rows: &Bound<'_, PyAny>,
        parallel: bool,
    ) -> PyResult<Py<PyAny>> {
        let op = Op::parse(op)?;
        let n_features = self.inner.n_features();
        let rows = rows
            .cast::<PySequence>()
            .map_err(|_| PyTypeError::new_err("rows must be a list or tuple of rows"))?;
        let n_rows = rows.len()?;
        let mut columns: Vec<Vec<Bound<'_, PyAny>>> = (0..n_features)
            .map(|_| Vec::with_capacity(n_rows))
            .collect();
        for i in 0..n_rows {
            let row = rows.get_item(i)?;
            if row.is_instance_of::<PyString>() || row.is_instance_of::<PyBytes>() {
                return Err(not_rows());
            }
            let row = row.cast_into::<PySequence>().map_err(|_| not_rows())?;
            let len = row.len()?;
            if len != n_features {
                return Err(PyValueError::new_err(format!(
                    "X has {len} columns but the model has {n_features} features"
                )));
            }
            if let Ok(list) = row.cast::<PyList>() {
                for (col, v) in columns.iter_mut().zip(list.iter()) {
                    col.push(v);
                }
            } else {
                for (j, col) in columns.iter_mut().enumerate() {
                    col.push(row.get_item(j)?);
                }
            }
        }
        let prepared = columns
            .iter()
            .enumerate()
            .map(|(j, c)| object_column(c, self.categorical(j)).map(Prepared::Objects))
            .collect::<PyResult<Vec<_>>>()?;
        self.score_prepared(py, op, &prepared, parallel, n_rows)
    }

    /// Score anything with `__arrow_c_stream__` (polars, pyarrow, DuckDB, ...).
    /// Columns are matched to features by name; extra columns are ignored.
    #[pyo3(signature = (op, table, parallel = true))]
    fn score_arrow(
        &self,
        py: Python<'_>,
        op: &str,
        table: PyTable,
        parallel: bool,
    ) -> PyResult<Py<PyAny>> {
        let op = Op::parse(op)?;
        let (mut batches, schema) = table.into_inner();
        let n: usize = batches.iter().map(RecordBatch::num_rows).sum();
        let out = py
            .detach(|| {
                let indexes = arrow_feature_indexes(&schema, self.inner.feature_names())?;
                if batches.is_empty() {
                    batches.push(RecordBatch::new_empty(schema));
                }
                let mut floats = Vec::new();
                let mut classes = Vec::new();
                for batch in &batches {
                    match score_record_batch(self, op, batch, &indexes, parallel)? {
                        Output::Floats(v) => floats.extend(v),
                        Output::Classes(v) => classes.extend(v),
                    }
                }
                let is_classes = matches!(op, Op::Predict)
                    && matches!(self.inner.task(), Task::Classification { .. });
                Ok::<_, String>(if is_classes {
                    Output::Classes(classes)
                } else {
                    Output::Floats(floats)
                })
            })
            .map_err(PyValueError::new_err)?;
        self.to_numpy(py, op, out, n)
    }

    /// Score a single record batch exported through `__arrow_c_array__`.
    #[pyo3(signature = (op, batch, parallel = true))]
    fn score_arrow_batch(
        &self,
        py: Python<'_>,
        op: &str,
        batch: PyRecordBatch,
        parallel: bool,
    ) -> PyResult<Py<PyAny>> {
        let batch = batch.into_inner();
        let schema = batch.schema();
        self.score_arrow(py, op, PyTable::try_new(vec![batch], schema)?, parallel)
    }

    fn __repr__(&self) -> String {
        format!(
            "Model(task='{}', features={}, terms={})",
            self.task(),
            self.inner.n_features(),
            self.inner.term_names().count()
        )
    }
}

#[pymodule]
fn _ebm_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Model>()?;
    Ok(())
}
