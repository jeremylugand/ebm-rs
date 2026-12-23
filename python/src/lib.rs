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

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, RwLock};
use std::time::Duration;

use arrow_array::RecordBatch;
use ebm::train::{EbmTrainer, Progress, Target, default_kind};
use ebm::{
    BinLayout, Binned, ClassLabel, Column, Ebm, FeatureKind, Link, LoadOptions, Prediction, Task,
    TermRef, Value, WriteOptions,
};
use numpy::ndarray::ArrayView2;
use numpy::{
    IntoPyArray, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PyMapping, PySequence, PySet,
    PyString, PyTuple,
};
use pyo3_arrow::{PyRecordBatch, PyTable};
use rayon::prelude::*;

fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A scoring error: `KeyError` for a column that isn't there, as for a missing
/// key of a dict, else `ValueError`. Doesn't need the GIL.
fn ebm_error(e: ebm::Error) -> PyErr {
    match e {
        ebm::Error::MissingColumn(_) => PyKeyError::new_err(e.to_string()),
        e => value_error(e),
    }
}

/// Run `f`, which uses rayon if `parallel`, on a thread pool of this very
/// process; if not, on this thread.
///
/// Threads don't survive a fork: in a process forked after rayon started its
/// global pool (a `multiprocessing` or gunicorn worker), work given to that
/// pool would wait forever. So the first process to call this uses the
/// global pool, and one forked from it a pool of its own.
fn with_threads<T: Send>(parallel: bool, f: impl FnOnce() -> T + Send) -> T {
    if !parallel {
        return f();
    }
    // No locks here: another thread could hold one at the time of the fork.
    static GLOBAL_POOL_OWNER: AtomicU32 = AtomicU32::new(0);
    static FORKED_POOL: AtomicPtr<(u32, rayon::ThreadPool)> = AtomicPtr::new(std::ptr::null_mut());
    let pid = std::process::id();
    match GLOBAL_POOL_OWNER.compare_exchange(0, pid, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => return f(),
        Err(owner) if owner == pid => return f(),
        Err(_) => {}
    }
    let current = FORKED_POOL.load(Ordering::Acquire);
    // SAFETY: the pointer is null or comes from `Box::into_raw` below, and pools
    // are never freed: a forked process can't stop its parent's anyway.
    let mut pool = unsafe { current.as_ref() }.filter(|(owner, _)| *owner == pid);
    if pool.is_none() {
        let Ok(new) = rayon::ThreadPoolBuilder::new().build() else {
            // As when rayon can't start its global pool.
            panic!("cannot start threads in this forked process");
        };
        let new = Box::into_raw(Box::new((pid, new)));
        // Two threads may both get here; each then keeps to its own pool,
        // and later calls use the last one stored.
        FORKED_POOL.store(new, Ordering::Release);
        // SAFETY: just allocated, and never freed.
        pool = unsafe { new.as_ref() };
    }
    pool.expect("just set").1.install(f)
}

/// Work given to other threads must be worth handing out: from this many
/// values copied, or rows × (features + terms) scored. Only affects speed.
const PAR_MIN_WORK: usize = 50_000;

/// Copy the columns of `x` one after another into `out`, as f64. `None` if the
/// values of a row aren't next to each other.
///
/// Rows are read in tiles, so that a column's next value is still in cache
/// when its turn comes, and each tile can be given to another thread.
fn copy_columns<T: Copy + Into<f64> + Sync>(
    x: ArrayView2<'_, T>,
    out: &mut [f64],
    parallel: bool,
) -> Option<()> {
    const TILE: usize = 512;
    const BLOCK: usize = 32;
    let (n_rows, n_cols) = x.dim();
    if out.is_empty() {
        return Some(());
    }
    x.row(0).to_slice()?;
    // `tiles[t][j]`: where the rows of tile `t` go in column `j`.
    let mut tiles: Vec<Vec<&mut [f64]>> = (0..n_rows.div_ceil(TILE))
        .map(|_| Vec::with_capacity(n_cols))
        .collect();
    for column in out.chunks_exact_mut(n_rows) {
        for (tile, part) in tiles.iter_mut().zip(column.chunks_mut(TILE)) {
            tile.push(part);
        }
    }
    let fill = |(t, mut tile): (usize, Vec<&mut [f64]>)| {
        let first = t * TILE;
        let end = (first + TILE).min(n_rows);
        for start in (first..end).step_by(BLOCK) {
            let n = BLOCK.min(end - start);
            let mut rows: [&[T]; BLOCK] = [&[]; BLOCK];
            for (i, row) in rows[..n].iter_mut().enumerate() {
                *row = x
                    .row(start + i)
                    .to_slice()
                    .expect("every row is laid out as the first one");
            }
            for (j, column) in tile.iter_mut().enumerate() {
                for (o, row) in column[start - first..][..n].iter_mut().zip(&rows) {
                    *o = row[j].into();
                }
            }
        }
    };
    if parallel {
        tiles.into_par_iter().enumerate().for_each(fill);
    } else {
        tiles.into_iter().enumerate().for_each(fill);
    }
    Some(())
}

/// Write the transpose of `x`, a float64 or float32 matrix, into `out`: each
/// row of `out` is then a column of `x`, ready to be scored. NumPy does the
/// same on one core, and in an order that misses the cache.
///
/// `x` must be aligned, with the values of each row next to each other.
#[pyfunction]
#[pyo3(signature = (x, out, parallel = true))]
fn transpose_into<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    mut out: PyReadwriteArray2<'py, f64>,
    parallel: bool,
) -> PyResult<()> {
    fn run<T: Copy + Into<f64> + Sync>(
        py: Python<'_>,
        x: ArrayView2<'_, T>,
        out: &mut [f64],
        parallel: bool,
    ) -> Option<()> {
        let parallel = parallel && out.len() >= PAR_MIN_WORK;
        py.detach(|| with_threads(parallel, || copy_columns(x, out, parallel)))
    }
    let shape = [out.shape()[1], out.shape()[0]];
    let out = out.as_slice_mut().map_err(value_error)?;
    let done = if let Ok(x) = x.extract::<PyReadonlyArray2<'py, f64>>() {
        (x.shape() == shape).then(|| run(py, x.as_array(), out, parallel))
    } else {
        let x = x.extract::<PyReadonlyArray2<'py, f32>>()?;
        (x.shape() == shape).then(|| run(py, x.as_array(), out, parallel))
    };
    done.flatten().ok_or_else(|| {
        PyValueError::new_err("x must have contiguous rows, and out the shape of its transpose")
    })
}

/// What a batch call computes.
#[derive(Clone, Copy)]
enum Op {
    DecisionFunction,
    PredictProba,
    Predict,
    Explain,
    /// The raw score and its standard deviation across bags.
    Uncertainty,
    /// The bins of every row, to score later.
    Bin,
}

impl Op {
    fn parse(s: &str) -> PyResult<Self> {
        Ok(match s {
            "decision_function" => Op::DecisionFunction,
            "predict_proba" => Op::PredictProba,
            "predict" => Op::Predict,
            "explain" => Op::Explain,
            "predict_with_uncertainty" => Op::Uncertainty,
            "bin" => Op::Bin,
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
    Binned(Binned),
}

/// Rows binned by a model, to score as many times as needed.
#[pyclass(frozen, module = "ebm_rs", name = "Binned")]
struct PyBinned(Binned);

#[pymethods]
impl PyBinned {
    /// Number of rows.
    #[getter]
    fn n_rows(&self) -> usize {
        self.0.n_rows()
    }

    /// Bytes of memory the bins take.
    #[getter]
    fn nbytes(&self) -> usize {
        self.0.memory_size()
    }

    fn __len__(&self) -> usize {
        self.0.n_rows()
    }

    fn __repr__(&self) -> String {
        format!("Binned(rows={}, nbytes={})", self.n_rows(), self.nbytes())
    }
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

/// A row's mapping lacks a feature some term reads.
fn no_value(feature: &str) -> PyErr {
    PyKeyError::new_err(format!("row has no value for feature '{feature}'"))
}

/// Whether feature `j` of `m` is nominal or ordinal.
fn categorical(m: &Ebm, j: usize) -> bool {
    m.feature_kind(j)
        .is_some_and(|k| k != FeatureKind::Continuous)
}

/// I/O errors as Python's `OSError` subclasses (`FileNotFoundError`, ...),
/// others as `ValueError`.
fn file_error(e: ebm::Error) -> PyErr {
    match e {
        ebm::Error::Io(e) => e.into(),
        e => value_error(e),
    }
}

/// A shape as Python prints a tuple: `(5,)`, `(5, 4)`.
fn shape_str(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Term `index` of `m`, or `IndexError`.
fn term_at(m: &Ebm, index: usize) -> PyResult<TermRef<'_>> {
    m.term(index).ok_or_else(|| {
        PyIndexError::new_err(format!(
            "term index {index} is out of range for a model with {} terms",
            m.n_terms()
        ))
    })
}

fn shaped(py: Python<'_>, values: &[f64], shape: &[usize]) -> PyResult<Py<PyAny>> {
    Ok(values
        .to_vec()
        .into_pyarray(py)
        .reshape(shape)?
        .into_any()
        .unbind())
}

fn not_rows() -> PyErr {
    PyValueError::new_err(
        "expected a list of rows (rows x features); use the *_one methods for a single row",
    )
}

/// Scores to start from, one row of `n_scores` values per row of the batch.
type InitScore<'py> = PyReadonlyArray1<'py, f64>;

/// The initial scores as a slice, checked against the batch's `n` rows.
fn init_values<'a>(
    init: Option<&'a InitScore<'_>>,
    m: &Ebm,
    n: usize,
) -> PyResult<Option<&'a [f64]>> {
    let Some(init) = init else {
        return Ok(None);
    };
    let init = init.as_slice().map_err(value_error)?;
    let k = m.n_scores();
    if Some(init.len()) != n.checked_mul(k) {
        return Err(PyValueError::new_err(format!(
            "init_score has {} rows but X has {n}",
            init.len() / k
        )));
    }
    Ok(Some(init))
}

/// The scored model, shared by every Python thread.
#[pyclass(frozen, module = "ebm_rs._ebm_rs", name = "Model")]
struct Model {
    /// Edits swap in a changed copy when a batch is still scoring the old
    /// one (copy on write), so scoring never holds the lock.
    inner: RwLock<Arc<Ebm>>,
    /// Reused Python keys for single-row dictionary lookups.
    feature_keys: Vec<Py<PyString>>,
    /// Per feature: whether some term reads it. The values of the others are
    /// neither needed nor read. Edits don't change it.
    used: Vec<bool>,
    /// Class labels as Python objects (empty for regression).
    classes: Vec<Py<PyAny>>,
    /// Whether what scoring doesn't need was kept when loading.
    keep_all_fields: bool,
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
    /// The model as it is now. Take it once per call: an edit from another
    /// thread then can't change the model halfway through.
    fn ebm(&self) -> Arc<Ebm> {
        Arc::clone(&self.inner.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Change the model. `f` must not run Python code: another thread
    /// waiting for the lock would hold the GIL.
    fn edit<T>(&self, f: impl FnOnce(&mut Ebm) -> T) -> T {
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        f(Arc::make_mut(&mut guard))
    }

    /// Score prepared columns without the GIL and shape the result.
    fn score_prepared(
        &self,
        py: Python<'_>,
        op: Op,
        prepared: &[Prepared<'_>],
        parallel: bool,
        n_rows: usize,
        init: Option<&InitScore<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let values = prepared_values(prepared);
        let columns = prepared_columns(prepared, &values);
        let n = columns.first().map_or(n_rows, Column::len);
        let m = self.ebm();
        let init = init_values(init, &m, n)?;
        let run = |op| Self::run(&m, op, &columns, parallel, n).map_err(ebm_error);
        let out = py.detach(|| {
            with_threads(parallel, || {
                Self::run_with_init(&m, op, init, parallel, run)
            })
        })?;
        self.to_numpy(py, op, out, n)
    }

    fn new(py: Python<'_>, ebm: Ebm, keep_all_fields: bool) -> PyResult<Self> {
        let used = ebm.features().map(|f| f.is_used()).collect();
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
            inner: RwLock::new(Arc::new(ebm)),
            feature_keys,
            used,
            classes,
            keep_all_fields,
        })
    }

    /// The row's values in feature order, from a mapping (`None` for features
    /// no term reads) or a sequence.
    fn row<'py>(&self, m: &Ebm, row: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let n = m.n_features();
        if let Ok(d) = row.cast::<PyDict>() {
            let mut items = Vec::with_capacity(n);
            for (key, &used) in self.feature_keys.iter().zip(&self.used) {
                if !used {
                    items.push(row.py().None().into_bound(row.py()));
                    continue;
                }
                let key = key.bind(row.py());
                let value = d
                    .get_item(key)?
                    .ok_or_else(|| no_value(&key.to_string_lossy()))?;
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
            return m
                .feature_names()
                .zip(&self.used)
                .map(|(name, &used)| {
                    if used {
                        mapping.get_item(name).map_err(|e| {
                            if e.is_instance_of::<PyKeyError>(row.py()) {
                                no_value(name)
                            } else {
                                e
                            }
                        })
                    } else {
                        Ok(row.py().None().into_bound(row.py()))
                    }
                })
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
        m: &Ebm,
        row: &Bound<'_, PyAny>,
        f: impl FnOnce(&[Value<'_>]) -> PyResult<T>,
    ) -> PyResult<T> {
        let items = self.row(m, row)?;
        let mut values = Vec::with_capacity(items.len());
        let mut owned_text = Vec::new();
        for (j, item) in items.iter().enumerate() {
            if !self.used[j] {
                values.push(Value::Missing);
                continue;
            }
            let value = match read_value(item, categorical(m, j))? {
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

    fn scores_to_py(&self, py: Python<'_>, scores: &[f64]) -> PyResult<Py<PyAny>> {
        Ok(if scores.len() == 1 {
            scores[0].into_pyobject(py)?.into_any().unbind()
        } else {
            PyList::new(py, scores)?.into_any().unbind()
        })
    }

    /// Score prepared columns; called without the GIL.
    fn run(
        m: &Ebm,
        op: Op,
        columns: &[Column<'_>],
        parallel: bool,
        n_rows: usize,
    ) -> ebm::Result<Output> {
        if columns.is_empty() && n_rows > 0 {
            return Self::run_without_features(m, op, n_rows);
        }
        Ok(match (op, parallel) {
            (Op::DecisionFunction, true) => Output::Floats(m.decision_function_batch_par(columns)?),
            (Op::DecisionFunction, false) => Output::Floats(m.decision_function_batch(columns)?),
            (Op::PredictProba, true) => Output::Floats(m.predict_proba_batch_par(columns)?),
            (Op::PredictProba, false) => Output::Floats(m.predict_proba_batch(columns)?),
            (Op::Explain, true) => Output::Floats(m.explain_batch_par(columns)?),
            (Op::Explain, false) => Output::Floats(m.explain_batch(columns)?),
            (Op::Uncertainty, true) => {
                Output::Floats(m.predict_with_uncertainty_batch_par(columns)?)
            }
            (Op::Uncertainty, false) => Output::Floats(m.predict_with_uncertainty_batch(columns)?),
            (Op::Bin, _) => {
                let mut binned = m.new_binned(n_rows)?;
                m.bin_columns_into_with(&mut binned, 0, columns, parallel)?;
                Output::Binned(binned)
            }
            (Op::Predict, true) => Self::predictions(m, &m.predict_batch_par(columns)?),
            (Op::Predict, false) => Self::predictions(m, &m.predict_batch(columns)?),
        })
    }

    fn predictions(m: &Ebm, predictions: &[Prediction<'_>]) -> Output {
        match m.task() {
            Task::Classification { classes } => Output::Classes(
                predictions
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
                predictions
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

    /// Compute `op` with `run`, adding `init` to the raw scores, if given:
    /// `n` rows of one value per score.
    fn run_with_init(
        m: &Ebm,
        op: Op,
        init: Option<&[f64]>,
        parallel: bool,
        run: impl FnOnce(Op) -> PyResult<Output>,
    ) -> PyResult<Output> {
        let Some(init) = init else {
            return run(op);
        };
        let first = match op {
            Op::Uncertainty => op,
            _ => Op::DecisionFunction,
        };
        let Output::Floats(mut scores) = run(first)? else {
            unreachable!("raw scores are floats")
        };
        if matches!(op, Op::Uncertainty) {
            for ([score, deviation], init) in scores.as_chunks_mut::<2>().0.iter_mut().zip(init) {
                // The same score added to every bag moves their mean only. An
                // infinite one makes the deviation NaN, as in interpret.
                *score += init;
                if init.is_infinite() {
                    *deviation = f64::NAN;
                }
            }
            return Ok(Output::Floats(scores));
        }
        for (score, init) in scores.iter_mut().zip(init) {
            *score += init;
        }
        Self::from_scores(m, op, scores, parallel).map_err(ebm_error)
    }

    /// Compute `op` from binned rows; called without the GIL.
    fn run_binned(m: &Ebm, op: Op, binned: &Binned, parallel: bool) -> PyResult<Output> {
        match op {
            Op::DecisionFunction | Op::PredictProba | Op::Predict => m
                .decision_function_binned_with(binned, parallel)
                .and_then(|scores| Self::from_scores(m, op, scores, parallel)),
            Op::Explain => m.explain_binned_with(binned, parallel).map(Output::Floats),
            Op::Uncertainty | Op::Bin => {
                return Err(PyTypeError::new_err(
                    "this method needs the rows themselves, not binned ones",
                ));
            }
        }
        .map_err(ebm_error)
    }

    /// Raw scores turned into what `op` gives.
    fn from_scores(m: &Ebm, op: Op, scores: Vec<f64>, parallel: bool) -> ebm::Result<Output> {
        match (op, parallel) {
            (Op::PredictProba, true) => {
                m.predict_proba_from_scores_par(&scores).map(Output::Floats)
            }
            (Op::PredictProba, false) => m.predict_proba_from_scores(&scores).map(Output::Floats),
            (Op::Predict, true) => m
                .predict_from_scores_par(&scores)
                .map(|p| Self::predictions(m, &p)),
            (Op::Predict, false) => m
                .predict_from_scores(&scores)
                .map(|p| Self::predictions(m, &p)),
            (Op::DecisionFunction | Op::Explain | Op::Uncertainty | Op::Bin, _) => {
                Ok(Output::Floats(scores))
            }
        }
    }

    fn run_without_features(m: &Ebm, op: Op, n: usize) -> ebm::Result<Output> {
        Ok(match op {
            Op::DecisionFunction => Output::Floats(repeat_output(m.intercept(), n)?),
            Op::PredictProba => Output::Floats(repeat_output(&m.predict_proba(&[])?, n)?),
            Op::Predict => match m.predict(&[])? {
                Prediction::Value(value) => Output::Floats(repeat_output(&[value], n)?),
                Prediction::Class(class) => {
                    let Task::Classification { classes } = m.task() else {
                        unreachable!()
                    };
                    let index = classes.iter().position(|c| std::ptr::eq(c, class)).unwrap();
                    Output::Classes(repeat_output(&[index as i64], n)?)
                }
                _ => unreachable!("predictions are classes or values"),
            },
            Op::Explain => Output::Floats(Vec::new()),
            Op::Uncertainty => Output::Floats(repeat_output(&m.predict_with_uncertainty(&[])?, n)?),
            Op::Bin => Output::Binned(m.new_binned(n)?),
        })
    }

    /// Values per row of the result of `op`.
    fn width(&self, op: Op) -> usize {
        let m = self.ebm();
        let k = m.n_scores();
        match op {
            Op::DecisionFunction => k,
            Op::PredictProba => {
                if m.link() == Link::Logit {
                    2
                } else {
                    k
                }
            }
            Op::Predict => 1,
            Op::Explain => m.n_terms() * k,
            Op::Uncertainty => 2,
            Op::Bin => unreachable!("binned rows aren't an array"),
        }
    }

    /// Shape results as interpret does: (n,) when there is one value per row,
    /// (n, k) for multiclass scores and probabilities, (n, terms[, k]) for
    /// explanations.
    fn to_numpy(&self, py: Python<'_>, op: Op, out: Output, n: usize) -> PyResult<Py<PyAny>> {
        if let Output::Binned(binned) = out {
            return Ok(Py::new(py, PyBinned(binned))?.into_any());
        }
        let m = self.ebm();
        let k = m.n_scores();
        let shape: Vec<usize> = match op {
            Op::Predict => vec![n],
            Op::PredictProba | Op::Uncertainty => vec![n, self.width(op)],
            Op::Explain if k == 1 => vec![n, m.n_terms()],
            Op::Explain => vec![n, m.n_terms(), k],
            _ if self.width(op) == 1 => vec![n],
            _ => vec![n, self.width(op)],
        };
        Ok(match out {
            Output::Floats(v) => v.into_pyarray(py).reshape(shape)?.into_any().unbind(),
            Output::Classes(v) => v.into_pyarray(py).reshape(shape)?.into_any().unbind(),
            Output::Binned(_) => unreachable!("returned above"),
        })
    }
}

/// The values of the columns that have some (codes' categories and object
/// columns): they borrow the text owned by their `Read`, so they are
/// collected before the columns that borrow them.
fn prepared_values<'a>(prepared: &'a [Prepared<'_>]) -> Vec<Vec<Value<'a>>> {
    prepared
        .iter()
        .map(|p| match p {
            Prepared::Codes(_, reads) | Prepared::Objects(ObjectColumn::Values(reads)) => {
                reads.iter().map(Read::value).collect()
            }
            _ => Vec::new(),
        })
        .collect()
}

/// Prepared columns as `Column`s, with the values from [`prepared_values`].
fn prepared_columns<'a>(
    prepared: &'a [Prepared<'_>],
    values: &'a [Vec<Value<'a>>],
) -> Vec<Column<'a>> {
    prepared
        .iter()
        .zip(values)
        .map(|(p, values)| match p {
            Prepared::Missing(n) => Column::Missing(*n),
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
        .collect()
}

/// Column specs borrowed as plain Rust data; `categorical(j)` says whether
/// column `j` is read as categories (see [`read_value`]).
fn prepare<'a>(
    specs: &'a [Spec<'_>],
    categorical: impl Fn(usize) -> bool,
) -> PyResult<Vec<Prepared<'a>>> {
    specs
        .iter()
        .enumerate()
        .map(|(j, s)| {
            let categorical = categorical(j);
            Ok(match s {
                Spec::Missing(n) => Prepared::Missing(*n),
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
        .collect()
}

/// A column borrowed as plain Rust data, so scoring can run without the GIL.
enum Prepared<'a> {
    /// A feature no term reads: this many rows.
    Missing(usize),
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
    /// A feature no term reads: this many rows.
    Missing(usize),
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
            "missing" => Ok(Spec::Missing(t.get_item(1)?.extract()?)),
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

/// Whether a table's columns are the model's features in order, whatever
/// their names: when the model was trained without names (its own,
/// `feature_0000` and so on, are made up) and none of them is a column.
/// Mirrored for pandas by `_by_position` in `ebm_rs/__init__.py`.
fn by_position(m: &Ebm, batch: &RecordBatch) -> bool {
    let schema = batch.schema_ref();
    m.n_features() > 0
        && schema.fields().len() == m.n_features()
        && m.feature_names()
            .enumerate()
            .all(|(j, name)| name == format!("feature_{j:04}") && schema.index_of(name).is_err())
}

/// `batch` with its columns named after the model's features.
fn with_names(m: &Ebm, batch: RecordBatch) -> PyResult<RecordBatch> {
    let mut schema = batch.schema_ref().as_ref().clone();
    let fields = schema.fields.iter().zip(m.feature_names());
    schema.fields = fields
        .map(|(field, name)| Arc::new(field.as_ref().clone().with_name(name)))
        .collect();
    RecordBatch::try_new(Arc::new(schema), batch.columns().to_vec()).map_err(value_error)
}

/// Score one record batch, with feature columns matched by name.
fn score_record_batch(m: &Ebm, op: Op, batch: &RecordBatch, parallel: bool) -> PyResult<Output> {
    let run = |columns: &[Column<'_>]| Model::run(m, op, columns, parallel, batch.num_rows());
    if parallel {
        m.with_arrow_columns_par(batch, run)
    } else {
        m.with_arrow_columns(batch, run)
    }
    .map_err(ebm_error)
}

#[pymethods]
impl Model {
    /// Load a model from the JSON written by interpret's `ebm.to_json(path)`.
    /// With `keep_all_fields`, also keep what scoring doesn't need (bagged
    /// scores, standard deviations, bin weights, ...) so it is written back.
    #[staticmethod]
    #[pyo3(signature = (path, keep_all_fields = false))]
    fn from_json_path(
        py: Python<'_>,
        path: std::path::PathBuf,
        keep_all_fields: bool,
    ) -> PyResult<Self> {
        let options = LoadOptions::new().keep_all_fields(keep_all_fields);
        let ebm = py
            .detach(|| Ebm::from_path_with(&path, &options))
            .map_err(file_error)?;
        Model::new(py, ebm, keep_all_fields)
    }

    /// Load a model from a JSON string in interpret's `to_json` format.
    #[staticmethod]
    #[pyo3(signature = (json, keep_all_fields = false))]
    fn from_json_str(py: Python<'_>, json: &str, keep_all_fields: bool) -> PyResult<Self> {
        let options = LoadOptions::new().keep_all_fields(keep_all_fields);
        let ebm = Ebm::from_json_str_with(json, &options).map_err(value_error)?;
        Model::new(py, ebm, keep_all_fields)
    }

    /// The model in interpret's JSON format, edits included.
    /// Without `keep_all_fields`, only what scoring needs.
    #[pyo3(signature = (keep_all_fields = true))]
    fn to_json_str(&self, py: Python<'_>, keep_all_fields: bool) -> PyResult<String> {
        let m = self.ebm();
        let options = WriteOptions::new().keep_all_fields(keep_all_fields);
        py.detach(|| m.to_json_string_with(&options))
            .map_err(value_error)
    }

    /// Write the model in interpret's JSON format, edits included.
    /// Without `keep_all_fields`, only what scoring needs.
    #[pyo3(signature = (path, keep_all_fields = true))]
    fn save(
        &self,
        py: Python<'_>,
        path: std::path::PathBuf,
        keep_all_fields: bool,
    ) -> PyResult<()> {
        let m = self.ebm();
        let options = WriteOptions::new().keep_all_fields(keep_all_fields);
        py.detach(|| m.to_path_with(&path, &options))
            .map_err(file_error)
    }

    /// An independent copy. It costs next to nothing: the first edit of
    /// either model is what copies the tables.
    fn copy(&self, py: Python<'_>) -> Self {
        Model {
            inner: RwLock::new(self.ebm()),
            feature_keys: self.feature_keys.iter().map(|k| k.clone_ref(py)).collect(),
            used: self.used.clone(),
            classes: self.classes.iter().map(|c| c.clone_ref(py)).collect(),
            keep_all_fields: self.keep_all_fields,
        }
    }

    /// Whether the model keeps what scoring doesn't need.
    #[getter]
    fn keep_all_fields(&self) -> bool {
        self.keep_all_fields
    }

    #[getter]
    fn feature_names(&self) -> Vec<String> {
        self.ebm().feature_names().map(String::from).collect()
    }

    #[getter]
    fn feature_types(&self) -> Vec<&'static str> {
        let m = self.ebm();
        (0..m.n_features())
            .map(|i| match m.feature_kind(i).unwrap() {
                FeatureKind::Continuous => "continuous",
                FeatureKind::Nominal => "nominal",
                FeatureKind::Ordinal => "ordinal",
            })
            .collect()
    }

    /// Per feature: whether some term reads it.
    #[getter]
    fn used_features(&self) -> Vec<bool> {
        self.used.clone()
    }

    #[getter]
    fn term_names(&self) -> Vec<String> {
        self.ebm().term_names().map(String::from).collect()
    }

    #[getter]
    fn classes(&self, py: Python<'_>) -> Option<Vec<Py<PyAny>>> {
        match self.ebm().task() {
            Task::Classification { .. } => {
                Some(self.classes.iter().map(|c| c.clone_ref(py)).collect())
            }
            _ => None,
        }
    }

    #[getter]
    fn task(&self) -> &'static str {
        match self.ebm().task() {
            Task::Classification { .. } => "classification",
            Task::Regression => "regression",
            _ => unreachable!("the bindings rejected this task when loading the model"),
        }
    }

    #[getter]
    fn link(&self) -> &'static str {
        self.ebm().link().name()
    }

    #[getter]
    fn intercept(&self) -> Vec<f64> {
        self.ebm().intercept().to_vec()
    }

    #[getter]
    fn n_scores(&self) -> usize {
        self.ebm().n_scores()
    }

    // ---- reading and editing ------------------------------------------

    /// Each feature's binnings, one per level, as interpret's `bins_`: the
    /// cut points of a continuous feature as an array, a dict from label to
    /// bin index (from 1) for a categorical one.
    #[getter]
    fn bins(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        let m = self.ebm();
        m.features()
            .map(|f| {
                (0..f.n_levels())
                    .map(|level| {
                        let binning = f.binning(level).expect("level is in range");
                        Ok(match binning.layout() {
                            BinLayout::Continuous { cuts } => {
                                cuts.to_vec().into_pyarray(py).into_any().unbind()
                            }
                            BinLayout::Categorical { categories } => {
                                let bins = PyDict::new(py);
                                for (i, labels) in categories.iter().enumerate() {
                                    for label in labels {
                                        bins.set_item(label, i + 1)?;
                                    }
                                }
                                bins.into_any().unbind()
                            }
                            other => {
                                return Err(value_error(format!("unsupported binning {other:?}")));
                            }
                        })
                    })
                    .collect()
            })
            .collect()
    }

    /// The feature index of each axis of each term.
    #[getter]
    fn term_features(&self) -> Vec<Vec<usize>> {
        self.ebm().terms().map(|t| t.features().to_vec()).collect()
    }

    /// The binning level each axis of each term uses.
    #[getter]
    fn term_binning_levels(&self) -> Vec<Vec<usize>> {
        self.ebm()
            .terms()
            .map(|t| t.binning_levels().to_vec())
            .collect()
    }

    /// A copy of a term's score table, shaped as interpret's `term_scores_`.
    fn term_scores(&self, py: Python<'_>, term: usize) -> PyResult<Py<PyAny>> {
        let m = self.ebm();
        let t = term_at(&m, term)?;
        shaped(py, t.scores(), t.shape())
    }

    /// A copy of a term's standard deviations, or `None` if the model wasn't
    /// loaded with `keep_all_fields` or the file has none.
    fn standard_deviations(&self, py: Python<'_>, term: usize) -> PyResult<Option<Py<PyAny>>> {
        let m = self.ebm();
        let t = term_at(&m, term)?;
        t.standard_deviations()
            .map(|v| shaped(py, v, t.shape()))
            .transpose()
    }

    /// A copy of a term's training bin weights (no class axis), or `None` if
    /// the model wasn't loaded with `keep_all_fields` or the file has none.
    fn bin_weights(&self, py: Python<'_>, term: usize) -> PyResult<Option<Py<PyAny>>> {
        let m = self.ebm();
        let t = term_at(&m, term)?;
        let axes = &t.shape()[..t.features().len()];
        t.bin_weights().map(|v| shaped(py, v, axes)).transpose()
    }

    /// Replace a term's score table with an array of the same shape.
    fn set_term_scores(&self, term: usize, scores: PyReadonlyArrayDyn<'_, f64>) -> PyResult<()> {
        let m = self.ebm();
        let t = term_at(&m, term)?;
        if scores.shape() != t.shape() {
            return Err(PyValueError::new_err(format!(
                "term {term} ('{}') has scores of shape {}, got shape {}",
                t.name(),
                shape_str(t.shape()),
                shape_str(scores.shape())
            )));
        }
        // Row-major whatever the array's memory layout.
        let values: Vec<f64> = scores.as_array().iter().copied().collect();
        drop(m);
        self.edit(|m| {
            m.term_scores_mut(term)
                .expect("the term exists")
                .copy_from_slice(&values);
        });
        Ok(())
    }

    /// Replace the intercept: one value per score.
    fn set_intercept(&self, values: Vec<f64>) -> PyResult<()> {
        let k = self.ebm().n_scores();
        if values.len() != k {
            return Err(PyValueError::new_err(format!(
                "the model has {k} intercept values, got {}",
                values.len()
            )));
        }
        self.edit(|m| m.intercept_mut().copy_from_slice(&values));
        Ok(())
    }

    // ---- single rows --------------------------------------------------

    fn decision_function_one(&self, py: Python<'_>, row: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let m = self.ebm();
        let scores = self.with_row(&m, row, |v| m.decision_function(v).map_err(value_error))?;
        self.scores_to_py(py, &scores)
    }

    fn predict_proba_one(&self, row: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let m = self.ebm();
        self.with_row(&m, row, |v| m.predict_proba(v).map_err(value_error))
    }

    fn predict_one(&self, py: Python<'_>, row: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let m = self.ebm();
        self.with_row(&m, row, |v| match m.predict(v).map_err(value_error)? {
            Prediction::Value(x) => Ok(x.into_pyobject(py)?.into_any().unbind()),
            Prediction::Class(c) => {
                let Task::Classification { classes } = m.task() else {
                    unreachable!()
                };
                let i = classes.iter().position(|x| std::ptr::eq(x, c)).unwrap();
                Ok(self.classes[i].clone_ref(py))
            }
            _ => unreachable!("predictions are classes or values"),
        })
    }

    fn explain_one<'py>(
        &self,
        py: Python<'py>,
        row: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let m = self.ebm();
        let exp = self.with_row(&m, row, |v| m.explain(v).map_err(value_error))?;
        let out = PyDict::new(py);
        for (name, c) in m.term_names().zip(exp.terms()) {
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
    /// None)`, `("codes", int32 array, [categories])`, `("values", [python values])`
    /// or, for a feature no term reads, `("missing", number of rows)`.
    #[pyo3(signature = (op, specs, parallel = true, n_rows = 0, init = None))]
    fn score_columns(
        &self,
        py: Python<'_>,
        op: &str,
        specs: &Bound<'_, PyList>,
        parallel: bool,
        n_rows: usize,
        init: Option<InitScore<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let op = Op::parse(op)?;
        let m = self.ebm();
        let n_features = m.n_features();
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

        let prepared = prepare(&specs, |j| categorical(&m, j))?;
        self.score_prepared(py, op, &prepared, parallel, n_rows, init.as_ref())
    }

    /// Score a list (or tuple) of rows, each a sequence of values in feature
    /// order. Values are read straight into columns and binned value by value,
    /// exactly as single rows are: no type is inferred from other rows.
    #[pyo3(signature = (op, rows, parallel = true, init = None))]
    fn score_rows(
        &self,
        py: Python<'_>,
        op: &str,
        rows: &Bound<'_, PyAny>,
        parallel: bool,
        init: Option<InitScore<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let op = Op::parse(op)?;
        let m = self.ebm();
        let n_features = m.n_features();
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
            .map(|(j, c)| {
                if self.used[j] {
                    object_column(c, categorical(&m, j)).map(Prepared::Objects)
                } else {
                    Ok(Prepared::Missing(n_rows))
                }
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.score_prepared(py, op, &prepared, parallel, n_rows, init.as_ref())
    }

    /// Score anything with `__arrow_c_stream__` (polars, pyarrow, DuckDB, ...).
    /// Columns are matched to features by name; extra columns are ignored.
    #[pyo3(signature = (op, table, parallel = true, init = None))]
    fn score_arrow(
        &self,
        py: Python<'_>,
        op: &str,
        table: PyTable,
        parallel: bool,
        init: Option<InitScore<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let op = Op::parse(op)?;
        let (mut batches, schema) = table.into_inner();
        let n: usize = batches.iter().map(RecordBatch::num_rows).sum();
        let m = self.ebm();
        let init = init_values(init.as_ref(), &m, n)?;
        let score_batches = |op| {
            if batches.is_empty() {
                batches.push(RecordBatch::new_empty(schema));
            }
            if by_position(&m, &batches[0]) {
                batches = batches
                    .into_iter()
                    .map(|batch| with_names(&m, batch))
                    .collect::<Result<_, _>>()?;
            }
            if matches!(op, Op::Bin) {
                let binned = m.bin_arrow_batches_with(&batches, parallel);
                return binned.map(Output::Binned).map_err(ebm_error);
            }
            let score = |batch| score_record_batch(&m, op, batch, parallel);
            // Batches too small to be split are spread over the threads;
            // large ones are split further by the scoring itself.
            let work = n.saturating_mul(m.n_features() + m.n_terms());
            let outputs: Vec<_> = if parallel && batches.len() > 1 && work >= PAR_MIN_WORK {
                batches.par_iter().map(score).collect()
            } else {
                batches.iter().map(score).collect()
            };
            let mut floats = Vec::new();
            let mut classes = Vec::new();
            // In order, so the error is the first batch's that has one.
            for output in outputs {
                match output? {
                    Output::Floats(v) => floats.extend(v),
                    Output::Classes(v) => classes.extend(v),
                    Output::Binned(_) => unreachable!("binned above"),
                }
            }
            let is_classes =
                matches!(op, Op::Predict) && matches!(m.task(), Task::Classification { .. });
            Ok::<_, PyErr>(if is_classes {
                Output::Classes(classes)
            } else {
                Output::Floats(floats)
            })
        };
        let out = py.detach(|| {
            with_threads(parallel, || {
                Self::run_with_init(&m, op, init, parallel, score_batches)
            })
        })?;
        self.to_numpy(py, op, out, n)
    }

    /// Score a single record batch exported through `__arrow_c_array__`.
    #[pyo3(signature = (op, batch, parallel = true, init = None))]
    fn score_arrow_batch(
        &self,
        py: Python<'_>,
        op: &str,
        batch: PyRecordBatch,
        parallel: bool,
        init: Option<InitScore<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let batch = batch.into_inner();
        let schema = batch.schema();
        self.score_arrow(
            py,
            op,
            PyTable::try_new(vec![batch], schema)?,
            parallel,
            init,
        )
    }

    /// Score rows binned by this model, or by one with the same bins.
    #[pyo3(signature = (op, binned, parallel = true, init = None))]
    fn score_binned(
        &self,
        py: Python<'_>,
        op: &str,
        binned: &Bound<'_, PyBinned>,
        parallel: bool,
        init: Option<InitScore<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let op = Op::parse(op)?;
        let binned = &binned.get().0;
        let n = binned.n_rows();
        let m = self.ebm();
        let init = init_values(init.as_ref(), &m, n)?;
        let run = |op| Self::run_binned(&m, op, binned, parallel);
        let out = py.detach(|| {
            with_threads(parallel, || {
                Self::run_with_init(&m, op, init, parallel, run)
            })
        })?;
        self.to_numpy(py, op, out, n)
    }

    /// One term's contribution to each binned row, shaped as raw scores.
    #[pyo3(signature = (term, binned, parallel = true))]
    fn term_contributions(
        &self,
        py: Python<'_>,
        term: usize,
        binned: &Bound<'_, PyBinned>,
        parallel: bool,
    ) -> PyResult<Py<PyAny>> {
        let binned = &binned.get().0;
        let m = self.ebm();
        let out = py
            .detach(|| {
                with_threads(parallel, || {
                    m.term_contributions_binned_with(term, binned, parallel)
                })
            })
            .map_err(value_error)?;
        self.to_numpy(
            py,
            Op::DecisionFunction,
            Output::Floats(out),
            binned.n_rows(),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "Model(task='{}', features={}, terms={})",
            self.task(),
            self.ebm().n_features(),
            self.ebm().term_names().count()
        )
    }
}

/// One class label from Python: a bool, an int, a float or a string (numpy
/// scalars included).
fn class_from_py(obj: &Bound<'_, PyAny>) -> PyResult<ClassLabel> {
    if obj.is_instance_of::<PyBool>() {
        return Ok(ClassLabel::Bool(obj.extract()?));
    }
    if obj.is_instance_of::<PyString>() {
        return Ok(ClassLabel::Str(obj.extract()?));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(ClassLabel::Float(obj.extract()?));
    }
    if let Ok(n) = obj.extract::<i64>() {
        return Ok(ClassLabel::Int(n));
    }
    Err(PyTypeError::new_err(format!(
        "class labels must be bools, ints, floats or strings, got '{}'",
        obj.get_type().name()?
    )))
}

fn feature_kind(kind: Option<&str>) -> PyResult<Option<FeatureKind>> {
    Ok(match kind {
        None | Some("auto") => None,
        Some("continuous") => Some(FeatureKind::Continuous),
        Some("nominal") => Some(FeatureKind::Nominal),
        Some("ordinal") => Some(FeatureKind::Ordinal),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "unknown feature type '{other}': expected 'auto', 'continuous' or 'nominal'"
            )));
        }
    })
}

/// The trainer for `task`, with the settings in `params` (names as in
/// `EbmTrainer`'s builder methods).
fn trainer(task: &str, params: &Bound<'_, PyDict>) -> PyResult<EbmTrainer> {
    let mut t = match task {
        "classification" => EbmTrainer::classifier(),
        "regression" => EbmTrainer::regressor(),
        other => return Err(PyValueError::new_err(format!("unknown task '{other}'"))),
    };
    for (key, value) in params.iter() {
        let key: String = key.extract()?;
        t = match key.as_str() {
            "max_bins" => t.max_bins(value.extract()?),
            "max_interaction_bins" => t.max_interaction_bins(value.extract()?),
            "interactions" => t.interactions(value.extract()?),
            "interactions_per_feature" => t.interactions_per_feature(value.extract()?),
            "validation_size" => t.validation_size(value.extract()?),
            "outer_bags" => t.outer_bags(value.extract()?),
            "random_state" => t.random_state(value.extract()?),
            "learning_rate" => t.learning_rate(value.extract()?),
            "greedy_ratio" => t.greedy_ratio(value.extract()?),
            "smoothing_rounds" => t.smoothing_rounds(value.extract()?),
            "interaction_smoothing_rounds" => t.interaction_smoothing_rounds(value.extract()?),
            "max_rounds" => t.max_rounds(value.extract()?),
            "early_stopping_rounds" => t.early_stopping_rounds(value.extract()?),
            "early_stopping_tolerance" => t.early_stopping_tolerance(value.extract()?),
            "min_samples_leaf" => t.min_samples_leaf(value.extract()?),
            "min_hessian" => t.min_hessian(value.extract()?),
            "reg_lambda" => t.reg_lambda(value.extract()?),
            "max_delta_step" => t.max_delta_step(value.extract()?),
            "gain_scale" => t.gain_scale(value.extract()?),
            "min_cat_samples" => t.min_cat_samples(value.extract()?),
            "cat_smooth" => t.cat_smooth(value.extract()?),
            "objective" => t.objective(value.extract::<String>()?.parse().map_err(value_error)?),
            "keep_category_order" => t.keep_category_order(&value.extract::<Vec<bool>>()?),
            other => {
                return Err(PyValueError::new_err(format!("unknown setting '{other}'")));
            }
        };
    }
    Ok(t)
}

/// Passes how far training is from its threads to a Python function, called
/// from the thread that waits for them: training never waits for Python.
struct ProgressRelay {
    callback: Py<PyAny>,
    /// The last report, until the function is told of it.
    latest: Arc<Mutex<Option<Progress>>>,
}

impl ProgressRelay {
    fn new(callback: Py<PyAny>) -> Self {
        ProgressRelay {
            callback,
            latest: Arc::default(),
        }
    }

    fn watch(&self, trainer: EbmTrainer) -> EbmTrainer {
        let latest = Arc::clone(&self.latest);
        trainer.on_progress(move |progress| {
            *latest.lock().unwrap_or_else(PoisonError::into_inner) = Some(*progress);
        })
    }

    /// Call the function, if there is anything new, as
    /// `callback(stage, fraction, bag, step, metric)`.
    fn tell(&self, py: Python<'_>) -> PyResult<()> {
        // Not locked during the call.
        let latest = self
            .latest
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let Some(p) = latest else {
            return Ok(());
        };
        let (bag, step, metric) = match p.bag {
            Some(bag) => (Some(bag.index), Some(bag.step), bag.metric),
            None => (None, None, None),
        };
        self.callback
            .call1(py, (p.stage.as_str(), p.fraction, bag, step, metric))?;
        Ok(())
    }
}

/// Run `f` without the GIL, so that Ctrl-C (or any signal whose Python
/// handler raises) stops it: `cancel` is then set, which `f` must watch, and
/// the handler's exception is returned. `progress` is told meanwhile, and
/// stops `f` too if it raises.
///
/// Python runs signal handlers on its main thread only, so `f` runs on
/// another thread while this one, the main thread or not, checks for them.
fn interruptible<T: Send>(
    py: Python<'_>,
    cancel: &AtomicBool,
    progress: Option<&ProgressRelay>,
    f: impl FnOnce() -> T + Send,
) -> PyResult<T> {
    const CHECK_EVERY: Duration = Duration::from_millis(100);
    /// Says that `f` is over when dropped, even by a panic.
    struct Finish<'a>(&'a Mutex<bool>, &'a Condvar);
    impl Drop for Finish<'_> {
        fn drop(&mut self) {
            *self.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
            self.1.notify_all();
        }
    }
    // Not a channel: on macOS, waiting on one uses a semaphore the thread
    // keeps, which crashes in a forked process if its parent used it.
    let (finished, changed) = (Mutex::new(false), Condvar::new());
    py.detach(|| {
        std::thread::scope(|scope| {
            let finish = Finish(&finished, &changed);
            let worker = std::thread::Builder::new()
                .name("ebm-rs-fit".into())
                .spawn_scoped(scope, move || {
                    let _finish = finish;
                    with_threads(true, f)
                })?;
            let running = || {
                let guard = finished.lock().unwrap_or_else(PoisonError::into_inner);
                let (guard, _) = changed
                    .wait_timeout_while(guard, CHECK_EVERY, |finished| !*finished)
                    .unwrap_or_else(PoisonError::into_inner);
                !*guard
            };
            let mut signal = Ok(());
            while signal.is_ok() && running() {
                // None when Python is shutting down: nothing left to check.
                signal = Python::try_attach(|py| {
                    py.check_signals()?;
                    progress.map_or(Ok(()), |p| p.tell(py))
                })
                .unwrap_or(Ok(()));
            }
            if signal.is_err() {
                cancel.store(true, Ordering::Relaxed);
            }
            let result = worker.join();
            signal?;
            result.map_err(|panic| std::panic::resume_unwind(panic))
        })
    })
}

/// Train a model (feature `train` of the `ebm` crate). `data` is a list of
/// column specs (as for scoring), in the order of `names`, or anything with
/// `__arrow_c_stream__`, whose columns `names` are used (all of them when
/// `names` is None). `target` is a float64 array for regression, a list of
/// labels for classification. The GIL is released while training, and Ctrl-C
/// stops it. `callback`, if any, is called meanwhile (see `ProgressRelay`),
/// and stops it by raising.
#[pyfunction]
#[pyo3(signature = (task, names, data, kinds, target, sample_weight, params, callback=None, init_score=None))]
#[allow(clippy::too_many_arguments)]
fn train(
    py: Python<'_>,
    task: &str,
    names: Option<Vec<String>>,
    data: &Bound<'_, PyAny>,
    kinds: Vec<Option<String>>,
    target: &Bound<'_, PyAny>,
    sample_weight: Option<PyReadonlyArray1<'_, f64>>,
    params: &Bound<'_, PyDict>,
    callback: Option<Py<PyAny>>,
    init_score: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Model> {
    let mut kinds: Vec<Option<FeatureKind>> = kinds
        .iter()
        .map(|k| feature_kind(k.as_deref()))
        .collect::<PyResult<_>>()?;
    let cancel = Arc::new(AtomicBool::new(false));
    let mut trainer = trainer(task, params)?.cancel_flag(Arc::clone(&cancel));
    let progress = callback.map(ProgressRelay::new);
    if let Some(progress) = &progress {
        trainer = progress.watch(trainer);
    }
    let progress = progress.as_ref();
    let values: Option<PyReadonlyArray1<'_, f64>> = (task == "regression")
        .then(|| target.extract())
        .transpose()?;
    let labels: Vec<ClassLabel> = if values.is_none() {
        target
            .try_iter()?
            .map(|o| class_from_py(&o?))
            .collect::<PyResult<_>>()?
    } else {
        Vec::new()
    };
    let target = match &values {
        Some(y) => Target::Values(y.as_slice().map_err(value_error)?),
        None => Target::Classes(&labels),
    };
    let weights = sample_weight
        .as_ref()
        .map(|w| w.as_slice().map_err(value_error))
        .transpose()?;
    let init = init_score
        .as_ref()
        .map(|s| s.as_slice().map_err(value_error))
        .transpose()?;
    let n_labels = match target {
        Target::Values(y) => y.len(),
        _ => labels.len(),
    };
    let fit = |trainer: &EbmTrainer, names: &[&str], columns: &[Column<'_>]| match (weights, init) {
        (Some(w), Some(init)) => trainer.fit_from_scores(names, columns, target, w, init),
        (None, Some(init)) => {
            trainer.fit_from_scores(names, columns, target, &vec![1.0; n_labels], init)
        }
        (Some(w), None) => trainer.fit_weighted(names, columns, target, w),
        (None, None) => trainer.fit(names, columns, target),
    };

    let ebm = if let Ok(specs) = data.cast::<PyList>() {
        let names = names.ok_or_else(|| PyValueError::new_err("names are needed with specs"))?;
        if names.len() != specs.len() {
            return Err(PyValueError::new_err(format!(
                "got {} names for {} columns",
                names.len(),
                specs.len()
            )));
        }
        let specs = specs
            .iter()
            .map(|s| parse_spec(&s))
            .collect::<PyResult<Vec<_>>>()?;
        let nominal = |j: usize| {
            kinds
                .get(j)
                .copied()
                .flatten()
                .is_some_and(|k| k != FeatureKind::Continuous)
        };
        let prepared = prepare(&specs, nominal)?;
        let values = prepared_values(&prepared);
        let columns = prepared_columns(&prepared, &values);
        // Codes of an unspecified kind are a text column, whose distinct
        // values were numbered to read each once: what they spell decides.
        // The Python layer gives the kind of categorical columns.
        for (kind, column) in kinds.iter_mut().zip(&columns) {
            if let (None, Column::Codes { categories, .. }) = (&kind, column) {
                *kind = Some(default_kind(&Column::Values(categories)));
            }
        }
        trainer = trainer.feature_kinds(&kinds);
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        interruptible(py, &cancel, progress, || {
            fit(&trainer, &name_refs, &columns)
        })?
    } else {
        let table: PyTable = data.extract()?;
        let (batches, schema) = table.into_inner();
        let names: Vec<String> =
            names.unwrap_or_else(|| schema.fields().iter().map(|f| f.name().clone()).collect());
        trainer = trainer.feature_kinds(&kinds);
        interruptible(py, &cancel, progress, || {
            let batch = arrow_select::concat::concat_batches(&schema, &batches)
                .map_err(|e| ebm::Error::Training(e.to_string()))?;
            let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
            ebm::arrow_columns_par(&batch, &name_refs, |columns| {
                fit(&trainer, &name_refs, columns)
            })
        })?
    }
    .map_err(value_error)?;
    // What came since the last call: at least that training is done.
    if let Some(progress) = progress {
        progress.tell(py)?;
    }
    // A trained model has every field, as `interpret` would write it.
    Model::new(py, ebm, true)
}

#[pymodule]
fn _ebm_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Model>()?;
    m.add_class::<PyBinned>()?;
    m.add_function(wrap_pyfunction!(train, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_into, m)?)?;
    Ok(())
}
