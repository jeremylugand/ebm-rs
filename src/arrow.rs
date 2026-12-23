//! Reading feature columns from Arrow record batches (feature `arrow`).
//!
//! Columns are matched to features by name and converted to [`Column`]s
//! without copying where the Arrow layout allows it (`Float64` and `Int64`
//! arrays without nulls are borrowed as they are). Values are binned the way
//! `interpret` bins the same data from pandas or polars: integers stay
//! exact, dictionary arrays are binned once per category, and decimals keep
//! the digits Python's `Decimal` shows.

use std::borrow::Cow;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type, DecimalType, Float64Type,
    Int32Type, Int64Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Schema};

use crate::batch::Column;
use crate::binned::{Binned, RowsMut};
use crate::error::{Error, Result};
use crate::model::{Ebm, Value};

/// An Arrow column converted to something a [`Column`] can borrow.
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

/// Text and binary Arrow arrays as text; binary values must be ASCII, as
/// `interpret` requires of bytes. `None` if the array holds neither.
fn arrow_strings(arr: &dyn Array) -> Option<std::result::Result<Vec<Option<&str>>, String>> {
    fn ascii(b: Option<&[u8]>) -> std::result::Result<Option<&str>, String> {
        b.map(|b| match std::str::from_utf8(b) {
            Ok(s) if s.is_ascii() => Ok(s),
            _ => Err("binary values must be ASCII text".to_string()),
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

fn arrow_numbers(arr: &dyn Array) -> std::result::Result<Cow<'_, [f64]>, String> {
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
fn arrow_integers(arr: &dyn Array) -> std::result::Result<ArrowCol<'_>, String> {
    let missing = arr
        .logical_nulls()
        .map(|nulls| nulls.iter().map(|valid| !valid).collect());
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
fn arrow_integer_values(arr: &dyn Array) -> std::result::Result<Vec<Value<'static>>, String> {
    let exact = |v: Option<i128>| v.map_or(Value::Missing, Value::Integer);
    if let DataType::UInt64 = arr.data_type() {
        let a = arr.as_primitive::<UInt64Type>();
        return Ok(a.iter().map(|v| exact(v.map(i128::from))).collect());
    }
    let cast = arrow_cast::cast(arr, &DataType::Int64).map_err(|e| e.to_string())?;
    let a = cast.as_primitive::<Int64Type>();
    Ok(a.iter().map(|v| exact(v.map(i128::from))).collect())
}

/// Decimals as the text Python's `Decimal` shows (its scale and exact
/// digits), which is what `interpret` bins.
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

/// Decimal arrays (or dictionaries of decimals) as text; `None` for others.
fn normalize_arrow_decimals(arr: &dyn Array) -> Option<ArrayRef> {
    Some(match arr.data_type() {
        DataType::Decimal32(_, scale) => arrow_decimal_strings::<Decimal32Type>(arr, *scale),
        DataType::Decimal64(_, scale) => arrow_decimal_strings::<Decimal64Type>(arr, *scale),
        DataType::Decimal128(_, scale) => arrow_decimal_strings::<Decimal128Type>(arr, *scale),
        DataType::Decimal256(_, scale) => arrow_decimal_strings::<Decimal256Type>(arr, *scale),
        DataType::Dictionary(..) => {
            let dict = arr.as_any_dictionary();
            dict.with_values(normalize_arrow_decimals(dict.values().as_ref())?)
        }
        _ => return None,
    })
}

/// Convert one column; errors are the reason, without the column's name.
fn convert_arrow(arr: &ArrayRef) -> std::result::Result<ArrowCol<'_>, String> {
    let arr = arr.as_ref();
    if let Some(texts) = arrow_strings(arr) {
        return Ok(ArrowCol::Texts(texts?));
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
                texts?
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
                    "unsupported dictionary values of type {value_type}"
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
        dt => Err(format!("unsupported type {dt}")),
    }
}

/// The index in `schema` of the column of each name, or `None` for those that
/// aren't `used`, whether there is one or not.
fn feature_indexes(
    schema: &Schema,
    names: &[&str],
    used: impl Fn(usize) -> bool,
) -> Result<Vec<Option<usize>>> {
    names
        .iter()
        .enumerate()
        .map(|(j, &name)| {
            if !used(j) {
                return Ok(None);
            }
            let mut matches = schema
                .fields()
                .iter()
                .enumerate()
                .filter(|(_, f)| f.name() == name);
            let (index, _) = matches
                .next()
                .ok_or_else(|| Error::MissingColumn(name.to_string()))?;
            if matches.next().is_some() {
                return Err(Error::DuplicateColumn(name.to_string()));
            }
            Ok(Some(index))
        })
        .collect()
}

/// Whether to convert a batch's columns on rayon's thread pool: more than
/// one column and enough values for the threads to pay off (measured: from
/// about 2,000 rows of 50 columns, numbers and texts).
#[cfg(feature = "parallel")]
fn arrow_uses_threads(rows: usize, columns: usize) -> bool {
    columns > 1 && rows.saturating_mul(columns) >= 2 * crate::batch::PAR_MIN_WORK
}

#[cfg(not(feature = "parallel"))]
fn arrow_uses_threads(_rows: usize, _columns: usize) -> bool {
    false
}

/// `f(j, indexes[j])` for every feature `j`, in feature order, on rayon's
/// thread pool when `parallel` is set (and the `parallel` feature is on).
fn map_features<T: Send>(
    indexes: &[Option<usize>],
    parallel: bool,
    f: impl Fn(usize, Option<usize>) -> T + Sync,
) -> Vec<T> {
    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        return indexes
            .par_iter()
            .enumerate()
            .map(|(j, &i)| f(j, i))
            .collect();
    }
    let _ = parallel;
    indexes.iter().enumerate().map(|(j, &i)| f(j, i)).collect()
}

impl Ebm {
    /// Read the model's feature columns from an Arrow record batch and pass
    /// them, in feature order, to `f`: typically a batch method.
    ///
    /// ```no_run
    /// # fn run(model: &ebm::Ebm, batch: &arrow_array::RecordBatch) -> ebm::Result<()> {
    /// let proba = model.with_arrow_columns(batch, |columns| {
    ///     model.predict_proba_batch(columns)
    /// })?;
    /// # Ok(()) }
    /// ```
    ///
    /// Columns are matched to features by name; other columns are ignored.
    /// A feature that no term reads needs no column, and one it has isn't
    /// read: `f` gets [`Column::Missing`] in its place. For a model without
    /// features, `f` gets one, for the number of rows.
    /// Supported types: numbers and booleans, integers of any width (kept
    /// exact), text and ASCII binary, decimals (binned by the text Python's
    /// `Decimal` shows), dictionaries of any of these (each category is
    /// binned once) and null columns. Nulls are missing values.
    ///
    /// Runs on the calling thread: `with_arrow_columns_par` (feature
    /// `parallel`, on by default) uses every core for large batches.
    ///
    /// Needs the `arrow` feature. The record batch must come from the
    /// `arrow-array` version this crate depends on.
    ///
    /// Fails with [`Error::MissingColumn`] or [`Error::DuplicateColumn`]
    /// when a feature some term reads has no column or several, and with
    /// [`Error::UnsupportedColumn`] if its column is of another type.
    pub fn with_arrow_columns<T>(
        &self,
        batch: &RecordBatch,
        f: impl FnOnce(&[Column<'_>]) -> Result<T>,
    ) -> Result<T> {
        self.arrow_columns(batch, false, f)
    }

    /// Multi-core [`with_arrow_columns`](Self::with_arrow_columns): a large
    /// batch's columns are converted one per task on rayon's thread pool.
    /// The columns and errors are the same.
    #[cfg(feature = "parallel")]
    pub fn with_arrow_columns_par<T>(
        &self,
        batch: &RecordBatch,
        f: impl FnOnce(&[Column<'_>]) -> Result<T>,
    ) -> Result<T> {
        self.arrow_columns(batch, true, f)
    }

    fn arrow_columns<T>(
        &self,
        batch: &RecordBatch,
        parallel: bool,
        f: impl FnOnce(&[Column<'_>]) -> Result<T>,
    ) -> Result<T> {
        if self.features.is_empty() {
            return f(&[Column::Missing(batch.num_rows())]);
        }
        let names: Vec<&str> = self.feature_names().collect();
        arrow_columns_impl(batch, &names, |j| self.used_features[j], parallel, f)
    }

    /// Bin the rows of every record batch, one batch after another, into one
    /// [`Binned`], as [`bin_columns`](Self::bin_columns) bins columns. Read
    /// the batches' columns as [`with_arrow_columns`](Self::with_arrow_columns)
    /// does.
    ///
    /// Uses rayon's thread pool when there are enough rows in all, even in
    /// many small batches, with the `parallel` feature (on by default).
    /// Fails like `with_arrow_columns`, for the first batch it can't read.
    pub fn bin_arrow_batches(&self, batches: &[RecordBatch]) -> Result<Binned> {
        self.bin_arrow_batches_with(batches, true)
    }

    /// [`bin_arrow_batches`](Self::bin_arrow_batches), on the calling thread
    /// unless `parallel`. For the Python bindings.
    #[doc(hidden)]
    pub fn bin_arrow_batches_with(
        &self,
        batches: &[RecordBatch],
        parallel: bool,
    ) -> Result<Binned> {
        let n_rows = batches.iter().map(RecordBatch::num_rows).sum();
        let mut binned = self.new_binned(n_rows)?;
        let mut others = binned.rows_mut();
        let mut parts = Vec::with_capacity(batches.len());
        for batch in batches {
            let (part, rest) = others.split_at(batch.num_rows());
            parts.push((batch, part));
            others = rest;
        }
        let bin = |(batch, out): (&RecordBatch, RowsMut<'_>)| {
            self.arrow_columns(batch, parallel, |columns| {
                let rows = self.check_columns(columns)?;
                self.bin_rows(columns, out, rows, parallel);
                Ok(())
            })
        };
        #[cfg(feature = "parallel")]
        if crate::binned::binned_uses_threads(parallel, n_rows, 1, self.used_slots.len()) {
            use rayon::prelude::*;
            let done: Vec<Result<()>> = parts.into_par_iter().map(bin).collect();
            // In order, so the error is the first batch's that has one.
            done.into_iter().collect::<Result<()>>()?;
            return Ok(binned);
        }
        parts.into_iter().try_for_each(bin)?;
        Ok(binned)
    }
}

/// Call `f` with the columns of `batch` named `names`, in that order,
/// converted as [`Ebm::with_arrow_columns`] converts a model's features: for
/// data without a model yet, such as training data (feature `train`).
///
/// Needs the `arrow` feature. Fails with [`Error::MissingColumn`] or
/// [`Error::DuplicateColumn`] when a name has no column or several, and with
/// [`Error::UnsupportedColumn`] for a column of another type.
pub fn arrow_columns<T>(
    batch: &RecordBatch,
    names: &[&str],
    f: impl FnOnce(&[Column<'_>]) -> Result<T>,
) -> Result<T> {
    arrow_columns_impl(batch, names, |_| true, false, f)
}

/// Multi-core [`arrow_columns`]: a large batch's columns are converted one
/// per task on rayon's thread pool. The columns and errors are the same.
#[cfg(feature = "parallel")]
pub fn arrow_columns_par<T>(
    batch: &RecordBatch,
    names: &[&str],
    f: impl FnOnce(&[Column<'_>]) -> Result<T>,
) -> Result<T> {
    arrow_columns_impl(batch, names, |_| true, true, f)
}

/// The columns named `names`, with [`Column::Missing`] for those that aren't
/// `used`.
fn arrow_columns_impl<T>(
    batch: &RecordBatch,
    names: &[&str],
    used: impl Fn(usize) -> bool,
    parallel: bool,
    f: impl FnOnce(&[Column<'_>]) -> Result<T>,
) -> Result<T> {
    let indexes = feature_indexes(&batch.schema(), names, used)?;
    let n_read = indexes.iter().flatten().count();
    let parallel = parallel && arrow_uses_threads(batch.num_rows(), n_read);
    let normalized = map_features(&indexes, parallel, |_, i| {
        i.and_then(|i| normalize_arrow_decimals(batch.column(i).as_ref()))
    });
    // Every result, then the first error in feature order, so the error
    // names the same column with or without threads.
    let converted = map_features(&indexes, parallel, |j, i| {
        let Some(i) = i else {
            return Ok(None);
        };
        let column = normalized[j].as_ref().unwrap_or_else(|| batch.column(i));
        match convert_arrow(column) {
            Ok(column) => Ok(Some(column)),
            Err(reason) => Err(Error::UnsupportedColumn {
                name: names[j].to_string(),
                reason,
            }),
        }
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let columns: Vec<Column<'_>> = converted
        .iter()
        .map(|column| match column {
            Some(column) => column.as_column(),
            None => Column::Missing(batch.num_rows()),
        })
        .collect();
    f(&columns)
}
