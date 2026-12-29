//! Shared conversion helpers: numpy ↔ Rust zero-copy bridge.
//!
//! All numpy ↔ Column conversion lives here so that higher-level Python
//! wrapper types can reuse without duplication.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use ndarray::{Array, CowArray, Dimension, IxDyn};
use numpy::PyArray;
use py_backed_ndarray::{PyBackedArray, cast_array};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::ColumnKey;
use crate::row::OwnedCellValue;
use crate::schema::Schema;
use crate::selector::SelectorRepr;
use crate::storage::arrow_backed_array::ArrowBackedArray;
use crate::storage::{MmapPolicy, ReadOptions};
use crate::types::{Column, ColumnShape, DType, DiscreteScalar, Scalar};
use crate::view::CollectionView;

use super::column_buffer::is_buffer_memory;

// ---------------------------------------------------------------------------
// Integer arguments
// ---------------------------------------------------------------------------

/// The value of the integer argument that a message calls `argument`. A value
/// below zero or beyond `usize` raises `ValueError`.
pub fn non_negative(argument: &str, value: i128) -> PyResult<usize> {
    usize::try_from(value).map_err(|_| {
        let problem = if value < 0 {
            "must not be negative"
        } else {
            "is too large"
        };
        PyValueError::new_err(format!("{argument} {problem}, got {value}"))
    })
}

/// The lengths of a shape argument, checked by [`non_negative`].
pub fn shape_lengths(shape: Vec<i128>) -> PyResult<Vec<usize>> {
    shape
        .into_iter()
        .map(|length| non_negative("a length in shape", length))
        .collect()
}

/// The rows from the argument `start` to the argument `stop`, checked by
/// [`non_negative`].
pub fn row_range(start: i128, stop: i128) -> PyResult<Range<usize>> {
    Ok(non_negative("start", start)?..non_negative("stop", stop)?)
}

/// The ranges of an argument with ``(start, stop)`` tuples, checked by
/// [`non_negative`].
pub fn non_negative_ranges(
    argument: &str,
    ranges: Vec<(i128, i128)>,
) -> PyResult<Vec<Range<usize>>> {
    let bound = format!("a bound in {argument}");
    ranges
        .into_iter()
        .map(|(start, stop)| Ok(non_negative(&bound, start)?..non_negative(&bound, stop)?))
        .collect()
}

/// The policy that a size in bytes, named `argument`, and `scratch_dir` describe.
pub(super) fn mmap_policy(
    argument: &str,
    threshold: Option<i128>,
    scratch_dir: Option<PathBuf>,
) -> PyResult<Option<MmapPolicy>> {
    threshold
        .map(|threshold| {
            Ok(MmapPolicy {
                threshold_bytes: non_negative(argument, threshold)?,
                scratch_dir,
            })
        })
        .transpose()
}

/// The options that the argument `mmap_threshold` of `from_file` describes.
pub fn read_options(mmap_threshold: Option<i128>) -> PyResult<ReadOptions> {
    Ok(ReadOptions {
        mmap_policy: mmap_policy("mmap_threshold", mmap_threshold, None)?,
    })
}

/// A category code argument. An integer outside `[0, 256)` raises `ValueError`; PyO3
/// raises `OverflowError` for a plain `u8`.
pub(super) struct CategoryCode(pub(super) u8);

impl<'py> FromPyObject<'_, 'py> for CategoryCode {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        obj.extract().map(Self).map_err(|err| {
            if err.is_instance_of::<PyOverflowError>(obj.py()) {
                PyValueError::new_err(format!("a categorical code cannot be {}", *obj))
            } else {
                err
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Contiguous array helpers
// ---------------------------------------------------------------------------

/// Copy the elements of a numpy array in the order of its axes, last axis fastest.
pub fn contiguous_vec<T: numpy::Element + Copy, D: Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
) -> PyResult<Vec<T>> {
    use numpy::PyArrayMethods;
    let readonly = arr
        .try_readonly()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("cannot read array: {e}")))?;
    let view = readonly.as_array();
    // `readonly.as_slice()` has the elements in memory order, also for Fortran order.
    Ok(match view.as_slice() {
        Some(slice) => slice.to_vec(),
        None => view.iter().copied().collect(),
    })
}

// ---------------------------------------------------------------------------
// DType → Python object
// ---------------------------------------------------------------------------

/// Convert a Rust [`DType`] to a Python DType subclass instance.
pub fn dtype_to_python<'py>(
    py: Python<'py>,
    dtype: &DType,
) -> PyResult<Bound<'py, pyo3::types::PyAny>> {
    use super::types::{PyCategoricalDType, PyDType, PyFloatDType, PyIntDType};
    match dtype {
        DType::F64 => {
            let o = Py::new(py, (PyFloatDType, PyDType))?;
            Ok(o.into_bound(py).into_any())
        }
        DType::I64 => {
            let o = Py::new(py, (PyIntDType, PyDType))?;
            Ok(o.into_bound(py).into_any())
        }
        DType::Categorical(cat) => {
            let o = Py::new(
                py,
                (
                    PyCategoricalDType {
                        inner: (**cat).clone(),
                    },
                    PyDType,
                ),
            )?;
            Ok(o.into_bound(py).into_any())
        }
    }
}

// ---------------------------------------------------------------------------
// Shape helpers
// ---------------------------------------------------------------------------

/// Convert an optional Python shape (trailing dims) to a [`ColumnShape`].
///
/// `None` or an empty vec → `Scalar`. Otherwise → `Fixed(dims)`.
pub fn shape_to_rust(shape: Option<Vec<usize>>) -> ColumnShape {
    match shape {
        None => ColumnShape::Scalar,
        Some(dims) if dims.is_empty() => ColumnShape::Scalar,
        Some(dims) => ColumnShape::Fixed(dims),
    }
}

// ---------------------------------------------------------------------------
// numpy → Column
// ---------------------------------------------------------------------------

/// Zero-copy numpy → [`Column`] conversion via [`PyBackedArray`].
///
/// The `array` must be a numpy array whose element type matches `dtype`:
/// - `DType::F64` → `float64` array
/// - `DType::I64` → `int64` array
/// - `DType::Categorical(_)` → `uint8` array
///
/// A mismatch is a `PyTypeError` naming `column`, the element type the schema
/// declares for it, and the one that arrived — the caller's mistake is against
/// that column's declaration, not against the set of element types a column can
/// have. Negative strides and unaligned elements are a `PyValueError`, as is a
/// code without a category.
///
/// An array of `ColumnBuffer.to_numpy` is copied: the buffer can still write to
/// its memory.
pub fn numpy_to_column(array: &Bound<'_, PyAny>, dtype: &DType, column: &str) -> PyResult<Column> {
    let parameter = format!("data for column '{column}'");
    let copy;
    let array = if is_buffer_memory(array)? {
        copy = array.call_method0("copy")?;
        &copy
    } else {
        array
    };
    match dtype {
        DType::F64 => {
            let arr = cast_array::<f64, IxDyn>(array, &parameter)?;
            let pba = PyBackedArray::<f64, IxDyn>::new_named(arr, &parameter)?;
            Ok(Column::F64(ArrowBackedArray::from_py_backed(pba)))
        }
        DType::I64 => {
            let arr = cast_array::<i64, IxDyn>(array, &parameter)?;
            let pba = PyBackedArray::<i64, IxDyn>::new_named(arr, &parameter)?;
            Ok(Column::I64(ArrowBackedArray::from_py_backed(pba)))
        }
        DType::Categorical(cat_dtype) => {
            let arr = cast_array::<u8, IxDyn>(array, &parameter)?;
            let pba = PyBackedArray::<u8, IxDyn>::new_named(arr, &parameter)?;
            cat_dtype
                .check_codes(pba.view())
                .map_err(|err| err.of_column(&ColumnKey::new(column)))?;
            Ok(Column::Categorical {
                codes: ArrowBackedArray::from_py_backed(pba),
                dtype: Arc::clone(cat_dtype),
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Column → numpy
// ---------------------------------------------------------------------------

/// Zero-copy [`Column`] → numpy conversion via `to_numpy`.
///
/// Returns a `PyAny` (dynamically typed numpy array) because the element type
/// depends on the column variant at runtime.
pub fn column_to_numpy<'py>(py: Python<'py>, col: &Column) -> PyResult<Bound<'py, PyAny>> {
    match col {
        Column::F64(arr) => arr.to_numpy(py).map(|a| a.into_any()),
        Column::I64(arr) => arr.to_numpy(py).map(|a| a.into_any()),
        Column::Categorical { codes, .. } => codes.to_numpy(py).map(|a| a.into_any()),
    }
}

// ---------------------------------------------------------------------------
// CollectionView column slice → numpy
// ---------------------------------------------------------------------------

/// Zero-copy column slice → numpy for contiguous selectors; gather for indexed.
///
/// Dispatch:
/// - `SelectorRepr::All` → zero-copy via `column_to_numpy`
/// - `SelectorRepr::Range` → slice column via `slice_axis0`, then zero-copy
/// - Other selectors → materialize via [`CowArray`] (copies)
pub fn column_slice_to_numpy<'py>(
    py: Python<'py>,
    view: &CollectionView,
    key: &ColumnKey,
) -> PyResult<Bound<'py, PyAny>> {
    let col = view.store().column(key)?;
    let selector = view.selector();

    match &selector.repr {
        SelectorRepr::All => column_to_numpy(py, col),

        SelectorRepr::Range(r) => {
            let sliced = col.slice_axis0(r.start, r.end);
            column_to_numpy(py, &sliced)
        }

        SelectorRepr::Indices(indices) => {
            materialize_indexed_column(py, col, indices.iter().copied())
        }

        SelectorRepr::Ranges(ranges) => {
            let indices = crate::selector::flatten_ranges(ranges);
            materialize_indexed_column(py, col, indices.into_iter())
        }
    }
}

/// Gather rows by index, materialize into a new owned array, then convert to numpy.
///
/// The returned array has `writeable=False` set, matching the backed
/// (zero-copy) path. The contract of `CollectionView.column` is that the
/// returned array is read-only regardless of selector variant; callers who
/// need a writable copy must call `.copy()` explicitly.
fn materialize_indexed_column<'py>(
    py: Python<'py>,
    col: &Column,
    indices: impl Iterator<Item = usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let indices: Vec<usize> = indices.collect();
    let n = indices.len();

    match col {
        Column::F64(arr) => {
            let view = arr.view();
            let shape = col.shape();
            let trailing = &shape[1..];
            let row_len: usize = if trailing.is_empty() {
                1
            } else {
                trailing.iter().product()
            };
            let mut data: Vec<f64> = Vec::with_capacity(n * row_len);
            for &i in &indices {
                let row = view.index_axis(ndarray::Axis(0), i);
                data.extend(row.iter().copied());
            }
            let mut full_shape = vec![n];
            full_shape.extend_from_slice(trailing);
            let owned: CowArray<'_, f64, IxDyn> = CowArray::from(
                Array::from_shape_vec(IxDyn(&full_shape), data)
                    .expect("shape matches gathered data"),
            );
            let np_arr: Bound<'_, PyArray<f64, IxDyn>> =
                numpy::PyArray::from_array(py, &owned.view());
            np_arr.getattr("flags")?.setattr("writeable", false)?;
            Ok(np_arr.into_any())
        }
        Column::I64(arr) => {
            let view = arr.view();
            let shape = col.shape();
            let trailing = &shape[1..];
            let row_len: usize = if trailing.is_empty() {
                1
            } else {
                trailing.iter().product()
            };
            let mut data: Vec<i64> = Vec::with_capacity(n * row_len);
            for &i in &indices {
                let row = view.index_axis(ndarray::Axis(0), i);
                data.extend(row.iter().copied());
            }
            let mut full_shape = vec![n];
            full_shape.extend_from_slice(trailing);
            let owned: CowArray<'_, i64, IxDyn> = CowArray::from(
                Array::from_shape_vec(IxDyn(&full_shape), data)
                    .expect("shape matches gathered data"),
            );
            let np_arr: Bound<'_, PyArray<i64, IxDyn>> =
                numpy::PyArray::from_array(py, &owned.view());
            np_arr.getattr("flags")?.setattr("writeable", false)?;
            Ok(np_arr.into_any())
        }
        Column::Categorical { codes, .. } => {
            let view = codes.view();
            let shape = col.shape();
            let trailing = &shape[1..];
            let row_len: usize = if trailing.is_empty() {
                1
            } else {
                trailing.iter().product()
            };
            let mut data: Vec<u8> = Vec::with_capacity(n * row_len);
            for &i in &indices {
                let row = view.index_axis(ndarray::Axis(0), i);
                data.extend(row.iter().copied());
            }
            let mut full_shape = vec![n];
            full_shape.extend_from_slice(trailing);
            let owned: CowArray<'_, u8, IxDyn> = CowArray::from(
                Array::from_shape_vec(IxDyn(&full_shape), data)
                    .expect("shape matches gathered data"),
            );
            let np_arr: Bound<'_, PyArray<u8, IxDyn>> =
                numpy::PyArray::from_array(py, &owned.view());
            np_arr.getattr("flags")?.setattr("writeable", false)?;
            Ok(np_arr.into_any())
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar → Python
// ---------------------------------------------------------------------------

/// Convert a [`Scalar`] to a Python object.
///
/// - `F64` → Python `float`
/// - `I64` → Python `int`
/// - `Categorical` → Python `str` (decoded label)
pub(crate) fn scalar_to_python(py: Python<'_>, scalar: &Scalar) -> PyResult<Py<PyAny>> {
    match scalar {
        Scalar::F64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        Scalar::I64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        Scalar::Categorical { code, dtype } => {
            let label = dtype.decode(*code).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("invalid categorical code: {e}"))
            })?;
            Ok(PyString::new(py, label).into_any().unbind())
        }
    }
}

// ---------------------------------------------------------------------------
// OwnedCellValue → Python
// ---------------------------------------------------------------------------

/// Convert an [`OwnedCellValue`] to a Python object.
///
/// - Scalars are forwarded to [`scalar_to_python`].
/// - N-D arrays are converted to numpy via a zero-copy path where possible,
///   or via a copy for arrays that are already owned.
pub(crate) fn owned_cell_to_python(py: Python<'_>, cell: &OwnedCellValue) -> PyResult<Py<PyAny>> {
    match cell {
        OwnedCellValue::Scalar(s) => scalar_to_python(py, s),
        OwnedCellValue::F64Array(arr) => {
            let np = numpy::PyArray::from_array(py, &arr.view());
            Ok(np.into_any().unbind())
        }
        OwnedCellValue::I64Array(arr) => {
            let np = numpy::PyArray::from_array(py, &arr.view());
            Ok(np.into_any().unbind())
        }
        OwnedCellValue::CategoricalArray { codes, .. } => {
            let np = numpy::PyArray::from_array(py, &codes.view());
            Ok(np.into_any().unbind())
        }
    }
}

// ---------------------------------------------------------------------------
// DiscreteScalar → Python (for partition_by keys)
// ---------------------------------------------------------------------------

/// Convert a [`DiscreteScalar`] group key to a Python object.
///
/// Looks up the key's dtype from the schema to resolve categorical labels.
///
/// - `I64` → Python `int`
/// - `Categorical` → Python `str` (decoded label) if the key's column is
///   categorical in `schema`, otherwise Python `int` (raw code)
pub fn discrete_scalar_to_python(
    py: Python<'_>,
    scalar: &DiscreteScalar,
    key: &ColumnKey,
    schema: &Schema,
) -> PyResult<Py<PyAny>> {
    match scalar {
        DiscreteScalar::I64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        DiscreteScalar::Categorical(code) => {
            // Try to resolve the categorical label from the schema.
            if let Ok(DType::Categorical(cat_dtype)) = schema.dtype_for(key) {
                let label = cat_dtype.decode(*code).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "invalid categorical code: {e}"
                    ))
                })?;
                return Ok(PyString::new(py, label).into_any().unbind());
            }
            // Fallback: return raw code as int.
            Ok((*code as i64).into_pyobject(py)?.into_any().unbind())
        }
    }
}
