//! Python wrapper for `ColumnBuffer`.
//!
//! Dispatches over `ColumnBuffer<f64>`, `ColumnBuffer<i64>`, and
//! `CategoricalColumnBuffer` via an internal enum.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ndarray::IxDyn;
use numpy::{PyArray, PyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use py_backed_ndarray::{addressable_or_copy, array_type_error, read_array};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::error::{Result, fmt_shape};
use crate::storage::column_writer::ColumnWriter;
use crate::storage::{CategoricalColumnBuffer, ColumnBuffer, MmapPolicy};
use crate::types::{Column, DType};

use super::column::PyColumn;
use super::convert::{
    CategoryCode, contiguous_vec, dtype_to_python, mmap_policy, non_negative, shape_lengths,
};
use super::types::dtype_from_pyany;

// ---------------------------------------------------------------------------
// Internal enum
// ---------------------------------------------------------------------------

enum InnerBuffer {
    F64(ColumnBuffer<f64>),
    I64(ColumnBuffer<i64>),
    Categorical(CategoricalColumnBuffer),
}

impl InnerBuffer {
    fn new(dtype: &DType, shape: &[usize], policy: Option<&MmapPolicy>) -> Result<Self> {
        Ok(match dtype {
            DType::F64 => InnerBuffer::F64(ColumnBuffer::new(shape, policy)?),
            DType::I64 => InnerBuffer::I64(ColumnBuffer::new(shape, policy)?),
            DType::Categorical(categories) => InnerBuffer::Categorical(
                CategoricalColumnBuffer::new(shape, Arc::clone(categories), policy)?,
            ),
        })
    }

    fn remaining(&self) -> usize {
        match self {
            InnerBuffer::F64(b) => b.remaining(),
            InnerBuffer::I64(b) => b.remaining(),
            InnerBuffer::Categorical(b) => b.remaining(),
        }
    }

    fn duplicate(&self, policy: Option<&MmapPolicy>) -> Result<Self> {
        Ok(match self {
            InnerBuffer::F64(b) => InnerBuffer::F64(b.duplicate(policy)?),
            InnerBuffer::I64(b) => InnerBuffer::I64(b.duplicate(policy)?),
            InnerBuffer::Categorical(b) => InnerBuffer::Categorical(b.duplicate(policy)?),
        })
    }

    fn into_column(self, shape: &[usize]) -> Result<Column> {
        match self {
            InnerBuffer::F64(b) => b.into_column(IxDyn(shape)),
            InnerBuffer::I64(b) => b.into_column(IxDyn(shape)),
            InnerBuffer::Categorical(b) => b.into_column(IxDyn(shape)),
        }
    }
}

/// The base object of every array handed out by `ColumnBuffer.to_numpy`. It
/// keeps the memory of the array alive.
#[pyclass(frozen)]
struct PyBufferMemory {
    _memory: Arc<Mutex<InnerBuffer>>,
}

/// Whether `array` is, or is a view of, an array from `ColumnBuffer.to_numpy`.
pub(super) fn is_buffer_memory(array: &Bound<'_, PyAny>) -> PyResult<bool> {
    let mut owner = array.clone();
    while owner.is_instance_of::<PyUntypedArray>() {
        owner = owner.getattr("base")?;
    }
    Ok(owner.is_instance_of::<PyBufferMemory>())
}

fn lock(memory: &Mutex<InnerBuffer>) -> MutexGuard<'_, InnerBuffer> {
    memory.lock().unwrap_or_else(PoisonError::into_inner)
}

fn consumed() -> PyErr {
    PyValueError::new_err("ColumnBuffer has already been consumed")
}

/// Resolve the repetition count for `fill_repeating`.
///
/// If `count` is `Some(n)`, returns `n` directly.
/// If `count` is `None`, computes `remaining / pattern_len` and errors
/// if not evenly divisible.
fn resolve_fill_count(
    pattern_len: usize,
    remaining: usize,
    count: Option<usize>,
) -> PyResult<usize> {
    match count {
        Some(n) => Ok(n),
        None => {
            if pattern_len == 0 || !remaining.is_multiple_of(pattern_len) {
                return Err(PyValueError::new_err(format!(
                    "pattern length {pattern_len} does not divide remaining count {remaining}"
                )));
            }
            Ok(remaining / pattern_len)
        }
    }
}

fn shape_error(parameter: &str, expected: &str, got: &[usize]) -> PyErr {
    PyTypeError::new_err(format!(
        "{parameter} must have shape {expected}, got {}",
        fmt_shape(got)
    ))
}

/// The elements of one row, an array of exactly the shape `trailing`.
fn row_values<T: numpy::Element + Copy>(
    value: &Bound<'_, PyAny>,
    trailing: &[usize],
) -> PyResult<Vec<T>> {
    let array = read_array::<T, IxDyn>(value, "value")?;
    if array.shape() != trailing {
        return Err(shape_error("value", &fmt_shape(trailing), array.shape()));
    }
    contiguous_vec(&array)
}

/// The elements of a chunk of rows, an array of shape `(n, *trailing)`.
fn chunk_values<T: numpy::Element + Copy>(
    chunk: &Bound<'_, PyAny>,
    trailing: &[usize],
) -> PyResult<Vec<T>> {
    let array = read_array::<T, IxDyn>(chunk, "chunk")?;
    if array.shape().get(1..) != Some(trailing) {
        let dims: Vec<String> = trailing.iter().map(|len| format!(" {len}")).collect();
        let expected = format!("(n,{})", dims.join(","));
        return Err(shape_error("chunk", &expected, array.shape()));
    }
    contiguous_vec(&array)
}

/// The elements of an array pattern for `fill_repeating`.
fn pattern_values<T: numpy::Element + Copy>(
    pattern: &Bound<'_, PyAny>,
    expected: &str,
) -> PyResult<Vec<T>> {
    let array = pattern
        .cast::<PyArrayDyn<T>>()
        .map_err(|_| array_type_error("pattern", expected, pattern))
        .and_then(addressable_or_copy)?;
    contiguous_vec(&array)
}

// ---------------------------------------------------------------------------
// PyColumnBuffer
// ---------------------------------------------------------------------------

//  @pyi-doc:ColumnBuffer:python/vassi/columnar_store/store/__init__.pyi
/// Pre-allocated buffer to fill a column step by step.
#[pyclass(name = "ColumnBuffer")]
pub struct PyColumnBuffer {
    /// Shared with the arrays that `to_numpy` hands out; `None` once consumed.
    memory: Option<Arc<Mutex<InnerBuffer>>>,
    /// Full shape including the leading row-count dimension.
    pub(crate) shape: Vec<usize>,
    /// The Rust DType used at construction.
    rust_dtype: DType,
    policy: Option<MmapPolicy>,
}

impl PyColumnBuffer {
    /// Create a buffer from a Rust DType and full shape.
    /// Used by Schema.buffer() and DataStore.buffer().
    pub(crate) fn from_rust_dtype(
        dtype: DType,
        shape: Vec<usize>,
        policy: Option<MmapPolicy>,
    ) -> PyResult<Self> {
        if shape.is_empty() {
            return Err(PyValueError::new_err(
                "shape must start with the number of rows, got ()",
            ));
        }
        let inner = InnerBuffer::new(&dtype, &shape, policy.as_ref())?;
        Ok(Self {
            memory: Some(Arc::new(Mutex::new(inner))),
            shape,
            rust_dtype: dtype,
            policy,
        })
    }

    fn memory(&self) -> PyResult<MutexGuard<'_, InnerBuffer>> {
        self.memory.as_deref().map(lock).ok_or_else(consumed)
    }

    fn trailing(&self) -> &[usize] {
        &self.shape[1..]
    }
}

#[pymethods]
impl PyColumnBuffer {
    //  @pyi-doc:ColumnBuffer.__init__:python/vassi/columnar_store/store/__init__.pyi
    /// Allocate a buffer for a column of the given element type and full shape.
    #[new]
    #[pyo3(signature = (dtype, shape, *, mmap_threshold=None, scratch_dir=None))]
    fn new(
        dtype: &Bound<'_, PyAny>,
        shape: Vec<i128>,
        mmap_threshold: Option<i128>,
        scratch_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        Self::from_rust_dtype(
            dtype_from_pyany(dtype)?,
            shape_lengths(shape)?,
            mmap_policy("mmap_threshold", mmap_threshold, scratch_dir)?,
        )
    }

    // -----------------------------------------------------------------------
    // Properties
    // -----------------------------------------------------------------------

    //  @pyi-doc:ColumnBuffer.dtype:python/vassi/columnar_store/store/__init__.pyi
    /// Element type of the buffer.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        dtype_to_python(py, &self.rust_dtype)
    }

    //  @pyi-doc:ColumnBuffer.shape:python/vassi/columnar_store/store/__init__.pyi
    /// Full shape of the buffer, starting with the number of rows.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.shape)
    }

    //  @pyi-doc:ColumnBuffer.trailing_shape:python/vassi/columnar_store/store/__init__.pyi
    /// Shape of the value in one row, ``()`` for a scalar buffer.
    #[getter]
    fn trailing_shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.trailing())
    }

    //  @pyi-doc:ColumnBuffer.remaining:python/vassi/columnar_store/store/__init__.pyi
    /// Number of elements (rows times values per row) not yet written with ``append``, ``extend`` or ``fill_repeating``.
    #[getter]
    fn remaining(&self) -> PyResult<usize> {
        Ok(self.memory()?.remaining())
    }

    // -----------------------------------------------------------------------
    // Write methods
    // -----------------------------------------------------------------------

    //  @pyi-doc:ColumnBuffer.append:python/vassi/columnar_store/store/__init__.pyi
    /// Append a single row to the buffer.
    fn append(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let trailing = self.trailing();
        let is_scalar = trailing.is_empty();
        match &mut *self.memory()? {
            InnerBuffer::F64(buf) if is_scalar => buf.push(value.extract()?)?,
            InnerBuffer::I64(buf) if is_scalar => buf.push(value.extract()?)?,
            InnerBuffer::Categorical(buf) if is_scalar => {
                buf.push(value.extract::<CategoryCode>()?.0)?
            }
            InnerBuffer::F64(buf) => buf.extend_from_slice(&row_values(value, trailing)?)?,
            InnerBuffer::I64(buf) => buf.extend_from_slice(&row_values(value, trailing)?)?,
            InnerBuffer::Categorical(buf) => {
                buf.extend_from_slice(&row_values(value, trailing)?)?
            }
        }
        Ok(())
    }

    //  @pyi-doc:ColumnBuffer.extend:python/vassi/columnar_store/store/__init__.pyi
    /// Append several rows from a numpy array.
    fn extend(&mut self, chunk: &Bound<'_, PyAny>) -> PyResult<()> {
        let trailing = self.trailing();
        match &mut *self.memory()? {
            InnerBuffer::F64(buf) => buf.extend_from_slice(&chunk_values(chunk, trailing)?)?,
            InnerBuffer::I64(buf) => buf.extend_from_slice(&chunk_values(chunk, trailing)?)?,
            InnerBuffer::Categorical(buf) => {
                buf.extend_from_slice(&chunk_values(chunk, trailing)?)?
            }
        }
        Ok(())
    }

    //  @pyi-doc:ColumnBuffer.fill_repeating:python/vassi/columnar_store/store/__init__.pyi
    /// Fill the buffer by repeating a pattern.
    #[pyo3(signature = (pattern, count = None))]
    fn fill_repeating(&mut self, pattern: &Bound<'_, PyAny>, count: Option<i128>) -> PyResult<()> {
        let count = count
            .map(|count| non_negative("count", count))
            .transpose()?;
        let mut memory = self.memory()?;
        let remaining = memory.remaining();
        match &mut *memory {
            InnerBuffer::F64(buf) => {
                let values = match pattern.extract() {
                    Ok(scalar) => vec![scalar],
                    Err(_) => {
                        pattern_values(pattern, "an array of dtype float64 or a float64 scalar")?
                    }
                };
                buf.fill_repeating(&values, resolve_fill_count(values.len(), remaining, count)?)?
            }
            InnerBuffer::I64(buf) => {
                let values = match pattern.extract() {
                    Ok(scalar) => vec![scalar],
                    Err(_) => {
                        pattern_values(pattern, "an array of dtype int64 or an int64 scalar")?
                    }
                };
                buf.fill_repeating(&values, resolve_fill_count(values.len(), remaining, count)?)?
            }
            InnerBuffer::Categorical(buf) => {
                let codes = match pattern.extract() {
                    Ok(CategoryCode(code)) => vec![code],
                    Err(err) if err.is_instance_of::<PyValueError>(pattern.py()) => {
                        return Err(err);
                    }
                    Err(_) => pattern_values(
                        pattern,
                        "an array of dtype uint8 or an integer category code",
                    )?,
                };
                buf.fill_repeating(&codes, resolve_fill_count(codes.len(), remaining, count)?)?
            }
        }
        Ok(())
    }

    //  @pyi-doc:ColumnBuffer.to_numpy:python/vassi/columnar_store/store/__init__.pyi
    /// Return the memory of the buffer as a writable numpy array.
    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let memory = self.memory.as_ref().ok_or_else(consumed)?;
        let owner = PyBufferMemory {
            _memory: Arc::clone(memory),
        };
        let base = Bound::new(py, owner)?.into_any();
        match &mut *lock(memory) {
            InnerBuffer::F64(buf) => numpy_mut_view(buf.as_mut_slice()?, &self.shape, base),
            InnerBuffer::I64(buf) => numpy_mut_view(buf.as_mut_slice()?, &self.shape, base),
            InnerBuffer::Categorical(buf) => numpy_mut_view(buf.as_mut_slice()?, &self.shape, base),
        }
    }

    //  @pyi-doc:ColumnBuffer.into_column:python/vassi/columnar_store/store/__init__.pyi
    /// Consume the buffer and return an immutable ``Column``.
    #[allow(clippy::wrong_self_convention)]
    fn into_column(&mut self) -> PyResult<PyColumn> {
        let memory = self.memory.take().ok_or_else(consumed)?;
        let inner = match Arc::try_unwrap(memory) {
            Ok(memory) => memory.into_inner().unwrap_or_else(PoisonError::into_inner),
            // An array of `to_numpy` can still write to this memory.
            Err(shared) => {
                let copy = lock(&shared).duplicate(self.policy.as_ref());
                copy.inspect_err(|_| self.memory = Some(shared))?
            }
        };
        Ok(PyColumn {
            inner: inner.into_column(&self.shape)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Helper: mutable slice → numpy array view (zero-copy, write-through)
// ---------------------------------------------------------------------------

/// Create a mutable numpy array that is a zero-copy view over `slice`.
///
/// Writes to the array modify `slice` directly. `base` becomes the base object
/// of the array and has to keep the memory of `slice` alive.
fn numpy_mut_view<'py, T: numpy::Element>(
    slice: &mut [T],
    shape: &[usize],
    base: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let view = ndarray::ArrayViewMut::from_shape(IxDyn(shape), slice)
        .map_err(|e| PyValueError::new_err(format!("shape mismatch: {e}")))?;

    // SAFETY: `base` keeps the memory alive for as long as the array exists.
    let array = unsafe { PyArray::borrow_from_array(&view, base) };

    // borrow_from_array creates a read-only array, and numpy refuses
    // `flags.writeable = True` for an array with a base.
    // SAFETY: a column only takes this memory over once no array is left.
    unsafe {
        let array_obj = array.as_ptr() as *mut numpy::npyffi::PyArrayObject;
        (*array_obj).flags |= numpy::npyffi::flags::NPY_ARRAY_WRITEABLE;
    }

    Ok(array.into_any())
}
