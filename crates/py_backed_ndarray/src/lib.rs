//! Zero-copy numpy↔Rust array bridging.
//!
//! Provides two directions of zero-copy data sharing:
//!
//! - [`PyBackedArray`] — Python → Rust: wraps a numpy buffer for Rust to read
//! - [`rust_backed_numpy_array`] — Rust → Python: exposes Rust-owned memory as a numpy array
//!
//! Both use reference counting to bridge Python GC and Rust ownership.
//!
//! # Usage
//!
//! ## Python → Rust ([`PyBackedArray`])
//!
//! ```rust,ignore
//! use py_backed_ndarray::PyBackedArray;
//! use numpy::PyArray3;
//! use ndarray::Ix3;
//!
//! fn accept_array(array: &Bound<'_, PyArray3<f64>>) -> PyResult<()> {
//!     // Zero-copy: just extracts pointer, shape, strides + sets non-writeable
//!     let backed = PyBackedArray::<f64, Ix3>::new(array)?;
//!
//!     // Clone is a refcount bump (no data copy)
//!     let shared = backed.clone();
//!
//!     // Get an ArrayView into the numpy buffer
//!     let view = backed.view(); // borrows from backed
//!     assert_eq!(view.shape(), backed.shape());
//!
//!     Ok(())
//! }
//! ```
//!
//! ## Rust → Python ([`rust_backed_numpy_array`])
//!
//! ```rust,ignore
//! use py_backed_ndarray::rust_backed_numpy_array;
//! use numpy::PyArray1;
//! use std::sync::Arc;
//! use ndarray::Ix1;
//!
//! fn return_array(py: Python<'_>) -> PyResult<Bound<'_, PyArray1<f64>>> {
//!     let data = Arc::new(vec![1.0, 2.0, 3.0]);
//!     let ptr = data.as_ptr();
//!     // SAFETY: ptr points into data, shape/strides are valid
//!     unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)) }
//! }
//! ```

use std::sync::Arc;

use ndarray::{ArrayView, Dimension, ShapeBuilder};
use numpy::{Element, PyArray, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// Whether the elements of `array` can be addressed in place.
///
/// The first element has to sit at an aligned address, and the byte strides
/// have to be multiples of the element size: the views of the numpy crate count
/// strides in elements and drop the remainder. The stride of an axis with fewer
/// than two elements is never used and can have any value.
fn is_addressable<A: Element, D: Dimension>(array: &Bound<'_, PyArray<A, D>>) -> bool {
    let element_size = std::mem::size_of::<A>() as isize;
    array.data().is_aligned()
        && array
            .shape()
            .iter()
            .zip(array.strides())
            .all(|(&len, &stride)| len < 2 || stride % element_size == 0)
}

/// Why an array that is not [addressable](is_addressable) is refused.
const UNALIGNED: &str = "its elements are not aligned in memory, as in a field of a record array";

/// The `ValueError` for an array called `name` that a caller cannot read in place.
fn unusable_in_place(name: &str, reason: &str) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(format!(
        "{name} cannot be used in place: {reason}. Pass a copy (.copy()) instead"
    ))
}

/// `array` itself, or a copy where its elements cannot be addressed in place.
///
/// For a caller that only reads the array: `as_array()` on the result gives the
/// right elements for every memory layout. Writes to a copy do not reach
/// `array`. [`read_array`] does the cast as well.
pub fn addressable_or_copy<'py, A: Element, D: Dimension>(
    array: &Bound<'py, PyArray<A, D>>,
) -> PyResult<Bound<'py, PyArray<A, D>>> {
    if is_addressable(array) {
        return Ok(array.clone());
    }
    Ok(array.call_method0("copy")?.cast_into()?)
}

/// A zero-copy reference to a numpy array buffer.
///
/// Holds a Python reference ([`Py<PyAny>`]) wrapped in [`Arc`] that prevents
/// the numpy array from being garbage collected. The array data lives on
/// the Python heap — no copy is made.
///
/// # Ownership model
///
/// ```text
/// PyBackedArray::clone()          (Rust Arc bump — no GIL, no data copy)
///       │
///       ▼
/// Arc<Py<PyAny>>                  (shared Rust ownership)
///       │
///       ▼ (last Arc dropped)
/// Py<PyAny>::drop()               (decrements Python refcount)
///       │
///       ▼ (Python refcount hits 0)
/// numpy buffer freed              (by Python's allocator)
/// ```
///
/// Cloning bumps the `Arc` refcount (Rust-side, no GIL needed). When the
/// last clone is dropped, the `Py<PyAny>` is dropped, decrementing the
/// Python refcount. If Python has also released its reference, the numpy
/// buffer is freed.
///
/// # Safety invariants
///
/// - The numpy array is set **non-writeable** at construction
///   (`arr.flags.writeable = False`), preventing mutation from Python.
/// - The `Py<PyAny>` anchor prevents garbage collection, so the data
///   pointer remains valid for the lifetime of the `PyBackedArray`.
/// - No GIL is required after construction.
///
/// # Thread safety
///
/// `PyBackedArray` is [`Send`] + [`Sync`]. This is safe because:
/// - The data is immutable (writeable flag cleared at construction).
/// - The `Py<PyAny>` handle is GIL-independent.
/// - The raw pointer is derived from Python-managed memory that cannot
///   be reallocated while the `Py` handle exists.
pub struct PyBackedArray<A: Element, D: Dimension> {
    /// Python object reference that prevents GC of the numpy buffer.
    /// Arc-wrapped for cheap Clone and to tie Rust refcount to Python's.
    anchor: Arc<Py<PyAny>>,
    /// Raw pointer to the start of the numpy data buffer.
    ptr: *const A,
    /// Array shape.
    dim: D,
    /// Array strides in units of elements (not bytes).
    strides: D,
}

// SAFETY: The numpy array is set non-writeable at construction. The data
// is immutable, and the Py<PyAny> anchor (which is itself Send) prevents
// GC. The raw pointer remains valid as long as the anchor exists.
unsafe impl<A: Element, D: Dimension> Send for PyBackedArray<A, D> {}
unsafe impl<A: Element, D: Dimension> Sync for PyBackedArray<A, D> {}

impl<A: Element, D: Dimension> Clone for PyBackedArray<A, D> {
    fn clone(&self) -> Self {
        Self {
            anchor: Arc::clone(&self.anchor),
            ptr: self.ptr,
            dim: self.dim.clone(),
            strides: self.strides.clone(),
        }
    }
}

impl<A: Element, D: Dimension> PyBackedArray<A, D> {
    /// Create a zero-copy `PyBackedArray` from a numpy array.
    ///
    /// Sets `arr.flags.writeable = False` and extracts the data pointer,
    /// shape, and strides. Creates a GIL-independent `Py<PyAny>` handle
    /// to prevent garbage collection.
    ///
    /// After construction, no GIL is needed to access the data.
    ///
    /// # Requirements
    ///
    /// - The data pointer must be aligned, and all strides must be non-negative
    ///   multiples of the element size.
    /// - The caller should ensure no other writeable views of the same
    ///   underlying buffer exist. Setting `writeable = False` only prevents
    ///   writes through *this* array object — other views of the same base
    ///   buffer may still be writeable.
    ///
    /// # Errors
    ///
    /// Returns [`PyErr`] if:
    /// - The writeable flag cannot be cleared (e.g., memory-mapped arrays
    ///   with OS-level write protection).
    /// - Any stride is negative (e.g., reversed views via `arr[::-1]`).
    /// - The elements are not aligned in memory (e.g., an `f8` field of a
    ///   record array that also has an `f4` field).
    ///
    /// For the last two, pass a contiguous copy (`.copy()`) from Python
    /// instead. They leave the writeable flag as it was.
    pub fn new(array: &Bound<'_, PyArray<A, D>>) -> PyResult<Self> {
        Self::new_named(array, "the array")
    }

    /// Create a `PyBackedArray` like [`new`](Self::new). The `ValueError` for a
    /// memory layout that is not supported starts with `name`.
    pub fn new_named(array: &Bound<'_, PyArray<A, D>>, name: &str) -> PyResult<Self> {
        if !is_addressable(array) {
            return Err(unusable_in_place(name, UNALIGNED));
        }
        if array.strides().iter().any(|&stride| stride < 0) {
            return Err(unusable_in_place(
                name,
                "it has negative strides, as in a reversed view",
            ));
        }

        // Prevent mutation from Python.
        let flags = array.getattr("flags")?;
        flags.setattr("writeable", false)?;

        // Extract raw pointer.
        let readonly = array.try_readonly().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "failed to acquire readonly access: {e}"
            ))
        })?;
        let view = readonly.as_array();
        let ptr = view.as_ptr();

        // Extract shape.
        let dim = view.raw_dim();

        // Extract strides (ndarray ArrayView strides are in element units).
        let ndim = dim.ndim();
        let raw_strides = view.strides();
        let mut strides = D::zeros(ndim);
        for (i, &s) in raw_strides.iter().enumerate() {
            strides[i] = s as usize;
        }

        // Drop the readonly guard. The pointer remains valid because the
        // Py<PyAny> anchor (created below) prevents garbage collection.
        drop(view);
        drop(readonly);

        // Create GIL-independent handle (increments Python refcount).
        let anchor = Arc::new(array.as_any().clone().unbind());

        Ok(Self {
            anchor,
            ptr,
            dim,
            strides,
        })
    }

    /// Get an immutable [`ArrayView`] into the numpy buffer.
    ///
    /// The view borrows from `self`, ensuring the numpy buffer stays
    /// alive for the duration of the view's use. Zero-cost — no data
    /// is copied or allocated.
    pub fn view(&self) -> ArrayView<'_, A, D> {
        // SAFETY: The pointer is valid because the anchor prevents GC.
        // Shape and strides were extracted from the numpy array at
        // construction. The data is immutable (writeable=false).
        unsafe {
            ArrayView::from_shape_ptr(self.dim.clone().strides(self.strides.clone()), self.ptr)
        }
    }

    /// The array's shape as a slice.
    pub fn shape(&self) -> &[usize] {
        self.dim.slice()
    }

    /// The number of dimensions.
    pub fn ndim(&self) -> usize {
        self.dim.ndim()
    }

    /// The total number of elements.
    pub fn len(&self) -> usize {
        self.dim.size()
    }

    /// Whether the array has zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Raw pointer to the data buffer.
    pub fn as_ptr(&self) -> *const A {
        self.ptr
    }

    /// Number of Rust-side references sharing this buffer.
    ///
    /// Does not reflect the Python-side reference count.
    pub fn rust_refcount(&self) -> usize {
        Arc::strong_count(&self.anchor)
    }
}

impl<A: Element, D: Dimension> std::fmt::Debug for PyBackedArray<A, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyBackedArray")
            .field("shape", &self.shape())
            .field("ndim", &self.ndim())
            .field("len", &self.len())
            .field("rust_refcount", &self.rust_refcount())
            .finish()
    }
}

/// Internal base object that prevents the `Arc` from being dropped while
/// Python holds a reference to the numpy array.
///
/// The `Arc<T>` is moved into a `Box<dyn Send + Sync>` because PyO3's
/// `#[pyclass]` does not support generic type parameters. When this
/// pyclass is garbage-collected, the `Box` drops, which drops the `Arc`,
/// which frees the Rust memory if no other `Arc` clones exist.
#[pyclass]
struct ArcOwner {
    /// Type-erased `Arc<T>`. Dropping this drops the `Arc`, which
    /// decrements the strong count and frees the backing memory when
    /// the count reaches zero.
    _prevent_drop: Box<dyn Send + Sync>,
}

/// Create a zero-copy numpy array backed by Rust-owned memory.
///
/// The `owner` [`Arc`] is moved into a [`#[pyclass]`][macro@pyo3::pyclass] base
/// object that serves as the numpy array's `base`. When Python
/// garbage-collects the array (and all views of it), the base object is
/// dropped, which drops the `Arc`, which frees the Rust memory if no other
/// `Arc` clones exist.
///
/// `strides` are in **element units** (consistent with [`PyBackedArray`]
/// and ndarray). The conversion to byte strides is handled internally by
/// [`PyArray::borrow_from_array`].
///
/// # Safety
///
/// - `ptr` must point into memory owned by `owner` (may be an interior
///   pointer, not necessarily the start of the allocation).
/// - The memory region described by `ptr`, `dim`, and `strides` must be
///   valid for reads of `A` values and lie entirely within `owner`'s memory.
/// - The memory must remain valid as long as the `Arc<T>` (or any clone) exists.
pub unsafe fn rust_backed_numpy_array<'py, A, D, T>(
    py: Python<'py>,
    owner: Arc<T>,
    ptr: *const A,
    dim: D,
    strides: D,
) -> PyResult<Bound<'py, PyArray<A, D>>>
where
    A: Element,
    D: Dimension,
    T: Send + Sync + 'static,
{
    // 1. Move the Arc into a type-erased ArcOwner pyclass.
    let arc_owner = ArcOwner {
        _prevent_drop: Box::new(owner),
    };
    let owner_bound = Bound::new(py, arc_owner)?;

    // 2. Create an ephemeral ArrayView to pass ptr/shape/strides to
    //    borrow_from_array. The ArrayView itself is dropped after; the
    //    real lifetime guarantee comes from the ArcOwner base object.
    //    SAFETY: The caller guarantees that `ptr`, `dim` and `strides` describe
    //    readable memory of the Arc, which `owner_bound` keeps alive.
    let view = unsafe { ArrayView::from_shape_ptr(dim.strides(strides), ptr) };

    // 3. Create the numpy array with the ArcOwner as its base.
    //    SAFETY: The caller guarantees that `ptr` points into memory owned
    //    by the Arc, and the ArcOwner prevents the Arc from being dropped
    //    while the numpy array exists (it is set as the array's base).
    let array = unsafe { PyArray::borrow_from_array(&view, owner_bound.into_any()) };

    // 4. Set writeable = False — same pattern as PyBackedArray::new().
    array.getattr("flags")?.setattr("writeable", false)?;

    Ok(array)
}

// ---------------------------------------------------------------------------
// Typed-array arguments at the Python → Rust boundary
// ---------------------------------------------------------------------------

/// Describe what a caller passed, for a message about what was wanted.
///
/// An array is described by rank and element type — `"a 2-D array of dtype
/// float32"` — which is what separates a wrong dtype from a wrong rank; the
/// bare Python type name is `"ndarray"` for both. Anything that is not an
/// array is named by its Python type, so a caller who passed a list sees that.
pub fn describe_array_like(obj: &Bound<'_, PyAny>) -> String {
    if let Ok(array) = obj.cast::<numpy::PyUntypedArray>() {
        let dtype = array
            .dtype()
            .str()
            .map(|dtype| dtype.to_string())
            .unwrap_or_else(|_| "<unknown>".to_string());
        return format!("a {}-D array of dtype {dtype}", array.ndim());
    }
    python_type_name(obj)
}

/// Name `obj`'s Python type the way a message says it: `"list"`, `"ndarray"`.
///
/// Falls back to `"<unknown>"` where the qualified name cannot be read.
pub fn python_type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .qualname()
        .map(|name| name.to_string())
        .unwrap_or_else(|_| "<unknown>".to_string())
}

/// Build the `TypeError` for `obj` where `parameter` had to be `expected`.
///
/// `expected` completes the sentence "`<parameter>` must be ...", so it reads
/// as a noun phrase: `"a 1-D array of dtype int64 or uint64"`. Use this where
/// the expectation is not a single element type and rank, which
/// [`cast_array`] covers on its own.
pub fn array_type_error(parameter: &str, expected: &str, obj: &Bound<'_, PyAny>) -> PyErr {
    pyo3::exceptions::PyTypeError::new_err(format!(
        "{parameter} must be {expected}, got {}",
        describe_array_like(obj)
    ))
}

/// Cast `obj` to a numpy array of element type `A` and rank `D`.
///
/// The `TypeError` on a mismatch names `parameter`, the element type and rank
/// wanted, and the ones that arrived. Take the argument as a `PyAny` rather
/// than a typed `PyArray` to reach this: PyO3's own argument extraction
/// rejects a wrong dtype, a wrong rank and a non-array with one unusable
/// message, `'ndarray' object is not an instance of 'ndarray'`.
///
/// A dimension-erased `D` (`IxDyn`) accepts any rank and leaves it out of the
/// message.
///
/// An array whose elements are not aligned in memory, such as an `f8` field of
/// a record array that also has an `f4` field, is a `ValueError` that names
/// `parameter` and asks for a copy. [`read_array`] accepts such an array, for a
/// caller that only reads the values. [`cast_output`] is for an array to write to.
pub fn cast_array<'a, 'py, A: Element, D: Dimension>(
    obj: &'a Bound<'py, PyAny>,
    parameter: &str,
) -> PyResult<&'a Bound<'py, PyArray<A, D>>> {
    let array = cast_any_layout(obj, parameter)?;
    if !is_addressable(array) {
        return Err(unusable_in_place(parameter, UNALIGNED));
    }
    Ok(array)
}

/// Cast `obj` like [`cast_array`], for a caller that writes its result to the array.
///
/// The result in a copy would not reach `obj`. The `ValueError` for elements that
/// are not aligned in memory asks for a new array and for copying the result back.
pub fn cast_output<'a, 'py, A: Element, D: Dimension>(
    obj: &'a Bound<'py, PyAny>,
    parameter: &str,
) -> PyResult<&'a Bound<'py, PyArray<A, D>>> {
    let array = cast_any_layout(obj, parameter)?;
    if !is_addressable(array) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{parameter} cannot be written in place: {UNALIGNED}. Pass a new array \
             (np.empty_like) instead and copy the result back"
        )));
    }
    Ok(array)
}

/// Cast `obj` like [`cast_array`], for a caller that only reads the values.
///
/// An array whose elements are not aligned in memory comes back as a copy, any
/// other as it is.
pub fn read_array<'py, A: Element, D: Dimension>(
    obj: &Bound<'py, PyAny>,
    parameter: &str,
) -> PyResult<Bound<'py, PyArray<A, D>>> {
    addressable_or_copy(cast_any_layout(obj, parameter)?)
}

/// The cast of [`cast_array`], without a look at the memory layout.
fn cast_any_layout<'a, 'py, A: Element, D: Dimension>(
    obj: &'a Bound<'py, PyAny>,
    parameter: &str,
) -> PyResult<&'a Bound<'py, PyArray<A, D>>> {
    obj.cast::<PyArray<A, D>>().map_err(|_| {
        let dtype = A::get_dtype(obj.py())
            .str()
            .map(|dtype| dtype.to_string())
            .unwrap_or_else(|_| "<unknown>".to_string());
        let expected = match D::NDIM {
            Some(ndim) => format!("a {ndim}-D array of dtype {dtype}"),
            None => format!("an array of dtype {dtype}"),
        };
        array_type_error(parameter, &expected, obj)
    })
}

// ---------------------------------------------------------------------------
// Zero-copy slice helpers for common Python → Rust boundary patterns
// ---------------------------------------------------------------------------

/// A `&[T]` that is either zero-copy borrowed from a numpy buffer
/// (via a readonly guard) or an owned `Vec<T>` (for non-contiguous
/// or type-converted arrays).
///
/// Dereferences to `&[T]` transparently. The borrowed variant keeps
/// the numpy buffer alive via the `PyReadonlyArray1` guard.
pub enum SliceOrVec<'py, T: numpy::Element> {
    /// Zero-copy: the readonly guard keeps the numpy buffer alive.
    Borrowed(numpy::PyReadonlyArray1<'py, T>),
    /// Copied or converted from a different dtype.
    Owned(Vec<T>),
}

impl<T: numpy::Element> std::ops::Deref for SliceOrVec<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            SliceOrVec::Borrowed(readonly) => readonly
                .as_slice()
                .expect("SliceOrVec::Borrowed is only constructed for contiguous arrays"),
            SliceOrVec::Owned(vec) => vec,
        }
    }
}

/// Extract a `&[bool]` from a numpy bool array.
///
/// Zero-copy when the array is contiguous. Copies otherwise. `parameter` names
/// the argument in error messages.
pub fn extract_bool_mask<'py>(
    arr: &'py Bound<'py, pyo3::types::PyAny>,
    parameter: &str,
) -> PyResult<SliceOrVec<'py, bool>> {
    use numpy::PyArrayMethods;

    let typed = cast_array::<bool, ndarray::Ix1>(arr, parameter)?;
    let readonly = typed.try_readonly().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("cannot read mask array: {e}"))
    })?;
    match readonly.as_slice() {
        Ok(_) => Ok(SliceOrVec::Borrowed(readonly)),
        Err(_) => {
            let vec = readonly.as_array().iter().copied().collect();
            Ok(SliceOrVec::Owned(vec))
        }
    }
}

/// Extract `&[usize]` indices from a numpy array.
///
/// Accepts:
/// - `uint64` (or `uintp`) arrays on 64-bit: zero-copy when contiguous and
///   aligned
/// - `int64` arrays: validated conversion (rejects negative values)
///
/// `parameter` names the argument in error messages — index arrays reach this
/// under several names (`indices`, `at`, `pool`), and the message has to be
/// about the one the caller passed.
pub fn extract_indices<'py>(
    arr: &'py Bound<'py, pyo3::types::PyAny>,
    parameter: &str,
) -> PyResult<SliceOrVec<'py, usize>> {
    use numpy::PyArrayMethods;

    // Try uint64/uintp first (zero-copy, no validation needed)
    if let Ok(typed) = arr.cast::<PyArray<usize, ndarray::Ix1>>() {
        let typed = addressable_or_copy(typed)?;
        let readonly = typed.try_readonly().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("cannot read array: {e}"))
        })?;
        return match readonly.as_slice() {
            Ok(_) => Ok(SliceOrVec::Borrowed(readonly)),
            Err(_) => Ok(SliceOrVec::Owned(
                readonly.as_array().iter().copied().collect(),
            )),
        };
    }

    // Fall back to int64 with negative check
    if let Ok(typed) = arr.cast::<PyArray<i64, ndarray::Ix1>>() {
        let typed = addressable_or_copy(typed)?;
        let readonly = typed.try_readonly().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("cannot read array: {e}"))
        })?;
        let array = readonly.as_array();
        let mut result = Vec::with_capacity(array.len());
        for &val in array.iter() {
            if val < 0 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{parameter} contains the negative index {val}"
                )));
            }
            result.push(val as usize);
        }
        return Ok(SliceOrVec::Owned(result));
    }

    Err(array_type_error(
        parameter,
        "a 1-D array of dtype int64 or uint64",
        arr,
    ))
}
