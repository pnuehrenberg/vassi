use std::fmt;
use std::sync::Arc;

use arrow::buffer::Buffer;
use memmap2::{Mmap, MmapMut};
use ndarray::{ArrayView, Dimension, ShapeBuilder};

/// Marker trait for element types that can be stored in an [`ArrowBackedArray`].
///
/// Implemented for `f64`, `i64`, and `u8` — the three numeric column types used
/// in posture data.
pub trait ArrowElement: Copy + Send + Sync + 'static + arrow::datatypes::ArrowNativeType {
    /// The additive identity for this type.
    fn zero() -> Self;
}

impl ArrowElement for f64 {
    fn zero() -> Self {
        0.0
    }
}

impl ArrowElement for i64 {
    fn zero() -> Self {
        0
    }
}

impl ArrowElement for u8 {
    fn zero() -> Self {
        0
    }
}

/// Number of elements a layout spans in memory: the largest element offset its
/// shape and strides reach, plus one. A row-major layout spans exactly
/// `dim.size()`, a strided view of a wider array more.
#[cfg(any(test, feature = "python"))]
fn element_extent<D: Dimension>(dim: &D, strides: &D) -> usize {
    if dim.size() == 0 {
        return 0; // `len - 1` would underflow.
    }
    dim.slice()
        .iter()
        .zip(strides.slice())
        .map(|(&len, &stride)| (len - 1) * stride)
        .sum::<usize>()
        + 1
}

/// A zero-copy, Arc-anchored wrapper around an Arrow [`Buffer`] that exposes
/// an ndarray [`ArrayView`] without viral lifetime propagation.
///
/// The raw pointer `ptr` points into the buffer's memory.  The `Arc<Buffer>`
/// anchor keeps the allocation alive for as long as any clone of this struct
/// exists.
pub struct ArrowBackedArray<A: ArrowElement, D: Dimension> {
    /// Arrow Buffer — heap-allocated or mmap-backed.
    anchor: Arc<Buffer>,
    /// Raw pointer into the buffer, cast to element type `A`.
    ptr: *const A,
    /// Array shape (e.g. `[T, K, 2]` for 3-D keypoint data).
    dim: D,
    /// Strides in *element* units (not bytes).
    strides: D,
    /// Whether the underlying buffer is backed by a memory-mapped file.
    is_mmap: bool,
}

// SAFETY: The raw pointer points into an Arc<Buffer> that is itself Send + Sync.
// ArrowElement requires Send + Sync + 'static, so the element type is safe to
// share.  No interior mutability exists.
unsafe impl<A: ArrowElement, D: Dimension> Send for ArrowBackedArray<A, D> {}
unsafe impl<A: ArrowElement, D: Dimension> Sync for ArrowBackedArray<A, D> {}

impl<A: ArrowElement, D: Dimension> Clone for ArrowBackedArray<A, D> {
    fn clone(&self) -> Self {
        Self {
            anchor: Arc::clone(&self.anchor),
            ptr: self.ptr,
            dim: self.dim.clone(),
            strides: self.strides.clone(),
            is_mmap: self.is_mmap,
        }
    }
}

impl<A: ArrowElement, D: Dimension> fmt::Debug for ArrowBackedArray<A, D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrowBackedArray")
            .field("shape", &self.dim.slice())
            .field("is_mmap", &self.is_mmap)
            .finish()
    }
}

impl<A, D> ArrowBackedArray<A, D>
where
    A: ArrowElement,
    D: Dimension,
{
    /// Create an `ArrowBackedArray` from a `Vec<A>`, taking ownership of the
    /// data via an Arrow heap buffer.
    ///
    /// # Panics
    ///
    /// Panics if `data.len()` does not equal the number of elements implied by
    /// `dim`.
    #[cfg(test)]
    pub(crate) fn from_vec(data: Vec<A>, dim: D) -> Self {
        let expected = dim.size();
        assert_eq!(
            data.len(),
            expected,
            "data length {} does not match shape size {}",
            data.len(),
            expected,
        );

        let buffer = Buffer::from_vec(data);
        let ptr = buffer.as_ptr() as *const A;
        let strides = dim.default_strides();

        Self {
            anchor: Arc::new(buffer),
            ptr,
            dim,
            strides,
            is_mmap: false,
        }
    }

    /// Construct from raw parts. Used by ColumnBuffer::finish.
    ///
    /// # Safety contract (enforced by callers, not `unsafe` keyword):
    /// - `ptr` must point into the memory owned by `anchor`
    /// - `dim` and `strides` must be consistent
    /// - `is_mmap` must reflect whether `anchor` is mmap-backed
    pub(crate) fn from_parts(
        anchor: Arc<Buffer>,
        ptr: *const A,
        dim: D,
        strides: D,
        is_mmap: bool,
    ) -> Self {
        Self {
            anchor,
            ptr,
            dim,
            strides,
            is_mmap,
        }
    }

    /// Create an `ArrowBackedArray` from an existing Arrow [`Buffer`].
    ///
    /// # Panics
    ///
    /// Panics if the buffer byte length is less than what is required for the
    /// given shape.
    pub(crate) fn from_arrow_buffer(buffer: Buffer, dim: D, is_mmap: bool) -> Self {
        let required_bytes = dim.size() * std::mem::size_of::<A>();
        assert!(
            buffer.len() >= required_bytes,
            "buffer length {} is less than required {} bytes for shape",
            buffer.len(),
            required_bytes,
        );

        let ptr = buffer.as_ptr() as *const A;
        let strides = dim.default_strides();

        Self {
            anchor: Arc::new(buffer),
            ptr,
            dim,
            strides,
            is_mmap,
        }
    }

    /// Create from a `MmapMut` that has been fully written.
    /// Freezes into read-only `Mmap`, then wraps as Arrow `Buffer`.
    pub(crate) fn from_mmap_mut(mmap: MmapMut, dim: D) -> Self {
        let mmap = mmap
            .make_read_only()
            .expect("failed to make mmap read-only");
        Self::from_mmap(mmap, dim)
    }

    /// Create from a read-only `Mmap`.
    pub(crate) fn from_mmap(mmap: Mmap, dim: D) -> Self {
        let ptr = mmap.as_ptr() as *const A;
        let len = mmap.len();
        // SAFETY: Mmap is pinned in memory and the Arc prevents deallocation.
        // We wrap the Mmap in an Arc to keep it alive as the buffer owner.
        let buffer = unsafe {
            Buffer::from_custom_allocation(
                std::ptr::NonNull::new(ptr as *mut u8).expect("mmap pointer is non-null"),
                len,
                Arc::new(mmap),
            )
        };
        let strides = dim.default_strides();
        let ptr = buffer.as_ptr() as *const A;
        Self {
            anchor: Arc::new(buffer),
            ptr,
            dim,
            strides,
            is_mmap: true,
        }
    }

    /// Return a zero-copy [`ArrayView`] over the data.
    ///
    /// # Safety (internal)
    ///
    /// Safe because the `Arc<Buffer>` anchor guarantees the memory remains valid
    /// for the lifetime of `&self`, and the pointer/shape/strides are maintained
    /// as invariants.
    pub(crate) fn view(&self) -> ArrayView<'_, A, D> {
        // SAFETY: ptr is valid and aligned for `A`, the anchor keeps the buffer
        // alive, and dim/strides are consistent with the allocation.
        unsafe {
            ArrayView::from_shape_ptr(self.dim.clone().strides(self.strides.clone()), self.ptr)
        }
    }

    /// Shape as a slice of axis lengths.
    pub(crate) fn shape(&self) -> &[usize] {
        self.dim.slice()
    }

    /// Number of dimensions.
    #[cfg(test)]
    pub(crate) fn ndim(&self) -> usize {
        self.dim.ndim()
    }

    /// Length of axis 0 (number of rows).
    pub(crate) fn len(&self) -> usize {
        if self.dim.ndim() == 0 {
            0
        } else {
            self.dim.slice()[0]
        }
    }

    /// Whether axis 0 has length zero.
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total size in bytes of the viewed elements.
    #[cfg(test)]
    pub(crate) fn byte_size(&self) -> usize {
        self.dim.size() * std::mem::size_of::<A>()
    }

    /// Whether the underlying buffer is memory-mapped.
    pub(crate) fn is_mmap(&self) -> bool {
        self.is_mmap
    }

    /// Raw pointer to the first element.
    #[cfg(test)]
    pub(crate) fn as_ptr(&self) -> *const A {
        self.ptr
    }

    /// Convert to dynamic dimensionality (`IxDyn`), zero-copy.
    pub(crate) fn into_dyn(self) -> ArrowBackedArray<A, ndarray::IxDyn> {
        let dim = ndarray::IxDyn(self.dim.slice());
        let strides = ndarray::IxDyn(self.strides.slice());
        ArrowBackedArray {
            anchor: self.anchor,
            ptr: self.ptr,
            dim,
            strides,
            is_mmap: self.is_mmap,
        }
    }

    /// If mmap-backed, copy data to a new heap buffer.  If already heap-backed,
    /// return a cheap clone (Arc bump).
    pub(crate) fn to_heap(&self) -> crate::error::Result<Self> {
        if !self.is_mmap {
            return Ok(self.clone());
        }

        let mut buf = crate::storage::column_buffer::ColumnBuffer::new(self.dim.slice(), None)?;
        let data = self.view();
        buf.extend_from_slice(
            data.as_slice()
                .expect("mmap-backed array is always contiguous"),
        )?;
        buf.finish(self.dim.clone())
    }

    /// Returns the underlying Arrow `Buffer` if this array covers the entire
    /// buffer in row-major order, the one layout whose memory order is the
    /// array's element order. Any other layout gives `None` and has to be read
    /// through [`view`](Self::view). The `Buffer` is Arc-cheap to clone.
    pub(crate) fn try_arrow_buffer(&self) -> Option<Buffer> {
        let buffer_start = self.anchor.as_ptr() as *const A;
        let required_bytes = self.dim.size() * std::mem::size_of::<A>();
        if self.ptr == buffer_start
            && self.anchor.len() == required_bytes
            && self.strides == self.dim.default_strides()
        {
            Some((*self.anchor).clone())
        } else {
            None
        }
    }

    /// Zero-copy sub-view along axis 0: rows `[start..end)`.
    ///
    /// The returned array shares the underlying buffer (Arc bump).
    ///
    /// # Panics
    ///
    /// Panics if `start > end` or `end > self.len()`.
    pub(crate) fn slice_axis0(&self, start: usize, end: usize) -> Self {
        assert!(start <= end, "start ({start}) > end ({end})");
        assert!(end <= self.len(), "end ({end}) > len ({})", self.len());

        let new_len = end - start;

        // Build new dim: replace axis 0 with `new_len`.
        let mut new_dim = self.dim.clone();
        new_dim.slice_mut()[0] = new_len;

        // Compute element offset: start * stride_of_axis_0 * (product of remaining axes).
        // With C-contiguous strides, axis-0 stride equals the product of the
        // remaining axis lengths.  We stored strides in element units, so the
        // offset in elements is simply start * strides[0].
        let offset_elements = start * self.strides.slice()[0];

        // SAFETY: the new pointer stays within the original buffer's allocation
        // because we checked `end <= self.len()`.
        let new_ptr = unsafe { self.ptr.add(offset_elements) };

        Self {
            anchor: Arc::clone(&self.anchor),
            ptr: new_ptr,
            dim: new_dim,
            strides: self.strides.clone(),
            is_mmap: self.is_mmap,
        }
    }
}

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// Newtype wrapper that asserts `RefUnwindSafe` for a `PyBackedArray`.
///
/// `PyBackedArray` holds `Arc<Py<PyAny>>`, and `Py<PyAny>` contains
/// `UnsafeCell<ffi::PyObject>` which is not `RefUnwindSafe`. However,
/// `PyBackedArray` is used here only as a lifetime anchor — its data is
/// accessed only through the raw pointer extracted before the wrap, and the
/// Python reference is never dereferenced inside a `catch_unwind` context.
/// The `RefUnwindSafe` assertion is therefore sound for Arrow's `Allocation`
/// bound.
#[cfg(feature = "python")]
struct PyAnchor<A: numpy::Element, D: Dimension>(py_backed_ndarray::PyBackedArray<A, D>);

#[cfg(feature = "python")]
// SAFETY: See struct-level documentation. No Python objects are accessed
// across the unwind boundary; this is an anchor-only use.
impl<A: numpy::Element, D: Dimension> std::panic::RefUnwindSafe for PyAnchor<A, D> {}

#[cfg(feature = "python")]
// SAFETY: PyBackedArray is already Send + Sync.
unsafe impl<A: numpy::Element, D: Dimension> Send for PyAnchor<A, D> {}

#[cfg(feature = "python")]
// SAFETY: PyBackedArray is already Send + Sync.
unsafe impl<A: numpy::Element, D: Dimension> Sync for PyAnchor<A, D> {}

#[cfg(feature = "python")]
impl<A, D> ArrowBackedArray<A, D>
where
    A: ArrowElement + numpy::Element,
    D: Dimension + 'static,
{
    /// Zero-copy numpy → Rust bridge via Arrow Buffer custom allocation.
    ///
    /// Wraps the numpy memory as an Arrow Buffer whose custom allocator
    /// keeps the `PyBackedArray` alive. No data is copied.
    pub(crate) fn from_py_backed(pba: py_backed_ndarray::PyBackedArray<A, D>) -> Self {
        // Extract pointer, dim, strides from the view before moving pba into the Arc.
        let view = pba.view();
        let ptr = view.as_ptr();
        let dim = view.raw_dim();
        let raw_strides = view.strides();
        let mut strides = D::zeros(dim.ndim());
        for (i, &s) in raw_strides.iter().enumerate() {
            // Strides from view() are already in element units (non-negative,
            // validated by PyBackedArray::new).
            strides[i] = s as usize;
        }
        drop(view);

        // numpy's allocation holds every element a strided view skips over.
        let byte_len = element_extent(&dim, &strides) * std::mem::size_of::<A>();
        // SAFETY: The PyAnchor (wrapping the PyBackedArray) is kept alive
        // inside the Arrow Buffer, so the pointer remains valid for the
        // lifetime of the buffer.
        let buffer = unsafe {
            Buffer::from_custom_allocation(
                std::ptr::NonNull::new(ptr as *mut u8).expect("numpy array pointer is non-null"),
                byte_len,
                Arc::new(PyAnchor(pba)),
            )
        };
        let ptr = buffer.as_ptr() as *const A;
        Self {
            anchor: Arc::new(buffer),
            ptr,
            dim,
            strides,
            is_mmap: false,
        }
    }

    /// Zero-copy Rust → numpy bridge via `rust_backed_numpy_array`.
    ///
    /// # Safety (internal)
    ///
    /// Safe because `self.ptr` is guaranteed to point into the memory owned
    /// by `self.anchor`, and the Arc keeps that memory alive for the lifetime
    /// of the returned numpy array.
    pub(crate) fn to_numpy<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<pyo3::Bound<'py, numpy::PyArray<A, D>>> {
        // SAFETY: ptr points into anchor's memory; Arc is cloned so the
        // memory outlives the numpy array (the ArcOwner in rust_backed_numpy_array).
        unsafe {
            py_backed_ndarray::rust_backed_numpy_array(
                py,
                Arc::clone(&self.anchor),
                self.ptr,
                self.dim.clone(),
                self.strides.clone(),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Ix1, Ix2, Ix3};

    #[test]
    fn from_vec_1d_view_matches() {
        let data = vec![1.0_f64, 2.0, 3.0];
        let arr = ArrowBackedArray::from_vec(data.clone(), Ix1(3));
        let view = arr.view();
        assert_eq!(view.len(), 3);
        assert_eq!(view[0], 1.0);
        assert_eq!(view[1], 2.0);
        assert_eq!(view[2], 3.0);
    }

    #[test]
    fn from_vec_2d_view_matches() {
        // shape [2, 3], C-contiguous
        let data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let arr = ArrowBackedArray::from_vec(data, Ix2(2, 3));
        let view = arr.view();
        assert_eq!(view.shape(), &[2, 3]);
        assert_eq!(view[[0, 0]], 1.0);
        assert_eq!(view[[0, 2]], 3.0);
        assert_eq!(view[[1, 0]], 4.0);
        assert_eq!(view[[1, 2]], 6.0);
    }

    #[test]
    fn from_vec_3d_keypoints() {
        // T=2, K=3, coords=2 => 12 elements
        let data: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let arr = ArrowBackedArray::from_vec(data, Ix3(2, 3, 2));
        assert_eq!(arr.shape(), &[2, 3, 2]);
        assert_eq!(arr.len(), 2);
        assert_eq!(arr.ndim(), 3);
        assert_eq!(arr.byte_size(), 12 * std::mem::size_of::<f64>());
        assert!(!arr.is_mmap());
    }

    #[test]
    fn clone_is_arc_bump() {
        let data = vec![1.0_f64, 2.0, 3.0];
        let arr = ArrowBackedArray::from_vec(data, Ix1(3));
        let cloned = arr.clone();
        assert_eq!(arr.as_ptr(), cloned.as_ptr());
    }

    #[test]
    fn slice_axis0_basic() {
        let data: Vec<f64> = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        let arr = ArrowBackedArray::from_vec(data, Ix1(5));
        let sliced = arr.slice_axis0(1, 4);
        let view = sliced.view();
        assert_eq!(view.len(), 3);
        assert_eq!(view[0], 20.0);
        assert_eq!(view[1], 30.0);
        assert_eq!(view[2], 40.0);
    }

    #[test]
    fn slice_axis0_2d() {
        // shape [4, 2]
        let data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let arr = ArrowBackedArray::from_vec(data, Ix2(4, 2));
        let sliced = arr.slice_axis0(1, 3);
        let view = sliced.view();
        assert_eq!(view.shape(), &[2, 2]);
        assert_eq!(view[[0, 0]], 3.0);
        assert_eq!(view[[0, 1]], 4.0);
        assert_eq!(view[[1, 0]], 5.0);
        assert_eq!(view[[1, 1]], 6.0);
    }

    #[test]
    fn to_heap_on_heap_backed_is_identity() {
        let data = vec![1.0_f64, 2.0, 3.0];
        let arr = ArrowBackedArray::from_vec(data, Ix1(3));
        let heap = arr.to_heap().unwrap();
        // Same pointer since it's already heap-backed (Arc bump).
        assert_eq!(arr.as_ptr(), heap.as_ptr());
        assert!(!heap.is_mmap());
        let view = heap.view();
        assert_eq!(view[0], 1.0);
        assert_eq!(view[1], 2.0);
        assert_eq!(view[2], 3.0);
    }

    #[test]
    fn empty_array() {
        let arr = ArrowBackedArray::<f64, _>::from_vec(vec![], Ix1(0));
        assert!(arr.is_empty());
        assert_eq!(arr.len(), 0);
        assert_eq!(arr.byte_size(), 0);
    }

    #[test]
    fn i64_basic() {
        let data = vec![10_i64, 20, 30];
        let arr = ArrowBackedArray::from_vec(data, Ix1(3));
        let view = arr.view();
        assert_eq!(view[0], 10);
        assert_eq!(view[1], 20);
        assert_eq!(view[2], 30);
    }

    #[test]
    fn u8_basic() {
        let data = vec![1_u8, 2, 255];
        let arr = ArrowBackedArray::from_vec(data, Ix1(3));
        let view = arr.view();
        assert_eq!(view[0], 1);
        assert_eq!(view[1], 2);
        assert_eq!(view[2], 255);
    }

    #[test]
    fn send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<ArrowBackedArray<f64, Ix1>>();
        assert_sync::<ArrowBackedArray<f64, Ix1>>();
        assert_send::<ArrowBackedArray<i64, Ix2>>();
        assert_sync::<ArrowBackedArray<i64, Ix2>>();
        assert_send::<ArrowBackedArray<u8, Ix3>>();
        assert_sync::<ArrowBackedArray<u8, Ix3>>();
    }

    #[test]
    fn try_arrow_buffer_returns_some_for_full_array() {
        let data = vec![1.0_f64, 2.0, 3.0];
        let arr = ArrowBackedArray::from_vec(data, Ix1(3));
        let buf = arr.try_arrow_buffer();
        assert!(buf.is_some());
        let buf = buf.unwrap();
        assert_eq!(buf.len(), 3 * std::mem::size_of::<f64>());
    }

    #[test]
    fn try_arrow_buffer_returns_none_for_sliced_array() {
        let data = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0];
        let arr = ArrowBackedArray::from_vec(data, Ix1(5));
        let sliced = arr.slice_axis0(1, 4);
        assert!(sliced.try_arrow_buffer().is_none());
    }

    #[test]
    fn try_arrow_buffer_returns_none_for_column_major_array() {
        let data: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let buffer = Buffer::from_vec(data);
        let ptr = buffer.as_ptr() as *const f64;
        let arr = ArrowBackedArray::from_parts(Arc::new(buffer), ptr, Ix2(6, 2), Ix2(1, 6), false);
        assert!(arr.try_arrow_buffer().is_none());
    }

    #[test]
    fn element_extent_of_row_major_layout_is_its_size() {
        let dim = Ix2(4, 3);
        assert_eq!(element_extent(&dim, &dim.default_strides()), 12);
    }

    #[test]
    fn element_extent_of_strided_layout_exceeds_its_size() {
        // Four elements at stride 3: the last sits at offset 9.
        assert_eq!(element_extent(&Ix1(4), &Ix1(3)), 10);
    }

    #[test]
    fn element_extent_of_column_major_layout_is_its_size() {
        assert_eq!(element_extent(&Ix2(6, 2), &Ix2(1, 6)), 12);
    }

    #[test]
    fn element_extent_of_empty_shape_is_zero() {
        assert_eq!(element_extent(&Ix1(0), &Ix1(1)), 0);
    }

    #[test]
    fn element_extent_of_zero_dimensional_shape_is_one() {
        assert_eq!(
            element_extent(&ndarray::IxDyn(&[]), &ndarray::IxDyn(&[])),
            1
        );
    }
}
