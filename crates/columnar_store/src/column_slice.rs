use std::ops::Range;
use std::sync::Arc;

use ndarray::{Array, ArrayView, Axis, CowArray, IxDyn, Slice};

use crate::categorical::CategoricalDtype;
use crate::error::{Error, Result};
use crate::types::{ColumnElement, F64, I64};

// ---------------------------------------------------------------------------
// ArraySliceRepr
// ---------------------------------------------------------------------------

/// Internal representation for array-backed column slices.
/// Used for F64 and I64 columns.
#[derive(Clone)]
pub enum ArraySliceRepr<'a, V> {
    /// Direct sub-view of the underlying array (contiguous along axis 0).
    Contiguous(ArrayView<'a, V, IxDyn>),
    /// Indexed access: yields elements for each index in order.
    Indexed {
        data: ArrayView<'a, V, IxDyn>,
        indices: Arc<[usize]>,
    },
}

impl<'a, V> ArraySliceRepr<'a, V> {
    /// Number of rows in this slice.
    pub fn len(&self) -> usize {
        match self {
            ArraySliceRepr::Contiguous(arr) => arr.shape().first().copied().unwrap_or(0),
            ArraySliceRepr::Indexed { indices, .. } => indices.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Sub-slice rows from this column slice by row range.
    ///
    /// For contiguous slices, returns a narrower `ArrayView` along axis 0.
    /// For indexed slices, returns a sub-slice of the indices array.
    /// Returns an error when `range.end > self.len()`.
    /// Inverted ranges and empty ranges are valid and produce an empty slice.
    pub fn slice_rows(&self, range: Range<usize>) -> Result<ArraySliceRepr<'a, V>> {
        let len = self.len();
        if range.end > len {
            return Err(Error::StopOutOfBounds {
                stop: range.end,
                len,
            });
        }
        // Normalize: inverted or empty ranges produce an empty slice.
        let range = range.start..range.end.max(range.start);
        match self {
            ArraySliceRepr::Contiguous(arr) => {
                let mut view = arr.clone();
                view.slice_axis_inplace(Axis(0), Slice::from(range));
                Ok(ArraySliceRepr::Contiguous(view))
            }
            ArraySliceRepr::Indexed { data, indices } => {
                let sub_indices = Arc::from(&indices[range]);
                Ok(ArraySliceRepr::Indexed {
                    data: data.clone(),
                    indices: sub_indices,
                })
            }
        }
    }

    /// Full shape of the slice (rows, trailing dims...).
    pub fn shape(&self) -> Vec<usize> {
        match self {
            ArraySliceRepr::Contiguous(arr) => arr.shape().to_vec(),
            ArraySliceRepr::Indexed { data, indices } => {
                let mut shape = vec![indices.len()];
                if data.ndim() > 1 {
                    shape.extend(&data.shape()[1..]);
                }
                shape
            }
        }
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        match self {
            ArraySliceRepr::Contiguous(arr) => arr.ndim(),
            ArraySliceRepr::Indexed { data, .. } => data.ndim(),
        }
    }

    /// Get a view of a single row (axis 0 element).
    pub fn get_row(&self, local_index: usize) -> Option<ArrayView<'_, V, IxDyn>> {
        match self {
            ArraySliceRepr::Contiguous(arr) => {
                if local_index < arr.shape().first().copied().unwrap_or(0) {
                    Some(arr.index_axis(Axis(0), local_index))
                } else {
                    None
                }
            }
            ArraySliceRepr::Indexed { data, indices } => indices.get(local_index).and_then(|&i| {
                if i < data.shape().first().copied().unwrap_or(0) {
                    Some(data.index_axis(Axis(0), i))
                } else {
                    None
                }
            }),
        }
    }
}

impl<'a, V: Clone> ArraySliceRepr<'a, V> {
    /// Materialize into a CowArray. Zero-copy for contiguous slices,
    /// allocates for indexed slices.
    pub fn to_array(&self) -> CowArray<'a, V, IxDyn> {
        match self {
            ArraySliceRepr::Contiguous(arr) => CowArray::from(arr.clone()),
            ArraySliceRepr::Indexed { data, indices } => {
                if data.ndim() == 1 {
                    // 1D case: gather elements
                    let gathered: Vec<V> = indices.iter().map(|&i| data[[i]].clone()).collect();
                    CowArray::from(Array::from_vec(gathered).into_dyn())
                } else {
                    // N-D case: gather rows and stack
                    let rows: Vec<_> = indices
                        .iter()
                        .map(|&i| data.index_axis(Axis(0), i).to_owned())
                        .collect();
                    if rows.is_empty() {
                        // Empty result with correct trailing shape
                        let mut shape = vec![0];
                        shape.extend(&data.shape()[1..]);
                        CowArray::from(
                            Array::from_shape_vec(IxDyn(&shape), vec![])
                                .expect("invariant: empty vec matches zero-length first dimension"),
                        )
                    } else {
                        let views: Vec<_> = rows.iter().map(|r| r.view()).collect();
                        CowArray::from(
                            ndarray::stack(Axis(0), &views)
                                .expect("invariant: non-empty views with matching shapes from same source array")
                                .into_dyn(),
                        )
                    }
                }
            }
        }
    }
}

impl<'a, V: Copy> ArraySliceRepr<'a, V> {
    /// Get a single scalar value by index.
    ///
    /// Returns `None` when the index is out of range, and for any slice with
    /// trailing dimensions.
    pub fn get(&self, local_index: usize) -> Option<&V> {
        if self.ndim() != 1 {
            return None;
        }
        match self {
            ArraySliceRepr::Contiguous(arr) => arr.get(local_index),
            ArraySliceRepr::Indexed { data, indices } => {
                indices.get(local_index).and_then(|&i| data.get(i))
            }
        }
    }

    /// Iterator over scalar values.
    ///
    /// Returns `None` for a slice with trailing dimensions.
    pub fn iter(&self) -> Option<ColumnSliceIter<'a, V>> {
        if self.ndim() != 1 {
            return None;
        }
        Some(match self {
            ArraySliceRepr::Contiguous(arr) => ColumnSliceIter::Contiguous {
                arr: arr.clone(),
                pos: 0,
            },
            ArraySliceRepr::Indexed { data, indices } => ColumnSliceIter::Indexed {
                data: data.clone(),
                indices: Arc::clone(indices),
                pos: 0,
            },
        })
    }

    /// Materialize a scalar slice into a `Vec<V>`, one value per row.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonScalarSlice`] when the slice has trailing
    /// dimensions.
    pub fn to_vec(&self) -> Result<Vec<V>> {
        if self.ndim() != 1 {
            return Err(Error::NonScalarSlice {
                key: None,
                shape: self.shape(),
            });
        }
        Ok(match self {
            ArraySliceRepr::Contiguous(arr) => arr.iter().copied().collect(),
            ArraySliceRepr::Indexed { data, indices } => indices
                .iter()
                .map(|&i| {
                    *data
                        .get(i)
                        .expect("invariant: Selector::indices validates every index against the store length")
                })
                .collect(),
        })
    }

    /// Iterator over consecutive pairs (windows of size 2).
    ///
    /// Returns `None` for a slice with trailing dimensions and for one shorter
    /// than two rows. Check [`ndim`](Self::ndim) to tell the two apart.
    pub fn pairs(&self) -> Option<ColumnSlicePairs<'a, V>> {
        if self.ndim() != 1 || self.len() < 2 {
            return None;
        }
        Some(match self {
            ArraySliceRepr::Contiguous(arr) => ColumnSlicePairs::Contiguous {
                arr: arr.clone(),
                pos: 0,
            },
            ArraySliceRepr::Indexed { data, indices } => ColumnSlicePairs::Indexed {
                data: data.clone(),
                indices: Arc::clone(indices),
                pos: 0,
            },
        })
    }

    /// Binary search using a predicate, returning the partition point.
    ///
    /// Returns `None` for a slice with trailing dimensions.
    pub fn partition_point<F>(&self, mut pred: F) -> Option<usize>
    where
        F: FnMut(&V) -> bool,
    {
        if self.ndim() != 1 {
            return None;
        }
        let len = self.len();
        let mut lo = 0;
        let mut hi = len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pred(
                self.get(mid)
                    .expect("invariant: mid is within bounds [lo, hi)"),
            ) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    }
}

// ---------------------------------------------------------------------------
// CategoricalRepr
// ---------------------------------------------------------------------------

/// Internal representation for categorical column slices.
#[derive(Clone)]
pub struct CategoricalRepr<'a> {
    pub(crate) codes: ArraySliceRepr<'a, u8>,
    pub(crate) dtype: &'a CategoricalDtype,
}

// ---------------------------------------------------------------------------
// ColumnSlice — generic struct wrapping a marker's SliceRepr
// ---------------------------------------------------------------------------

/// A read-only view of column data, possibly non-contiguous.
/// Returned by view column accessors. Borrows from the DataStore.
pub struct ColumnSlice<'a, T: ColumnElement> {
    pub(crate) inner: T::SliceRepr<'a>,
}

/// Delegate len/is_empty/shape/ndim to an inner path.
macro_rules! delegate_slice_common {
    ($($path:tt)*) => {
        pub fn len(&self) -> usize { self.$($path)*.len() }
        pub fn is_empty(&self) -> bool { self.$($path)*.is_empty() }
        pub fn shape(&self) -> Vec<usize> { self.$($path)*.shape() }
        pub fn ndim(&self) -> usize { self.$($path)*.ndim() }
    };
}

/// Implement Clone for ColumnSlice<T>.
macro_rules! impl_column_slice_clone {
    ($marker:ty) => {
        impl Clone for ColumnSlice<'_, $marker> {
            fn clone(&self) -> Self {
                Self {
                    inner: self.inner.clone(),
                }
            }
        }
    };
}

// --- F64 impl ---

impl<'a> ColumnSlice<'a, F64> {
    delegate_slice_common!(inner);

    /// Get a single value by index.
    ///
    /// Returns `None` when the index is out of range, and for any column with
    /// trailing dimensions.
    pub fn get(&self, local_index: usize) -> Option<&f64> {
        self.inner.get(local_index)
    }

    /// Iterator over the column's values, one per row.
    ///
    /// Returns `None` for a column with trailing dimensions.
    pub fn iter(&self) -> Option<ColumnSliceIter<'a, f64>> {
        self.inner.iter()
    }

    /// Materialize the slice into a `Vec<f64>`, one value per row.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonScalarSlice`] when the column has trailing
    /// dimensions.
    pub fn to_vec(&self) -> Result<Vec<f64>> {
        self.inner.to_vec()
    }

    /// Iterator over consecutive pairs (windows of size 2).
    ///
    /// Returns `None` for a column with trailing dimensions and for one shorter
    /// than two rows. Check [`ndim`](Self::ndim) to tell the two apart.
    pub fn pairs(&self) -> Option<ColumnSlicePairs<'a, f64>> {
        self.inner.pairs()
    }

    /// Binary search using a predicate, returning the partition point.
    ///
    /// Returns `None` for a column with trailing dimensions.
    pub fn partition_point<F>(&self, pred: F) -> Option<usize>
    where
        F: FnMut(&f64) -> bool,
    {
        self.inner.partition_point(pred)
    }

    pub fn get_row(&self, local_index: usize) -> Option<ArrayView<'_, f64, IxDyn>> {
        self.inner.get_row(local_index)
    }

    pub fn to_array(&self) -> CowArray<'a, f64, IxDyn> {
        self.inner.to_array()
    }

    pub fn slice_rows(&self, range: Range<usize>) -> Result<ColumnSlice<'a, F64>> {
        self.inner
            .slice_rows(range)
            .map(|inner| ColumnSlice { inner })
    }
}

impl_column_slice_clone!(F64);

// --- I64 impl ---

impl<'a> ColumnSlice<'a, I64> {
    delegate_slice_common!(inner);

    /// Get a single value by index.
    ///
    /// Returns `None` when the index is out of range, and for any column with
    /// trailing dimensions.
    pub fn get(&self, local_index: usize) -> Option<&i64> {
        self.inner.get(local_index)
    }

    /// Iterator over the column's values, one per row.
    ///
    /// Returns `None` for a column with trailing dimensions.
    pub fn iter(&self) -> Option<ColumnSliceIter<'a, i64>> {
        self.inner.iter()
    }

    /// Materialize the slice into a `Vec<i64>`, one value per row.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonScalarSlice`] when the column has trailing
    /// dimensions.
    pub fn to_vec(&self) -> Result<Vec<i64>> {
        self.inner.to_vec()
    }

    /// Iterator over consecutive pairs (windows of size 2).
    ///
    /// Returns `None` for a column with trailing dimensions and for one shorter
    /// than two rows. Check [`ndim`](Self::ndim) to tell the two apart.
    pub fn pairs(&self) -> Option<ColumnSlicePairs<'a, i64>> {
        self.inner.pairs()
    }

    /// Binary search using a predicate, returning the partition point.
    ///
    /// Returns `None` for a column with trailing dimensions.
    pub fn partition_point<F>(&self, pred: F) -> Option<usize>
    where
        F: FnMut(&i64) -> bool,
    {
        self.inner.partition_point(pred)
    }

    pub fn get_row(&self, local_index: usize) -> Option<ArrayView<'_, i64, IxDyn>> {
        self.inner.get_row(local_index)
    }

    pub fn to_array(&self) -> CowArray<'a, i64, IxDyn> {
        self.inner.to_array()
    }

    pub fn slice_rows(&self, range: Range<usize>) -> Result<ColumnSlice<'a, I64>> {
        self.inner
            .slice_rows(range)
            .map(|inner| ColumnSlice { inner })
    }
}

impl_column_slice_clone!(I64);

// --- CategoricalDtype impl ---

impl<'a> ColumnSlice<'a, CategoricalDtype> {
    delegate_slice_common!(inner.codes);

    /// Get the decoded string label at the given index (1D only).
    pub fn get(&self, local_index: usize) -> Option<&str> {
        let code = self.inner.codes.get(local_index)?;
        Some(
            self.inner
                .dtype
                .decode(*code)
                .expect("invariant: column codes are valid for their dtype"),
        )
    }

    /// Get the raw u8 code at the given index (1D only).
    pub fn code(&self, local_index: usize) -> Option<u8> {
        self.inner.codes.get(local_index).copied()
    }

    /// Get the CategoricalDtype.
    pub fn dtype(&self) -> &CategoricalDtype {
        self.inner.dtype
    }

    /// Materialize the slice into its raw codes, one per row.
    ///
    /// Decode a code with [`dtype`](Self::dtype) to recover its label.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonScalarSlice`] when the column has trailing
    /// dimensions.
    pub fn codes_to_vec(&self) -> Result<Vec<u8>> {
        self.inner.codes.to_vec()
    }

    pub fn get_row(&self, local_index: usize) -> Option<ArrayView<'_, u8, IxDyn>> {
        self.inner.codes.get_row(local_index)
    }

    pub fn to_array(&self) -> CowArray<'a, u8, IxDyn> {
        self.inner.codes.to_array()
    }

    pub fn slice_rows(&self, range: Range<usize>) -> Result<ColumnSlice<'a, CategoricalDtype>> {
        self.inner.codes.slice_rows(range).map(|codes| ColumnSlice {
            inner: CategoricalRepr {
                codes,
                dtype: self.inner.dtype,
            },
        })
    }
}

impl_column_slice_clone!(CategoricalDtype);

// ---------------------------------------------------------------------------
// ColumnSliceIter and ColumnSlicePairs (operate on raw value types)
// ---------------------------------------------------------------------------

/// Iterator over a 1D `ArraySliceRepr`.
pub enum ColumnSliceIter<'a, T> {
    Contiguous {
        arr: ArrayView<'a, T, IxDyn>,
        pos: usize,
    },
    Indexed {
        data: ArrayView<'a, T, IxDyn>,
        indices: Arc<[usize]>,
        pos: usize,
    },
}

impl<'a, T: Copy> Iterator for ColumnSliceIter<'a, T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            ColumnSliceIter::Contiguous { arr, pos } => {
                let result = arr.get(*pos).copied();
                if result.is_some() {
                    *pos += 1;
                }
                result
            }
            ColumnSliceIter::Indexed { data, indices, pos } => {
                if *pos < indices.len() {
                    let idx = indices[*pos];
                    *pos += 1;
                    data.get(idx).copied()
                } else {
                    None
                }
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            ColumnSliceIter::Contiguous { arr, pos } => {
                let remaining = arr.len().saturating_sub(*pos);
                (remaining, Some(remaining))
            }
            ColumnSliceIter::Indexed { indices, pos, .. } => {
                let remaining = indices.len() - *pos;
                (remaining, Some(remaining))
            }
        }
    }
}

impl<T: Copy> ExactSizeIterator for ColumnSliceIter<'_, T> {}

/// Iterator over consecutive pairs in a 1D `ArraySliceRepr`.
pub enum ColumnSlicePairs<'a, T> {
    Contiguous {
        arr: ArrayView<'a, T, IxDyn>,
        pos: usize,
    },
    Indexed {
        data: ArrayView<'a, T, IxDyn>,
        indices: Arc<[usize]>,
        pos: usize,
    },
}

impl<'a, T: Copy> Iterator for ColumnSlicePairs<'a, T> {
    type Item = (T, T);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            ColumnSlicePairs::Contiguous { arr, pos } => {
                let first = arr.get(*pos).copied()?;
                let second = arr.get(*pos + 1).copied()?;
                *pos += 1;
                Some((first, second))
            }
            ColumnSlicePairs::Indexed { data, indices, pos } => {
                if *pos + 1 < indices.len() {
                    let first = data.get(indices[*pos]).copied()?;
                    let second = data.get(indices[*pos + 1]).copied()?;
                    *pos += 1;
                    Some((first, second))
                } else {
                    None
                }
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            ColumnSlicePairs::Contiguous { arr, pos } => {
                let remaining = arr.len().saturating_sub(*pos + 1);
                (remaining, Some(remaining))
            }
            ColumnSlicePairs::Indexed { indices, pos, .. } => {
                let remaining = indices.len().saturating_sub(*pos + 1);
                (remaining, Some(remaining))
            }
        }
    }
}

impl<T: Copy> ExactSizeIterator for ColumnSlicePairs<'_, T> {}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{ArcArray, Array};

    fn make_1d_arr() -> ArcArray<f64, IxDyn> {
        Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0])
            .into_dyn()
            .into_shared()
    }

    fn make_2d_arr() -> ArcArray<f64, IxDyn> {
        // 4 rows, 3 cols
        Array::from_shape_vec(
            IxDyn(&[4, 3]),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        )
        .unwrap()
        .into_shared()
    }

    fn make_3d_arr() -> ArcArray<f64, IxDyn> {
        // 3 rows, 2x2 each
        Array::from_shape_vec(IxDyn(&[3, 2, 2]), (1..=12).map(|i| i as f64).collect())
            .unwrap()
            .into_shared()
    }

    // Helper: construct a ColumnSlice<F64> from an ArraySliceRepr
    fn cs_contiguous(arr: &ArcArray<f64, IxDyn>) -> ColumnSlice<'_, F64> {
        ColumnSlice {
            inner: ArraySliceRepr::Contiguous(arr.view()),
        }
    }

    fn cs_indexed<'a>(arr: &'a ArcArray<f64, IxDyn>, indices: &[usize]) -> ColumnSlice<'a, F64> {
        ColumnSlice {
            inner: ArraySliceRepr::Indexed {
                data: arr.view(),
                indices: Arc::from(indices),
            },
        }
    }

    // --- 1D tests ---

    #[test]
    fn contiguous_1d_len() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        assert_eq!(cs.len(), 5);
        assert!(!cs.is_empty());
        assert_eq!(cs.shape(), vec![5]);
        assert_eq!(cs.ndim(), 1);
    }

    #[test]
    fn indexed_1d_len() {
        let arr = make_1d_arr();
        let indices = [0, 2, 4];
        let cs = cs_indexed(&arr, &indices);
        assert_eq!(cs.len(), 3);
        assert_eq!(cs.shape(), vec![3]);
    }

    #[test]
    fn contiguous_1d_get() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        assert_eq!(cs.get(0), Some(&1.0));
        assert_eq!(cs.get(4), Some(&5.0));
        assert_eq!(cs.get(5), None);
    }

    #[test]
    fn indexed_1d_get() {
        let arr = make_1d_arr();
        let indices = [1, 3];
        let cs = cs_indexed(&arr, &indices);
        assert_eq!(cs.get(0), Some(&2.0));
        assert_eq!(cs.get(1), Some(&4.0));
        assert_eq!(cs.get(2), None);
    }

    #[test]
    fn contiguous_1d_iter() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        let collected: Vec<f64> = cs.iter().unwrap().collect();
        assert_eq!(collected, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn indexed_1d_iter() {
        let arr = make_1d_arr();
        let indices = [4, 2, 0];
        let cs = cs_indexed(&arr, &indices);
        let collected: Vec<f64> = cs.iter().unwrap().collect();
        assert_eq!(collected, vec![5.0, 3.0, 1.0]);
    }

    #[test]
    fn contiguous_1d_to_vec() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        assert_eq!(cs.to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn indexed_1d_to_vec() {
        let arr = make_1d_arr();
        let indices = [3, 1];
        let cs = cs_indexed(&arr, &indices);
        assert_eq!(cs.to_vec().unwrap(), vec![4.0, 2.0]);
    }

    #[test]
    fn contiguous_1d_to_array() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        let result = cs.to_array();
        assert_eq!(result.shape(), &[5]);
        assert_eq!(result[[0]], 1.0);
    }

    #[test]
    fn indexed_1d_to_array() {
        let arr = make_1d_arr();
        let indices = [2, 4];
        let cs = cs_indexed(&arr, &indices);
        let result = cs.to_array();
        assert_eq!(result.shape(), &[2]);
        assert_eq!(result[[0]], 3.0);
        assert_eq!(result[[1]], 5.0);
    }

    // --- 2D tests ---

    #[test]
    fn contiguous_2d_len() {
        let arr = make_2d_arr();
        let cs = cs_contiguous(&arr);
        assert_eq!(cs.len(), 4);
        assert_eq!(cs.shape(), vec![4, 3]);
        assert_eq!(cs.ndim(), 2);
    }

    #[test]
    fn indexed_2d_shape() {
        let arr = make_2d_arr();
        let indices = [0, 2];
        let cs = cs_indexed(&arr, &indices);
        assert_eq!(cs.len(), 2);
        assert_eq!(cs.shape(), vec![2, 3]);
    }

    #[test]
    fn contiguous_2d_get_row() {
        let arr = make_2d_arr();
        let cs = cs_contiguous(&arr);
        let row = cs.get_row(1).unwrap();
        assert_eq!(row.shape(), &[3]);
        assert_eq!(row[[0]], 4.0);
        assert_eq!(row[[1]], 5.0);
        assert_eq!(row[[2]], 6.0);
    }

    #[test]
    fn indexed_2d_get_row() {
        let arr = make_2d_arr();
        let indices = [3, 1];
        let cs = cs_indexed(&arr, &indices);
        let row = cs.get_row(0).unwrap();
        assert_eq!(row[[0]], 10.0); // row 3
        let row = cs.get_row(1).unwrap();
        assert_eq!(row[[0]], 4.0); // row 1
    }

    #[test]
    fn contiguous_2d_to_array() {
        let arr = make_2d_arr();
        let cs = cs_contiguous(&arr);
        let result = cs.to_array();
        assert_eq!(result.shape(), &[4, 3]);
        assert_eq!(result[[2, 1]], 8.0);
    }

    #[test]
    fn indexed_2d_to_array() {
        let arr = make_2d_arr();
        let indices = [2, 0];
        let cs = cs_indexed(&arr, &indices);
        let result = cs.to_array();
        assert_eq!(result.shape(), &[2, 3]);
        assert_eq!(result[[0, 0]], 7.0); // row 2
        assert_eq!(result[[1, 0]], 1.0); // row 0
    }

    #[test]
    fn contiguous_2d_get_returns_none() {
        // get() only works for 1D
        let arr = make_2d_arr();
        let cs = cs_contiguous(&arr);
        assert_eq!(cs.get(0), None);
    }

    #[test]
    fn contiguous_2d_iter_returns_none() {
        // iter() only works for 1D
        let arr = make_2d_arr();
        let cs = cs_contiguous(&arr);
        assert!(cs.iter().is_none());
    }

    #[test]
    fn contiguous_2d_to_vec_errors() {
        let arr = make_2d_arr();
        let cs = cs_contiguous(&arr);
        let err = cs.to_vec().expect_err("a 2D slice is not a scalar column");
        assert!(matches!(err, Error::NonScalarSlice { key: None, shape } if shape == vec![4, 3]));
    }

    #[test]
    fn indexed_3d_to_vec_errors() {
        let arr = make_3d_arr();
        let indices = [2, 0];
        let cs = cs_indexed(&arr, &indices);
        let err = cs.to_vec().expect_err("a 3D slice is not a scalar column");
        assert!(
            matches!(err, Error::NonScalarSlice { key: None, shape } if shape == vec![2, 2, 2])
        );
    }

    // --- 3D tests ---

    #[test]
    fn contiguous_3d_shape() {
        let arr = make_3d_arr();
        let cs = cs_contiguous(&arr);
        assert_eq!(cs.len(), 3);
        assert_eq!(cs.shape(), vec![3, 2, 2]);
        assert_eq!(cs.ndim(), 3);
    }

    #[test]
    fn indexed_3d_to_array() {
        let arr = make_3d_arr();
        let indices = [2, 0];
        let cs = cs_indexed(&arr, &indices);
        let result = cs.to_array();
        assert_eq!(result.shape(), &[2, 2, 2]);
        // Row 2 starts at index 8 in flat layout
        assert_eq!(result[[0, 0, 0]], 9.0);
        // Row 0 starts at index 0
        assert_eq!(result[[1, 0, 0]], 1.0);
    }

    // --- Edge cases ---

    #[test]
    fn empty_contiguous() {
        let arr: ArcArray<f64, IxDyn> = Array::from_vec(vec![]).into_dyn().into_shared();
        let cs = cs_contiguous(&arr);
        assert!(cs.is_empty());
        assert_eq!(cs.len(), 0);
        assert_eq!(cs.get(0), None);
        assert_eq!(cs.iter().unwrap().count(), 0);
    }

    #[test]
    fn empty_indexed() {
        let arr = make_1d_arr();
        let indices: [usize; 0] = [];
        let cs = cs_indexed(&arr, &indices);
        assert!(cs.is_empty());
        assert_eq!(cs.iter().unwrap().count(), 0);
    }

    #[test]
    fn iter_exact_size() {
        let arr = make_1d_arr();
        let indices = [0, 2, 4];

        let cs = cs_contiguous(&arr);
        assert_eq!(cs.iter().unwrap().len(), 5);

        let cs = cs_indexed(&arr, &indices);
        assert_eq!(cs.iter().unwrap().len(), 3);
    }

    // --- pairs() tests ---

    #[test]
    fn contiguous_1d_pairs() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        let pairs: Vec<(f64, f64)> = cs.pairs().unwrap().collect();
        assert_eq!(pairs, vec![(1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.0)]);
    }

    #[test]
    fn indexed_1d_pairs() {
        let arr = make_1d_arr();
        let indices = [0, 2, 4];
        let cs = cs_indexed(&arr, &indices);
        let pairs: Vec<(f64, f64)> = cs.pairs().unwrap().collect();
        // indices [0, 2, 4] -> values [1.0, 3.0, 5.0]
        // pairs: [(1.0, 3.0), (3.0, 5.0)]
        assert_eq!(pairs, vec![(1.0, 3.0), (3.0, 5.0)]);
    }

    #[test]
    fn pairs_exact_size() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        let pairs = cs.pairs().unwrap();
        assert_eq!(pairs.len(), 4); // 5 elements -> 4 pairs

        let indices = [0, 2, 4];
        let cs = cs_indexed(&arr, &indices);
        let pairs = cs.pairs().unwrap();
        assert_eq!(pairs.len(), 2); // 3 elements -> 2 pairs
    }

    #[test]
    fn pairs_single_element() {
        let arr: ArcArray<f64, IxDyn> = Array::from_vec(vec![1.0]).into_dyn().into_shared();
        let cs = cs_contiguous(&arr);
        assert!(cs.pairs().is_none()); // < 2 elements
    }

    #[test]
    fn pairs_empty() {
        let arr: ArcArray<f64, IxDyn> = Array::from_vec(vec![]).into_dyn().into_shared();
        let cs = cs_contiguous(&arr);
        assert!(cs.pairs().is_none());
    }

    #[test]
    fn pairs_2d_returns_none() {
        let arr = make_2d_arr();
        let cs = cs_contiguous(&arr);
        assert!(cs.pairs().is_none());
    }

    #[test]
    fn pairs_two_elements() {
        let arr: ArcArray<f64, IxDyn> = Array::from_vec(vec![1.0, 2.0]).into_dyn().into_shared();
        let cs = cs_contiguous(&arr);
        let pairs: Vec<(f64, f64)> = cs.pairs().unwrap().collect();
        assert_eq!(pairs, vec![(1.0, 2.0)]);
    }

    // --- partition_point() tests ---

    #[test]
    fn partition_point_contiguous_lower() {
        let arr: ArcArray<f64, IxDyn> = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0])
            .into_dyn()
            .into_shared();
        let cs = cs_contiguous(&arr);
        // Find first >= 2.5
        assert_eq!(cs.partition_point(|&t| t < 2.5), Some(2));
        // Find first >= 1.0 (exact match)
        assert_eq!(cs.partition_point(|&t| t < 1.0), Some(0));
        // Find first >= 5.0 (exact match at end)
        assert_eq!(cs.partition_point(|&t| t < 5.0), Some(4));
        // Find first >= 6.0 (beyond end)
        assert_eq!(cs.partition_point(|&t| t < 6.0), Some(5));
    }

    #[test]
    fn partition_point_contiguous_upper() {
        let arr: ArcArray<f64, IxDyn> = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0])
            .into_dyn()
            .into_shared();
        let cs = cs_contiguous(&arr);
        // Find first > 2.5
        assert_eq!(cs.partition_point(|&t| t <= 2.5), Some(2));
        // Find first > 3.0 (exact match)
        assert_eq!(cs.partition_point(|&t| t <= 3.0), Some(3));
        // Find first > 5.0 (at end)
        assert_eq!(cs.partition_point(|&t| t <= 5.0), Some(5));
    }

    #[test]
    fn partition_point_indexed() {
        let arr: ArcArray<f64, IxDyn> = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0])
            .into_dyn()
            .into_shared();
        let indices = [0, 2, 4]; // values: [1.0, 3.0, 5.0]
        let cs = cs_indexed(&arr, &indices);
        // Find first >= 2.0 in [1.0, 3.0, 5.0]
        assert_eq!(cs.partition_point(|&t| t < 2.0), Some(1));
        // Find first >= 3.0
        assert_eq!(cs.partition_point(|&t| t < 3.0), Some(1));
        // Find first > 3.0
        assert_eq!(cs.partition_point(|&t| t <= 3.0), Some(2));
    }

    #[test]
    fn partition_point_2d_returns_none() {
        let arr = make_2d_arr();
        let cs = cs_contiguous(&arr);
        assert!(cs.partition_point(|_| true).is_none());
    }

    #[test]
    fn partition_point_empty() {
        let arr: ArcArray<f64, IxDyn> = Array::from_vec(vec![]).into_dyn().into_shared();
        let cs = cs_contiguous(&arr);
        assert_eq!(cs.partition_point(|_| true), Some(0));
    }

    #[test]
    fn contiguous_to_array_is_zero_copy() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        let cow = cs.to_array();
        assert!(
            cow.is_view(),
            "contiguous to_array should return a borrowed view, not an owned copy"
        );
    }

    // --- slice_rows() tests ---

    #[test]
    fn slice_rows_contiguous_1d() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        let result = cs
            .inner
            .slice_rows(1..4)
            .expect("slice_rows(1..4) should succeed");
        assert_eq!(result.len(), 3);
        let arr_result = result.to_array();
        assert_eq!(arr_result[[0]], 2.0);
        assert_eq!(arr_result[[1]], 3.0);
        assert_eq!(arr_result[[2]], 4.0);
    }

    #[test]
    fn slice_rows_contiguous_2d() {
        let arr = make_2d_arr();
        let cs = cs_contiguous(&arr);
        let result = cs
            .inner
            .slice_rows(1..3)
            .expect("slice_rows(1..3) should succeed");
        assert_eq!(result.shape(), vec![2, 3]);
        let arr_result = result.to_array();
        assert_eq!(arr_result[[0, 0]], 4.0);
        assert_eq!(arr_result[[0, 1]], 5.0);
        assert_eq!(arr_result[[0, 2]], 6.0);
    }

    #[test]
    fn slice_rows_contiguous_3d() {
        let arr = make_3d_arr();
        let cs = cs_contiguous(&arr);
        let result = cs
            .inner
            .slice_rows(0..2)
            .expect("slice_rows(0..2) should succeed");
        assert_eq!(result.shape(), vec![2, 2, 2]);
        let arr_result = result.to_array();
        assert_eq!(arr_result[[0, 0, 0]], 1.0);
    }

    #[test]
    fn slice_rows_indexed_1d() {
        let arr = make_1d_arr();
        let cs = cs_indexed(&arr, &[4, 2, 0]);
        // indices [4,2,0] -> values [5.0, 3.0, 1.0]; slice 0..2 -> [5.0, 3.0]
        let result = cs
            .inner
            .slice_rows(0..2)
            .expect("slice_rows(0..2) should succeed");
        assert_eq!(result.len(), 2);
        let arr_result = result.to_array();
        assert_eq!(arr_result[[0]], 5.0);
        assert_eq!(arr_result[[1]], 3.0);
    }

    #[test]
    fn slice_rows_indexed_2d() {
        let arr = make_2d_arr();
        let cs = cs_indexed(&arr, &[3, 1]);
        // indices [3,1]; slice 1..2 -> index 1 -> data row 1 -> [4.0, 5.0, 6.0]
        let result = cs
            .inner
            .slice_rows(1..2)
            .expect("slice_rows(1..2) should succeed");
        assert_eq!(result.shape(), vec![1, 3]);
        let arr_result = result.to_array();
        assert_eq!(arr_result[[0, 0]], 4.0);
        assert_eq!(arr_result[[0, 1]], 5.0);
        assert_eq!(arr_result[[0, 2]], 6.0);
    }

    #[test]
    fn slice_rows_empty_range_contiguous() {
        let arr = make_2d_arr();
        let cs = cs_contiguous(&arr);
        let result = cs
            .inner
            .slice_rows(0..0)
            .expect("slice_rows(0..0) should succeed");
        assert_eq!(result.len(), 0);
        assert_eq!(result.shape()[0], 0);
        assert_eq!(result.shape()[1], 3);
    }

    #[test]
    fn slice_rows_empty_range_indexed() {
        let arr = make_1d_arr();
        let cs = cs_indexed(&arr, &[4, 2, 0]);
        let result = cs
            .inner
            .slice_rows(0..0)
            .expect("slice_rows(0..0) should succeed");
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn slice_rows_boundary_empty() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        let len = cs.len();
        let result = cs
            .inner
            .slice_rows(len..len)
            .expect("slice_rows(len..len) should succeed");
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn slice_rows_mid_range_empty() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        let result = cs
            .inner
            .slice_rows(2..2)
            .expect("slice_rows(2..2) should succeed");
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn slice_rows_inverted_range() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        // Rust Range with start > end is empty; constructed via struct
        // literal to document intent and avoid clippy::reversed_empty_ranges
        // on a bare `3..1` literal.
        let inverted = std::ops::Range::<usize> { start: 3, end: 1 };
        let result = cs
            .inner
            .slice_rows(inverted)
            .expect("slice_rows(3..1) should succeed");
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn slice_rows_inverted_range_indexed() {
        let arr = make_1d_arr();
        let cs = cs_indexed(&arr, &[4, 2, 0]);
        let inverted = std::ops::Range::<usize> { start: 3, end: 1 };
        let result = cs
            .inner
            .slice_rows(inverted)
            .expect("inverted range on indexed should succeed");
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn slice_rows_on_empty_contiguous() {
        let arr: ArcArray<f64, IxDyn> = Array::from_vec(vec![]).into_dyn().into_shared();
        let cs = cs_contiguous(&arr);
        let result = cs
            .inner
            .slice_rows(0..0)
            .expect("slice_rows(0..0) on empty should succeed");
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn slice_rows_on_empty_indexed() {
        let arr = make_1d_arr();
        let cs = cs_indexed(&arr, &[]);
        let result = cs
            .inner
            .slice_rows(0..0)
            .expect("slice_rows(0..0) on empty indexed should succeed");
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn slice_rows_full_range_contiguous() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        let result = cs
            .inner
            .slice_rows(0..5)
            .expect("slice_rows(0..5) should succeed");
        assert_eq!(result.len(), 5);
        let arr_result = result.to_array();
        assert_eq!(arr_result[[0]], 1.0);
        assert_eq!(arr_result[[4]], 5.0);
    }

    #[test]
    fn slice_rows_full_range_indexed() {
        let arr = make_1d_arr();
        let cs = cs_indexed(&arr, &[4, 2, 0]);
        let result = cs
            .inner
            .slice_rows(0..3)
            .expect("slice_rows(0..3) should succeed");
        assert_eq!(result.len(), 3);
        let arr_result = result.to_array();
        assert_eq!(arr_result[[0]], 5.0);
        assert_eq!(arr_result[[1]], 3.0);
        assert_eq!(arr_result[[2]], 1.0);
    }

    #[test]
    fn slice_rows_out_of_bounds() {
        use crate::error::Error;
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        match cs.inner.slice_rows(0..6) {
            Err(err) => assert_eq!(err, Error::StopOutOfBounds { stop: 6, len: 5 }),
            Ok(_) => panic!("slice_rows(0..6) should have failed with StopOutOfBounds"),
        }
    }

    #[test]
    fn slice_rows_oob_on_empty() {
        use crate::error::Error;
        let arr: ArcArray<f64, IxDyn> = Array::from_vec(vec![]).into_dyn().into_shared();
        let cs = cs_contiguous(&arr);
        match cs.inner.slice_rows(0..1) {
            Err(err) => assert_eq!(err, Error::StopOutOfBounds { stop: 1, len: 0 }),
            Ok(_) => panic!("slice_rows(0..1) on empty should have failed with StopOutOfBounds"),
        }
    }

    #[test]
    fn slice_rows_contiguous_is_zero_copy() {
        let arr = make_1d_arr();
        let cs = cs_contiguous(&arr);
        let result = cs
            .inner
            .slice_rows(1..4)
            .expect("slice_rows(1..4) should succeed");
        let cow = result.to_array();
        assert!(
            cow.is_view(),
            "contiguous slice_rows result should be a zero-copy view"
        );
    }

    // --- ColumnSlice::slice_rows delegation tests ---

    fn make_1d_i64_arr() -> ArcArray<i64, IxDyn> {
        Array::from_vec(vec![10, 20, 30, 40, 50])
            .into_dyn()
            .into_shared()
    }

    fn cs_contiguous_i64(arr: &ArcArray<i64, IxDyn>) -> ColumnSlice<'_, I64> {
        ColumnSlice {
            inner: ArraySliceRepr::Contiguous(arr.view()),
        }
    }

    fn make_categorical_slice<'a>(
        codes: &'a ArcArray<u8, IxDyn>,
        dtype: &'a CategoricalDtype,
    ) -> ColumnSlice<'a, CategoricalDtype> {
        ColumnSlice {
            inner: CategoricalRepr {
                codes: ArraySliceRepr::Contiguous(codes.view()),
                dtype,
            },
        }
    }

    #[test]
    fn column_slice_f64_slice_rows() {
        let arr = make_2d_arr(); // 4 rows, 3 cols
        let cs = cs_contiguous(&arr);
        let sliced = cs.slice_rows(1..3).expect("valid range");
        assert_eq!(sliced.len(), 2);
        assert_eq!(sliced.shape(), vec![2, 3]);
        let row = sliced.get_row(0).expect("row 0");
        assert_eq!(row[[0]], 4.0);
    }

    #[test]
    fn column_slice_f64_slice_rows_error() {
        let arr = make_1d_arr(); // 5 elements
        let cs = cs_contiguous(&arr);
        assert!(cs.slice_rows(0..6).is_err());
    }

    #[test]
    fn column_slice_i64_slice_rows() {
        let arr = make_1d_i64_arr();
        let cs = cs_contiguous_i64(&arr);
        let sliced = cs.slice_rows(1..4).expect("valid range");
        assert_eq!(sliced.len(), 3);
        assert_eq!(sliced.to_vec().unwrap(), vec![20, 30, 40]);
    }

    #[test]
    fn column_slice_i64_slice_rows_error() {
        let arr = make_1d_i64_arr(); // 5 elements
        let cs = cs_contiguous_i64(&arr);
        assert!(cs.slice_rows(0..6).is_err());
    }

    #[test]
    fn column_slice_categorical_slice_rows() {
        let codes: ArcArray<u8, IxDyn> = Array::from_vec(vec![0u8, 1, 0, 1, 0])
            .into_dyn()
            .into_shared();
        let dtype = CategoricalDtype::new(vec!["a".into(), "b".into()]).expect("valid dtype");
        let cs = make_categorical_slice(&codes, &dtype);
        let sliced = cs.slice_rows(1..4).expect("valid range");
        assert_eq!(sliced.len(), 3);
        assert_eq!(sliced.get(0), Some("b"));
        assert_eq!(sliced.get(1), Some("a"));
        assert_eq!(sliced.get(2), Some("b"));
    }

    #[test]
    fn column_slice_categorical_slice_rows_error() {
        let codes: ArcArray<u8, IxDyn> = Array::from_vec(vec![0u8, 1, 0]).into_dyn().into_shared();
        let dtype = CategoricalDtype::new(vec!["a".into(), "b".into()]).expect("valid dtype");
        let cs = make_categorical_slice(&codes, &dtype);
        assert!(cs.slice_rows(0..4).is_err());
    }
}
