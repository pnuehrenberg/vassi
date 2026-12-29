use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use ndarray::{ArrayView, Axis, IxDyn};

use crate::categorical::CategoricalDtype;
use crate::column_slice::{ArraySliceRepr, CategoricalRepr, ColumnSlice};
use crate::error::{Error, Result};
use crate::selector::{Selector, SelectorRepr};
use crate::storage::arrow_backed_array::{ArrowBackedArray, ArrowElement};

// ---------------------------------------------------------------------------
// ColumnKey
// ---------------------------------------------------------------------------

/// Column identifier. Lightweight, cloneable, hashable.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ColumnKey(String);

impl ColumnKey {
    pub fn new(s: impl Into<String>) -> Self {
        Self(s.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ColumnKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<&str> for ColumnKey {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for ColumnKey {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&ColumnKey> for ColumnKey {
    fn from(k: &ColumnKey) -> Self {
        k.clone()
    }
}

// ---------------------------------------------------------------------------
// TypedKey
// ---------------------------------------------------------------------------

/// A column key that carries its element type at compile time.
///
/// `CollectionView::column` takes a `TypedKey<T>` and returns a slice of `T`.
///
/// # Example
/// ```
/// use columnar_store::*;
/// use ndarray::IxDyn;
/// use std::sync::Arc;
/// # fn main() -> Result<()> {
/// let timestamp = TypedKey::<F64>::new("timestamp");
/// let identity = TypedKey::<I64>::new("identity");
///
/// // Schema uses DType directly
/// let schema = Schema::new()
///     .column("timestamp", DType::F64, ColumnShape::Scalar)?
///     .column("identity", DType::I64, ColumnShape::Scalar)?;
///
/// # let schema = Arc::new(schema);
/// # let mut ts_buf = ColumnBuffer::<f64>::new(&[2], None)?;
/// # ts_buf.extend_from_slice(&[1.0, 2.0])?;
/// # let mut id_buf = ColumnBuffer::<i64>::new(&[2], None)?;
/// # id_buf.extend_from_slice(&[1, 1])?;
/// # let store = Arc::new(DataStore::new(schema)
/// #     .with_column("timestamp", ts_buf.into_column(IxDyn(&[2]))?)?
/// #     .with_column("identity", id_buf.into_column(IxDyn(&[2]))?)?);
/// # let view = CollectionView::new(store);
/// // Access with type safety
/// let ts: ColumnSlice<'_, F64> = view.column(&timestamp)?;
/// let id: ColumnSlice<'_, I64> = view.column(&identity)?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct TypedKey<T> {
    key: ColumnKey,
    _marker: PhantomData<T>,
}

impl<T> TypedKey<T> {
    /// Create a new typed key from a string.
    pub fn new(name: impl Into<ColumnKey>) -> Self {
        Self {
            key: name.into(),
            _marker: PhantomData,
        }
    }

    /// Get the underlying ColumnKey.
    pub fn key(&self) -> &ColumnKey {
        &self.key
    }
}

// ---------------------------------------------------------------------------
// Marker types for ColumnElement
// ---------------------------------------------------------------------------

/// Marker type for f64 columns. Used as type parameter for TypedKey and ColumnSlice.
#[derive(Debug)]
pub struct F64;

/// Marker type for i64 columns.
#[derive(Debug)]
pub struct I64;

// CategoricalDtype serves as its own marker (from src/categorical.rs)

// ---------------------------------------------------------------------------
// ColumnElement
// ---------------------------------------------------------------------------

/// Trait implemented by marker types for column element access.
///
/// Links marker type to value type, slice representation, and extraction logic.
/// Implemented for `F64`, `I64`, and `CategoricalDtype`.
pub trait ColumnElement {
    /// The underlying value type stored in the column.
    type Value;

    /// The slice representation type (parameterized by lifetime).
    type SliceRepr<'a>;

    /// Check if a DType matches this element type.
    fn matches_dtype(dtype: &DType) -> bool;

    /// Extract a typed slice from a column, applying the selector.
    fn extract_slice<'a>(col: &'a Column, selector: &'a Selector) -> Result<ColumnSlice<'a, Self>>
    where
        Self: Sized;

    /// Materialize a slice into one value per row.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonScalarSlice`] when the slice has trailing
    /// dimensions.
    fn slice_to_vec(slice: &ColumnSlice<'_, Self>) -> Result<Vec<Self::Value>>
    where
        Self: Sized;
}

fn make_numeric_slice_repr<'a, V: ArrowElement>(
    arr: &'a ArrowBackedArray<V, IxDyn>,
    selector: &'a Selector,
) -> ArraySliceRepr<'a, V> {
    match &selector.repr {
        SelectorRepr::All => ArraySliceRepr::Contiguous(arr.view()),
        SelectorRepr::Range(r) => {
            let mut view = arr.view();
            view.slice_axis_inplace(ndarray::Axis(0), ndarray::Slice::from(r.clone()));
            ArraySliceRepr::Contiguous(view)
        }
        SelectorRepr::Indices(indices) => ArraySliceRepr::Indexed {
            data: arr.view(),
            indices: Arc::clone(indices),
        },
        SelectorRepr::Ranges(ranges) => ArraySliceRepr::Indexed {
            data: arr.view(),
            indices: crate::selector::flatten_ranges(ranges).into(),
        },
    }
}

impl ColumnElement for F64 {
    type Value = f64;
    type SliceRepr<'a> = ArraySliceRepr<'a, f64>;

    fn matches_dtype(dtype: &DType) -> bool {
        matches!(dtype, DType::F64)
    }

    fn extract_slice<'a>(col: &'a Column, selector: &'a Selector) -> Result<ColumnSlice<'a, Self>> {
        match col {
            Column::F64(arr) => Ok(ColumnSlice {
                inner: make_numeric_slice_repr(arr, selector),
            }),
            other => Err(Error::TypeMismatch {
                key: None,
                expected: DType::F64,
                got: other.dtype(),
            }),
        }
    }

    fn slice_to_vec(slice: &ColumnSlice<'_, Self>) -> Result<Vec<f64>> {
        slice.to_vec()
    }
}

impl ColumnElement for I64 {
    type Value = i64;
    type SliceRepr<'a> = ArraySliceRepr<'a, i64>;

    fn matches_dtype(dtype: &DType) -> bool {
        matches!(dtype, DType::I64)
    }

    fn extract_slice<'a>(col: &'a Column, selector: &'a Selector) -> Result<ColumnSlice<'a, Self>> {
        match col {
            Column::I64(arr) => Ok(ColumnSlice {
                inner: make_numeric_slice_repr(arr, selector),
            }),
            other => Err(Error::TypeMismatch {
                key: None,
                expected: DType::I64,
                got: other.dtype(),
            }),
        }
    }

    fn slice_to_vec(slice: &ColumnSlice<'_, Self>) -> Result<Vec<i64>> {
        slice.to_vec()
    }
}

impl ColumnElement for CategoricalDtype {
    type Value = u8;
    type SliceRepr<'a> = CategoricalRepr<'a>;

    fn matches_dtype(dtype: &DType) -> bool {
        matches!(dtype, DType::Categorical(_))
    }

    fn extract_slice<'a>(col: &'a Column, selector: &'a Selector) -> Result<ColumnSlice<'a, Self>> {
        match col {
            Column::Categorical { codes, dtype } => {
                let codes_repr = make_numeric_slice_repr(codes, selector);
                Ok(ColumnSlice {
                    inner: CategoricalRepr {
                        codes: codes_repr,
                        dtype,
                    },
                })
            }
            other => Err(Error::ExpectedCategorical {
                key: None,
                got: other.dtype(),
            }),
        }
    }

    fn slice_to_vec(slice: &ColumnSlice<'_, Self>) -> Result<Vec<u8>> {
        slice.codes_to_vec()
    }
}

// ---------------------------------------------------------------------------
// DType
// ---------------------------------------------------------------------------

/// Column data type discriminant.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F64,
    I64,
    Categorical(Arc<CategoricalDtype>),
}

impl DType {
    /// The name of the element type in a message: that of numpy, or `categorical`.
    pub fn name(&self) -> &'static str {
        match self {
            DType::F64 => "float64",
            DType::I64 => "int64",
            DType::Categorical(_) => "categorical",
        }
    }

    /// A value of this dtype as a message shows it: an integer, or a label in quotes.
    pub fn describe_value(&self, value: &DiscreteScalar) -> String {
        match (self, value) {
            (DType::Categorical(dtype), DiscreteScalar::Categorical(code)) => dtype
                .decode(*code)
                .map_or_else(|_| value.to_string(), |label| format!("'{label}'")),
            _ => value.to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// ColumnShape
// ---------------------------------------------------------------------------

/// Shape specification for a column (trailing dimensions only).
/// The first dimension (axis 0) is always the number of rows.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ColumnShape {
    /// Scalar: shape is (n_rows,) - a 1D array
    Scalar,
    /// Fixed trailing dimensions: shape is (n_rows, dim1, dim2, ...)
    Fixed(Vec<usize>),
}

impl ColumnShape {
    /// Get the trailing dimensions (excluding axis 0).
    pub fn trailing_dims(&self) -> &[usize] {
        match self {
            ColumnShape::Scalar => &[],
            ColumnShape::Fixed(dims) => dims,
        }
    }

    /// Check if this is a scalar shape (1D).
    pub fn is_scalar(&self) -> bool {
        matches!(self, ColumnShape::Scalar)
    }

    /// Get the full shape given the number of rows.
    pub fn full_shape(&self, n_rows: usize) -> Vec<usize> {
        let mut shape = vec![n_rows];
        shape.extend(self.trailing_dims());
        shape
    }
}

// ---------------------------------------------------------------------------
// Scalar
// ---------------------------------------------------------------------------

/// A single cell value (for 1D columns only).
#[derive(Clone, Debug, PartialEq)]
pub enum Scalar {
    F64(f64),
    I64(i64),
    Categorical {
        code: u8,
        dtype: Arc<CategoricalDtype>,
    },
}

impl Scalar {
    pub fn dtype(&self) -> DType {
        match self {
            Scalar::F64(_) => DType::F64,
            Scalar::I64(_) => DType::I64,
            Scalar::Categorical { dtype, .. } => DType::Categorical(Arc::clone(dtype)),
        }
    }
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Scalar::F64(v) => write!(f, "{v}"),
            Scalar::I64(v) => write!(f, "{v}"),
            Scalar::Categorical { code, dtype } => match dtype.decode(*code) {
                Ok(label) => write!(f, "{label}"),
                Err(_) => write!(f, "<invalid categorical code {code}>"),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// CellValue
// ---------------------------------------------------------------------------

/// A single cell value from a column at a given row index.
///
/// For 1-D columns, this is a `Scalar`. For N-D columns, this is a
/// zero-copy `ArrayView` of the trailing dimensions (axis 0 squeezed).
#[derive(Debug)]
pub enum CellValue<'a> {
    Scalar(Scalar),
    F64Array(ArrayView<'a, f64, IxDyn>),
    I64Array(ArrayView<'a, i64, IxDyn>),
    CategoricalArray {
        codes: ArrayView<'a, u8, IxDyn>,
        dtype: &'a Arc<CategoricalDtype>,
    },
}

impl fmt::Display for CellValue<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CellValue::Scalar(s) => write!(f, "{s}"),
            CellValue::F64Array(arr) => write!(f, "f64{:?}", arr.shape()),
            CellValue::I64Array(arr) => write!(f, "i64{:?}", arr.shape()),
            CellValue::CategoricalArray { codes, .. } => {
                write!(f, "cat{:?}", codes.shape())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// DiscreteScalar
// ---------------------------------------------------------------------------

/// A scalar value restricted to discrete (hashable, orderable) types.
///
/// Used as group keys where F64 is not allowed (not hashable).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiscreteScalar {
    I64(i64),
    Categorical(u8),
}

impl From<DiscreteScalar> for Scalar {
    fn from(ds: DiscreteScalar) -> Self {
        match ds {
            DiscreteScalar::I64(v) => Scalar::I64(v),
            // Categorical codes without dtype context — convert to I64
            DiscreteScalar::Categorical(code) => Scalar::I64(code as i64),
        }
    }
}

impl fmt::Display for DiscreteScalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DiscreteScalar::I64(v) => write!(f, "{v}"),
            DiscreteScalar::Categorical(code) => write!(f, "cat({code})"),
        }
    }
}

// ---------------------------------------------------------------------------
// DiscreteDType
// ---------------------------------------------------------------------------

/// DType restricted to discrete (hashable, orderable) types.
///
/// Mirrors the relationship between `Scalar` and `DiscreteScalar`:
/// `DType` includes F64, `DiscreteDType` does not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiscreteDType {
    I64,
    Categorical(Arc<CategoricalDtype>),
}

impl TryFrom<&DType> for DiscreteDType {
    type Error = Error;

    fn try_from(dtype: &DType) -> Result<Self> {
        match dtype {
            DType::I64 => Ok(DiscreteDType::I64),
            DType::Categorical(d) => Ok(DiscreteDType::Categorical(Arc::clone(d))),
            DType::F64 => Err(Error::NotDiscrete {
                key: None,
                got: DType::F64,
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// Column
// ---------------------------------------------------------------------------

/// A typed, immutable column of data. Shared via Arc for zero-copy.
/// All variants use ArrowBackedArray.
#[derive(Debug)]
pub enum Column {
    F64(ArrowBackedArray<f64, IxDyn>),
    I64(ArrowBackedArray<i64, IxDyn>),
    Categorical {
        codes: ArrowBackedArray<u8, IxDyn>,
        dtype: Arc<CategoricalDtype>,
    },
}

impl Clone for Column {
    fn clone(&self) -> Self {
        match self {
            Column::F64(arr) => Column::F64(arr.clone()),
            Column::I64(arr) => Column::I64(arr.clone()),
            Column::Categorical { codes, dtype } => Column::Categorical {
                codes: codes.clone(),
                dtype: Arc::clone(dtype),
            },
        }
    }
}

/// Generate a typed view accessor that returns `Result<ArrayView<$ty, IxDyn>>`.
macro_rules! column_view_accessor {
    ($name:ident, $variant:ident, $ty:ty, $dtype:expr) => {
        pub fn $name(&self) -> Result<ndarray::ArrayView<'_, $ty, IxDyn>> {
            match self {
                Column::$variant(data) => Ok(data.view()),
                other => Err(Error::TypeMismatch {
                    key: None,
                    expected: $dtype,
                    got: other.dtype(),
                }),
            }
        }
    };
}

impl Column {
    /// Number of rows (axis 0 length).
    pub fn len(&self) -> usize {
        self.shape().first().copied().unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dtype(&self) -> DType {
        match self {
            Column::F64(_) => DType::F64,
            Column::I64(_) => DType::I64,
            Column::Categorical { dtype, .. } => DType::Categorical(Arc::clone(dtype)),
        }
    }

    /// Full shape of the array.
    pub fn shape(&self) -> &[usize] {
        match self {
            Column::F64(data) => data.shape(),
            Column::I64(data) => data.shape(),
            Column::Categorical { codes, .. } => codes.shape(),
        }
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        self.shape().len()
    }

    /// Trailing shape (all dimensions except axis 0).
    pub fn trailing_shape(&self) -> &[usize] {
        let shape = self.shape();
        if shape.is_empty() { &[] } else { &shape[1..] }
    }

    /// Get the ColumnShape for this column.
    pub fn column_shape(&self) -> ColumnShape {
        let trailing = self.trailing_shape();
        if trailing.is_empty() {
            ColumnShape::Scalar
        } else {
            ColumnShape::Fixed(trailing.to_vec())
        }
    }

    column_view_accessor!(as_f64_view, F64, f64, DType::F64);
    column_view_accessor!(as_i64_view, I64, i64, DType::I64);

    /// Access categorical codes as an ArrayView and dtype together.
    /// Returns Err on type mismatch.
    pub fn as_categorical(
        &self,
    ) -> Result<(ndarray::ArrayView<'_, u8, IxDyn>, &Arc<CategoricalDtype>)> {
        match self {
            Column::Categorical { codes, dtype } => Ok((codes.view(), dtype)),
            other => Err(Error::ExpectedCategorical {
                key: None,
                got: other.dtype(),
            }),
        }
    }

    /// Access the underlying u8 codes view (categorical columns only).
    /// Returns Err on type mismatch.
    pub fn as_u8_view(&self) -> Result<ndarray::ArrayView<'_, u8, IxDyn>> {
        self.as_categorical().map(|(view, _)| view)
    }

    /// True if the column's data is backed by a memory-mapped file.
    pub fn is_mmap(&self) -> bool {
        match self {
            Column::F64(data) => data.is_mmap(),
            Column::I64(data) => data.is_mmap(),
            Column::Categorical { codes, .. } => codes.is_mmap(),
        }
    }

    /// Get a single scalar value by index (only works for 1D columns).
    pub fn get(&self, index: usize) -> Option<Scalar> {
        if self.ndim() != 1 {
            return None;
        }
        match self {
            Column::F64(data) => data.view().get(index).map(|v| Scalar::F64(*v)),
            Column::I64(data) => data.view().get(index).map(|v| Scalar::I64(*v)),
            Column::Categorical { codes, dtype } => {
                codes.view().get(index).map(|&code| Scalar::Categorical {
                    code,
                    dtype: Arc::clone(dtype),
                })
            }
        }
    }

    /// Get the value at the given row index for any column dimensionality.
    ///
    /// For 1-D columns, returns `CellValue::Scalar`.
    /// For N-D columns, returns a zero-copy array view with axis 0 squeezed.
    pub(crate) fn get_cell(&self, index: usize) -> Option<CellValue<'_>> {
        if index >= self.len() {
            return None;
        }
        if self.ndim() == 1 {
            return self.get(index).map(CellValue::Scalar);
        }
        match self {
            Column::F64(data) => Some(CellValue::F64Array(
                data.view().index_axis_move(Axis(0), index),
            )),
            Column::I64(data) => Some(CellValue::I64Array(
                data.view().index_axis_move(Axis(0), index),
            )),
            Column::Categorical { codes, dtype } => Some(CellValue::CategoricalArray {
                codes: codes.view().index_axis_move(Axis(0), index),
                dtype,
            }),
        }
    }

    /// Slice along axis 0 (rows), returning a new Column.
    pub fn slice_axis0(&self, start: usize, end: usize) -> Self {
        match self {
            Column::F64(data) => Column::F64(data.slice_axis0(start, end)),
            Column::I64(data) => Column::I64(data.slice_axis0(start, end)),
            Column::Categorical { codes, dtype } => Column::Categorical {
                codes: codes.slice_axis0(start, end),
                dtype: Arc::clone(dtype),
            },
        }
    }

    /// Replicate the first row `n` times, producing a new Column.
    ///
    /// Works for both 1-D (scalar repeat) and N-D (row-repeat) columns.
    /// Panics if the column is empty.
    pub fn replicate_first_row(&self, n: usize) -> Self {
        self.replicate_first_row_with_policy(n, None)
    }

    /// Replicate the first row `n` times, producing a new Column.
    /// Uses ColumnBuffer to respect MmapPolicy when provided.
    pub(crate) fn replicate_first_row_with_policy(
        &self,
        n: usize,
        policy: Option<&crate::storage::MmapPolicy>,
    ) -> Self {
        match self {
            Column::F64(data) => {
                let view = data.view();
                let row = view.index_axis(Axis(0), 0);
                let mut shape = vec![n];
                shape.extend(&view.shape()[1..]);
                let mut buf = crate::storage::ColumnBuffer::<f64>::new(&shape, policy)
                    .expect("ColumnBuffer allocation for replicate_first_row");
                if let Some(slice) = row.as_slice() {
                    buf.fill_repeating(slice, n)
                        .expect("fill_repeating within pre-sized buffer");
                } else {
                    for _ in 0..n {
                        for &v in row.iter() {
                            buf.push(v).expect("push within pre-sized buffer");
                        }
                    }
                }
                Column::F64(
                    buf.finish(IxDyn(&shape))
                        .expect("finish with matching shape"),
                )
            }
            Column::I64(data) => {
                let view = data.view();
                let row = view.index_axis(Axis(0), 0);
                let mut shape = vec![n];
                shape.extend(&view.shape()[1..]);
                let mut buf = crate::storage::ColumnBuffer::<i64>::new(&shape, policy)
                    .expect("ColumnBuffer allocation for replicate_first_row");
                if let Some(slice) = row.as_slice() {
                    buf.fill_repeating(slice, n)
                        .expect("fill_repeating within pre-sized buffer");
                } else {
                    for _ in 0..n {
                        for &v in row.iter() {
                            buf.push(v).expect("push within pre-sized buffer");
                        }
                    }
                }
                Column::I64(
                    buf.finish(IxDyn(&shape))
                        .expect("finish with matching shape"),
                )
            }
            Column::Categorical { codes, dtype } => {
                let view = codes.view();
                let row = view.index_axis(Axis(0), 0);
                let mut shape = vec![n];
                shape.extend(&view.shape()[1..]);
                let mut buf = crate::storage::ColumnBuffer::<u8>::new(&shape, policy)
                    .expect("ColumnBuffer allocation for replicate_first_row");
                if let Some(slice) = row.as_slice() {
                    buf.fill_repeating(slice, n)
                        .expect("fill_repeating within pre-sized buffer");
                } else {
                    for _ in 0..n {
                        for &v in row.iter() {
                            buf.push(v).expect("push within pre-sized buffer");
                        }
                    }
                }
                Column::Categorical {
                    codes: buf
                        .finish(IxDyn(&shape))
                        .expect("finish with matching shape"),
                    dtype: Arc::clone(dtype),
                }
            }
        }
    }

    /// Build a column from a vec of discrete scalars.
    ///
    /// All values must match the `dtype` variant (all I64 or all
    /// Categorical). Returns `DiscreteScalarMismatch` if a value's
    /// variant disagrees with the target dtype. Returns
    /// `InvalidCategoricalCode` if a categorical code exceeds the
    /// dtype's valid range.
    pub fn from_discrete_scalars(
        values: Vec<DiscreteScalar>,
        dtype: &DiscreteDType,
    ) -> Result<Self> {
        match dtype {
            DiscreteDType::I64 => {
                let n = values.len();
                let mut buf = crate::storage::ColumnBuffer::<i64>::new(&[n], None)?;
                for s in values {
                    match s {
                        DiscreteScalar::I64(v) => buf.push(v)?,
                        _ => {
                            return Err(Error::DiscreteScalarMismatch {
                                expected: dtype.clone(),
                            });
                        }
                    }
                }
                buf.into_column(IxDyn(&[n]))
            }
            DiscreteDType::Categorical(cat_dtype) => {
                let n = values.len();
                let mut buf = crate::storage::ColumnBuffer::<u8>::new(&[n], None)?;
                for s in values {
                    match s {
                        DiscreteScalar::Categorical(code) => {
                            cat_dtype.decode(code)?;
                            buf.push(code)?;
                        }
                        _ => {
                            return Err(Error::DiscreteScalarMismatch {
                                expected: dtype.clone(),
                            });
                        }
                    }
                }
                buf.into_categorical_column(IxDyn(&[n]), Arc::clone(cat_dtype))
            }
        }
    }
}

use crate::storage::column_writer::ColumnWriter;

#[cfg(test)]
impl Column {
    /// Test-only: create F64 column from vec.
    pub(crate) fn from_vec_f64(v: Vec<f64>) -> Self {
        let len = v.len();
        crate::storage::ColumnBuffer::from_vec(v)
            .into_column(IxDyn(&[len]))
            .expect("from_vec_f64: infallible for valid vec")
    }

    /// Test-only: create I64 column from vec.
    pub(crate) fn from_vec_i64(v: Vec<i64>) -> Self {
        let len = v.len();
        crate::storage::ColumnBuffer::from_vec(v)
            .into_column(IxDyn(&[len]))
            .expect("from_vec_i64: infallible for valid vec")
    }

    /// Test-only: create F64 column from shape + vec.
    pub(crate) fn from_shape_vec_f64(shape: &[usize], data: Vec<f64>) -> Result<Self> {
        let expected_len: usize = shape.iter().product();
        if data.len() != expected_len {
            return Err(Error::LengthMismatch {
                data: "data".to_string(),
                expected: expected_len,
                got: data.len(),
            });
        }
        crate::storage::ColumnBuffer::from_vec(data).into_column(IxDyn(shape))
    }

    /// Test-only: create I64 column from shape + vec.
    pub(crate) fn from_shape_vec_i64(shape: &[usize], data: Vec<i64>) -> Result<Self> {
        let expected_len: usize = shape.iter().product();
        if data.len() != expected_len {
            return Err(Error::LengthMismatch {
                data: "data".to_string(),
                expected: expected_len,
                got: data.len(),
            });
        }
        crate::storage::ColumnBuffer::from_vec(data).into_column(IxDyn(shape))
    }

    /// Test-only: create Categorical column from strings.
    pub(crate) fn from_categorical(dtype: Arc<CategoricalDtype>, strings: &[&str]) -> Result<Self> {
        let codes: Result<Vec<u8>> = strings.iter().map(|&s| dtype.encode(s)).collect();
        let codes = codes?;
        let len = codes.len();
        crate::storage::ColumnBuffer::from_vec(codes).into_categorical_column(IxDyn(&[len]), dtype)
    }

    /// Test-only: create Categorical column from codes.
    pub(crate) fn from_codes(codes: Vec<u8>, dtype: Arc<CategoricalDtype>) -> Result<Self> {
        dtype.check_codes(&codes)?;
        let len = codes.len();
        crate::storage::ColumnBuffer::from_vec(codes).into_categorical_column(IxDyn(&[len]), dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_clone_shares_arc() {
        let col = Column::from_vec_f64(vec![1.0, 2.0, 3.0]);
        let col2 = col.clone();
        // Both should point to the same data
        if let (Column::F64(a), Column::F64(b)) = (&col, &col2) {
            // ArrowBackedArray uses Arc internally, so clones share data
            assert_eq!(a.as_ptr(), b.as_ptr());
        } else {
            panic!("expected F64 columns");
        }
    }

    #[test]
    fn from_codes_invalid_code_errors() {
        use crate::categorical::CategoricalDtype;
        let dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
        let result = Column::from_codes(vec![0, 1, 5], dtype);
        assert!(result.is_err());
    }

    #[test]
    fn replicate_first_row_with_policy_mmap() {
        use crate::storage::MmapPolicy;

        let policy = MmapPolicy {
            threshold_bytes: 10,
            scratch_dir: None,
        };
        let col = Column::from_vec_f64(vec![1.0, 2.0, 3.0]);
        // replicate_first_row(5) on a 1D col with 3 elements picks the first row (1.0)
        // and replicates it 5 times → [1.0, 1.0, 1.0, 1.0, 1.0] = 40 bytes > 10 threshold
        let replicated = col.replicate_first_row_with_policy(5, Some(&policy));
        assert!(replicated.is_mmap());
        let view = replicated.as_f64_view().unwrap();
        assert_eq!(view.len(), 5);
        assert_eq!(view.as_slice().unwrap(), &[1.0, 1.0, 1.0, 1.0, 1.0]);
    }

    // -- get_cell tests --

    #[test]
    fn get_cell_2d_f64_returns_f64_array() {
        // 2 rows x 3 cols: [[1,2,3],[4,5,6]]
        let col = Column::from_shape_vec_f64(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("valid shape");
        let cell = col.get_cell(1).expect("index 1 in bounds");
        match cell {
            CellValue::F64Array(view) => {
                assert_eq!(view.shape(), &[3]);
                assert_eq!(view.as_slice().expect("contiguous"), &[4.0, 5.0, 6.0]);
            }
            other => panic!("expected F64Array, got {other:?}"),
        }
    }

    #[test]
    fn get_cell_2d_i64_returns_i64_array() {
        let col =
            Column::from_shape_vec_i64(&[2, 3], vec![10, 20, 30, 40, 50, 60]).expect("valid shape");
        let cell = col.get_cell(0).expect("index 0 in bounds");
        match cell {
            CellValue::I64Array(view) => {
                assert_eq!(view.shape(), &[3]);
                assert_eq!(view.as_slice().expect("contiguous"), &[10, 20, 30]);
            }
            other => panic!("expected I64Array, got {other:?}"),
        }
    }

    #[test]
    fn get_cell_1d_returns_scalar() {
        let col = Column::from_vec_f64(vec![1.0, 2.0, 3.0]);
        let cell = col.get_cell(1).expect("index 1 in bounds");
        match cell {
            CellValue::Scalar(Scalar::F64(v)) => assert_eq!(v, 2.0),
            other => panic!("expected Scalar(F64), got {other:?}"),
        }
    }

    #[test]
    fn get_cell_out_of_bounds_returns_none() {
        let col = Column::from_vec_f64(vec![1.0, 2.0]);
        assert!(col.get_cell(2).is_none());
        assert!(col.get_cell(100).is_none());
    }

    #[test]
    fn get_cell_3d_returns_correct_trailing_shape() {
        // 3 rows x 2 x 2: 12 elements total
        let data: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let col = Column::from_shape_vec_f64(&[3, 2, 2], data).expect("valid shape");
        let cell = col.get_cell(1).expect("index 1 in bounds");
        match cell {
            CellValue::F64Array(view) => {
                assert_eq!(view.shape(), &[2, 2]);
                // Row 1 = elements 4..8 → [[4,5],[6,7]]
                assert_eq!(view.as_slice().expect("contiguous"), &[4.0, 5.0, 6.0, 7.0]);
            }
            other => panic!("expected F64Array, got {other:?}"),
        }
    }

    // -- CellValue Display tests --

    #[test]
    fn cell_value_display_scalar_f64() {
        let cell = CellValue::Scalar(Scalar::F64(1.5));
        assert_eq!(cell.to_string(), "1.5");
    }

    #[test]
    fn cell_value_display_f64_array() {
        let col = Column::from_shape_vec_f64(&[1, 3], vec![1.0, 2.0, 3.0]).expect("valid shape");
        let cell = col.get_cell(0).expect("in bounds");
        assert_eq!(cell.to_string(), "f64[3]");
    }
}
