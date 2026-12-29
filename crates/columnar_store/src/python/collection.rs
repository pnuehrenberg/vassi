//  @pyi-doc:__module__:python/vassi/columnar_store/view/__init__.pyi

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::types::ColumnKey;
use crate::view::CollectionView;

use super::convert::{
    column_slice_to_numpy, discrete_scalar_to_python, non_negative, non_negative_ranges, row_range,
};
use super::row::PyRow;
use super::schema::PySchema;
use super::store::PyDataStore;

// ---------------------------------------------------------------------------
// Iterator helper
// ---------------------------------------------------------------------------

#[pyclass]
pub struct PyCollectionViewIter {
    rows: Vec<crate::row::Row>,
    index: usize,
}

#[pymethods]
impl PyCollectionViewIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<PyRow> {
        if slf.index >= slf.rows.len() {
            return None;
        }
        let row = slf.rows[slf.index].clone();
        slf.index += 1;
        Some(PyRow { inner: row })
    }
}

// ---------------------------------------------------------------------------
// CollectionView wrapper
// ---------------------------------------------------------------------------

//  @pyi-doc:CollectionView:python/vassi/columnar_store/view/__init__.pyi
/// Immutable view of selected rows of a ``DataStore``.
#[pyclass(name = "CollectionView")]
pub struct PyCollectionView {
    pub(crate) inner: CollectionView,
}

/// Convert a Selector (in view-logical space) to Python range tuples.
fn selector_to_range_tuples(sel: &crate::Selector, view_len: usize) -> Vec<(usize, usize)> {
    use crate::selector::SelectorRepr;
    match &sel.repr {
        SelectorRepr::All => vec![(0, view_len)],
        SelectorRepr::Range(r) => vec![(r.start, r.end)],
        SelectorRepr::Ranges(ranges) => ranges.iter().map(|r| (r.start, r.end)).collect(),
        SelectorRepr::Indices(indices) => indices.iter().map(|&i| (i, i + 1)).collect(),
    }
}

impl PyCollectionView {
    pub(crate) fn new(store: Arc<crate::store::DataStore>) -> Self {
        Self {
            inner: CollectionView::new(store),
        }
    }

    fn wrap(view: CollectionView) -> Self {
        Self { inner: view }
    }

    /// The Rust view, for other crates.
    pub fn inner_ref(&self) -> &CollectionView {
        &self.inner
    }

    /// Construct from an existing `CollectionView`, for other crates.
    pub fn from_inner(view: CollectionView) -> Self {
        Self { inner: view }
    }
}

#[pymethods]
impl PyCollectionView {
    //  @pyi-doc:CollectionView.__init__:python/vassi/columnar_store/view/__init__.pyi
    /// Create a view of all rows of a store.
    #[new]
    fn py_new(store: &PyDataStore) -> Self {
        Self::new(Arc::clone(&store.inner))
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "CollectionView(len={}, keys={:?})",
            self.inner.len(),
            self.keys()
        )
    }

    //  @pyi-doc:CollectionView.schema:python/vassi/columnar_store/view/__init__.pyi
    /// Schema of the ``DataStore`` that the view refers to, without its extra metadata.
    #[getter]
    fn schema(&self) -> PySchema {
        PySchema::from_arc(self.inner.store().schema_arc())
    }

    //  @pyi-doc:CollectionView.keys:python/vassi/columnar_store/view/__init__.pyi
    /// Return the sorted names of all columns with data.
    fn keys(&self) -> Vec<String> {
        self.inner
            .keys()
            .into_iter()
            .map(|k| k.as_str().to_owned())
            .collect()
    }

    //  @pyi-doc:CollectionView.column:python/vassi/columnar_store/view/__init__.pyi
    /// Return the values of one column as a read-only numpy array.
    fn column<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        let col_key = ColumnKey::new(key);
        column_slice_to_numpy(py, &self.inner, &col_key)
    }

    //  @pyi-doc:CollectionView.slice:python/vassi/columnar_store/view/__init__.pyi
    /// Return a view of the rows from ``start`` to ``stop``.
    fn slice(&self, start: i128, stop: i128) -> PyResult<Self> {
        Ok(Self::wrap(self.inner.slice(row_range(start, stop)?)?))
    }

    //  @pyi-doc:CollectionView.select_indices:python/vassi/columnar_store/view/__init__.pyi
    /// Return a view of the rows at the given indices, in the given order.
    fn select_indices(&self, indices: &Bound<'_, PyAny>) -> PyResult<Self> {
        let idx = py_backed_ndarray::extract_indices(indices, "indices")?;
        let view = self.inner.select_indices(&idx).map_err(PyErr::from)?;
        Ok(Self::wrap(view))
    }

    //  @pyi-doc:CollectionView.select_mask:python/vassi/columnar_store/view/__init__.pyi
    /// Return a view of the rows where ``mask`` is ``True``.
    fn select_mask(&self, mask: &Bound<'_, PyAny>) -> PyResult<Self> {
        let m = py_backed_ndarray::extract_bool_mask(mask, "mask")?;
        let view = self.inner.select_mask(&m).map_err(PyErr::from)?;
        Ok(Self::wrap(view))
    }

    //  @pyi-doc:CollectionView.select_ranges:python/vassi/columnar_store/view/__init__.pyi
    /// Return a view of several ranges of rows, one after the other.
    fn select_ranges(&self, ranges: Vec<(i128, i128)>) -> PyResult<Self> {
        let ranges = non_negative_ranges("ranges", ranges)?;
        Ok(Self::wrap(self.inner.select_ranges(&ranges)?))
    }

    //  @pyi-doc:CollectionView.select_composed:python/vassi/columnar_store/view/__init__.pyi
    /// Return one view of the rows of several inner views.
    fn select_composed(&self, inner_views: Vec<Vec<(i128, i128)>>) -> PyResult<Self> {
        let selectors = inner_views
            .into_iter()
            .map(|ranges| {
                let ranges = non_negative_ranges("inner_views", ranges)?;
                Ok(crate::Selector::ranges(ranges, self.inner.len())?)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let refs: Vec<&crate::Selector> = selectors.iter().collect();
        let view = self.inner.select_composed(&refs).map_err(PyErr::from)?;
        Ok(Self::wrap(view))
    }

    //  @pyi-doc:CollectionView.relative_selector:python/vassi/columnar_store/view/__init__.pyi
    /// Return the positions of the rows of ``inner`` in this view.
    fn relative_selector(&self, inner: &PyCollectionView) -> PyResult<Vec<(usize, usize)>> {
        let sel = self
            .inner
            .relative_selector(&inner.inner)
            .map_err(PyErr::from)?;
        Ok(selector_to_range_tuples(&sel, self.inner.len()))
    }

    //  @pyi-doc:CollectionView.select_columns:python/vassi/columnar_store/view/__init__.pyi
    /// Return a view with only the given columns.
    fn select_columns(&self, keys: Vec<String>) -> PyResult<Self> {
        let col_keys: Vec<ColumnKey> = keys.into_iter().map(ColumnKey::new).collect();
        Ok(Self::wrap(self.inner.select_columns(&col_keys)?))
    }

    //  @pyi-doc:CollectionView.row:python/vassi/columnar_store/view/__init__.pyi
    /// Return a ``Row`` with the values at ``index``.
    fn row(&self, index: i128) -> PyResult<PyRow> {
        let row_ref = self.inner.row(non_negative("index", index)?)?;
        Ok(PyRow {
            inner: row_ref.to_owned_row(),
        })
    }

    //  @pyi-doc:CollectionView.to_store:python/vassi/columnar_store/view/__init__.pyi
    /// Return a ``DataStore`` with only the rows of this view.
    fn to_store(&self) -> PyResult<PyDataStore> {
        let store = self.inner.to_store().map_err(PyErr::from)?;
        Ok(PyDataStore { inner: store })
    }

    //  @pyi-doc:CollectionView.concatenate:python/vassi/columnar_store/view/__init__.pyi
    /// Concatenate the rows of several views into a new ``DataStore``.
    #[staticmethod]
    fn concatenate(views: &Bound<'_, PyList>) -> PyResult<PyDataStore> {
        let bound_views: Vec<Bound<'_, PyCollectionView>> = views
            .iter()
            .map(|item| {
                item.cast::<PyCollectionView>()
                    .cloned()
                    .map_err(PyErr::from)
            })
            .collect::<PyResult<_>>()?;
        let borrows: Vec<PyRef<'_, PyCollectionView>> =
            bound_views.iter().map(|b| b.borrow()).collect();
        let refs: Vec<&CollectionView> = borrows.iter().map(|b| &b.inner).collect();
        let store = CollectionView::concatenate(&refs).map_err(PyErr::from)?;
        Ok(PyDataStore { inner: store })
    }

    //  @pyi-doc:CollectionView.partition_by:python/vassi/columnar_store/view/__init__.pyi
    /// Split the view into one view per group of rows with the same key values.
    fn partition_by<'py>(
        &self,
        py: Python<'py>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Vec<Py<PyAny>>, PyCollectionView)>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let groups = self.inner.partition_by(&col_keys).map_err(PyErr::from)?;
        convert_groups(py, groups, &col_keys, self.inner.schema())
    }

    //  @pyi-doc:CollectionView.partition_by_sorted:python/vassi/columnar_store/view/__init__.pyi
    /// Split a view with sorted rows into one view per group.
    fn partition_by_sorted<'py>(
        &self,
        py: Python<'py>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Vec<Py<PyAny>>, PyCollectionView)>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let groups = self
            .inner
            .partition_by_sorted(&col_keys)
            .map_err(PyErr::from)?;
        convert_groups(py, groups, &col_keys, self.inner.schema())
    }

    fn __iter__(&self) -> PyCollectionViewIter {
        let rows: Vec<crate::row::Row> = self.inner.rows().map(|r| r.to_owned_row()).collect();
        PyCollectionViewIter { rows, index: 0 }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn convert_groups(
    py: Python<'_>,
    groups: Vec<(Vec<crate::types::DiscreteScalar>, CollectionView)>,
    col_keys: &[ColumnKey],
    schema: &crate::schema::Schema,
) -> PyResult<Vec<(Vec<Py<PyAny>>, PyCollectionView)>> {
    groups
        .into_iter()
        .map(|(scalars, view)| {
            let py_keys: Vec<Py<PyAny>> = scalars
                .iter()
                .zip(col_keys.iter())
                .map(|(scalar, key)| discrete_scalar_to_python(py, scalar, key, schema))
                .collect::<PyResult<_>>()?;
            Ok((py_keys, PyCollectionView::wrap(view)))
        })
        .collect()
}
