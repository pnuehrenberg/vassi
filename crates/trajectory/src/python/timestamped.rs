use std::sync::Arc;

use pyo3::PyClassInitializer;
use pyo3::prelude::*;
use pyo3::types::PyList;

use columnar_store::python::collection::PyCollectionView;
use columnar_store::python::convert::{
    discrete_scalar_to_python, non_negative, non_negative_ranges, row_range,
};
use columnar_store::python::row::PyRow;
use columnar_store::python::schema::PySchema;
use columnar_store::python::store::PyDataStore;
use columnar_store::{CollectionView, ColumnKey};

use super::convert::{raw_timestamps_to_numpy, timestamps_to_numpy, timestep_from_python};
use super::inner_view::InnerView;
use super::schema::PyTrajectorySchema;
use super::types::PyTimestampTransform;

// ---------------------------------------------------------------------------
// Shared partition helper
// ---------------------------------------------------------------------------

/// Convert partition groups to Python, wrapping each InnerView via `wrap_fn`.
///
/// Shared by `partition_by` and `partition_by_sorted` on all view classes.
pub(crate) fn convert_partition_groups<T, F>(
    py: Python<'_>,
    groups: Vec<(Vec<columnar_store::DiscreteScalar>, InnerView)>,
    col_keys: &[ColumnKey],
    store_schema: &columnar_store::Schema,
    wrap_fn: F,
) -> PyResult<Vec<(Vec<Py<PyAny>>, T)>>
where
    F: Fn(Python<'_>, InnerView) -> PyResult<T>,
{
    groups
        .into_iter()
        .map(|(scalars, inner)| {
            let py_keys: Vec<Py<PyAny>> = scalars
                .iter()
                .zip(col_keys.iter())
                .map(|(scalar, key)| discrete_scalar_to_python(py, scalar, key, store_schema))
                .collect::<PyResult<_>>()?;
            let wrapped = wrap_fn(py, inner)?;
            Ok((py_keys, wrapped))
        })
        .collect()
}

use crate::schema::Schema;
use crate::timestamped::TimestampedView;

// ---------------------------------------------------------------------------
// PyTimestampedView — base class
// ---------------------------------------------------------------------------

//  @pyi-doc:TimestampedView:python/vassi/trajectory/view/__init__.pyi
/// View of a table with a timestamp column.
#[pyclass(name = "TimestampedView", subclass)]
pub struct PyTimestampedView {
    pub(crate) inner: InnerView,
}

#[pymethods]
impl PyTimestampedView {
    //  @pyi-doc:TimestampedView.__init__:python/vassi/trajectory/view/__init__.pyi
    /// Wrap a view with a schema that names its timestamp column.
    #[new]
    fn new(view: &PyCollectionView, schema: PyRef<'_, PyTrajectorySchema>) -> PyResult<Self> {
        let collection = view.inner_ref().clone();
        let traj_schema = Arc::clone(&schema.inner);
        let ts_view = TimestampedView::new(collection, traj_schema)?;
        Ok(Self {
            inner: InnerView::Unsorted(ts_view),
        })
    }

    //  @pyi-doc:TimestampedView.schema:python/vassi/trajectory/view/__init__.pyi
    /// Trajectory Schema of the view, with its columns, key columns and timestep.
    #[getter]
    fn schema(&self, py: Python<'_>) -> PyResult<Py<PyTrajectorySchema>> {
        let schema = self.inner.schema();
        let parent =
            PySchema::from_arc_with_metadata(schema.store_schema(), schema.to_store_metadata());
        Py::new(
            py,
            (
                PyTrajectorySchema {
                    inner: Arc::clone(schema),
                },
                parent,
            ),
        )
    }

    //  @pyi-doc:TimestampedView.timestamp_key:python/vassi/trajectory/view/__init__.pyi
    /// Name of the timestamp column.
    #[getter]
    fn timestamp_key(&self) -> String {
        self.inner.timestamp_key().as_str().to_owned()
    }

    //  @pyi-doc:TimestampedView.timestamp_transform:python/vassi/trajectory/view/__init__.pyi
    /// Active timestamp transform of the view, or ``None``.
    #[getter]
    fn timestamp_transform(&self) -> Option<PyTimestampTransform> {
        self.inner
            .timestamp_transform()
            .map(|t| PyTimestampTransform { inner: t })
    }

    //  @pyi-doc:TimestampedView.keys:python/vassi/trajectory/view/__init__.pyi
    /// Return the column names of the view.
    fn keys(&self) -> Vec<String> {
        self.inner.keys()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    //  @pyi-doc:TimestampedView.column:python/vassi/trajectory/view/__init__.pyi
    /// Return one column's values as a read-only numpy array.
    fn column<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        let col_key = ColumnKey::new(key);
        columnar_store::python::convert::column_slice_to_numpy(
            py,
            self.inner.as_collection(),
            &col_key,
        )
    }

    //  @pyi-doc:TimestampedView.timestamps:python/vassi/trajectory/view/__init__.pyi
    /// Return the timestamps after the active timestamp transform.
    fn timestamps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        timestamps_to_numpy(py, &self.inner)
    }

    //  @pyi-doc:TimestampedView.raw_timestamps:python/vassi/trajectory/view/__init__.pyi
    /// Return the stored timestamps, without the active timestamp transform.
    fn raw_timestamps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        raw_timestamps_to_numpy(py, &self.inner)
    }

    //  @pyi-doc:TimestampedView.as_collection:python/vassi/trajectory/view/__init__.pyi
    /// Return the ``CollectionView`` that this view wraps.
    fn as_collection(&self) -> PyCollectionView {
        PyCollectionView::from_inner(self.inner.as_collection().clone())
    }

    //  @pyi-doc:TimestampedView.is_sorted:python/vassi/trajectory/view/__init__.pyi
    /// Check whether the raw timestamps are in ascending order.
    fn is_sorted(&self) -> bool {
        self.inner.is_sorted()
    }

    //  @pyi-doc:TimestampedView.sort:python/vassi/trajectory/view/__init__.pyi
    /// Return the rows in timestamp order as a ``SortedTimestampedView``.
    fn sort(&self, py: Python<'_>) -> PyResult<Py<PySortedTimestampedView>> {
        let new_inner = self.inner.sort()?;
        Py::new(
            py,
            (
                PySortedTimestampedView,
                PyTimestampedView { inner: new_inner },
            ),
        )
    }

    //  @pyi-doc:TimestampedView.slice:python/vassi/trajectory/view/__init__.pyi
    /// Select the rows ``[start, stop)`` by position.
    fn slice(&self, start: i128, stop: i128) -> PyResult<Self> {
        let new_inner = self.inner.slice(row_range(start, stop)?)?;
        Ok(Self { inner: new_inner })
    }

    //  @pyi-doc:TimestampedView.select_indices:python/vassi/trajectory/view/__init__.pyi
    /// Select rows by a list of positions.
    fn select_indices(&self, indices: &Bound<'_, PyAny>) -> PyResult<Self> {
        let idx = py_backed_ndarray::extract_indices(indices, "indices")?;
        let new_inner = self.inner.select_indices(&idx)?;
        Ok(Self { inner: new_inner })
    }

    //  @pyi-doc:TimestampedView.select_mask:python/vassi/trajectory/view/__init__.pyi
    /// Select the rows where ``mask`` is ``True``.
    fn select_mask(&self, mask: &Bound<'_, PyAny>) -> PyResult<Self> {
        let m = py_backed_ndarray::extract_bool_mask(mask, "mask")?;
        let new_inner = self.inner.select_mask(&m)?;
        Ok(Self { inner: new_inner })
    }

    //  @pyi-doc:TimestampedView.select_ranges:python/vassi/trajectory/view/__init__.pyi
    /// Select several ranges of rows by position.
    fn select_ranges(&self, ranges: Vec<(i128, i128)>) -> PyResult<Self> {
        let new_inner = self
            .inner
            .select_ranges(&non_negative_ranges("ranges", ranges)?)?;
        Ok(Self { inner: new_inner })
    }

    //  @pyi-doc:TimestampedView.select_columns:python/vassi/trajectory/view/__init__.pyi
    /// Keep only the named columns and the timestamp column.
    fn select_columns(&self, keys: Vec<String>) -> PyResult<Self> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let new_inner = self.inner.select_columns(&col_keys)?;
        Ok(Self { inner: new_inner })
    }

    //  @pyi-doc:TimestampedView.partition_by:python/vassi/trajectory/view/__init__.pyi
    /// Partition the view by the values of ``keys``.
    fn partition_by(
        &self,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Vec<Py<PyAny>>, Self)>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let groups = self.inner.partition_by(&col_keys)?;
        let store_schema = self.inner.schema().store_schema();
        convert_partition_groups(py, groups, &col_keys, store_schema, |_py, inner| {
            Ok(Self { inner })
        })
    }

    //  @pyi-doc:TimestampedView.partition_by_sorted:python/vassi/trajectory/view/__init__.pyi
    /// Partition a view whose rows are already grouped by ``keys``.
    fn partition_by_sorted(
        &self,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Vec<Py<PyAny>>, Self)>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let groups = self.inner.partition_by_sorted(&col_keys)?;
        let store_schema = self.inner.schema().store_schema();
        convert_partition_groups(py, groups, &col_keys, store_schema, |_py, inner| {
            Ok(Self { inner })
        })
    }

    //  @pyi-doc:TimestampedView.concatenate:python/vassi/trajectory/view/__init__.pyi
    /// Join the rows of several views in a new DataStore, a table of columns.
    #[staticmethod]
    fn concatenate(views: &Bound<'_, PyList>) -> PyResult<PyDataStore> {
        let bound_views: Vec<Bound<'_, PyTimestampedView>> = views
            .iter()
            .map(|item| {
                item.cast::<PyTimestampedView>().cloned().map_err(|e| {
                    pyo3::exceptions::PyTypeError::new_err(format!(
                        "expected TimestampedView, got: {e}"
                    ))
                })
            })
            .collect::<PyResult<_>>()?;
        let borrows: Vec<PyRef<'_, PyTimestampedView>> =
            bound_views.iter().map(|b| b.borrow()).collect();
        let refs: Vec<&CollectionView> = borrows.iter().map(|b| b.inner.as_collection()).collect();
        let store = CollectionView::concatenate(&refs)?;
        let Some(first) = borrows.first() else {
            return Ok(PyDataStore::from_arc(&store));
        };
        let mut schema = Schema::clone(first.inner.schema());
        if borrows
            .iter()
            .any(|view| view.inner.schema().timestep != schema.timestep)
        {
            schema.timestep = None;
        }
        Ok(PyDataStore::from_arc(&schema.describe(store)))
    }

    //  @pyi-doc:TimestampedView.instance:python/vassi/trajectory/view/__init__.pyi
    /// Return the row at ``index`` as an ``Instance``.
    fn instance(&self, py: Python<'_>, index: i128) -> PyResult<Py<super::instance::PyInstance>> {
        let row_ref = self.inner.instance(non_negative("index", index)?)?;
        row_ref_to_instance(py, row_ref)
    }

    fn __iter__(&self) -> PyViewIter {
        PyViewIter::new(self.inner.clone(), self.inner.len())
    }

    //  @pyi-doc:TimestampedView.map_timestamps:python/vassi/trajectory/view/__init__.pyi
    /// Apply a timestamp transform.
    fn map_timestamps(&self, transform: &PyTimestampTransform) -> PyResult<Self> {
        let new_inner = self.inner.map_timestamps(transform.inner)?;
        Ok(Self { inner: new_inner })
    }

    //  @pyi-doc:TimestampedView.to_store:python/vassi/trajectory/view/__init__.pyi
    /// Return the rows of the view as a new DataStore, a table of columns.
    fn to_store(&self) -> PyResult<PyDataStore> {
        let store = self.inner.to_store()?;
        Ok(PyDataStore::from_arc(&store))
    }

    fn __repr__(&self) -> String {
        format!(
            "TimestampedView(len={}, keys={:?})",
            self.inner.len(),
            self.inner.keys()
        )
    }
}

// ---------------------------------------------------------------------------
// Shared helper — RowRef → Py<PyInstance>
// ---------------------------------------------------------------------------

pub(crate) fn row_ref_to_instance(
    py: Python<'_>,
    row_ref: columnar_store::RowRef<'_>,
) -> PyResult<Py<super::instance::PyInstance>> {
    let owned = row_ref.to_owned_row();
    let py_row = PyRow::from_row(owned);
    Py::new(py, (super::instance::PyInstance, py_row))
}

// ---------------------------------------------------------------------------
// PyViewIter — shared iterator for all view types
// ---------------------------------------------------------------------------

#[pyclass]
pub struct PyViewIter {
    inner: InnerView,
    index: usize,
    len: usize,
}

impl PyViewIter {
    pub(crate) fn new(inner: InnerView, len: usize) -> Self {
        Self {
            inner,
            index: 0,
            len,
        }
    }
}

#[pymethods]
impl PyViewIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<super::instance::PyInstance>>> {
        if self.index >= self.len {
            return Ok(None);
        }
        let row_ref = self.inner.instance(self.index)?;
        let result = row_ref_to_instance(py, row_ref)?;
        self.index += 1;
        Ok(Some(result))
    }
}

// ---------------------------------------------------------------------------
// PySortedTimestampedView — extends PyTimestampedView
// ---------------------------------------------------------------------------

//  @pyi-doc:SortedTimestampedView:python/vassi/trajectory/view/__init__.pyi
/// Timestamped view with its rows in ascending order of the timestamps.
#[pyclass(name = "SortedTimestampedView", extends = PyTimestampedView, subclass)]
pub struct PySortedTimestampedView;

#[pymethods]
impl PySortedTimestampedView {
    //  @pyi-doc:SortedTimestampedView.time_range:python/vassi/trajectory/view/__init__.pyi
    /// Find the positions of the rows in a time window, with both ends included.
    fn time_range(self_: PyRef<'_, Self>, start: f64, stop: f64) -> PyResult<(usize, usize)> {
        let root = self_.as_ref();
        let range = root.inner.time_range(start, stop)?;
        Ok((range.start, range.end))
    }

    //  @pyi-doc:SortedTimestampedView.slice_window:python/vassi/trajectory/view/__init__.pyi
    /// Select the rows in a time window, with both ends included.
    fn slice_window(self_: PyRef<'_, Self>, start: f64, stop: f64) -> PyResult<Py<Self>> {
        let root = self_.as_ref();
        let new_inner = root.inner.slice_window(start, stop)?;
        let py = self_.py();
        Py::new(py, (Self, PyTimestampedView { inner: new_inner }))
    }

    //  @pyi-doc:SortedTimestampedView.as_trajectory:python/vassi/trajectory/view/__init__.pyi
    /// Return the rows as a ``TrajectoryView``.
    #[pyo3(signature = (timestep = None))]
    fn as_trajectory(
        self_: PyRef<'_, Self>,
        timestep: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<super::trajectory_view::PyTrajectoryView>> {
        let root = self_.as_ref();
        let ts = timestep.map(timestep_from_python).transpose()?;
        let new_inner = root.inner.as_trajectory(ts)?;
        let py = self_.py();
        let init = PyClassInitializer::from(PyTimestampedView { inner: new_inner })
            .add_subclass(PySortedTimestampedView)
            .add_subclass(super::trajectory_view::PyTrajectoryView);
        Py::new(py, init)
    }

    //  @pyi-doc:SortedTimestampedView.slice:python/vassi/trajectory/view/__init__.pyi
    /// Select the rows ``[start, stop)`` by position.
    fn slice(self_: PyRef<'_, Self>, start: i128, stop: i128) -> PyResult<Py<Self>> {
        let root = self_.as_ref();
        let new_inner = root.inner.slice(row_range(start, stop)?)?;
        let py = self_.py();
        Py::new(py, (Self, PyTimestampedView { inner: new_inner }))
    }

    //  @pyi-doc:SortedTimestampedView.select_indices:python/vassi/trajectory/view/__init__.pyi
    /// Select rows by a list of positions.
    fn select_indices(
        self_: PyRef<'_, Self>,
        indices: &Bound<'_, PyAny>,
    ) -> PyResult<PyTimestampedView> {
        let root = self_.as_ref();
        let idx = py_backed_ndarray::extract_indices(indices, "indices")?;
        let new_inner = root.inner.select_indices(&idx)?;
        Ok(PyTimestampedView { inner: new_inner })
    }

    //  @pyi-doc:SortedTimestampedView.select_columns:python/vassi/trajectory/view/__init__.pyi
    /// Keep only the named columns and the timestamp column.
    fn select_columns(self_: PyRef<'_, Self>, keys: Vec<String>) -> PyResult<Py<Self>> {
        let root = self_.as_ref();
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let new_inner = root.inner.select_columns(&col_keys)?;
        let py = self_.py();
        Py::new(py, (Self, PyTimestampedView { inner: new_inner }))
    }

    //  @pyi-doc:SortedTimestampedView.partition_by_sorted:python/vassi/trajectory/view/__init__.pyi
    /// Partition a view whose rows are already grouped by ``keys``.
    #[allow(clippy::type_complexity)]
    fn partition_by_sorted(
        self_: PyRef<'_, Self>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Vec<Py<PyAny>>, Py<Self>)>> {
        let root = self_.as_ref();
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let groups = root.inner.partition_by_sorted(&col_keys)?;
        let store_schema = root.inner.schema().store_schema();
        let py = self_.py();
        convert_partition_groups(py, groups, &col_keys, store_schema, |py, inner| {
            Py::new(py, (Self, PyTimestampedView { inner }))
        })
    }

    //  @pyi-doc:SortedTimestampedView.map_timestamps:python/vassi/trajectory/view/__init__.pyi
    /// Apply a timestamp transform.
    fn map_timestamps(
        self_: PyRef<'_, Self>,
        transform: &PyTimestampTransform,
    ) -> PyResult<Py<Self>> {
        let root = self_.as_ref();
        let new_inner = root.inner.map_timestamps(transform.inner)?;
        let py = self_.py();
        Py::new(py, (Self, PyTimestampedView { inner: new_inner }))
    }

    fn __repr__(self_: PyRef<'_, Self>) -> String {
        let root = self_.as_ref();
        format!(
            "SortedTimestampedView(len={}, keys={:?})",
            root.inner.len(),
            root.inner.keys()
        )
    }
}
