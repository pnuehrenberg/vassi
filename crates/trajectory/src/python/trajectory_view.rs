use columnar_store::ColumnKey;
use columnar_store::python::convert::{contiguous_vec, non_negative, row_range};
use ndarray::Ix1;
use py_backed_ndarray::read_array;
use pyo3::PyClassInitializer;
use pyo3::prelude::*;

use super::convert::{timestep_from_python, timestep_to_python};
use super::inner_view::InnerView;
use super::timestamped::{PySortedTimestampedView, PyTimestampedView};
use super::types::PyTimestampTransform;

// ---------------------------------------------------------------------------
// Helper — reach into the root PyTimestampedView from each depth
// ---------------------------------------------------------------------------

fn inner_from_traj<'py>(self_: &'py PyRef<'py, PyTrajectoryView>) -> &'py InnerView {
    // PyTrajectoryView -> PySortedTimestampedView -> PyTimestampedView
    let root: &PyRef<'_, PyTimestampedView> = self_.as_super().as_super();
    &root.inner
}

fn inner_from_complete<'py>(self_: &'py PyRef<'py, PyCompleteTrajectoryView>) -> &'py InnerView {
    // PyCompleteTrajectoryView -> PyTrajectoryView -> PySortedTimestampedView -> PyTimestampedView
    let root: &PyRef<'_, PyTimestampedView> = self_.as_super().as_super().as_super();
    &root.inner
}

fn inner_from_quantized<'py>(self_: &'py PyRef<'py, PyQuantizedTrajectoryView>) -> &'py InnerView {
    // PyQuantizedTrajectoryView -> PyCompleteTrajectoryView -> PyTrajectoryView ->
    //   PySortedTimestampedView -> PyTimestampedView
    let root: &PyRef<'_, PyTimestampedView> = self_.as_super().as_super().as_super().as_super();
    &root.inner
}

// ---------------------------------------------------------------------------
// Initializer chains
// ---------------------------------------------------------------------------

fn init_trajectory(inner: InnerView) -> PyClassInitializer<PyTrajectoryView> {
    PyClassInitializer::from(PyTimestampedView { inner })
        .add_subclass(PySortedTimestampedView)
        .add_subclass(PyTrajectoryView)
}

fn init_complete(inner: InnerView) -> PyClassInitializer<PyCompleteTrajectoryView> {
    init_trajectory(inner).add_subclass(PyCompleteTrajectoryView)
}

fn init_quantized(inner: InnerView) -> PyClassInitializer<PyQuantizedTrajectoryView> {
    init_complete(inner).add_subclass(PyQuantizedTrajectoryView)
}

// ---------------------------------------------------------------------------
// Public accessors for cross-crate use (non-#[pymethods])
// ---------------------------------------------------------------------------

impl PyTimestampedView {
    pub fn inner_ref(&self) -> &InnerView {
        &self.inner
    }

    pub fn new_from_inner(inner: InnerView) -> Self {
        Self { inner }
    }
}

pub fn new_quantized(py: Python<'_>, inner: InnerView) -> PyResult<Py<PyQuantizedTrajectoryView>> {
    Py::new(py, init_quantized(inner))
}

use super::timestamped::row_ref_to_instance;

// ---------------------------------------------------------------------------
// PyTrajectoryView
// ---------------------------------------------------------------------------

//  @pyi-doc:TrajectoryView:python/vassi/trajectory/trajectory/__init__.pyi
/// Time series of one individual, sorted by timestamp.
#[pyclass(name = "TrajectoryView", extends = PySortedTimestampedView, subclass)]
pub struct PyTrajectoryView;

#[pymethods]
impl PyTrajectoryView {
    //  @pyi-doc:TrajectoryView.is_complete:python/vassi/trajectory/trajectory/__init__.pyi
    /// Check whether the timestamps are evenly spaced and without gaps.
    fn is_complete(self_: PyRef<'_, Self>) -> PyResult<bool> {
        Ok(inner_from_traj(&self_).is_complete()?)
    }

    //  @pyi-doc:TrajectoryView.is_quantized:python/vassi/trajectory/trajectory/__init__.pyi
    /// Check whether the timestamps are consecutive whole numbers.
    fn is_quantized(self_: PyRef<'_, Self>) -> PyResult<bool> {
        Ok(inner_from_traj(&self_).is_quantized()?)
    }

    //  @pyi-doc:TrajectoryView.timestep:python/vassi/trajectory/trajectory/__init__.pyi
    /// Spacing of the effective timestamps, declared by the schema or inferred.
    #[getter]
    fn timestep(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ts = inner_from_traj(&self_).timestep()?;
        timestep_to_python(py, &ts)
    }

    //  @pyi-doc:TrajectoryView.interpolated_length:python/vassi/trajectory/trajectory/__init__.pyi
    /// Compute the number of rows after an interpolation to a timestep.
    #[pyo3(signature = (timestep = None))]
    fn interpolated_length(
        self_: PyRef<'_, Self>,
        timestep: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let ts = timestep.map(timestep_from_python).transpose()?;
        Ok(inner_from_traj(&self_).interpolated_length(ts)?)
    }

    //  @pyi-doc:TrajectoryView.instance:python/vassi/trajectory/trajectory/__init__.pyi
    /// Return the row at ``index`` as an ``Instance``.
    fn instance(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        index: i128,
    ) -> PyResult<Py<super::instance::PyInstance>> {
        let row_ref = inner_from_traj(&self_).instance(non_negative("index", index)?)?;
        row_ref_to_instance(py, row_ref)
    }

    fn __iter__(self_: PyRef<'_, Self>) -> PyResult<super::timestamped::PyViewIter> {
        let inner = inner_from_traj(&self_).clone();
        let len = inner.len();
        Ok(super::timestamped::PyViewIter::new(inner, len))
    }

    //  @pyi-doc:TrajectoryView.interpolate:python/vassi/trajectory/trajectory/__init__.pyi
    /// Fill gaps and resample to evenly spaced timestamps.
    #[pyo3(signature = (timestep = None))]
    fn interpolate(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        timestep: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyCompleteTrajectoryView>> {
        let ts = timestep.map(timestep_from_python).transpose()?;
        let new_inner = inner_from_traj(&self_).interpolate(ts)?;
        Py::new(py, init_complete(new_inner))
    }

    //  @pyi-doc:TrajectoryView.quantize:python/vassi/trajectory/trajectory/__init__.pyi
    /// Convert to a view with consecutive whole-number timestamps.
    fn quantize(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyQuantizedTrajectoryView>> {
        let new_inner = inner_from_traj(&self_).quantize()?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:TrajectoryView.sample:python/vassi/trajectory/trajectory/__init__.pyi
    /// Resample at arbitrary timestamps.
    fn sample(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        timestamps: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyTrajectoryView>> {
        let timestamps = read_array::<f64, Ix1>(timestamps, "timestamps")?;
        let vec = contiguous_vec(&timestamps)?;
        let new_inner = inner_from_traj(&self_).sample(&vec)?;
        Py::new(py, init_trajectory(new_inner))
    }

    //  @pyi-doc:TrajectoryView.slice_at:python/vassi/trajectory/trajectory/__init__.pyi
    /// Select the rows in a time window, with both ends included.
    fn slice_at(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        start: f64,
        stop: f64,
    ) -> PyResult<Py<PyTrajectoryView>> {
        let new_inner = inner_from_traj(&self_).slice_at_float(start, stop)?;
        Py::new(py, init_trajectory(new_inner))
    }

    //  @pyi-doc:TrajectoryView.slice:python/vassi/trajectory/trajectory/__init__.pyi
    /// Select the rows ``[start, stop)`` by position.
    fn slice(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        start: i128,
        stop: i128,
    ) -> PyResult<Py<PyTrajectoryView>> {
        let new_inner = inner_from_traj(&self_).slice(row_range(start, stop)?)?;
        Py::new(py, init_trajectory(new_inner))
    }

    //  @pyi-doc:TrajectoryView.slice_window:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from SortedTimestampedView.slice_window, returning a TrajectoryView.
    fn slice_window(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        start: f64,
        stop: f64,
    ) -> PyResult<Py<Self>> {
        let new_inner = inner_from_traj(&self_).slice_window(start, stop)?;
        Py::new(py, init_trajectory(new_inner))
    }

    //  @pyi-doc:TrajectoryView.map_timestamps:python/vassi/trajectory/trajectory/__init__.pyi
    /// Apply a timestamp transform.
    fn map_timestamps(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        transform: &PyTimestampTransform,
    ) -> PyResult<Py<PyTrajectoryView>> {
        let new_inner = inner_from_traj(&self_).map_timestamps(transform.inner)?;
        Py::new(py, init_trajectory(new_inner))
    }

    //  @pyi-doc:TrajectoryView.select_columns:python/vassi/trajectory/trajectory/__init__.pyi
    /// Keep only the named columns and the timestamp column.
    fn select_columns(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Py<Self>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let new_inner = inner_from_traj(&self_).select_columns(&col_keys)?;
        Py::new(py, init_trajectory(new_inner))
    }

    //  @pyi-doc:TrajectoryView.partition_by_sorted:python/vassi/trajectory/trajectory/__init__.pyi
    /// Partition a view whose rows are already grouped by ``keys``.
    #[allow(clippy::type_complexity)]
    fn partition_by_sorted(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Vec<Py<PyAny>>, Py<Self>)>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let groups = inner_from_traj(&self_).partition_by_sorted(&col_keys)?;
        let store_schema = inner_from_traj(&self_).schema().store_schema();
        super::timestamped::convert_partition_groups(
            py,
            groups,
            &col_keys,
            store_schema,
            |py, inner| Py::new(py, init_trajectory(inner)),
        )
    }

    //  @pyi-doc:TrajectoryView.partition_by:python/vassi/trajectory/trajectory/__init__.pyi
    /// Partition the view by the values of ``keys``.
    #[allow(clippy::type_complexity)]
    fn partition_by(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Vec<Py<PyAny>>, Py<PyTimestampedView>)>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let groups = inner_from_traj(&self_).partition_by(&col_keys)?;
        let store_schema = inner_from_traj(&self_).schema().store_schema();
        super::timestamped::convert_partition_groups(
            py,
            groups,
            &col_keys,
            store_schema,
            |py, inner| Py::new(py, PyTimestampedView::new_from_inner(inner)),
        )
    }

    fn __repr__(self_: PyRef<'_, Self>) -> String {
        let inner = inner_from_traj(&self_);
        format!(
            "TrajectoryView(len={}, keys={:?})",
            inner.len(),
            inner.keys()
        )
    }
}

// ---------------------------------------------------------------------------
// PyCompleteTrajectoryView
// ---------------------------------------------------------------------------

//  @pyi-doc:CompleteTrajectoryView:python/vassi/trajectory/trajectory/__init__.pyi
/// Time series of one individual at evenly spaced timestamps, without gaps.
#[pyclass(name = "CompleteTrajectoryView", extends = PyTrajectoryView, subclass)]
pub struct PyCompleteTrajectoryView;

#[pymethods]
impl PyCompleteTrajectoryView {
    //  @pyi-doc:CompleteTrajectoryView.grid_transform:python/vassi/trajectory/trajectory/__init__.pyi
    /// Build the transform that maps the timestamps to 0, 1, 2 and so on.
    fn grid_transform(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyTimestampTransform> {
        let _ = py;
        let gt = inner_from_complete(&self_).grid_transform()?;
        Ok(PyTimestampTransform { inner: gt })
    }

    //  @pyi-doc:CompleteTrajectoryView.map_timestamps_to_grid:python/vassi/trajectory/trajectory/__init__.pyi
    /// Map the timestamps to 0, 1, 2 and so on.
    fn map_timestamps_to_grid(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
    ) -> PyResult<Py<PyCompleteTrajectoryView>> {
        let new_inner = inner_from_complete(&self_).map_timestamps_to_grid()?;
        Py::new(py, init_complete(new_inner))
    }

    //  @pyi-doc:CompleteTrajectoryView.try_quantize:python/vassi/trajectory/trajectory/__init__.pyi
    /// Return the view as a quantized one if its timestamps already allow it.
    fn try_quantize(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
    ) -> PyResult<Py<PyQuantizedTrajectoryView>> {
        let new_inner = inner_from_complete(&self_).try_quantize()?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:CompleteTrajectoryView.slice:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.slice, returning a CompleteTrajectoryView.
    fn slice(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        start: i128,
        stop: i128,
    ) -> PyResult<Py<PyCompleteTrajectoryView>> {
        let new_inner = inner_from_complete(&self_).slice(row_range(start, stop)?)?;
        Py::new(py, init_complete(new_inner))
    }

    //  @pyi-doc:CompleteTrajectoryView.slice_at:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.slice_at, returning a CompleteTrajectoryView.
    fn slice_at(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        start: f64,
        stop: f64,
    ) -> PyResult<Py<PyCompleteTrajectoryView>> {
        let new_inner = inner_from_complete(&self_).slice_at_float(start, stop)?;
        Py::new(py, init_complete(new_inner))
    }

    //  @pyi-doc:CompleteTrajectoryView.slice_window:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from SortedTimestampedView.slice_window, returning a CompleteTrajectoryView.
    fn slice_window(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        start: f64,
        stop: f64,
    ) -> PyResult<Py<Self>> {
        let new_inner = inner_from_complete(&self_).slice_window(start, stop)?;
        Py::new(py, init_complete(new_inner))
    }

    //  @pyi-doc:CompleteTrajectoryView.map_timestamps:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.map_timestamps, returning a CompleteTrajectoryView.
    fn map_timestamps(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        transform: &PyTimestampTransform,
    ) -> PyResult<Py<PyCompleteTrajectoryView>> {
        let new_inner = inner_from_complete(&self_).map_timestamps(transform.inner)?;
        Py::new(py, init_complete(new_inner))
    }

    //  @pyi-doc:CompleteTrajectoryView.select_columns:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.select_columns, returning a CompleteTrajectoryView.
    fn select_columns(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Py<Self>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let new_inner = inner_from_complete(&self_).select_columns(&col_keys)?;
        Py::new(py, init_complete(new_inner))
    }

    //  @pyi-doc:CompleteTrajectoryView.partition_by_sorted:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.partition_by_sorted, returning a CompleteTrajectoryView.
    #[allow(clippy::type_complexity)]
    fn partition_by_sorted(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Vec<Py<PyAny>>, Py<Self>)>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let groups = inner_from_complete(&self_).partition_by_sorted(&col_keys)?;
        let store_schema = inner_from_complete(&self_).schema().store_schema();
        super::timestamped::convert_partition_groups(
            py,
            groups,
            &col_keys,
            store_schema,
            |py, inner| Py::new(py, init_complete(inner)),
        )
    }

    //  @pyi-doc:CompleteTrajectoryView.partition_by:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.partition_by, returning a TimestampedView.
    #[allow(clippy::type_complexity)]
    fn partition_by(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Vec<Py<PyAny>>, Py<PyTimestampedView>)>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let groups = inner_from_complete(&self_).partition_by(&col_keys)?;
        let store_schema = inner_from_complete(&self_).schema().store_schema();
        super::timestamped::convert_partition_groups(
            py,
            groups,
            &col_keys,
            store_schema,
            |py, inner| Py::new(py, PyTimestampedView::new_from_inner(inner)),
        )
    }

    fn __repr__(self_: PyRef<'_, Self>) -> String {
        let inner = inner_from_complete(&self_);
        format!(
            "CompleteTrajectoryView(len={}, keys={:?})",
            inner.len(),
            inner.keys()
        )
    }
}

// ---------------------------------------------------------------------------
// PyQuantizedTrajectoryView
// ---------------------------------------------------------------------------

//  @pyi-doc:QuantizedTrajectoryView:python/vassi/trajectory/trajectory/__init__.pyi
/// Time series of one individual at consecutive whole-number timestamps.
#[pyclass(name = "QuantizedTrajectoryView", extends = PyCompleteTrajectoryView)]
pub struct PyQuantizedTrajectoryView;

#[pymethods]
impl PyQuantizedTrajectoryView {
    //  @pyi-doc:QuantizedTrajectoryView.start_timestamp:python/vassi/trajectory/trajectory/__init__.pyi
    /// Lowest timestamp value in the view, or 0 if the view is empty.
    #[getter]
    fn start_timestamp(self_: PyRef<'_, Self>) -> PyResult<i64> {
        Ok(inner_from_quantized(&self_).start_timestamp()?)
    }

    //  @pyi-doc:QuantizedTrajectoryView.end_timestamp:python/vassi/trajectory/trajectory/__init__.pyi
    /// Highest timestamp value in the view, or 0 if the view is empty.
    #[getter]
    fn end_timestamp(self_: PyRef<'_, Self>) -> PyResult<i64> {
        Ok(inner_from_quantized(&self_).end_timestamp()?)
    }

    //  @pyi-doc:QuantizedTrajectoryView.at:python/vassi/trajectory/trajectory/__init__.pyi
    /// Return the row at a given timestamp.
    fn at(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        timestamp: i64,
    ) -> PyResult<Py<super::instance::PyInstance>> {
        let row_ref = inner_from_quantized(&self_).at(timestamp)?;
        row_ref_to_instance(py, row_ref)
    }

    //  @pyi-doc:QuantizedTrajectoryView.slice_at:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.slice_at, with integer bounds.
    fn slice_at(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        start: i64,
        stop: i64,
    ) -> PyResult<Py<PyQuantizedTrajectoryView>> {
        let new_inner = inner_from_quantized(&self_).slice_at_int(start, stop)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedTrajectoryView.slice:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.slice, returning a QuantizedTrajectoryView.
    fn slice(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        start: i128,
        stop: i128,
    ) -> PyResult<Py<PyQuantizedTrajectoryView>> {
        let new_inner = inner_from_quantized(&self_).slice(row_range(start, stop)?)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedTrajectoryView.slice_window:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from SortedTimestampedView.slice_window, returning a QuantizedTrajectoryView.
    fn slice_window(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        start: f64,
        stop: f64,
    ) -> PyResult<Py<Self>> {
        let new_inner = inner_from_quantized(&self_).slice_window(start, stop)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedTrajectoryView.map_timestamps:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.map_timestamps, returning a QuantizedTrajectoryView.
    fn map_timestamps(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        transform: &PyTimestampTransform,
    ) -> PyResult<Py<PyQuantizedTrajectoryView>> {
        let new_inner = inner_from_quantized(&self_).map_timestamps(transform.inner)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedTrajectoryView.select_columns:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.select_columns, returning a QuantizedTrajectoryView.
    fn select_columns(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Py<Self>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let new_inner = inner_from_quantized(&self_).select_columns(&col_keys)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedTrajectoryView.partition_by_sorted:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.partition_by_sorted, returning a QuantizedTrajectoryView.
    #[allow(clippy::type_complexity)]
    fn partition_by_sorted(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Vec<Py<PyAny>>, Py<Self>)>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let groups = inner_from_quantized(&self_).partition_by_sorted(&col_keys)?;
        let store_schema = inner_from_quantized(&self_).schema().store_schema();
        super::timestamped::convert_partition_groups(
            py,
            groups,
            &col_keys,
            store_schema,
            |py, inner| Py::new(py, init_quantized(inner)),
        )
    }

    //  @pyi-doc:QuantizedTrajectoryView.partition_by:python/vassi/trajectory/trajectory/__init__.pyi
    /// Inherited from TrajectoryView.partition_by, returning a TimestampedView.
    #[allow(clippy::type_complexity)]
    fn partition_by(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Vec<Py<PyAny>>, Py<PyTimestampedView>)>> {
        let col_keys: Vec<ColumnKey> = keys.iter().map(ColumnKey::new).collect();
        let groups = inner_from_quantized(&self_).partition_by(&col_keys)?;
        let store_schema = inner_from_quantized(&self_).schema().store_schema();
        super::timestamped::convert_partition_groups(
            py,
            groups,
            &col_keys,
            store_schema,
            |py, inner| Py::new(py, PyTimestampedView::new_from_inner(inner)),
        )
    }

    fn __repr__(self_: PyRef<'_, Self>) -> String {
        let inner = inner_from_quantized(&self_);
        format!(
            "QuantizedTrajectoryView(len={}, keys={:?})",
            inner.len(),
            inner.keys()
        )
    }
}
