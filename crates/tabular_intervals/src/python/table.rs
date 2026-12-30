use std::io::Write;
use std::path::{Path, PathBuf};

use ndarray::Ix1;
use numpy::PyArrayDyn;
use py_backed_ndarray::{describe_array_like, read_array};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use columnar_store::python::collection::PyCollectionView;
use columnar_store::python::convert::{
    contiguous_vec, discrete_scalar_to_python, non_negative_ranges, read_options, row_range,
};
use columnar_store::python::schema::PySchema;
use columnar_store::storage::replace_file;
use columnar_store::{ColumnKey, cannot_read, cannot_write};

use super::convert::{
    background_filter_from_python, column_defaults_from_python, float_bounds_from_python,
    group_by_from_python, integer_bounds_from_python, merge_condition_from_python,
    priority_order_from_python,
};
use super::inner_table::InnerTable;

use crate::error::Error;
use crate::io::csv::{CsvParseOutput, from_csv_impl};
use crate::table::IntervalTable;
use crate::types::{Float, Integer, IntervalBound};

// ---------------------------------------------------------------------------
// CSV hint warnings
// ---------------------------------------------------------------------------

/// Emit Python warnings for CSV parsing.
///
/// Emits warnings from the parse output (type suggestions), plus
/// float-is-int detection on the loaded table (if any).
///
/// `is_float_table`: true for IntervalTable (Float), false for QuantizedIntervalTable.
fn emit_csv_warnings<S: IntervalBound>(
    py: Python<'_>,
    output: &CsvParseOutput<S>,
    is_float_table: bool,
) -> PyResult<()> {
    let mut all_msgs: Vec<String> = Vec::new();

    // Float-is-int detection (only on success, when we have a table to inspect)
    if let Ok(table) = &output.result {
        let view = table.view();
        let schema = view.store().schema();
        let mut whole_bounds = 0;
        for key in schema.keys.iter() {
            if schema.dtype_for(key).ok() != Some(&columnar_store::DType::F64) {
                continue;
            }
            let col = match view.store().column(key) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let vals = match col.as_f64_view() {
                Ok(v) => v,
                Err(_) => continue,
            };
            if vals.is_empty() || !vals.iter().all(|v| v.fract() == 0.0) {
                continue;
            }
            let name = key.as_str();
            if is_float_table && (name == "start" || name == "stop") {
                whole_bounds += 1;
            } else {
                all_msgs.push(format!(
                    "column '{name}': all values are integers (hint: use int for integer columns)"
                ));
            }
        }
        if whole_bounds == 2 {
            all_msgs.push(
                "start/stop contain only integers \
                 (hint: use QuantizedIntervalTable for integer intervals)"
                    .to_string(),
            );
        }
    }

    // Parse-time warnings (type suggestions, emitted even on error)
    all_msgs.extend(output.warnings.iter().cloned());

    if all_msgs.is_empty() {
        return Ok(());
    }

    let warnings_mod = py.import("warnings")?;

    // Suppress source line in warning output
    py.run(
        c"
import warnings as _w
_w._orig_fmt = _w.formatwarning
def _no_source(msg, cat, fn, ln, line=None):
    return f'{fn}:{ln}: {cat.__name__}: {msg}\\n'
_w.formatwarning = _no_source
",
        None,
        None,
    )?;

    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("stacklevel", 2i32)?;

    for msg in &all_msgs {
        warnings_mod.call_method("warn", (msg,), Some(&kwargs))?;
    }

    py.run(
        c"
import warnings as _w
_w.formatwarning = _w._orig_fmt
del _w._orig_fmt
",
        None,
        None,
    )?;
    Ok(())
}

/// Read a table from the CSV file at `path`. `is_float_table` is as in
/// [`emit_csv_warnings`].
fn read_csv<S: IntervalBound>(
    py: Python<'_>,
    path: &Path,
    schema: &PySchema,
    is_float_table: bool,
) -> PyResult<IntervalTable<S>> {
    let content = std::fs::read(path).map_err(|err| Error::Io(cannot_read(path, err)))?;
    let output = from_csv_impl::<S, _>(content.as_slice(), schema.inner_arc());
    emit_csv_warnings(py, &output, is_float_table)?;
    output.result.map_err(|err| match err {
        Error::CsvHeader { .. }
        | Error::CsvMalformed(_)
        | Error::CsvParseErrors(_)
        | Error::InvalidDuration { .. }
        | Error::NaNValue { .. } => PyValueError::new_err(cannot_read(path, err)),
        other => other.into(),
    })
}

// ---------------------------------------------------------------------------
// Base class
// ---------------------------------------------------------------------------

//  @pyi-doc:IntervalTableBase:python/vassi/tabular_intervals/__init__.pyi
/// Base class of the interval tables, which have one interval per row.
#[pyclass(name = "IntervalTableBase", subclass)]
pub struct PyIntervalTableBase {
    pub(crate) inner: InnerTable,
}

impl PyIntervalTableBase {
    pub fn inner_ref(&self) -> &InnerTable {
        &self.inner
    }
}

#[pymethods]
impl PyIntervalTableBase {
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    //  @pyi-doc:IntervalTableBase.is_empty:python/vassi/tabular_intervals/__init__.pyi
    /// Return ``True`` if the table does not contain any intervals.
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    //  @pyi-doc:IntervalTableBase.columns:python/vassi/tabular_intervals/__init__.pyi
    /// List of column names, with ``start`` and ``stop`` first.
    #[getter]
    fn columns(&self) -> Vec<String> {
        let schema = self.inner.view().schema();
        let mut keys = Vec::with_capacity(schema.keys.len());
        let start = ColumnKey::new("start");
        let stop = ColumnKey::new("stop");
        if schema.keys.contains(&start) {
            keys.push("start".to_owned());
        }
        if schema.keys.contains(&stop) {
            keys.push("stop".to_owned());
        }
        for key in &schema.keys {
            if key.as_str() != "start" && key.as_str() != "stop" {
                keys.push(key.as_str().to_owned());
            }
        }
        keys
    }

    //  @pyi-doc:IntervalTableBase.dtype_for:python/vassi/tabular_intervals/__init__.pyi
    /// Return the element type of a column.
    fn dtype_for<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        let dtype = self.inner.dtype_for(&ColumnKey::new(key))?;
        columnar_store::python::convert::dtype_to_python(py, dtype)
    }

    //  @pyi-doc:IntervalTableBase.start:python/vassi/tabular_intervals/__init__.pyi
    /// Start boundaries as a numpy array.
    #[getter]
    fn start<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let key = ColumnKey::new("start");
        columnar_store::python::convert::column_slice_to_numpy(py, self.inner.view(), &key)
    }

    //  @pyi-doc:IntervalTableBase.stop:python/vassi/tabular_intervals/__init__.pyi
    /// Stop boundaries as a numpy array.
    #[getter]
    fn stop<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let key = ColumnKey::new("stop");
        columnar_store::python::convert::column_slice_to_numpy(py, self.inner.view(), &key)
    }

    //  @pyi-doc:IntervalTableBase.column:python/vassi/tabular_intervals/__init__.pyi
    /// Return a metadata or boundary column as a numpy array.
    fn column<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        let col_key = ColumnKey::new(key);
        self.inner.dtype_for(&col_key)?;
        columnar_store::python::convert::column_slice_to_numpy(py, self.inner.view(), &col_key)
    }

    //  @pyi-doc:IntervalTableBase.as_view:python/vassi/tabular_intervals/__init__.pyi
    /// Return the table as a ``CollectionView``.
    fn as_view(&self) -> PyCollectionView {
        PyCollectionView::from_inner(self.inner.view().clone())
    }

    //  @pyi-doc:IntervalTableBase.check:python/vassi/tabular_intervals/__init__.pyi
    /// Check that intervals do not overlap.
    #[pyo3(signature = (group_by = None))]
    fn check(&self, group_by: Option<Vec<String>>) -> PyResult<()> {
        let keys = group_by_from_python(group_by);
        self.inner.check(&keys)?;
        Ok(())
    }

    //  @pyi-doc:IntervalTableBase.check_sorted:python/vassi/tabular_intervals/__init__.pyi
    /// Check that the intervals of a sorted table do not overlap.
    #[pyo3(signature = (group_by = None))]
    fn check_sorted(&self, group_by: Option<Vec<String>>) -> PyResult<()> {
        let keys = group_by_from_python(group_by);
        self.inner.check_sorted(&keys)?;
        Ok(())
    }

    //  @pyi-doc:IntervalTableBase.to_file:python/vassi/tabular_intervals/__init__.pyi
    /// Write the table to an Arrow IPC file.
    fn to_file(&self, path: PathBuf) -> PyResult<()> {
        self.inner.to_file(&path)?;
        Ok(())
    }

    //  @pyi-doc:IntervalTableBase.to_csv:python/vassi/tabular_intervals/__init__.pyi
    /// Write the table to a CSV file with a header row.
    fn to_csv(&self, path: PathBuf) -> PyResult<()> {
        // A table that CSV cannot represent leaves an existing file untouched.
        let mut content = Vec::new();
        self.inner.to_csv(&mut content)?;
        replace_file(&path, None, |mut file| Ok(file.write_all(&content)?))
            .map_err(|err| Error::Io(cannot_write(&path, err)))?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        super::repr::text_repr(&self.inner)
    }

    fn _repr_html_(&self) -> String {
        super::repr::html_repr(&self.inner)
    }
}

// ---------------------------------------------------------------------------
// Initializer helpers
// ---------------------------------------------------------------------------

fn init_interval_table(inner: InnerTable) -> (PyIntervalTable, PyIntervalTableBase) {
    (PyIntervalTable, PyIntervalTableBase { inner })
}

fn init_quantized(inner: InnerTable) -> (PyQuantizedIntervalTable, PyIntervalTableBase) {
    (PyQuantizedIntervalTable, PyIntervalTableBase { inner })
}

/// Create a `PyQuantizedIntervalTable` Python object from a Rust `IntervalTable<Integer>`.
pub fn new_quantized_from_integer(
    py: Python<'_>,
    table: IntervalTable<Integer>,
) -> PyResult<Py<PyQuantizedIntervalTable>> {
    Py::new(py, init_quantized(InnerTable::Integer(table)))
}

// ---------------------------------------------------------------------------
// numpy → Column helper
// ---------------------------------------------------------------------------

/// Convert a numpy array (or a pre-built `Column` object) to a `Column`.
///
/// The column gets a copy of the array and the element type of the array.
fn numpy_array_to_column(data: &Bound<'_, PyAny>, name: &str) -> PyResult<columnar_store::Column> {
    use columnar_store::DType;
    use columnar_store::python::convert::numpy_to_column;

    // Try Column object first
    if let Ok(py_col) = data.cast::<columnar_store::python::column::PyColumn>() {
        return Ok(py_col.borrow().inner_clone());
    }
    let dtype = if data.cast::<PyArrayDyn<f64>>().is_ok() {
        DType::F64
    } else if data.cast::<PyArrayDyn<i64>>().is_ok() {
        DType::I64
    } else {
        // Codes of dtype uint8 need the labels of their categories, which only a
        // `Column` has.
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "data for column '{name}' must be an array of dtype {} or {}, or a \
             Column object, got {}; categorical (uint8) data must be passed as a Column \
             object with explicit labels",
            DType::F64.name(),
            DType::I64.name(),
            describe_array_like(data)
        )));
    };
    // `numpy_to_column` uses the memory of its array and makes the array read-only.
    let copy = data.call_method0("copy")?;
    numpy_to_column(&copy, &dtype, name)
}

// ---------------------------------------------------------------------------
// Shared self-returning method helpers
// ---------------------------------------------------------------------------

fn sort_impl(base: &PyIntervalTableBase, group_by: Option<Vec<String>>) -> PyResult<InnerTable> {
    let keys = group_by_from_python(group_by);
    Ok(base.inner.sort(&keys)?)
}

fn with_sorted_start_impl(base: &PyIntervalTableBase) -> PyResult<InnerTable> {
    Ok(base.inner.with_sorted_start()?)
}

fn with_column_impl(
    base: &PyIntervalTableBase,
    name: &str,
    data: &Bound<'_, PyAny>,
) -> PyResult<InnerTable> {
    let col = numpy_array_to_column(data, name)?;
    Ok(base.inner.with_column(name, col)?)
}

fn merge_impl(
    base: &PyIntervalTableBase,
    group_by: Option<Vec<String>>,
    condition: Option<Vec<String>>,
) -> PyResult<InnerTable> {
    let keys = group_by_from_python(group_by);
    let cond = merge_condition_from_python(condition);
    Ok(base.inner.merge(&keys, cond)?)
}

fn select_mask_impl(base: &PyIntervalTableBase, mask: &Bound<'_, PyAny>) -> PyResult<InnerTable> {
    let m = py_backed_ndarray::extract_bool_mask(mask, "mask")?;
    Ok(base.inner.select_mask(&m)?)
}

fn select_indices_impl(
    base: &PyIntervalTableBase,
    indices: &Bound<'_, PyAny>,
) -> PyResult<InnerTable> {
    let idx = py_backed_ndarray::extract_indices(indices, "indices")?;
    Ok(base.inner.select_indices(&idx)?)
}

fn select_metadata_columns_impl(
    base: &PyIntervalTableBase,
    keys: Vec<String>,
) -> PyResult<InnerTable> {
    let key_refs: Vec<&str> = keys.iter().map(|s| s.as_str()).collect();
    Ok(base.inner.select_metadata_columns(&key_refs)?)
}

fn slice_impl(base: &PyIntervalTableBase, start: i128, stop: i128) -> PyResult<InnerTable> {
    Ok(base.inner.slice(row_range(start, stop)?)?)
}

fn select_ranges_impl(
    base: &PyIntervalTableBase,
    ranges: Vec<(i128, i128)>,
) -> PyResult<InnerTable> {
    let ranges = non_negative_ranges("ranges", ranges)?;
    Ok(base.inner.select_ranges(&ranges)?)
}

fn partition_by_impl(
    base: &PyIntervalTableBase,
    py: Python<'_>,
    group_by: Vec<String>,
) -> PyResult<Vec<(Py<pyo3::types::PyTuple>, InnerTable)>> {
    partition_impl(base, py, group_by, false)
}

fn partition_by_sorted_impl(
    base: &PyIntervalTableBase,
    py: Python<'_>,
    group_by: Vec<String>,
) -> PyResult<Vec<(Py<pyo3::types::PyTuple>, InnerTable)>> {
    partition_impl(base, py, group_by, true)
}

fn partition_impl(
    base: &PyIntervalTableBase,
    py: Python<'_>,
    group_by: Vec<String>,
    sorted: bool,
) -> PyResult<Vec<(Py<pyo3::types::PyTuple>, InnerTable)>> {
    let keys = group_by_from_python(Some(group_by));
    let (partitions, schema) = if sorted {
        base.inner.partition_by_sorted(&keys)?
    } else {
        base.inner.partition_by(&keys)?
    };
    let mut result = Vec::with_capacity(partitions.len());
    for (scalars, sub_table) in partitions {
        let py_keys: Vec<Py<PyAny>> = scalars
            .iter()
            .zip(keys.iter())
            .map(|(s, k)| discrete_scalar_to_python(py, s, k, schema))
            .collect::<PyResult<_>>()?;
        let py_tuple = pyo3::types::PyTuple::new(py, &py_keys)?.unbind();
        result.push((py_tuple, sub_table));
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// IntervalTable (float)
// ---------------------------------------------------------------------------

//  @pyi-doc:IntervalTable:python/vassi/tabular_intervals/__init__.pyi
/// Immutable table of intervals with ``np.float64`` boundaries.
#[pyclass(name = "IntervalTable", extends = PyIntervalTableBase)]
pub struct PyIntervalTable;

#[pymethods]
impl PyIntervalTable {
    //  @pyi-doc:IntervalTable.__init__:python/vassi/tabular_intervals/__init__.pyi
    /// Build an interval table from start and stop arrays.
    #[new]
    fn new(
        start: &Bound<'_, PyAny>,
        stop: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, PyIntervalTableBase)> {
        let start_vec = contiguous_vec(&read_array::<f64, Ix1>(start, "start")?)?;
        let stop_vec = contiguous_vec(&read_array::<f64, Ix1>(stop, "stop")?)?;
        let table = IntervalTable::<Float>::new(start_vec, stop_vec)?;
        Ok((
            Self,
            PyIntervalTableBase {
                inner: InnerTable::Float(table),
            },
        ))
    }

    //  @pyi-doc:IntervalTable.from_view:python/vassi/tabular_intervals/__init__.pyi
    /// Build an interval table from a ``CollectionView``.
    #[staticmethod]
    fn from_view(py: Python<'_>, view: &PyCollectionView) -> PyResult<Py<Self>> {
        let table = IntervalTable::<Float>::from_view(view.inner_ref().clone())?;
        Py::new(py, init_interval_table(InnerTable::Float(table)))
    }

    //  @pyi-doc:IntervalTable.from_file:python/vassi/tabular_intervals/__init__.pyi
    /// Read an interval table from an Arrow IPC file.
    #[staticmethod]
    #[pyo3(signature = (path, *, mmap_threshold = 0))]
    fn from_file(
        py: Python<'_>,
        path: PathBuf,
        mmap_threshold: Option<i128>,
    ) -> PyResult<Py<Self>> {
        let table = IntervalTable::<Float>::from_file(path, read_options(mmap_threshold)?)?;
        Py::new(py, init_interval_table(InnerTable::Float(table)))
    }

    //  @pyi-doc:IntervalTable.from_csv:python/vassi/tabular_intervals/__init__.pyi
    /// Read an interval table from a CSV file.
    #[staticmethod]
    fn from_csv(py: Python<'_>, path: PathBuf, schema: &PySchema) -> PyResult<Py<Self>> {
        let table = read_csv::<Float>(py, &path, schema, true)?;
        Py::new(py, init_interval_table(InnerTable::Float(table)))
    }

    //  @pyi-doc:IntervalTable.clip:python/vassi/tabular_intervals/__init__.pyi
    /// Limit intervals to the given bounds.
    #[pyo3(signature = (bounds, group_by = None))]
    fn clip(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        bounds: &Bound<'_, PyAny>,
        group_by: Option<Vec<String>>,
    ) -> PyResult<Py<Self>> {
        let base = self_.as_ref();
        let rust_bounds = float_bounds_from_python(bounds)?;
        let keys = group_by_from_python(group_by);
        let inner_table = match &base.inner {
            InnerTable::Float(t) => t,
            InnerTable::Integer(_) => unreachable!("PyIntervalTable always holds Float"),
        };
        let clipped = inner_table.clip(rust_bounds, &keys)?;
        Py::new(py, init_interval_table(InnerTable::Float(clipped)))
    }

    //  @pyi-doc:IntervalTable.quantize:python/vassi/tabular_intervals/__init__.pyi
    /// Convert float boundaries to integer boundaries.
    #[pyo3(signature = (factor = None))]
    fn quantize(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        factor: Option<f64>,
    ) -> PyResult<(Py<PyQuantizedIntervalTable>, f64)> {
        let base = self_.as_ref();
        let inner_table = match &base.inner {
            InnerTable::Float(t) => t,
            InnerTable::Integer(_) => unreachable!("PyIntervalTable always holds Float"),
        };
        let (qt, f) = inner_table.quantize(factor)?;
        let py_qt = Py::new(py, init_quantized(InnerTable::Integer(qt)))?;
        Ok((py_qt, f))
    }

    // --- Self-returning shared methods ---

    //  @pyi-doc:IntervalTable.sort:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table sorted by ``start``, in ascending order.
    #[pyo3(signature = (group_by = None))]
    fn sort(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        group_by: Option<Vec<String>>,
    ) -> PyResult<Py<Self>> {
        let new_inner = sort_impl(self_.as_ref(), group_by)?;
        Py::new(py, init_interval_table(new_inner))
    }

    //  @pyi-doc:IntervalTable.with_sorted_start:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table sorted by ``start``, without grouping.
    fn with_sorted_start(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<Self>> {
        let new_inner = with_sorted_start_impl(self_.as_ref())?;
        Py::new(py, init_interval_table(new_inner))
    }

    //  @pyi-doc:IntervalTable.with_column:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with an additional metadata column.
    fn with_column(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        name: &str,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Py<Self>> {
        let new_inner = with_column_impl(self_.as_ref(), name, data)?;
        Py::new(py, init_interval_table(new_inner))
    }

    //  @pyi-doc:IntervalTable.merge:python/vassi/tabular_intervals/__init__.pyi
    /// Join overlapping and touching intervals into one row.
    #[pyo3(signature = (group_by = None, condition = None))]
    fn merge(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        group_by: Option<Vec<String>>,
        condition: Option<Vec<String>>,
    ) -> PyResult<Py<Self>> {
        let new_inner = merge_impl(self_.as_ref(), group_by, condition)?;
        Py::new(py, init_interval_table(new_inner))
    }

    //  @pyi-doc:IntervalTable.select_mask:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with the rows where ``mask`` is ``True``.
    fn select_mask(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        mask: &Bound<'_, PyAny>,
    ) -> PyResult<Py<Self>> {
        let new_inner = select_mask_impl(self_.as_ref(), mask)?;
        Py::new(py, init_interval_table(new_inner))
    }

    //  @pyi-doc:IntervalTable.select_indices:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with the rows at the given indices.
    fn select_indices(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        indices: &Bound<'_, PyAny>,
    ) -> PyResult<Py<Self>> {
        let new_inner = select_indices_impl(self_.as_ref(), indices)?;
        Py::new(py, init_interval_table(new_inner))
    }

    //  @pyi-doc:IntervalTable.select_metadata_columns:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with only the named metadata columns.
    fn select_metadata_columns(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Py<Self>> {
        let new_inner = select_metadata_columns_impl(self_.as_ref(), keys)?;
        Py::new(py, init_interval_table(new_inner))
    }

    //  @pyi-doc:IntervalTable.slice:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with a contiguous range of rows.
    fn slice(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        start: i128,
        stop: i128,
    ) -> PyResult<Py<Self>> {
        let new_inner = slice_impl(self_.as_ref(), start, stop)?;
        Py::new(py, init_interval_table(new_inner))
    }

    //  @pyi-doc:IntervalTable.select_ranges:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with the rows of several ranges.
    fn select_ranges(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        ranges: Vec<(i128, i128)>,
    ) -> PyResult<Py<Self>> {
        let new_inner = select_ranges_impl(self_.as_ref(), ranges)?;
        Py::new(py, init_interval_table(new_inner))
    }

    //  @pyi-doc:IntervalTable.partition_by:python/vassi/tabular_intervals/__init__.pyi
    /// Split the table by group columns.
    fn partition_by(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Py<pyo3::types::PyTuple>, Py<Self>)>> {
        partition_by_impl(self_.as_ref(), py, keys)?
            .into_iter()
            .map(|(tup, inner)| Ok((tup, Py::new(py, init_interval_table(inner))?)))
            .collect()
    }

    //  @pyi-doc:IntervalTable.partition_by_sorted:python/vassi/tabular_intervals/__init__.pyi
    /// Split a sorted table by group columns.
    fn partition_by_sorted(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Py<pyo3::types::PyTuple>, Py<Self>)>> {
        partition_by_sorted_impl(self_.as_ref(), py, keys)?
            .into_iter()
            .map(|(tup, inner)| Ok((tup, Py::new(py, init_interval_table(inner))?)))
            .collect()
    }

    //  @pyi-doc:IntervalTable.concatenate:python/vassi/tabular_intervals/__init__.pyi
    /// Join multiple tables of the same type into one.
    #[staticmethod]
    fn concatenate(py: Python<'_>, tables: Vec<PyRef<'_, Self>>) -> PyResult<Py<Self>> {
        let table_refs: Vec<&IntervalTable<Float>> = tables
            .iter()
            .map(|t| match &t.as_ref().inner {
                InnerTable::Float(inner) => inner,
                InnerTable::Integer(_) => unreachable!("PyIntervalTable always holds Float"),
            })
            .collect();
        let combined = IntervalTable::concatenate(&table_refs)?;
        Py::new(py, init_interval_table(InnerTable::Float(combined)))
    }
}

// ---------------------------------------------------------------------------
// QuantizedIntervalTable (integer)
// ---------------------------------------------------------------------------

//  @pyi-doc:QuantizedIntervalTable:python/vassi/tabular_intervals/__init__.pyi
/// Immutable table of intervals with ``np.int64`` boundaries.
#[pyclass(name = "QuantizedIntervalTable", extends = PyIntervalTableBase)]
pub struct PyQuantizedIntervalTable;

#[pymethods]
impl PyQuantizedIntervalTable {
    //  @pyi-doc:QuantizedIntervalTable.__init__:python/vassi/tabular_intervals/__init__.pyi
    /// Build a quantized interval table from start and stop arrays.
    #[new]
    fn new(
        start: &Bound<'_, PyAny>,
        stop: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, PyIntervalTableBase)> {
        let start_vec = contiguous_vec(&read_array::<i64, Ix1>(start, "start")?)?;
        let stop_vec = contiguous_vec(&read_array::<i64, Ix1>(stop, "stop")?)?;
        let table = IntervalTable::<Integer>::new(start_vec, stop_vec)?;
        Ok((
            Self,
            PyIntervalTableBase {
                inner: InnerTable::Integer(table),
            },
        ))
    }

    //  @pyi-doc:QuantizedIntervalTable.from_view:python/vassi/tabular_intervals/__init__.pyi
    /// Build a QuantizedIntervalTable from a CollectionView.
    #[staticmethod]
    fn from_view(py: Python<'_>, view: &PyCollectionView) -> PyResult<Py<Self>> {
        let table = IntervalTable::<Integer>::from_view(view.inner_ref().clone())?;
        Py::new(py, init_quantized(InnerTable::Integer(table)))
    }

    //  @pyi-doc:QuantizedIntervalTable.from_file:python/vassi/tabular_intervals/__init__.pyi
    /// Read a QuantizedIntervalTable from an Arrow IPC file.
    #[staticmethod]
    #[pyo3(signature = (path, *, mmap_threshold = 0))]
    fn from_file(
        py: Python<'_>,
        path: PathBuf,
        mmap_threshold: Option<i128>,
    ) -> PyResult<Py<Self>> {
        let table = IntervalTable::<Integer>::from_file(path, read_options(mmap_threshold)?)?;
        Py::new(py, init_quantized(InnerTable::Integer(table)))
    }

    //  @pyi-doc:QuantizedIntervalTable.from_csv:python/vassi/tabular_intervals/__init__.pyi
    /// Read a QuantizedIntervalTable from a CSV file.
    #[staticmethod]
    fn from_csv(py: Python<'_>, path: PathBuf, schema: &PySchema) -> PyResult<Py<Self>> {
        let table = read_csv::<Integer>(py, &path, schema, false)?;
        Py::new(py, init_quantized(InnerTable::Integer(table)))
    }

    //  @pyi-doc:QuantizedIntervalTable.clip:python/vassi/tabular_intervals/__init__.pyi
    /// Limit intervals to the given bounds.
    #[pyo3(signature = (bounds, group_by = None))]
    fn clip(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        bounds: &Bound<'_, PyAny>,
        group_by: Option<Vec<String>>,
    ) -> PyResult<Py<Self>> {
        let base = self_.as_ref();
        let rust_bounds = integer_bounds_from_python(bounds)?;
        let keys = group_by_from_python(group_by);
        let inner_table = match &base.inner {
            InnerTable::Integer(t) => t,
            InnerTable::Float(_) => unreachable!("PyQuantizedIntervalTable always holds Integer"),
        };
        let clipped = inner_table.clip(rust_bounds, &keys)?;
        Py::new(py, init_quantized(InnerTable::Integer(clipped)))
    }

    //  @pyi-doc:QuantizedIntervalTable.densify:python/vassi/tabular_intervals/__init__.pyi
    /// Fill the gaps between intervals with new rows.
    #[pyo3(signature = (group_by = None, *, within = None, defaults = None))]
    fn densify(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        group_by: Option<Vec<String>>,
        within: Option<&Bound<'_, PyAny>>,
        defaults: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Py<Self>> {
        let base = self_.as_ref();
        let keys = group_by_from_python(group_by);
        let rust_within = within.map(integer_bounds_from_python).transpose()?;
        let rust_defaults = column_defaults_from_python(defaults, base.inner.view())?;
        let inner_table = match &base.inner {
            InnerTable::Integer(t) => t,
            InnerTable::Float(_) => unreachable!("PyQuantizedIntervalTable always holds Integer"),
        };
        let result = inner_table.densify(&keys, rust_within, &rust_defaults)?;
        Py::new(py, init_quantized(InnerTable::Integer(result)))
    }

    //  @pyi-doc:QuantizedIntervalTable.resolve:python/vassi/tabular_intervals/__init__.pyi
    /// Keep one interval per timestamp, chosen by priority.
    #[pyo3(signature = (priority_col, *, priority_order = "higher", group_by = None, drop_partial = false))]
    fn resolve(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        priority_col: &str,
        priority_order: &str,
        group_by: Option<Vec<String>>,
        drop_partial: bool,
    ) -> PyResult<Py<Self>> {
        let base = self_.as_ref();
        let col_key = ColumnKey::new(priority_col);
        let order = priority_order_from_python(priority_order)?;
        let keys = group_by_from_python(group_by);
        let inner_table = match &base.inner {
            InnerTable::Integer(t) => t,
            InnerTable::Float(_) => unreachable!("PyQuantizedIntervalTable always holds Integer"),
        };
        let result = inner_table.resolve(&col_key, order, &keys, drop_partial)?;
        Py::new(py, init_quantized(InnerTable::Integer(result)))
    }

    //  @pyi-doc:QuantizedIntervalTable.aggregate:python/vassi/tabular_intervals/__init__.pyi
    /// Group intervals separated by short gaps into bouts.
    #[pyo3(signature = (max_gap, group_by = None, *, background = None))]
    fn aggregate(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        max_gap: i64,
        group_by: Option<Vec<String>>,
        background: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<Self>, Py<Self>)> {
        let base = self_.as_ref();
        let keys = group_by_from_python(group_by);
        // Extract (str, value) tuple from the PyAny if provided
        let bg_pair: Option<(String, Bound<'_, PyAny>)> = match background {
            Some(obj) => Some(obj.extract()?),
            None => None,
        };
        let bg = match &bg_pair {
            Some((col, val)) => {
                background_filter_from_python(Some((col.clone(), val)), base.inner.view())?
            }
            None => None,
        };
        let inner_table = match &base.inner {
            InnerTable::Integer(t) => t,
            InnerTable::Float(_) => unreachable!("PyQuantizedIntervalTable always holds Integer"),
        };
        let (bouts, with_ids) = inner_table.aggregate(max_gap, &keys, bg.as_ref())?;
        let py_bouts = Py::new(py, init_quantized(InnerTable::Integer(bouts)))?;
        let py_with_ids = Py::new(py, init_quantized(InnerTable::Integer(with_ids)))?;
        Ok((py_bouts, py_with_ids))
    }

    //  @pyi-doc:QuantizedIntervalTable.dequantize:python/vassi/tabular_intervals/__init__.pyi
    /// Convert integer boundaries back to float boundaries.
    fn dequantize(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        factor: f64,
    ) -> PyResult<Py<PyIntervalTable>> {
        let base = self_.as_ref();
        let inner_table = match &base.inner {
            InnerTable::Integer(t) => t,
            InnerTable::Float(_) => unreachable!("PyQuantizedIntervalTable always holds Integer"),
        };
        let ft = inner_table.dequantize(factor)?;
        Py::new(py, init_interval_table(InnerTable::Float(ft)))
    }

    // --- Self-returning shared methods ---

    //  @pyi-doc:QuantizedIntervalTable.sort:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table sorted by ``start``, in ascending order.
    #[pyo3(signature = (group_by = None))]
    fn sort(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        group_by: Option<Vec<String>>,
    ) -> PyResult<Py<Self>> {
        let new_inner = sort_impl(self_.as_ref(), group_by)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedIntervalTable.with_sorted_start:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table sorted by ``start``, without grouping.
    fn with_sorted_start(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<Self>> {
        let new_inner = with_sorted_start_impl(self_.as_ref())?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedIntervalTable.with_column:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with an additional metadata column.
    fn with_column(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        name: &str,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Py<Self>> {
        let new_inner = with_column_impl(self_.as_ref(), name, data)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedIntervalTable.merge:python/vassi/tabular_intervals/__init__.pyi
    /// Join overlapping and adjacent intervals into one row.
    #[pyo3(signature = (group_by = None, condition = None))]
    fn merge(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        group_by: Option<Vec<String>>,
        condition: Option<Vec<String>>,
    ) -> PyResult<Py<Self>> {
        let new_inner = merge_impl(self_.as_ref(), group_by, condition)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedIntervalTable.select_mask:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with the rows where ``mask`` is ``True``.
    fn select_mask(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        mask: &Bound<'_, PyAny>,
    ) -> PyResult<Py<Self>> {
        let new_inner = select_mask_impl(self_.as_ref(), mask)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedIntervalTable.select_indices:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with the rows at the given indices.
    fn select_indices(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        indices: &Bound<'_, PyAny>,
    ) -> PyResult<Py<Self>> {
        let new_inner = select_indices_impl(self_.as_ref(), indices)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedIntervalTable.select_metadata_columns:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with only the named metadata columns.
    fn select_metadata_columns(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Py<Self>> {
        let new_inner = select_metadata_columns_impl(self_.as_ref(), keys)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedIntervalTable.slice:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with a contiguous range of rows.
    fn slice(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        start: i128,
        stop: i128,
    ) -> PyResult<Py<Self>> {
        let new_inner = slice_impl(self_.as_ref(), start, stop)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedIntervalTable.select_ranges:python/vassi/tabular_intervals/__init__.pyi
    /// Return a new table with the rows of several ranges.
    fn select_ranges(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        ranges: Vec<(i128, i128)>,
    ) -> PyResult<Py<Self>> {
        let new_inner = select_ranges_impl(self_.as_ref(), ranges)?;
        Py::new(py, init_quantized(new_inner))
    }

    //  @pyi-doc:QuantizedIntervalTable.partition_by:python/vassi/tabular_intervals/__init__.pyi
    /// Split the table by group columns.
    fn partition_by(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Py<pyo3::types::PyTuple>, Py<Self>)>> {
        partition_by_impl(self_.as_ref(), py, keys)?
            .into_iter()
            .map(|(tup, inner)| Ok((tup, Py::new(py, init_quantized(inner))?)))
            .collect()
    }

    //  @pyi-doc:QuantizedIntervalTable.partition_by_sorted:python/vassi/tabular_intervals/__init__.pyi
    /// Split a sorted table by group columns.
    fn partition_by_sorted(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        keys: Vec<String>,
    ) -> PyResult<Vec<(Py<pyo3::types::PyTuple>, Py<Self>)>> {
        partition_by_sorted_impl(self_.as_ref(), py, keys)?
            .into_iter()
            .map(|(tup, inner)| Ok((tup, Py::new(py, init_quantized(inner))?)))
            .collect()
    }

    //  @pyi-doc:QuantizedIntervalTable.concatenate:python/vassi/tabular_intervals/__init__.pyi
    /// Join multiple tables of the same type into one.
    #[staticmethod]
    fn concatenate(py: Python<'_>, tables: Vec<PyRef<'_, Self>>) -> PyResult<Py<Self>> {
        let table_refs: Vec<&IntervalTable<Integer>> = tables
            .iter()
            .map(|t| match &t.as_ref().inner {
                InnerTable::Integer(inner) => inner,
                InnerTable::Float(_) => {
                    unreachable!("PyQuantizedIntervalTable always holds Integer")
                }
            })
            .collect();
        let combined = IntervalTable::concatenate(&table_refs)?;
        Py::new(py, init_quantized(InnerTable::Integer(combined)))
    }
}
