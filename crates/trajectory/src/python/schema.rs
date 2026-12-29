use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyType;

use columnar_store::ColumnKey;
use columnar_store::python::convert::{shape_lengths, shape_to_rust};
use columnar_store::python::schema::PySchema;
use columnar_store::python::store::PyDataStore;
use columnar_store::python::types::dtype_from_pyany;

use crate::types::Timestep;

use super::convert::{timestep_from_python, timestep_to_python};

//  @pyi-doc:Schema:python/vassi/trajectory/__init__.pyi
/// Schema of a trajectory, with its columns, key columns and timestep.
#[pyclass(name = "Schema", extends = PySchema, eq, skip_from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyTrajectorySchema {
    pub(crate) inner: Arc<crate::schema::Schema>,
}

#[pymethods]
impl PyTrajectorySchema {
    /// Create an empty trajectory schema.
    #[new]
    fn new() -> (Self, PySchema) {
        let schema = crate::schema::Schema::new();
        let parent =
            PySchema::from_arc_with_metadata(schema.store_schema(), schema.to_store_metadata());
        (
            Self {
                inner: Arc::new(schema),
            },
            parent,
        )
    }

    //  @pyi-doc:Schema.column:python/vassi/trajectory/__init__.pyi
    /// Add a column to the schema and keep its key columns and timestep.
    fn column(
        self_: PyRef<'_, Self>,
        name: &str,
        dtype: &Bound<'_, PyAny>,
        shape: Option<Vec<i128>>,
    ) -> PyResult<Py<Self>> {
        let rs_dtype = dtype_from_pyany(dtype)?;
        let rs_shape = shape_to_rust(shape.map(shape_lengths).transpose()?);
        let new_schema = self_
            .inner
            .column(name, rs_dtype, rs_shape)
            .map_err(PyErr::from)?;
        let parent = PySchema::from_arc_with_metadata(
            new_schema.store_schema(),
            new_schema.to_store_metadata(),
        );
        let py = self_.py();
        Py::new(
            py,
            (
                Self {
                    inner: Arc::new(new_schema),
                },
                parent,
            ),
        )
    }

    //  @pyi-doc:Schema.select_keys:python/vassi/trajectory/__init__.pyi
    /// Restrict the schema to a subset of columns.
    fn select_keys(self_: PyRef<'_, Self>, keys: Vec<String>) -> PyResult<Py<Self>> {
        let key_set: BTreeSet<ColumnKey> = keys.into_iter().map(ColumnKey::new).collect();
        let new_schema = self_.inner.select_keys(&key_set)?;
        let parent = PySchema::from_arc_with_metadata(
            new_schema.store_schema(),
            new_schema.to_store_metadata(),
        );
        let py = self_.py();
        Py::new(
            py,
            (
                Self {
                    inner: Arc::new(new_schema),
                },
                parent,
            ),
        )
    }

    //  @pyi-doc:Schema.with_timestamp_key:python/vassi/trajectory/__init__.pyi
    /// Set the timestamp column.
    fn with_timestamp_key(self_: PyRef<'_, Self>, key: &str) -> PyResult<Py<Self>> {
        let new_schema = self_.inner.timestamp_key(key).map_err(PyErr::from)?;
        let parent = PySchema::from_arc_with_metadata(
            new_schema.store_schema(),
            new_schema.to_store_metadata(),
        );
        let py = self_.py();
        Py::new(
            py,
            (
                Self {
                    inner: Arc::new(new_schema),
                },
                parent,
            ),
        )
    }

    //  @pyi-doc:Schema.with_identity_key:python/vassi/trajectory/__init__.pyi
    /// Set the identity column, which contains the ids of the individuals.
    fn with_identity_key(self_: PyRef<'_, Self>, key: &str) -> PyResult<Py<Self>> {
        let new_schema = self_.inner.identity_key(key).map_err(PyErr::from)?;
        let parent = PySchema::from_arc_with_metadata(
            new_schema.store_schema(),
            new_schema.to_store_metadata(),
        );
        let py = self_.py();
        Py::new(
            py,
            (
                Self {
                    inner: Arc::new(new_schema),
                },
                parent,
            ),
        )
    }

    //  @pyi-doc:Schema.with_group_key:python/vassi/trajectory/__init__.pyi
    /// Set the group column, which contains the ids of the groups.
    fn with_group_key(self_: PyRef<'_, Self>, key: &str) -> PyResult<Py<Self>> {
        let new_schema = self_.inner.group_key(key).map_err(PyErr::from)?;
        let parent = PySchema::from_arc_with_metadata(
            new_schema.store_schema(),
            new_schema.to_store_metadata(),
        );
        let py = self_.py();
        Py::new(
            py,
            (
                Self {
                    inner: Arc::new(new_schema),
                },
                parent,
            ),
        )
    }

    //  @pyi-doc:Schema.with_timestep:python/vassi/trajectory/__init__.pyi
    /// Set the spacing of the stored timestamps.
    fn with_timestep(self_: PyRef<'_, Self>, ts: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let timestep = timestep_from_python(ts)?;
        let new_schema = self_.inner.timestep(timestep).map_err(PyErr::from)?;
        let parent = PySchema::from_arc_with_metadata(
            new_schema.store_schema(),
            new_schema.to_store_metadata(),
        );
        let py = self_.py();
        Py::new(
            py,
            (
                Self {
                    inner: Arc::new(new_schema),
                },
                parent,
            ),
        )
    }

    //  @pyi-doc:Schema.timestamp_key:python/vassi/trajectory/__init__.pyi
    /// Name of the timestamp column, or ``None`` if not set.
    #[getter]
    fn timestamp_key(self_: PyRef<'_, Self>) -> Option<String> {
        self_
            .inner
            .timestamp_key
            .as_ref()
            .map(|k| k.as_str().to_owned())
    }

    //  @pyi-doc:Schema.identity_key:python/vassi/trajectory/__init__.pyi
    /// Name of the identity column, or ``None`` if not set.
    #[getter]
    fn identity_key(self_: PyRef<'_, Self>) -> Option<String> {
        self_
            .inner
            .identity_key
            .as_ref()
            .map(|k| k.as_str().to_owned())
    }

    //  @pyi-doc:Schema.group_key:python/vassi/trajectory/__init__.pyi
    /// Name of the group column, or ``None`` if not set.
    #[getter]
    fn group_key(self_: PyRef<'_, Self>) -> Option<String> {
        self_
            .inner
            .group_key
            .as_ref()
            .map(|k| k.as_str().to_owned())
    }

    //  @pyi-doc:Schema.timestep:python/vassi/trajectory/__init__.pyi
    /// Spacing of the stored timestamps, or ``None`` if not set.
    #[getter]
    fn timestep(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self_
            .inner
            .timestep
            .as_ref()
            .map(|ts| timestep_to_python(py, ts))
            .transpose()
    }

    //  @pyi-doc:Schema.extra_metadata:python/vassi/trajectory/__init__.pyi
    /// Key columns and timestep as entries for the metadata of a ``DataStore``.
    #[getter]
    fn extra_metadata(self_: PyRef<'_, Self>) -> HashMap<String, String> {
        self_.inner.to_store_metadata()
    }

    //  @pyi-doc:Schema.from_store_schema:python/vassi/trajectory/__init__.pyi
    /// Build a trajectory ``Schema`` from a ``columnar_store.Schema``.
    #[classmethod]
    fn from_store_schema(_cls: &Bound<'_, PyType>, store_schema: &PySchema) -> PyResult<Py<Self>> {
        let arc = Arc::clone(store_schema.inner_arc());
        let schema = crate::schema::Schema::from_store_schema(arc);
        let parent =
            PySchema::from_arc_with_metadata(schema.store_schema(), schema.to_store_metadata());
        let py = _cls.py();
        Py::new(
            py,
            (
                Self {
                    inner: Arc::new(schema),
                },
                parent,
            ),
        )
    }

    //  @pyi-doc:Schema.from_file:python/vassi/trajectory/__init__.pyi
    /// Read a trajectory ``Schema`` directly from an Arrow IPC file.
    #[staticmethod]
    fn from_file(py: Python<'_>, path: PathBuf) -> PyResult<Py<Self>> {
        let (schema, extra_metadata) =
            crate::schema::Schema::from_file_with_metadata(path).map_err(PyErr::from)?;
        let parent = PySchema::from_arc_with_metadata(schema.store_schema(), extra_metadata);
        Py::new(
            py,
            (
                Self {
                    inner: Arc::new(schema),
                },
                parent,
            ),
        )
    }

    //  @pyi-doc:Schema.from_store:python/vassi/trajectory/__init__.pyi
    /// Read the trajectory ``Schema`` of a ``DataStore``.
    #[classmethod]
    fn from_store(_cls: &Bound<'_, PyType>, store: &PyDataStore) -> PyResult<Py<Self>> {
        let arc = Arc::clone(store.inner_arc().schema_arc());
        let meta = store.inner_arc().extra_metadata();
        let schema = crate::schema::Schema::from_store_metadata(arc, meta).map_err(PyErr::from)?;
        let parent =
            PySchema::from_arc_with_metadata(schema.store_schema(), schema.to_store_metadata());
        let py = _cls.py();
        Py::new(
            py,
            (
                Self {
                    inner: Arc::new(schema),
                },
                parent,
            ),
        )
    }

    //  @pyi-doc:Schema.validate_timestamps:python/vassi/trajectory/__init__.pyi
    /// Check the timestamp column of a store for duplicate values.
    fn validate_timestamps(self_: PyRef<'_, Self>, store: &PyDataStore) -> PyResult<()> {
        self_
            .inner
            .validate_timestamps(store.inner_arc())
            .map_err(PyErr::from)
    }

    fn __repr__(self_: PyRef<'_, Self>) -> String {
        let keys: Vec<&str> = self_.inner.keys.iter().map(|k| k.as_str()).collect();
        let ts_key = self_
            .inner
            .timestamp_key
            .as_ref()
            .map(|k| format!("\"{}\"", k.as_str()));
        let id_key = self_
            .inner
            .identity_key
            .as_ref()
            .map(|k| format!("\"{}\"", k.as_str()));
        let group_key = self_
            .inner
            .group_key
            .as_ref()
            .map(|k| format!("\"{}\"", k.as_str()));
        let timestep = self_.inner.timestep.map(|ts| match ts {
            Timestep::Integer(i) => i.to_string(),
            Timestep::Float(f) => f.to_string(),
        });
        format!(
            "Schema(keys={keys:?}, timestamp_key={ts}, identity_key={id}, group_key={gk}, timestep={step})",
            ts = ts_key.as_deref().unwrap_or("None"),
            id = id_key.as_deref().unwrap_or("None"),
            gk = group_key.as_deref().unwrap_or("None"),
            step = timestep.as_deref().unwrap_or("None"),
        )
    }
}
