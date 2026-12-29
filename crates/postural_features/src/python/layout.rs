//! Python bindings for the Layout type.

use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::sync::Arc;

use crate::layout::Layout;

//  @pyi-doc:Layout:python/vassi/postural_features/__init__.pyi
/// Names of the positions along the feature axis of a source, in order.
#[pyclass(from_py_object, name = "Layout")]
#[derive(Clone, Debug)]
pub struct PyLayout {
    pub(crate) inner: Arc<Layout>,
}

/// Read an attribute every enum member has. An object without it is no enum
/// member, which is a `TypeError`.
fn enum_attribute<'py>(member: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let py = member.py();
    member.getattr(name).map_err(|error| {
        if error.is_instance_of::<PyAttributeError>(py) {
            PyTypeError::new_err(format!(
                "enum_class must iterate to members with 'name' and 'value': {error}"
            ))
        } else {
            error
        }
    })
}

#[pymethods]
impl PyLayout {
    /// Create a new empty layout.
    #[new]
    #[pyo3(signature = ())]
    fn new() -> Self {
        PyLayout {
            inner: Arc::new(Layout::new()),
        }
    }

    //  @pyi-doc:Layout.entry:python/vassi/postural_features/__init__.pyi
    /// Return a new Layout with one more entry at the end.
    #[pyo3(signature = (name,))]
    fn entry(&self, name: &str) -> PyResult<PyLayout> {
        let layout = (*self.inner)
            .clone()
            .entry(name)
            .map_err(PyValueError::new_err)?;
        Ok(PyLayout {
            inner: Arc::new(layout),
        })
    }

    //  @pyi-doc:Layout.get:python/vassi/postural_features/__init__.pyi
    /// Return the index of an entry.
    #[pyo3(signature = (name,))]
    fn get(&self, name: &str) -> PyResult<usize> {
        self.inner.get(name).map_err(PyValueError::new_err)
    }

    //  @pyi-doc:Layout.cardinality:python/vassi/postural_features/__init__.pyi
    /// Number of entries in this layout.
    #[getter]
    fn cardinality(&self) -> usize {
        self.inner.cardinality()
    }

    //  @pyi-doc:Layout.entry_names:python/vassi/postural_features/__init__.pyi
    /// Names of the entries, in the order of their indices.
    #[getter]
    fn entry_names(&self) -> Vec<String> {
        self.inner.entry_names().to_vec()
    }

    //  @pyi-doc:Layout.from_enum:python/vassi/postural_features/__init__.pyi
    /// Build a Layout from an `IntEnum` whose values are the indices of the entries.
    #[staticmethod]
    #[pyo3(signature = (enum_class,))]
    fn from_enum(enum_class: &Bound<'_, PyAny>) -> PyResult<PyLayout> {
        let members = enum_class.try_iter()?;
        let mut pairs: Vec<(String, i64)> = Vec::new();

        for member in members {
            let member = member?;
            let name: String = enum_attribute(&member, "name")?.extract()?;
            let value: i64 = enum_attribute(&member, "value")?.extract()?;
            pairs.push((name, value));
        }

        if pairs.is_empty() {
            return Err(PyValueError::new_err("enum class has no members"));
        }

        pairs.sort_by_key(|(_, v)| *v);

        for (i, (name, value)) in pairs.iter().enumerate() {
            if *value != i as i64 {
                return Err(PyValueError::new_err(format!(
                    "enum member '{name}' has value {value}, expected {i} (values must be consecutive from 0)"
                )));
            }
        }

        let mut layout = Layout::new();
        for (name, _) in &pairs {
            layout = layout.entry(name).map_err(PyValueError::new_err)?;
        }

        Ok(PyLayout {
            inner: Arc::new(layout),
        })
    }

    fn __repr__(&self) -> String {
        let names = self.inner.entry_names();
        if names.is_empty() {
            "Layout()".to_string()
        } else {
            format!("Layout({})", names.join(", "))
        }
    }

    fn __len__(&self) -> usize {
        self.inner.cardinality()
    }
}
