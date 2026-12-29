//! Python bindings for the input data.

use std::collections::HashMap;

use ndarray::IxDyn;
use numpy::PyUntypedArrayMethods;
use py_backed_ndarray::{PyBackedArray, cast_array};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::input::{SourceShape, validate_source_addition};

//  @pyi-doc:InputData:python/vassi/postural_features/__init__.pyi
/// Container for the source arrays from which a kernel computes features.
#[pyclass(from_py_object, name = "InputData")]
#[derive(Debug, Clone)]
pub struct PyInputData {
    /// Handles of the numpy arrays. A clone shares the array.
    ///
    /// The rank is not part of the type: one map contains sources of two and of
    /// three axes.
    sources: HashMap<String, PyBackedArray<f64, IxDyn>>,
    /// Handles of the static arrays.
    static_sources: HashMap<String, PyBackedArray<f64, IxDyn>>,
}

#[pymethods]
impl PyInputData {
    /// Create an empty container.
    #[new]
    fn new() -> Self {
        PyInputData {
            sources: HashMap::new(),
            static_sources: HashMap::new(),
        }
    }

    //  @pyi-doc:InputData.add:python/vassi/postural_features/__init__.pyi
    /// Add a named temporal source and return a new InputData.
    #[pyo3(name = "add", signature = (name, data))]
    fn add(&self, name: &str, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let existing_t_len = if self.sources.is_empty() {
            None
        } else {
            Some(self.t_len())
        };
        self.with_source(name, data, SourceShape::Temporal, existing_t_len)
    }

    //  @pyi-doc:InputData.add_scalar:python/vassi/postural_features/__init__.pyi
    /// Add a named temporal scalar source and return a new InputData.
    #[pyo3(name = "add_scalar", signature = (name, data))]
    fn add_scalar(&self, name: &str, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let existing_t_len = if self.sources.is_empty() {
            None
        } else {
            Some(self.t_len())
        };
        self.with_source(name, data, SourceShape::TemporalScalar, existing_t_len)
    }

    //  @pyi-doc:InputData.t_len:python/vassi/postural_features/__init__.pyi
    /// Number of timestamps of the temporal sources, or `0` if there are none.
    #[getter]
    fn t_len(&self) -> usize {
        self.sources
            .values()
            .next()
            .map(|arr| arr.shape()[0])
            .unwrap_or(0)
    }

    //  @pyi-doc:InputData.source_names:python/vassi/postural_features/__init__.pyi
    /// Names of the temporal sources, in no fixed order.
    #[getter]
    fn source_names(&self) -> Vec<String> {
        self.sources.keys().cloned().collect()
    }

    //  @pyi-doc:InputData.has_source:python/vassi/postural_features/__init__.pyi
    /// Return `True` if there is a temporal source with this name.
    #[pyo3(signature = (name))]
    pub fn has_source(&self, name: &str) -> bool {
        self.sources.contains_key(name)
    }

    //  @pyi-doc:InputData.source_shape:python/vassi/postural_features/__init__.pyi
    /// Return the shape of a temporal source, or `None`.
    #[pyo3(signature = (name))]
    fn source_shape<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.sources
            .get(name)
            .map(|arr| PyTuple::new(py, arr.shape()))
            .transpose()
    }

    fn __repr__(&self) -> String {
        let sources: Vec<String> = self
            .sources
            .iter()
            .map(|(name, arr)| format!("{}:{:?}", name, arr.shape()))
            .collect();
        format!("InputData(sources={{{}}})", sources.join(", "))
    }

    fn __len__(&self) -> usize {
        self.sources.len() + self.static_sources.len()
    }

    //  @pyi-doc:InputData.add_static:python/vassi/postural_features/__init__.pyi
    /// Add a named static source and return a new InputData.
    #[pyo3(name = "add_static", signature = (name, data))]
    fn add_static(&self, name: &str, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.with_source(name, data, SourceShape::Static, None)
    }

    //  @pyi-doc:InputData.add_static_scalar:python/vassi/postural_features/__init__.pyi
    /// Add a named static scalar source and return a new InputData.
    #[pyo3(name = "add_static_scalar", signature = (name, data))]
    fn add_static_scalar(&self, name: &str, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.with_source(name, data, SourceShape::StaticScalar, None)
    }

    //  @pyi-doc:InputData.static_source_names:python/vassi/postural_features/__init__.pyi
    /// Names of the static sources, in no fixed order.
    #[getter]
    fn static_source_names(&self) -> Vec<String> {
        self.static_sources.keys().cloned().collect()
    }

    //  @pyi-doc:InputData.has_static_source:python/vassi/postural_features/__init__.pyi
    /// Return `True` if there is a static source with this name.
    #[pyo3(signature = (name))]
    pub fn has_static_source(&self, name: &str) -> bool {
        self.static_sources.contains_key(name)
    }

    //  @pyi-doc:InputData.static_source_shape:python/vassi/postural_features/__init__.pyi
    /// Return the shape of a static source, or `None`.
    #[pyo3(signature = (name))]
    fn static_source_shape<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.static_sources
            .get(name)
            .map(|arr| PyTuple::new(py, arr.shape()))
            .transpose()
    }
}

impl PyInputData {
    pub fn sources(&self) -> &HashMap<String, PyBackedArray<f64, IxDyn>> {
        &self.sources
    }

    pub fn static_sources(&self) -> &HashMap<String, PyBackedArray<f64, IxDyn>> {
        &self.static_sources
    }

    /// Check `data` and return a container with it added as `name`.
    ///
    /// The rules and the messages are those of [`crate::input::InputData`].
    fn with_source(
        &self,
        name: &str,
        data: &Bound<'_, PyAny>,
        accepts: SourceShape,
        existing_t_len: Option<usize>,
    ) -> PyResult<Self> {
        let parameter = format!("data for source '{name}'");
        let data = cast_array::<f64, IxDyn>(data, &parameter)?;
        validate_source_addition(
            name,
            data.shape(),
            accepts,
            self.sources.keys().chain(self.static_sources.keys()),
            existing_t_len,
        )
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

        let backed = PyBackedArray::new_named(data, &parameter)?;
        let mut result = self.clone();
        if accepts.is_temporal() {
            result.sources.insert(name.to_string(), backed);
        } else {
            result.static_sources.insert(name.to_string(), backed);
        }
        Ok(result)
    }
}
