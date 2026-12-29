//! Python bindings for config file loading and validation.

use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::config::{self, ConfigError};

use super::kernel::{PyKernel, PyStaticKernel};

impl From<ConfigError> for PyErr {
    fn from(err: ConfigError) -> Self {
        PyValueError::new_err(err.to_string())
    }
}

//  @pyi-doc:ConfigInfo:python/vassi/postural_features/__init__.pyi
/// Description of the kernel of a config file, made without compiling it.
#[pyclass(name = "ConfigInfo")]
pub struct PyConfigInfo {
    info: config::ConfigInfo,
}

#[pymethods]
impl PyConfigInfo {
    //  @pyi-doc:ConfigInfo.num_features:python/vassi/postural_features/__init__.pyi
    /// Number of output features.
    #[getter]
    fn num_features(&self) -> usize {
        self.info.num_features
    }

    //  @pyi-doc:ConfigInfo.dimensionality:python/vassi/postural_features/__init__.pyi
    /// Number of values per feature, `1` for scalars and `2` for points and vectors.
    #[getter]
    fn dimensionality(&self) -> usize {
        self.info.dimensionality
    }

    //  @pyi-doc:ConfigInfo.required_sources:python/vassi/postural_features/__init__.pyi
    /// Names of the temporal sources that the kernel reads, in sorted order.
    #[getter]
    fn required_sources(&self) -> Vec<String> {
        self.info.required_sources.clone()
    }

    //  @pyi-doc:ConfigInfo.required_static_sources:python/vassi/postural_features/__init__.pyi
    /// Names of the static sources that the kernel reads, in sorted order.
    #[getter]
    fn required_static_sources(&self) -> Vec<String> {
        self.info.required_static_sources.clone()
    }

    //  @pyi-doc:ConfigInfo.is_static:python/vassi/postural_features/__init__.pyi
    /// `True` if the config compiles to a StaticKernel.
    #[getter]
    fn is_static(&self) -> bool {
        self.info.is_static
    }

    //  @pyi-doc:ConfigInfo.names:python/vassi/postural_features/__init__.pyi
    /// Names of the output features, in the order of the output.
    #[getter]
    fn names(&self) -> Vec<String> {
        self.info.names.clone()
    }

    //  @pyi-doc:ConfigInfo.num_instructions:python/vassi/postural_features/__init__.pyi
    /// Number of instructions in the compiled config.
    #[getter]
    fn num_instructions(&self) -> usize {
        self.info.num_instructions
    }

    //  @pyi-doc:ConfigInfo.num_loads:python/vassi/postural_features/__init__.pyi
    /// Number of times the compiled config reads a temporal or static source.
    #[getter]
    fn num_loads(&self) -> usize {
        self.info.num_loads
    }

    //  @pyi-doc:ConfigInfo.num_cache_loads:python/vassi/postural_features/__init__.pyi
    /// Number of times the compiled config reads a cached intermediate result.
    #[getter]
    fn num_cache_loads(&self) -> usize {
        self.info.num_cache_loads
    }

    //  @pyi-doc:ConfigInfo.num_selects:python/vassi/postural_features/__init__.pyi
    /// Number of selections between values in the compiled config.
    #[getter]
    fn num_selects(&self) -> usize {
        self.info.num_selects
    }

    fn __repr__(&self) -> String {
        format!(
            "ConfigInfo(num_features={}, dimensionality={}, is_static={}, required_sources={:?}, required_static_sources={:?}, num_instructions={}, num_loads={}, num_cache_loads={}, num_selects={})",
            self.info.num_features,
            self.info.dimensionality,
            self.info.is_static,
            self.info.required_sources,
            self.info.required_static_sources,
            self.info.num_instructions,
            self.info.num_loads,
            self.info.num_cache_loads,
            self.info.num_selects,
        )
    }
}

//  @pyi-doc:load_config:python/vassi/postural_features/__init__.pyi
/// Read a config file and compile it to a kernel.
#[pyfunction]
#[pyo3(name = "load_config", signature = (path))]
pub fn py_load_config(py: Python<'_>, path: PathBuf) -> PyResult<Py<PyAny>> {
    let config_kernel = config::load_config(&path)?;
    config_kernel_to_py(py, config_kernel)
}

//  @pyi-doc:load_config_str:python/vassi/postural_features/__init__.pyi
/// Compile the text of a config file to a kernel.
#[pyfunction]
#[pyo3(name = "load_config_str", signature = (source, *, name="<config>"))]
pub fn py_load_config_str(py: Python<'_>, source: &str, name: &str) -> PyResult<Py<PyAny>> {
    let config_kernel = config::load_config_str(source, name)?;
    config_kernel_to_py(py, config_kernel)
}

//  @pyi-doc:validate_config:python/vassi/postural_features/__init__.pyi
/// Read a config file and describe its kernel without compiling it.
#[pyfunction]
#[pyo3(name = "validate_config", signature = (path))]
pub fn py_validate_config(path: PathBuf) -> PyResult<PyConfigInfo> {
    let info = config::validate_config(&path)?;
    Ok(PyConfigInfo { info })
}

//  @pyi-doc:validate_config_str:python/vassi/postural_features/__init__.pyi
/// Read the text of a config file and describe its kernel without compiling it.
#[pyfunction]
#[pyo3(name = "validate_config_str", signature = (source, *, name="<config>"))]
pub fn py_validate_config_str(source: &str, name: &str) -> PyResult<PyConfigInfo> {
    let info = config::validate_config_str(source, name)?;
    Ok(PyConfigInfo { info })
}

fn config_kernel_to_py(py: Python<'_>, kernel: config::ConfigKernel) -> PyResult<Py<PyAny>> {
    match kernel {
        config::ConfigKernel::Temporal(k) => {
            let (py_kernel, base) = PyKernel::new(k);
            Ok(Py::new(py, (py_kernel, base))?.into_any())
        }
        config::ConfigKernel::Static(k) => {
            let (py_kernel, base) = PyStaticKernel::new(k);
            Ok(Py::new(py, (py_kernel, base))?.into_any())
        }
    }
}
