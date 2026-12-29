//! Bridges the Python argument `balance_sample_weights`, a `bool` or a callable,
//! into the trait `WeightingFunction`.

use std::sync::Arc;

use numpy::PyArrayMethods;
use py_backed_ndarray::read_array;
use pyo3::Borrowed;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::category_config::CategoryConfig;
use crate::error::{Error, Result};
use crate::sampling::{SampleWeighting, WeightingFunction};

/// A Python callable that weights drawn training labels.
pub struct PyWeightingFunction {
    callable: Py<PyAny>,
}

impl PyWeightingFunction {
    pub fn new(callable: Py<PyAny>) -> PyResult<Self> {
        Python::attach(|py| {
            if !callable.bind(py).is_callable() {
                return Err(PyTypeError::new_err(
                    "balance_sample_weights must be a bool or a callable",
                ));
            }
            Ok(Self { callable })
        })
    }
}

impl WeightingFunction for PyWeightingFunction {
    fn weigh(&self, labels: &[u8], category_config: &Arc<CategoryConfig>) -> Result<Vec<f64>> {
        Python::attach(|py| {
            let labels_py = numpy::PyArray1::from_slice(py, labels);
            let config = super::category_config::PyCategoryConfig::from_arc(category_config);
            let kwargs = PyDict::new(py);
            kwargs
                .set_item("category_config", config)
                .map_err(Error::PythonError)?;
            let result = self
                .callable
                .bind(py)
                .call((labels_py,), Some(&kwargs))
                .map_err(Error::PythonError)?;
            let weights = read_array::<f64, ndarray::Ix1>(&result, "balance_sample_weights")
                .map_err(Error::PythonError)?
                .readonly()
                .as_array()
                .to_vec();
            Ok(weights)
        })
    }
}

/// The `balance_sample_weights` argument as it arrives from Python.
///
/// It owns the callable, because a default in `#[pyo3(signature)]` cannot borrow.
pub enum PySampleWeighting {
    Flag(bool),
    Callable(PyWeightingFunction),
}

impl PySampleWeighting {
    pub const fn balanced() -> Self {
        Self::Flag(true)
    }

    pub fn as_weighting(&self) -> SampleWeighting<'_> {
        match self {
            Self::Flag(true) => SampleWeighting::Balanced,
            Self::Flag(false) => SampleWeighting::Unweighted,
            Self::Callable(weighting) => SampleWeighting::Custom(weighting),
        }
    }
}

impl<'py> FromPyObject<'_, 'py> for PySampleWeighting {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        // This accepts a Python and a numpy bool, and nothing else.
        match obj.extract::<bool>() {
            Ok(flag) => Ok(Self::Flag(flag)),
            Err(_) => Ok(Self::Callable(PyWeightingFunction::new(
                obj.to_owned().unbind(),
            )?)),
        }
    }
}
