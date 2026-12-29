//! Bridges Python callables into the traits `SamplingFunction` and
//! `MultiTargetSamplingFunction`.

use std::sync::Arc;

use ndarray::Array2;
use numpy::PyArrayMethods;
use py_backed_ndarray::{array_type_error, read_array};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::category_config::CategoryConfig;
use crate::element::Element;
use crate::error::{Error, Result};
use crate::extractor::Extractor;
use crate::multi_target::fit::MultiTargetSamplingFunction;
use crate::multi_target::sampling::TargetSample;
use crate::multi_target::{MultiTarget, TargetDataset};
use crate::sampling::SamplingFunction;

use super::conversions;
use super::multi_target::{InnerMultiTarget, configs_by_target, wrap_targets};

pub struct PySamplingFunction {
    callable: Py<PyAny>,
}

impl PySamplingFunction {
    pub fn new(callable: Py<PyAny>) -> PyResult<Self> {
        Python::attach(|py| {
            if !callable.bind(py).is_callable() {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "sampling_fn must be callable",
                ));
            }
            Ok(Self { callable })
        })
    }

    /// Call the function. Returns the features and the other two elements of its
    /// result.
    fn call<'py>(
        &self,
        py: Python<'py>,
        py_container: &Bound<'py, PyAny>,
        py_extractor: &Bound<'py, PyAny>,
        random_state: u32,
    ) -> Result<(Array2<f64>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let kwargs = PyDict::new(py);
        kwargs
            .set_item("random_state", random_state)
            .map_err(Error::PythonError)?;
        let result = self
            .callable
            .bind(py)
            .call((py_container, py_extractor), Some(&kwargs))
            .map_err(Error::PythonError)?;
        let tuple = result.cast::<PyTuple>().map_err(|_| {
            Error::PythonError(PyTypeError::new_err(
                "sampling_fn must return a 3-tuple (X, y, category_config)",
            ))
        })?;
        if tuple.len() != 3 {
            return Err(Error::PythonError(PyTypeError::new_err(format!(
                "sampling_fn must return a 3-tuple, got length {}",
                tuple.len()
            ))));
        }
        let x_obj = tuple.get_item(0).map_err(Error::PythonError)?;
        let x = read_array(&x_obj, "sampling_fn X").map_err(Error::PythonError)?;
        let x: Array2<f64> = conversions::owned_copy(x.readonly().as_array());
        let y_obj = tuple.get_item(1).map_err(Error::PythonError)?;
        let cfg_obj = tuple.get_item(2).map_err(Error::PythonError)?;
        Ok((x, y_obj, cfg_obj))
    }

    /// Call the Python callable for a dataset with one set of categories.
    pub(crate) fn call_with_py_args(
        &self,
        py: Python<'_>,
        py_container: &Bound<'_, PyAny>,
        py_extractor: &Bound<'_, PyAny>,
        random_state: u32,
    ) -> Result<(Array2<f64>, Vec<u8>, Arc<CategoryConfig>)> {
        let (x, y_obj, cfg_obj) = self.call(py, py_container, py_extractor, random_state)?;
        let y: Vec<u8> = y_obj
            .cast::<numpy::PyArray1<u8>>()
            .map_err(|_| {
                let error = array_type_error("sampling_fn y", "a 1-D array of dtype uint8", &y_obj);
                Error::PythonError(conversions::with_labels_hint(error, &y_obj))
            })?
            .readonly()
            .as_array()
            .to_vec();
        let py_cfg: PyRef<'_, super::category_config::PyCategoryConfig> =
            cfg_obj.extract().map_err(|_| {
                Error::PythonError(PyTypeError::new_err(
                    "sampling_fn element 2 must be CategoryConfig",
                ))
            })?;
        Ok((x, y, Arc::clone(py_cfg.inner_arc())))
    }
}

/// A Python sampling function for one set of categories. Its calls receive the
/// Python `extractor` and the dataset that `dataset_to_python` wraps.
pub(crate) struct SamplingFunctionAdapter<F> {
    inner: PySamplingFunction,
    extractor: Py<PyAny>,
    dataset_to_python: F,
}

impl<F> SamplingFunctionAdapter<F> {
    pub(crate) fn new<D>(
        sampling_fn: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        dataset_to_python: F,
    ) -> PyResult<Self>
    where
        F: Fn(Python<'_>, &D) -> PyResult<Py<PyAny>>,
    {
        Ok(Self {
            inner: PySamplingFunction::new(sampling_fn.clone().unbind())?,
            extractor: extractor.clone().unbind(),
            dataset_to_python,
        })
    }
}

impl<D, E, F> SamplingFunction<D, E> for SamplingFunctionAdapter<F>
where
    E: Element,
    F: Fn(Python<'_>, &D) -> PyResult<Py<PyAny>>,
{
    fn sample(
        &self,
        train: &D,
        _extractor: &dyn Extractor<E>,
        random_state: u32,
    ) -> Result<(Array2<f64>, Vec<u8>, Arc<CategoryConfig>)> {
        Python::attach(|py| {
            let train = (self.dataset_to_python)(py, train).map_err(Error::PythonError)?;
            let extractor = self.extractor.bind(py);
            self.inner
                .call_with_py_args(py, train.bind(py), extractor, random_state)
        })
    }
}

/// A Python sampling function for several targets, with the extractor that its
/// calls receive.
pub(crate) struct MultiTargetSamplingAdapter {
    inner: PySamplingFunction,
    extractor: Py<PyAny>,
}

impl MultiTargetSamplingAdapter {
    pub(crate) fn new(
        sampling_fn: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: PySamplingFunction::new(sampling_fn.clone().unbind())?,
            extractor: extractor.clone().unbind(),
        })
    }

    fn draw(
        &self,
        py: Python<'_>,
        train: InnerMultiTarget,
        random_state: u32,
    ) -> Result<TargetSample> {
        let train = wrap_targets(py, train).map_err(Error::PythonError)?;
        let extractor = self.extractor.bind(py);
        let (x, y, configs) = self
            .inner
            .call(py, train.bind(py), extractor, random_state)?;
        let y = conversions::extract_target_codes(&y, "sampling_fn y");
        let category_configs = configs_by_target("sampling_fn category_config", &configs);
        Ok(TargetSample {
            x,
            y: y.map_err(Error::PythonError)?,
            category_configs: category_configs.map_err(Error::PythonError)?,
        })
    }
}

impl<D: TargetDataset + Clone> MultiTargetSamplingFunction<D> for MultiTargetSamplingAdapter
where
    MultiTarget<D>: Into<InnerMultiTarget>,
{
    fn sample(&self, train: &MultiTarget<D>, random_state: u32) -> Result<TargetSample> {
        Python::attach(|py| self.draw(py, train.clone().into(), random_state))
    }
}

#[cfg(test)]
mod sampling_fn_return_dtype_tests {
    use super::PySamplingFunction;
    use crate::error::Error;
    use crate::python::testing::init_python;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;
    use std::ffi::CString;

    /// A sampling function returning `(x_expr, y_expr, None)`. The element types of
    /// the first two are checked before the third is read.
    fn make_sampling_fn(py: Python<'_>, x_expr: &str, y_expr: &str) -> Py<PyAny> {
        let code = CString::new(format!(
            "import numpy as np\n\
             def sampling_fn(container, extractor, *, random_state=None):\n\
             \x20   return ({x_expr}, {y_expr}, None)\n"
        ))
        .expect("test source has no interior nul");
        let globals = PyDict::new(py);
        py.run(code.as_c_str(), Some(&globals), Some(&globals))
            .expect("stub definition");
        py.eval(c"sampling_fn", Some(&globals), Some(&globals))
            .expect("stub lookup")
            .unbind()
    }

    /// The error message about the arrays that a sampling function returned.
    fn rejection_message(py: Python<'_>, x_expr: &str, y_expr: &str) -> String {
        let sampling_fn =
            PySamplingFunction::new(make_sampling_fn(py, x_expr, y_expr)).expect("callable stub");
        let none = py.None();
        let result = sampling_fn.call_with_py_args(py, none.bind(py), none.bind(py), 0);
        match result {
            Ok(_) => panic!("expected the returned arrays to be rejected"),
            Err(Error::PythonError(err)) => err.value(py).to_string(),
            Err(other) => panic!("expected a Python error, got {other:?}"),
        }
    }

    #[test]
    fn x_of_the_wrong_element_type_names_the_dtype_and_what_arrived() {
        init_python();
        Python::attach(|py| {
            assert_eq!(
                rejection_message(
                    py,
                    "np.zeros((2, 3), dtype=np.float32)",
                    "np.zeros(2, dtype=np.uint8)",
                ),
                "sampling_fn X must be a 2-D array of dtype float64, \
                 got a 2-D array of dtype float32"
            );
        });
    }

    #[test]
    fn y_of_the_wrong_element_type_names_the_dtype_and_what_arrived() {
        init_python();
        Python::attach(|py| {
            assert_eq!(
                rejection_message(
                    py,
                    "np.zeros((2, 3), dtype=np.float64)",
                    "np.zeros(2, dtype=np.int64)",
                ),
                "sampling_fn y must be a 1-D array of dtype uint8, \
                 got a 1-D array of dtype int64"
            );
        });
    }
}
