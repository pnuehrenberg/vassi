//! Python bindings for the compiled kernels.

use std::sync::Arc;

use ndarray::Ix3;
use numpy::{PyArray2, PyArray3, ToPyArray};
use py_backed_ndarray::cast_output;
use pyo3::prelude::*;

use crate::input::InputError;
use crate::kernel::{ComputeError, Kernel, StaticKernel};

use super::input::PyInputData;
use super::{build_input_data, int_at_least, name_limits, parse_at_indices, writable_out};

impl From<ComputeError> for PyErr {
    fn from(err: ComputeError) -> Self {
        pyo3::exceptions::PyValueError::new_err(err.to_string())
    }
}

impl From<InputError> for PyErr {
    fn from(err: InputError) -> Self {
        pyo3::exceptions::PyValueError::new_err(err.to_string())
    }
}

//  @pyi-doc:BaseKernel:python/vassi/postural_features/kernel/__init__.pyi
/// Base class of all kernels, the compiled form of expressions.
#[pyclass(name = "BaseKernel", subclass)]
pub struct PyBaseKernel {
    pub(crate) num_features: usize,
    /// 1 for scalars, 2 for vectors
    pub(crate) dimensionality: usize,
}

#[pymethods]
impl PyBaseKernel {
    //  @pyi-doc:BaseKernel.num_features:python/vassi/postural_features/kernel/__init__.pyi
    /// Number of output features.
    #[getter]
    fn num_features(&self) -> usize {
        self.num_features
    }

    //  @pyi-doc:BaseKernel.dimensionality:python/vassi/postural_features/kernel/__init__.pyi
    /// Number of values per feature, `1` for scalars and `2` for points and vectors.
    #[getter]
    fn dimensionality(&self) -> usize {
        self.dimensionality
    }
}

//  @pyi-doc:Kernel:python/vassi/postural_features/kernel/__init__.pyi
/// Kernel that computes features from temporal sources.
#[pyclass(name = "Kernel", extends = PyBaseKernel)]
pub struct PyKernel {
    pub(crate) kernel: Arc<Kernel>,
}

impl PyKernel {
    pub fn kernel_arc(&self) -> &Arc<Kernel> {
        &self.kernel
    }

    pub fn new(kernel: Kernel) -> (Self, PyBaseKernel) {
        Self::from_arc(Arc::new(kernel))
    }

    /// The Python object of a kernel that is shared, with the base class PyO3 needs.
    pub fn from_arc(kernel: Arc<Kernel>) -> (Self, PyBaseKernel) {
        let base = PyBaseKernel {
            num_features: kernel.num_features(),
            dimensionality: kernel.dimensionality(),
        };
        (Self { kernel }, base)
    }
}

#[pymethods]
impl PyKernel {
    //  @pyi-doc:Kernel.compute:python/vassi/postural_features/kernel/__init__.pyi
    /// Compute the features from the arrays in `inputs`.
    #[pyo3(signature = (inputs, *, at = None, out = None))]
    fn compute<'py>(
        &self,
        py: Python<'py>,
        inputs: &PyInputData,
        at: Option<&Bound<'py, PyAny>>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let input_data = build_input_data(inputs);
        let at_indices = at.map(parse_at_indices).transpose()?;

        match out {
            Some(out) => {
                let out_array = cast_output::<f64, Ix3>(out, "out")?;
                let mut out_rw = writable_out(out_array)?;
                let mut out_view = out_rw.as_array_mut();
                self.kernel
                    .compute_into(&input_data, at_indices.as_deref(), &mut out_view)?;
                drop(out_rw);
                Ok(out_array.clone())
            }
            None => {
                let result = self.kernel.compute(&input_data, at_indices.as_deref())?;
                Ok(result.to_pyarray(py))
            }
        }
    }

    //  @pyi-doc:Kernel.output_shape:python/vassi/postural_features/kernel/__init__.pyi
    /// Return the shape of the output for an input of `t_len` timestamps.
    #[pyo3(signature = (t_len))]
    fn output_shape(&self, t_len: i64) -> PyResult<(usize, usize, usize)> {
        Ok(self.kernel.output_shape(int_at_least("t_len", 0, t_len)?))
    }

    //  @pyi-doc:Kernel.required_sources:python/vassi/postural_features/kernel/__init__.pyi
    /// Names of the temporal sources that `compute` needs in its input, in sorted order.
    #[getter]
    fn required_sources(&self) -> Vec<String> {
        self.kernel.required_sources().to_vec()
    }

    //  @pyi-doc:Kernel.required_static_sources:python/vassi/postural_features/kernel/__init__.pyi
    /// Names of the static sources that `compute` needs in its input, in sorted order.
    #[getter]
    fn required_static_sources(&self) -> Vec<String> {
        self.kernel.required_static_sources().to_vec()
    }

    //  @pyi-doc:Kernel.names:python/vassi/postural_features/kernel/__init__.pyi
    /// Return the names of the output features, one per feature.
    #[pyo3(signature = (*, depth=0, max_args=4, max_reduce_args=4))]
    fn names(
        &self,
        depth: Option<i64>,
        max_args: i64,
        max_reduce_args: i64,
    ) -> PyResult<Vec<String>> {
        let (depth, max_args, max_reduce_args) = name_limits(depth, max_args, max_reduce_args)?;
        self.kernel
            .names(depth, max_args, max_reduce_args)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "Kernel(num_features={}, dimensionality={}, required_sources={:?}, required_static_sources={:?})",
            self.kernel.num_features(),
            self.kernel.dimensionality(),
            self.kernel.required_sources(),
            self.kernel.required_static_sources()
        )
    }
}

//  @pyi-doc:StaticKernel:python/vassi/postural_features/kernel/__init__.pyi
/// Kernel that computes features from static sources.
#[pyclass(name = "StaticKernel", extends = PyBaseKernel)]
pub struct PyStaticKernel {
    pub(crate) kernel: StaticKernel,
}

impl PyStaticKernel {
    pub fn new(kernel: StaticKernel) -> (Self, PyBaseKernel) {
        let base = PyBaseKernel {
            num_features: kernel.num_features(),
            dimensionality: kernel.dimensionality(),
        };
        (Self { kernel }, base)
    }
}

#[pymethods]
impl PyStaticKernel {
    //  @pyi-doc:StaticKernel.compute:python/vassi/postural_features/kernel/__init__.pyi
    /// Compute the features from the static arrays in `inputs`.
    #[pyo3(signature = (inputs))]
    fn compute<'py>(
        &self,
        py: Python<'py>,
        inputs: &PyInputData,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let input_data = build_input_data(inputs);
        let result = self.kernel.compute(&input_data)?;
        Ok(result.to_pyarray(py))
    }

    //  @pyi-doc:StaticKernel.output_shape:python/vassi/postural_features/kernel/__init__.pyi
    /// Shape of the output, `(num_features, dimensionality)`.
    #[getter]
    fn output_shape(&self) -> (usize, usize) {
        self.kernel.output_shape()
    }

    //  @pyi-doc:StaticKernel.required_static_sources:python/vassi/postural_features/kernel/__init__.pyi
    /// Names of the static sources that `compute` needs in its input, in sorted order.
    #[getter]
    fn required_static_sources(&self) -> Vec<String> {
        self.kernel.required_static_sources().to_vec()
    }

    //  @pyi-doc:StaticKernel.names:python/vassi/postural_features/kernel/__init__.pyi
    /// Return the names of the output features, one per feature.
    #[pyo3(signature = (*, depth=0, max_args=4, max_reduce_args=4))]
    fn names(
        &self,
        depth: Option<i64>,
        max_args: i64,
        max_reduce_args: i64,
    ) -> PyResult<Vec<String>> {
        let (depth, max_args, max_reduce_args) = name_limits(depth, max_args, max_reduce_args)?;
        self.kernel
            .names(depth, max_args, max_reduce_args)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticKernel(num_features={}, dimensionality={}, required_static_sources={:?})",
            self.kernel.num_features(),
            self.kernel.dimensionality(),
            self.kernel.required_static_sources()
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::PyKernel;
    use crate::builder::ExprBuilder;
    use crate::kernel::Kernel;
    use crate::types::Point;

    /// Three features of two components: the two counts differ.
    fn vector_kernel() -> Kernel {
        let coords = ExprBuilder::<Point>::new("pose", 5);
        let origins = coords.select(&[0, 1, 2]).unwrap();
        let targets = coords.select(&[1, 2, 3]).unwrap();
        origins.to(&targets, false).unwrap().compile().unwrap()
    }

    #[test]
    fn from_arc_derives_the_base_from_the_kernel() {
        let kernel = Arc::new(vector_kernel());

        let (wrapper, base) = PyKernel::from_arc(Arc::clone(&kernel));

        assert_eq!(base.num_features, 3);
        assert_eq!(base.dimensionality, 2);
        assert_eq!(wrapper.kernel_arc().num_features(), 3);
        assert_eq!(wrapper.kernel_arc().dimensionality(), 2);
    }

    #[test]
    fn from_arc_shares_the_handle_it_is_given() {
        let kernel = Arc::new(vector_kernel());
        assert_eq!(Arc::strong_count(&kernel), 1);

        let (wrapper, _base) = PyKernel::from_arc(Arc::clone(&kernel));

        assert_eq!(Arc::strong_count(&kernel), 2);
        assert!(Arc::ptr_eq(wrapper.kernel_arc(), &kernel));
    }

    #[test]
    fn new_derives_the_base_from_the_kernel_it_takes_by_value() {
        let (wrapper, base) = PyKernel::new(vector_kernel());

        assert_eq!(base.num_features, 3);
        assert_eq!(base.dimensionality, 2);
        assert_eq!(Arc::strong_count(wrapper.kernel_arc()), 1);
    }
}
