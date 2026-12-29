//! Python bindings for the sliding windows.

use std::sync::Arc;

use ndarray::{Ix1, Ix2, Ix3};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, ToPyArray};
use py_backed_ndarray::{cast_output, read_array};
use pyo3::PyClassInitializer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::window::WindowError;
use crate::window::types::{Aggregation, MemoryLayout};

use super::PyInputData;
use super::kernel::{PyBaseKernel, PyKernel};
use super::{build_input_data, int_at_least, name_limits, parse_at_indices, writable_out};

impl From<WindowError> for PyErr {
    fn from(err: WindowError) -> Self {
        PyValueError::new_err(err.to_string())
    }
}

fn parse_order(order: &str) -> PyResult<MemoryLayout> {
    match order {
        "C" => Ok(MemoryLayout::C),
        "F" => Ok(MemoryLayout::Fortran),
        _ => Err(PyValueError::new_err(format!(
            "order must be 'C' or 'F', got '{order}'"
        ))),
    }
}

/// Refuse the order "C" together with an output array, which has a memory layout.
/// The default "F" cannot be told apart from no order.
fn refuse_order_with_out(order: &str, out: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    if out.is_some() && order != "F" {
        return Err(PyValueError::new_err(format!(
            "order='{order}' cannot be combined with out: the result has the memory layout \
             of out. Leave out one of the two arguments"
        )));
    }
    Ok(())
}

/// An aggregation: `"min"`, `"max"`, `"mean"`, `"median"` or `("quantile", 0.25)`
fn parse_aggregation(obj: &Bound<'_, PyAny>) -> PyResult<Aggregation> {
    if let Ok(s) = obj.extract::<String>() {
        return match s.as_str() {
            "min" => Ok(Aggregation::Min),
            "max" => Ok(Aggregation::Max),
            "mean" => Ok(Aggregation::Mean),
            "median" => Ok(Aggregation::Quantile(0.5)),
            other => Err(PyValueError::new_err(format!(
                "Unknown aggregation '{other}'. Expected 'min', 'max', 'mean', 'median', or ('quantile', q)"
            ))),
        };
    }

    if let Ok(tuple) = obj.extract::<(String, f64)>() {
        return match tuple.0.as_str() {
            "quantile" => Ok(Aggregation::Quantile(tuple.1)),
            other => Err(PyValueError::new_err(format!(
                "Unknown aggregation '{other}'. Only ('quantile', q) tuples are supported"
            ))),
        };
    }

    Err(PyValueError::new_err(
        "Aggregation must be a string ('min', 'max', 'mean', 'median') or tuple ('quantile', q)",
    ))
}

//  @pyi-doc:WindowAggregator:python/vassi/postural_features/window/__init__.pyi
/// Compute statistics of features over a sliding window, for example their mean.
#[pyclass(name = "WindowAggregator")]
pub struct PyWindowAggregator {
    pub(crate) inner: crate::window::WindowAggregator,
}

#[pymethods]
impl PyWindowAggregator {
    //  @pyi-doc:WindowAggregator.__init__:python/vassi/postural_features/window/__init__.pyi
    /// Set the window size, the aggregations and the slices.
    #[new]
    #[pyo3(signature = (window_size, aggregations, slices=None, passthrough=false))]
    fn new(
        window_size: i64,
        aggregations: Vec<Bound<'_, PyAny>>,
        slices: Option<Vec<(f64, f64)>>,
        passthrough: bool,
    ) -> PyResult<Self> {
        let window_size = int_at_least("window_size", 1, window_size)?;
        let aggs: Vec<Aggregation> = aggregations
            .iter()
            .map(parse_aggregation)
            .collect::<PyResult<_>>()?;

        let inner = crate::window::WindowAggregator::new(window_size, aggs, slices)?
            .with_passthrough(passthrough);
        Ok(Self { inner })
    }

    //  @pyi-doc:WindowAggregator.aggregate:python/vassi/postural_features/window/__init__.pyi
    /// Compute the statistics of a 3-D feature array.
    #[pyo3(signature = (data, *, at=None, order="F", out=None))]
    fn aggregate<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        at: Option<&Bound<'py, PyAny>>,
        order: &str,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        refuse_order_with_out(order, out)?;
        let data = read_array::<f64, Ix3>(data, "data")?.try_readonly()?;
        let at_indices = at.map(parse_at_indices).transpose()?;
        match out {
            Some(out) => {
                let out_array = cast_output::<f64, Ix3>(out, "out")?;
                let mut out_rw = writable_out(out_array)?;
                let mut out_view = out_rw.as_array_mut();
                self.inner.aggregate_impl_into(
                    &data.as_array(),
                    at_indices.as_deref(),
                    &mut out_view,
                )?;
                drop(out_rw);
                Ok(out_array.clone())
            }
            None => {
                let layout = parse_order(order)?;
                let result =
                    self.inner
                        .aggregate_impl(&data.as_array(), at_indices.as_deref(), layout)?;
                Ok(result.to_pyarray(py))
            }
        }
    }

    //  @pyi-doc:WindowAggregator.aggregate_2d:python/vassi/postural_features/window/__init__.pyi
    /// Compute the statistics of a 2-D feature array.
    #[pyo3(signature = (data, *, at=None, order="F", out=None))]
    fn aggregate_2d<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        at: Option<&Bound<'py, PyAny>>,
        order: &str,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        refuse_order_with_out(order, out)?;
        let data = read_array::<f64, Ix2>(data, "data")?.try_readonly()?;
        let at_indices = at.map(parse_at_indices).transpose()?;
        match out {
            Some(out) => {
                let out_array = cast_output::<f64, Ix2>(out, "out")?;
                let mut out_rw = writable_out(out_array)?;
                let mut out_view = out_rw.as_array_mut();
                self.inner.aggregate_2d_into(
                    &data.as_array(),
                    at_indices.as_deref(),
                    &mut out_view,
                )?;
                drop(out_rw);
                Ok(out_array.clone())
            }
            None => {
                let layout = parse_order(order)?;
                let result =
                    self.inner
                        .aggregate_2d(&data.as_array(), at_indices.as_deref(), layout)?;
                Ok(result.to_pyarray(py))
            }
        }
    }

    //  @pyi-doc:WindowAggregator.aggregate_1d:python/vassi/postural_features/window/__init__.pyi
    /// Compute the statistics of a single scalar feature.
    #[pyo3(signature = (data, *, at=None, order="F", out=None))]
    fn aggregate_1d<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        at: Option<&Bound<'py, PyAny>>,
        order: &str,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        refuse_order_with_out(order, out)?;
        let data = read_array::<f64, Ix1>(data, "data")?.try_readonly()?;
        let at_indices = at.map(parse_at_indices).transpose()?;
        match out {
            Some(out) => {
                let out_array = cast_output::<f64, Ix2>(out, "out")?;
                let mut out_rw = writable_out(out_array)?;
                let mut out_view = out_rw.as_array_mut();
                self.inner.aggregate_1d_into(
                    &data.as_array(),
                    at_indices.as_deref(),
                    &mut out_view,
                )?;
                drop(out_rw);
                Ok(out_array.clone())
            }
            None => {
                let layout = parse_order(order)?;
                let result =
                    self.inner
                        .aggregate_1d(&data.as_array(), at_indices.as_deref(), layout)?;
                Ok(result.to_pyarray(py))
            }
        }
    }

    //  @pyi-doc:WindowAggregator.num_output_features:python/vassi/postural_features/window/__init__.pyi
    /// Return the number of output features for a number of input features.
    #[pyo3(signature = (num_input_features,))]
    fn num_output_features(&self, num_input_features: i64) -> PyResult<usize> {
        let num_input_features = int_at_least("num_input_features", 0, num_input_features)?;
        Ok(self.inner.num_output_features(num_input_features))
    }

    //  @pyi-doc:WindowAggregator.window_size:python/vassi/postural_features/window/__init__.pyi
    /// Number of timestamps in the centered window.
    #[getter]
    fn window_size(&self) -> usize {
        self.inner.window_size()
    }

    fn __repr__(&self) -> String {
        let passthrough = if self.inner.passthrough() {
            "True"
        } else {
            "False"
        };
        format!(
            "WindowAggregator(window_size={}, aggregations={:?}, slices={:?}, passthrough={})",
            self.inner.window_size(),
            self.inner.aggregation_names(),
            self.inner.slices(),
            passthrough,
        )
    }
}

// ============================================================================
// WindowedKernel
// ============================================================================

//  @pyi-doc:WindowedKernel:python/vassi/postural_features/window/__init__.pyi
/// Kernel that computes features and their statistics over a sliding window.
#[pyclass(name = "WindowedKernel", extends = PyBaseKernel)]
pub struct PyWindowedKernel {
    inner: crate::window::WindowedKernel,
}

impl PyWindowedKernel {
    pub fn inner_ref(&self) -> &crate::window::WindowedKernel {
        &self.inner
    }

    /// The Python object of a `WindowedKernel`, with the base class PyO3 needs.
    pub fn from_windowed(inner: crate::window::WindowedKernel) -> (Self, PyBaseKernel) {
        let base = PyBaseKernel {
            num_features: inner.num_features(),
            dimensionality: inner.dimensionality(),
        };
        (Self { inner }, base)
    }
}

#[pymethods]
impl PyWindowedKernel {
    //  @pyi-doc:WindowedKernel.__init__:python/vassi/postural_features/window/__init__.pyi
    /// Combine a compiled temporal kernel with a sliding-window aggregator.
    #[new]
    #[pyo3(signature = (kernel, aggregator))]
    fn __new__(
        kernel: &Bound<'_, PyKernel>,
        aggregator: &Bound<'_, PyWindowAggregator>,
    ) -> PyResult<(Self, PyBaseKernel)> {
        let k = kernel.borrow();
        let agg = aggregator.borrow();

        Ok(Self::from_windowed(crate::window::WindowedKernel::new(
            Arc::clone(&k.kernel),
            Arc::new(agg.inner.clone()),
        )))
    }

    //  @pyi-doc:WindowedKernel.compute:python/vassi/postural_features/window/__init__.pyi
    /// Compute the features and their statistics over the sliding window.
    #[pyo3(signature = (inputs, *, at=None, order="F", out=None))]
    fn compute<'py>(
        &self,
        py: Python<'py>,
        inputs: &PyInputData,
        at: Option<&Bound<'py, PyAny>>,
        order: &str,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        refuse_order_with_out(order, out)?;
        let input_data = build_input_data(inputs);
        let at_indices = at.map(parse_at_indices).transpose()?;

        match out {
            Some(out) => {
                let out_array = cast_output::<f64, Ix3>(out, "out")?;
                let mut out_rw = writable_out(out_array)?;
                let mut out_view = out_rw.as_array_mut();
                self.inner
                    .compute_into(&input_data, at_indices.as_deref(), &mut out_view)?;
                drop(out_rw);
                Ok(out_array.clone())
            }
            None => {
                let layout = parse_order(order)?;
                let result = self
                    .inner
                    .compute(&input_data, at_indices.as_deref(), layout)?;
                Ok(result.to_pyarray(py))
            }
        }
    }

    //  @pyi-doc:WindowedKernel.aggregator:python/vassi/postural_features/window/__init__.pyi
    /// The WindowAggregator that computes the statistics.
    #[getter]
    fn aggregator(&self, py: Python<'_>) -> PyResult<Py<PyWindowAggregator>> {
        let agg = PyWindowAggregator {
            inner: (**self.inner.aggregator()).clone(),
        };
        Py::new(py, agg)
    }

    //  @pyi-doc:WindowedKernel.kernel:python/vassi/postural_features/window/__init__.pyi
    /// The temporal Kernel that computes the features.
    #[getter]
    fn kernel(&self, py: Python<'_>) -> PyResult<Py<PyKernel>> {
        let (wrapper, base) = PyKernel::from_arc(Arc::clone(self.inner.kernel()));
        Py::new(py, PyClassInitializer::from(base).add_subclass(wrapper))
    }

    //  @pyi-doc:WindowedKernel.output_shape:python/vassi/postural_features/window/__init__.pyi
    /// Return the shape of the output for an input of `t_len` timestamps.
    #[pyo3(signature = (t_len,))]
    fn output_shape(&self, t_len: i64) -> PyResult<(usize, usize, usize)> {
        Ok(self.inner.output_shape(int_at_least("t_len", 0, t_len)?))
    }

    //  @pyi-doc:WindowedKernel.required_sources:python/vassi/postural_features/window/__init__.pyi
    /// Names of the temporal sources that compute() needs in its input, in sorted order.
    #[getter]
    fn required_sources(&self) -> Vec<String> {
        self.inner.required_sources().to_vec()
    }

    //  @pyi-doc:WindowedKernel.required_static_sources:python/vassi/postural_features/window/__init__.pyi
    /// Names of the static sources that compute() needs in its input, in sorted order.
    #[getter]
    fn required_static_sources(&self) -> Vec<String> {
        self.inner.required_static_sources().to_vec()
    }

    //  @pyi-doc:WindowedKernel.names:python/vassi/postural_features/window/__init__.pyi
    /// Return the names of the output features, one per feature.
    #[pyo3(signature = (*, depth=0, max_args=4, max_reduce_args=4))]
    fn names(
        &self,
        depth: Option<i64>,
        max_args: i64,
        max_reduce_args: i64,
    ) -> PyResult<Vec<String>> {
        let (depth, max_args, max_reduce_args) = name_limits(depth, max_args, max_reduce_args)?;
        self.inner
            .names(depth, max_args, max_reduce_args)
            .map_err(PyValueError::new_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "WindowedKernel(num_features={}, dimensionality={}, window_size={}, required_sources={:?})",
            self.inner.num_features(),
            self.inner.dimensionality(),
            self.inner.aggregator().window_size(),
            self.inner.required_sources()
        )
    }
}

//  @pyi-doc:sliding_metric:python/vassi/postural_features/window/__init__.pyi
/// Compute one statistic of a 1-D time series over a sliding window.
#[pyfunction]
#[pyo3(name = "sliding_metric", signature = (data, *, window_size, aggregation, at=None))]
pub fn py_sliding_metric<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    window_size: i64,
    aggregation: &Bound<'py, PyAny>,
    at: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let window_size = int_at_least("window_size", 1, window_size)?;
    let data = read_array::<f64, Ix1>(data, "data")?.try_readonly()?;
    let agg = parse_aggregation(aggregation)?;
    let wa = crate::window::WindowAggregator::new(window_size, vec![agg], None)?;

    let at_indices = at.map(parse_at_indices).transpose()?;

    let result = wa.aggregate_1d(&data.as_array(), at_indices.as_deref(), MemoryLayout::C)?;

    // (T, 1) to (T,)
    let len = result.len();
    let result_1d = result
        .into_shape_with_order(len)
        .expect("the array is in C order and has one column");
    Ok(result_1d.to_pyarray(py))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::PyWindowedKernel;
    use crate::builder::ExprBuilder;
    use crate::types::Point;
    use crate::window::{Aggregation, WindowAggregator, WindowedKernel};

    #[test]
    fn from_windowed_derives_the_base_from_the_windowed_kernel() {
        let coords = ExprBuilder::<Point>::new("pose", 5);
        let origins = coords.select(&[0, 1, 2]).unwrap();
        let targets = coords.select(&[1, 2, 3]).unwrap();
        let kernel = Arc::new(origins.to(&targets, false).unwrap().compile().unwrap());
        let aggregator = Arc::new(
            WindowAggregator::new(5, vec![Aggregation::Min, Aggregation::Max], None).unwrap(),
        );

        let windowed = WindowedKernel::new(Arc::clone(&kernel), aggregator);
        let expected_num_features = windowed.num_features();
        let expected_dimensionality = windowed.dimensionality();
        let (wrapper, base) = PyWindowedKernel::from_windowed(windowed);

        assert_eq!(base.num_features, expected_num_features);
        assert_eq!(base.dimensionality, expected_dimensionality);
        // Two aggregations of 3 features.
        assert_eq!(base.num_features, 2 * kernel.num_features());
        assert_eq!(wrapper.inner_ref().num_features(), expected_num_features);
    }
}
