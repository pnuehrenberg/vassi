//! Python bindings. The stubs in `python/vassi/postural_features` contain their documentation.

use std::sync::Arc;

use numpy::{BorrowError, PyArray, PyArrayMethods, PyReadwriteArray};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::input::InputData;
use crate::logical::{CacheReferencer, LogicalNode};
use crate::primitives::below_minimum;

mod common;
mod config;
mod enums;
mod expr;
mod input;
pub mod kernel;
mod layout;
pub mod window;

pub use expr::{
    Point, PyExpression, PyShiftedExpression, PyStaticExpression, PyUnshiftedExpression, Scalar,
    ShiftedPoint, ShiftedScalar, ShiftedVector, StaticPoint, StaticScalar, StaticVector, Vector,
};
use expr::{PyIntOrLayout, cache_load_expression};
pub use input::PyInputData;
pub use kernel::{PyBaseKernel, PyKernel, PyStaticKernel};
pub use layout::PyLayout;

// ============================================================================
// Shared helpers for InputData building and at-index parsing
// ============================================================================

/// Views of the numpy arrays as `InputData`.
///
/// A source of scalars gets the last axis of extent 1 that `InputData` stores it
/// with. The rank of every source was checked when it was added.
pub(crate) fn build_input_data(inputs: &PyInputData) -> InputData<'_> {
    InputData::from_views(
        inputs.sources().iter().map(|(name, arr)| {
            let view = arr.view();
            let view = if view.ndim() == 2 {
                view.insert_axis(ndarray::Axis(2))
            } else {
                view
            };
            let view = view
                .into_dimensionality::<ndarray::Ix3>()
                .expect("temporal sources are admitted with rank 3 or 2");
            (name.clone(), view)
        }),
        inputs.static_sources().iter().map(|(name, arr)| {
            let view = arr.view();
            let view = if view.ndim() == 1 {
                view.insert_axis(ndarray::Axis(1))
            } else {
                view
            };
            let view = view
                .into_dimensionality::<ndarray::Ix2>()
                .expect("static sources are admitted with rank 2 or 1");
            (name.clone(), view)
        }),
    )
}

/// The indices of an `at` argument, of the type int64 or uint64.
pub(crate) fn parse_at_indices<'py>(
    at: &'py Bound<'py, PyAny>,
) -> PyResult<py_backed_ndarray::SliceOrVec<'py, usize>> {
    py_backed_ndarray::extract_indices(at, "at")
}

/// An integer argument of at least `minimum`. The error of a conversion to an
/// unsigned type does not name the argument.
pub(crate) fn int_at_least<T: TryFrom<i64>>(name: &str, minimum: u32, value: i64) -> PyResult<T> {
    if value < i64::from(minimum) {
        return Err(PyValueError::new_err(below_minimum(name, minimum, value)));
    }
    T::try_from(value)
        .map_err(|_| PyOverflowError::new_err(format!("{name} is too large, got {value}")))
}

/// The arguments of the `names()` methods as unsigned integers.
pub(crate) fn name_limits(
    depth: Option<i64>,
    max_args: i64,
    max_reduce_args: i64,
) -> PyResult<(Option<usize>, usize, usize)> {
    Ok((
        depth.map(|n| int_at_least("depth", 0, n)).transpose()?,
        int_at_least("max_args", 0, max_args)?,
        int_at_least("max_reduce_args", 0, max_reduce_args)?,
    ))
}

/// The `out` argument of a call, for writing.
pub(crate) fn writable_out<'py, D: ndarray::Dimension>(
    out: &Bound<'py, PyArray<f64, D>>,
) -> PyResult<PyReadwriteArray<'py, f64, D>> {
    out.try_readwrite().map_err(|error| {
        PyValueError::new_err(match error {
            BorrowError::NotWriteable => "out is read-only",
            _ => "out shares its memory with an array that is in use",
        })
    })
}

// ============================================================================
// Concatenate function
// ============================================================================

enum ScalarKind {
    Shifted,
    Temporal,
    /// A static scalar or a number.
    Static,
}

/// The node and kind of a scalar or a number.
fn extract_scalar_item(item: &Bound<'_, PyAny>) -> PyResult<(Arc<LogicalNode>, ScalarKind)> {
    if let Ok(shifted) = item.cast::<ShiftedScalar>() {
        let node = Arc::clone(&shifted.borrow().into_super().into_super().node);
        return Ok((node, ScalarKind::Shifted));
    }
    if let Ok(scalar) = item.cast::<Scalar>() {
        let node = Arc::clone(&scalar.borrow().into_super().into_super().node);
        return Ok((node, ScalarKind::Temporal));
    }
    if let Ok(static_scalar) = item.cast::<StaticScalar>() {
        let node = Arc::clone(&static_scalar.borrow().into_super().into_super().node);
        return Ok((node, ScalarKind::Static));
    }
    if let Ok(value) = item.extract::<f64>() {
        let node = Arc::new(LogicalNode::Constant(value));
        return Ok((node, ScalarKind::Static));
    }
    Err(PyTypeError::new_err(format!(
        "concatenate items must be Scalar, ShiftedScalar, StaticScalar, or float, got {}",
        item.get_type().name()?
    )))
}

//  @pyi-doc:concatenate:python/vassi/postural_features/__init__.pyi
/// Join several scalar expressions into one.
#[pyfunction]
#[pyo3(name = "concatenate", signature = (items))]
fn py_concatenate(py: Python<'_>, items: Vec<Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
    if items.is_empty() {
        return Err(PyValueError::new_err(
            "concatenate requires at least one item",
        ));
    }

    let mut nodes: Vec<Arc<LogicalNode>> = Vec::with_capacity(items.len());
    let mut has_shifted = false;
    let mut has_unshifted = false;
    let mut all_static = true;

    for item in &items {
        let (node, kind) = extract_scalar_item(item)?;
        nodes.push(node);
        match kind {
            ScalarKind::Shifted => {
                has_shifted = true;
                all_static = false;
            }
            ScalarKind::Temporal => {
                has_unshifted = true;
                all_static = false;
            }
            ScalarKind::Static => has_unshifted = true,
        }
    }

    if has_shifted && has_unshifted {
        return Err(PyTypeError::new_err(
            "Cannot mix ShiftedScalar with Scalar, StaticScalar, or float in concatenate(); \
             finalize_shift() the shifted input(s) first",
        ));
    }

    let result = LogicalNode::concatenate_all(nodes).map_err(PyValueError::new_err)?;

    if has_shifted {
        let init = PyClassInitializer::from(PyExpression {
            node: result,
            layout: None,
        })
        .add_subclass(PyShiftedExpression)
        .add_subclass(ShiftedScalar);
        Ok(Py::new(py, init)?.into_any())
    } else if all_static {
        let init = PyClassInitializer::from(PyExpression {
            node: result,
            layout: None,
        })
        .add_subclass(PyStaticExpression)
        .add_subclass(StaticScalar);
        Ok(Py::new(py, init)?.into_any())
    } else {
        let init = PyClassInitializer::from(PyExpression {
            node: result,
            layout: None,
        })
        .add_subclass(PyUnshiftedExpression)
        .add_subclass(Scalar);
        Ok(Py::new(py, init)?.into_any())
    }
}

//  @pyi-doc:cached_scalar:python/vassi/postural_features/expressions/temporal/__init__.pyi
/// Create a reference to a cached scalar expression by name.
#[pyfunction]
#[pyo3(name = "cached_scalar", signature = (name, cardinality))]
fn py_cached_scalar(name: &str, cardinality: PyIntOrLayout<'_>) -> PyResult<Py<Scalar>> {
    cache_load_expression(name, cardinality, CacheReferencer::Scalar)
}

//  @pyi-doc:cached_vector:python/vassi/postural_features/expressions/temporal/__init__.pyi
/// Create a reference to a cached vector expression by name.
#[pyfunction]
#[pyo3(name = "cached_vector", signature = (name, cardinality))]
fn py_cached_vector(name: &str, cardinality: PyIntOrLayout<'_>) -> PyResult<Py<Vector>> {
    cache_load_expression(name, cardinality, CacheReferencer::Vector)
}

//  @pyi-doc:cached_point:python/vassi/postural_features/expressions/temporal/__init__.pyi
/// Create a reference to a cached point expression by name.
#[pyfunction]
#[pyo3(name = "cached_point", signature = (name, cardinality))]
fn py_cached_point(name: &str, cardinality: PyIntOrLayout<'_>) -> PyResult<Py<Point>> {
    cache_load_expression(name, cardinality, CacheReferencer::Point)
}

//  @pyi-doc:cached_static_scalar:python/vassi/postural_features/expressions/static/__init__.pyi
/// Create a reference to a cached static scalar expression by name.
#[pyfunction]
#[pyo3(name = "cached_static_scalar", signature = (name, cardinality))]
fn py_cached_static_scalar(
    name: &str,
    cardinality: PyIntOrLayout<'_>,
) -> PyResult<Py<StaticScalar>> {
    cache_load_expression(name, cardinality, CacheReferencer::StaticScalar)
}

//  @pyi-doc:cached_static_vector:python/vassi/postural_features/expressions/static/__init__.pyi
/// Create a reference to a cached static vector expression by name.
#[pyfunction]
#[pyo3(name = "cached_static_vector", signature = (name, cardinality))]
fn py_cached_static_vector(
    name: &str,
    cardinality: PyIntOrLayout<'_>,
) -> PyResult<Py<StaticVector>> {
    cache_load_expression(name, cardinality, CacheReferencer::StaticVector)
}

//  @pyi-doc:cached_static_point:python/vassi/postural_features/expressions/static/__init__.pyi
/// Create a reference to a cached static point expression by name.
#[pyfunction]
#[pyo3(name = "cached_static_point", signature = (name, cardinality))]
fn py_cached_static_point(name: &str, cardinality: PyIntOrLayout<'_>) -> PyResult<Py<StaticPoint>> {
    cache_load_expression(name, cardinality, CacheReferencer::StaticPoint)
}

//  @pyi-doc:registered_config_functions:python/vassi/postural_features/testing/__init__.pyi
/// List the functions that a config file can call.
#[pyfunction]
#[pyo3(name = "registered_config_functions")]
fn py_registered_config_functions() -> Vec<(String, String)> {
    crate::config::iter_function_names()
        .into_iter()
        .map(|(n, m)| (n.to_string(), m))
        .collect()
}

//  @pyi-doc:registered_config_methods:python/vassi/postural_features/testing/__init__.pyi
/// List the methods that a config file can call.
#[pyfunction]
#[pyo3(name = "registered_config_methods")]
fn py_registered_config_methods() -> Vec<(String, String)> {
    crate::config::iter_method_names()
        .into_iter()
        .map(|(k, n)| (k.to_string(), n.to_string()))
        .collect()
}

//  @pyi-doc:registered_config_properties:python/vassi/postural_features/testing/__init__.pyi
/// List the properties that a config file can read.
#[pyfunction]
#[pyo3(name = "registered_config_properties")]
fn py_registered_config_properties() -> Vec<(String, String)> {
    crate::config::iter_property_names()
        .into_iter()
        .map(|(k, n)| (k.to_string(), n.to_string()))
        .collect()
}

//  @pyi-doc:registered_config_function_params:python/vassi/postural_features/testing/__init__.pyi
/// List the parameters of each config function that can be given by position or by name.
#[pyfunction]
#[pyo3(name = "registered_config_function_params")]
fn py_registered_config_function_params() -> Vec<(String, String, Vec<String>)> {
    crate::config::iter_function_params()
        .into_iter()
        .map(|(n, m, params)| {
            (
                n.to_string(),
                m,
                params.into_iter().map(|p| p.to_string()).collect(),
            )
        })
        .collect()
}

//  @pyi-doc:registered_config_method_params:python/vassi/postural_features/testing/__init__.pyi
/// List the parameters of each config method that can be given by position or by name.
#[pyfunction]
#[pyo3(name = "registered_config_method_params")]
fn py_registered_config_method_params() -> Vec<(String, String, Vec<String>)> {
    crate::config::iter_method_params()
        .into_iter()
        .map(|(k, n, params)| {
            (
                k.to_string(),
                n.to_string(),
                params.into_iter().map(|p| p.to_string()).collect(),
            )
        })
        .collect()
}

//  @pyi-doc:registered_config_function_keywords:python/vassi/postural_features/testing/__init__.pyi
/// List the parameters of each config function that can only be given by name.
#[pyfunction]
#[pyo3(name = "registered_config_function_keywords")]
fn py_registered_config_function_keywords() -> Vec<(String, String, Vec<String>)> {
    crate::config::iter_function_keywords()
        .into_iter()
        .map(|(n, m, params)| {
            (
                n.to_string(),
                m,
                params.into_iter().map(|p| p.to_string()).collect(),
            )
        })
        .collect()
}

//  @pyi-doc:registered_config_method_keywords:python/vassi/postural_features/testing/__init__.pyi
/// List the parameters of each config method that can only be given by name.
#[pyfunction]
#[pyo3(name = "registered_config_method_keywords")]
fn py_registered_config_method_keywords() -> Vec<(String, String, Vec<String>)> {
    crate::config::iter_method_keywords()
        .into_iter()
        .map(|(k, n, params)| {
            (
                k.to_string(),
                n.to_string(),
                params.into_iter().map(|p| p.to_string()).collect(),
            )
        })
        .collect()
}

//  @pyi-doc:__module__:python/vassi/postural_features/__init__.pyi
//  @pyi-doc:__module__:python/vassi/postural_features/common/__init__.pyi
//  @pyi-doc:__module__:python/vassi/postural_features/kernel/__init__.pyi
//  @pyi-doc:__module__:python/vassi/postural_features/window/__init__.pyi
//  @pyi-doc:__module__:python/vassi/postural_features/expressions/__init__.pyi
//  @pyi-doc:__module__:python/vassi/postural_features/expressions/static/__init__.pyi
//  @pyi-doc:__module__:python/vassi/postural_features/expressions/temporal/__init__.pyi
//  @pyi-doc:__module__:python/vassi/postural_features/testing/__init__.pyi
/// Add the Python classes and functions of this crate to `m`.
pub fn register_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Base expression classes
    m.add_class::<PyExpression>()?;
    m.add_class::<PyUnshiftedExpression>()?;
    m.add_class::<PyShiftedExpression>()?;
    m.add_class::<PyStaticExpression>()?;

    // Unshifted expression types
    m.add_class::<Point>()?;
    m.add_class::<Vector>()?;
    m.add_class::<Scalar>()?;

    // Shifted expression types
    m.add_class::<ShiftedPoint>()?;
    m.add_class::<ShiftedVector>()?;
    m.add_class::<ShiftedScalar>()?;

    // Static expression types
    m.add_class::<StaticPoint>()?;
    m.add_class::<StaticVector>()?;
    m.add_class::<StaticScalar>()?;

    // Segment types
    m.add_class::<common::PyBaseSegment>()?;
    m.add_class::<common::PySegment>()?;
    m.add_class::<common::PyShiftedSegment>()?;
    m.add_class::<common::PyStaticSegment>()?;

    // Layout
    m.add_class::<PyLayout>()?;

    // Execution
    m.add_class::<PyInputData>()?;
    m.add_class::<PyBaseKernel>()?;
    m.add_class::<PyKernel>()?;
    m.add_class::<PyStaticKernel>()?;

    // Functions
    m.add_function(wrap_pyfunction!(py_concatenate, m)?)?;
    m.add_function(wrap_pyfunction!(py_cached_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(py_cached_vector, m)?)?;
    m.add_function(wrap_pyfunction!(py_cached_point, m)?)?;
    m.add_function(wrap_pyfunction!(py_cached_static_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(py_cached_static_vector, m)?)?;
    m.add_function(wrap_pyfunction!(py_cached_static_point, m)?)?;

    // Window aggregation
    m.add_class::<window::PyWindowAggregator>()?;
    m.add_class::<window::PyWindowedKernel>()?;
    m.add_function(wrap_pyfunction!(window::py_sliding_metric, m)?)?;

    // Common convenience functions
    m.add_function(wrap_pyfunction!(common::py_segment, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_distance, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_velocity, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_speed, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_angle, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_alignment, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_clamped_projection, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_segment_distance, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_angular_change, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_angular_velocity, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_angular_speed, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_projected_velocity, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_target_angles, m)?)?;
    m.add_function(wrap_pyfunction!(common::py_gradient, m)?)?;

    // Config file loading and validation
    m.add_class::<config::PyConfigInfo>()?;
    m.add_function(wrap_pyfunction!(config::py_load_config, m)?)?;
    m.add_function(wrap_pyfunction!(config::py_load_config_str, m)?)?;
    m.add_function(wrap_pyfunction!(config::py_validate_config, m)?)?;
    m.add_function(wrap_pyfunction!(config::py_validate_config_str, m)?)?;

    // The registry of the config, for tests
    m.add_function(wrap_pyfunction!(py_registered_config_functions, m)?)?;
    m.add_function(wrap_pyfunction!(py_registered_config_methods, m)?)?;
    m.add_function(wrap_pyfunction!(py_registered_config_properties, m)?)?;
    m.add_function(wrap_pyfunction!(py_registered_config_function_params, m)?)?;
    m.add_function(wrap_pyfunction!(py_registered_config_method_params, m)?)?;
    m.add_function(wrap_pyfunction!(py_registered_config_function_keywords, m)?)?;
    m.add_function(wrap_pyfunction!(py_registered_config_method_keywords, m)?)?;

    Ok(())
}
