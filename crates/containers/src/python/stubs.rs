use std::sync::Arc;

use py_backed_ndarray::python_type_name;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyMapping;
use trajectory::{Quantized, TrajectoryView};

use crate::category_config::CategoryConfig;

use super::category_config::PyCategoryConfig;

/// The trajectory that the caller passes in `argument`.
pub(crate) fn extract_quantized_trajectory(
    obj: &Bound<'_, PyAny>,
    argument: &str,
) -> PyResult<TrajectoryView<Quantized>> {
    let view = obj.extract::<PyRef<'_, trajectory::python::timestamped::PyTimestampedView>>();
    let quantized = view
        .as_ref()
        .ok()
        .and_then(|v| v.inner_ref().as_quantized());
    quantized.cloned().ok_or_else(|| {
        let how = if view.is_ok() {
            ". The method quantize of a trajectory returns one"
        } else {
            ""
        };
        PyTypeError::new_err(format!(
            "{argument} must be a QuantizedTrajectoryView, got {}{how}",
            python_type_name(obj)
        ))
    })
}

pub(crate) fn wrap_quantized_trajectory(
    py: Python<'_>,
    traj: TrajectoryView<Quantized>,
) -> PyResult<Py<trajectory::python::trajectory_view::PyQuantizedTrajectoryView>> {
    trajectory::python::trajectory_view::new_quantized(
        py,
        trajectory::python::inner_view::InnerView::Quantized(traj),
    )
}

/// The argument `category_config`.
pub(crate) fn extract_category_config(obj: &Bound<'_, PyAny>) -> PyResult<Arc<CategoryConfig>> {
    if let Ok(config) = obj.extract::<PyRef<'_, PyCategoryConfig>>() {
        return Ok(Arc::clone(config.inner_arc()));
    }
    if let Ok((dtype, background)) = obj.extract::<(Bound<'_, PyAny>, String)>() {
        let config = PyCategoryConfig::from_dtype(&dtype, &background)?;
        return Ok(Arc::clone(config.inner_arc()));
    }
    Err(PyTypeError::new_err(format!(
        "category_config must be a CategoryConfig or a pair (CategoricalDType, background), \
         got {}",
        python_type_name(obj)
    )))
}

/// The argument `category_config` of `predict` for one set of categories.
pub(crate) fn extract_prediction_config(obj: &Bound<'_, PyAny>) -> PyResult<Arc<CategoryConfig>> {
    if obj.cast::<PyMapping>().is_ok() {
        return Err(PyTypeError::new_err(
            "category_config must be one configuration here, got a mapping by target. To \
             predict several targets, annotate a Dataset for them first: \
             dataset.with_annotations({}, category_config=configs, gaps=\"unlabeled\")\
             .predict(model, extractor, category_config=configs)",
        ));
    }
    extract_category_config(obj)
}

/// The argument `observations`.
pub(crate) fn extract_integer_interval_table(
    obj: &Bound<'_, PyAny>,
) -> PyResult<tabular_intervals::IntervalTable<tabular_intervals::Integer>> {
    let py_ref = obj
        .extract::<PyRef<'_, tabular_intervals::python::table::PyIntervalTableBase>>()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "observations must be a QuantizedIntervalTable or an IntervalTable, got {}",
                python_type_name(obj)
            ))
        })?;
    let inner = py_ref.inner_ref();
    // Float bounds are taken where all of them are whole numbers.
    Ok(inner.to_integer()?)
}
