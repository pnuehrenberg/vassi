use std::sync::Arc;

use py_backed_ndarray::python_type_name;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use columnar_store::{CollectionView, ColumnKey, DType, Scalar, fmt_unknown_category};

use crate::error::Error;
use crate::types::{
    BackgroundFilter, Bounds, ColumnDefaults, Float, Integer, MergeCondition, PriorityOrder,
};

/// Convert group_by: list[str] | None → Vec<ColumnKey>
pub(crate) fn group_by_from_python(group_by: Option<Vec<String>>) -> Vec<ColumnKey> {
    group_by
        .unwrap_or_default()
        .into_iter()
        .map(ColumnKey::new)
        .collect()
}

/// Convert condition: list[str] | None → Option<MergeCondition>
pub(crate) fn merge_condition_from_python(
    condition: Option<Vec<String>>,
) -> Option<MergeCondition> {
    condition.map(|cols| MergeCondition::Equal(cols.into_iter().map(ColumnKey::new).collect()))
}

/// Convert priority_order: str → PriorityOrder
pub(crate) fn priority_order_from_python(order: &str) -> PyResult<PriorityOrder> {
    match order {
        "higher" => Ok(PriorityOrder::Higher),
        "lower" => Ok(PriorityOrder::Lower),
        _ => Err(PyValueError::new_err(
            "priority_order must be 'higher' or 'lower'",
        )),
    }
}

/// Convert bounds: tuple[int, int] | QuantizedIntervalTable → Bounds<Integer>
pub(crate) fn integer_bounds_from_python(bounds: &Bound<'_, PyAny>) -> PyResult<Bounds<Integer>> {
    // Try tuple first
    if let Ok(tuple) = bounds.extract::<(i64, i64)>() {
        return Ok(Bounds::Uniform(tuple.0, tuple.1));
    }
    // Try QuantizedIntervalTable
    if let Ok(table_ref) = bounds.extract::<PyRef<'_, super::table::PyQuantizedIntervalTable>>() {
        let base = table_ref.as_ref();
        let inner_table = match &base.inner {
            super::inner_table::InnerTable::Integer(t) => t.clone(),
            super::inner_table::InnerTable::Float(_) => {
                return Err(PyTypeError::new_err(
                    "expected QuantizedIntervalTable (integer), got IntervalTable (float)",
                ));
            }
        };
        return Ok(Bounds::PerGroup(inner_table));
    }
    Err(PyTypeError::new_err(
        "bounds must be (int, int) or QuantizedIntervalTable",
    ))
}

/// Convert bounds: tuple[float, float] | IntervalTable → Bounds<Float>
pub(crate) fn float_bounds_from_python(bounds: &Bound<'_, PyAny>) -> PyResult<Bounds<Float>> {
    if let Ok(tuple) = bounds.extract::<(f64, f64)>() {
        return Ok(Bounds::Uniform(tuple.0, tuple.1));
    }
    if let Ok(table_ref) = bounds.extract::<PyRef<'_, super::table::PyIntervalTable>>() {
        let base = table_ref.as_ref();
        let inner_table = match &base.inner {
            super::inner_table::InnerTable::Float(t) => t.clone(),
            super::inner_table::InnerTable::Integer(_) => {
                return Err(PyTypeError::new_err(
                    "expected IntervalTable (float), got QuantizedIntervalTable (integer)",
                ));
            }
        };
        return Ok(Bounds::PerGroup(inner_table));
    }
    Err(PyTypeError::new_err(
        "bounds must be (float, float) or IntervalTable",
    ))
}

/// Convert defaults: dict[str, int|float|str] | None → ColumnDefaults
///
/// `view` is needed to encode string values as categorical scalars, and to
/// refuse a key that is not one of its columns.
pub(crate) fn column_defaults_from_python(
    defaults: Option<&Bound<'_, PyDict>>,
    view: &CollectionView,
) -> PyResult<ColumnDefaults> {
    let Some(dict) = defaults else {
        return Ok(ColumnDefaults::new());
    };
    let mut result = ColumnDefaults::new();
    for (key, value) in dict.iter() {
        let key_str: String = key.extract()?;
        let col_key = ColumnKey::new(&key_str);
        let scalar = scalar_from_python(&value, "default", &col_key, view)?;
        result = result.with_default(key_str, scalar);
    }
    Ok(result)
}

/// Convert the value that the argument gives for the column `key` to a Scalar.
///
/// A string is encoded with the categories of the column. `argument` names the value
/// in the errors.
fn scalar_from_python(
    obj: &Bound<'_, PyAny>,
    argument: &str,
    key: &ColumnKey,
    view: &CollectionView,
) -> PyResult<Scalar> {
    let dtype = view.schema().dtype_for(key).map_err(Error::from)?;
    // Try int first (before float, since int is also extractable as float)
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(Scalar::I64(i));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(Scalar::F64(f));
    }
    let label: String = obj.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{argument} for column '{key}' must be int, float or str, got {}",
            python_type_name(obj)
        ))
    })?;
    let DType::Categorical(categories) = dtype else {
        return Err(PyTypeError::new_err(format!(
            "{argument} for column '{key}' must be a number, because that column has dtype {}, \
             got '{label}'",
            dtype.name()
        )));
    };
    let code = categories.encode(&label).map_err(|_| {
        PyValueError::new_err(format!(
            "{argument} for column '{key}': {}",
            fmt_unknown_category(&label, categories.categories())
        ))
    })?;
    Ok(Scalar::Categorical {
        code,
        dtype: Arc::clone(categories),
    })
}

/// Convert background: tuple[str, int|float|str] | None → Option<BackgroundFilter>
///
/// `view` is needed to encode string values as categorical scalars.
pub(crate) fn background_filter_from_python(
    background: Option<(String, &Bound<'_, PyAny>)>,
    view: &CollectionView,
) -> PyResult<Option<BackgroundFilter>> {
    let Some((col, val)) = background else {
        return Ok(None);
    };
    let col_key = ColumnKey::new(&col);
    let scalar = scalar_from_python(val, "background value", &col_key, view)?;
    Ok(Some(BackgroundFilter::ColumnEquals(col_key, scalar)))
}
