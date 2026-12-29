use std::sync::Arc;

use pyo3::prelude::*;

use crate::types::Timestep;

/// Convert a Timestep (int|float) from Python to Rust.
pub(crate) fn timestep_from_python(obj: &Bound<'_, pyo3::types::PyAny>) -> PyResult<Timestep> {
    if let Ok(i) = obj.extract::<i64>() {
        Ok(Timestep::Integer(i))
    } else if let Ok(f) = obj.extract::<f64>() {
        Ok(Timestep::Float(f))
    } else {
        Err(pyo3::exceptions::PyValueError::new_err(
            "timestep must be int or float",
        ))
    }
}

/// Convert a Rust Timestep to Python int|float.
pub(crate) fn timestep_to_python(py: Python<'_>, ts: &Timestep) -> PyResult<Py<PyAny>> {
    match ts {
        Timestep::Integer(i) => Ok(i.into_pyobject(py)?.into_any().unbind()),
        Timestep::Float(f) => Ok(f.into_pyobject(py)?.into_any().unbind()),
    }
}

/// Convert timestamps to a numpy array.
///
/// No transform: zero-copy via `column_slice_to_numpy`.
/// With transform: materialize via `rust_backed_numpy_array` (immutable).
pub(crate) fn timestamps_to_numpy<'py>(
    py: Python<'py>,
    inner: &super::inner_view::InnerView,
) -> PyResult<Bound<'py, pyo3::types::PyAny>> {
    let ts = inner.timestamps();
    match ts.transform() {
        None => {
            let key = inner.timestamp_key().clone();
            columnar_store::python::convert::column_slice_to_numpy(py, inner.as_collection(), &key)
        }
        Some(_) => {
            let vec = ts.to_vec();
            let len = vec.len();
            let arc = Arc::new(vec);
            let ptr = arc.as_ptr();
            // SAFETY: `ptr` points into the Vec inside `arc`. The Arc keeps the
            // memory alive as long as the numpy array exists (via ArcOwner base).
            // Shape and strides match a contiguous 1-D array of `len` f64s.
            unsafe {
                let arr = py_backed_ndarray::rust_backed_numpy_array(
                    py,
                    arc,
                    ptr,
                    ndarray::Ix1(len),
                    ndarray::Ix1(1),
                )?;
                Ok(arr.into_any())
            }
        }
    }
}

/// Convert timestamps to a numpy array without the transform.
pub(crate) fn raw_timestamps_to_numpy<'py>(
    py: Python<'py>,
    inner: &super::inner_view::InnerView,
) -> PyResult<Bound<'py, pyo3::types::PyAny>> {
    let key = inner.timestamp_key().clone();
    columnar_store::python::convert::column_slice_to_numpy(py, inner.as_collection(), &key)
}
