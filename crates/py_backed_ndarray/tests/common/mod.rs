use std::ffi::CStr;
use std::sync::Once;

use numpy::PyArrayDyn;
use pyo3::prelude::*;
use pyo3::types::PyDict;

static INIT: Once = Once::new();

/// Call once per test to ensure Python is initialized.
pub fn init_python() {
    INIT.call_once(|| {
        pyo3::Python::initialize();
    });
}

/// Create a C-contiguous f64 array from flat data and shape.
#[allow(dead_code)]
pub fn make_array_c_f64<'py>(
    py: Python<'py>,
    shape: &[usize],
    data: &[f64],
) -> Bound<'py, PyArrayDyn<f64>> {
    let np = py.import("numpy").unwrap();
    let arr = np
        .call_method1("array", (data.to_vec(),))
        .unwrap()
        .call_method1("reshape", (shape.to_vec(),))
        .unwrap();
    arr.cast_into::<PyArrayDyn<f64>>().unwrap()
}

/// Create an F-contiguous f64 array from flat data and shape.
#[allow(dead_code)]
pub fn make_array_f_f64<'py>(
    py: Python<'py>,
    shape: &[usize],
    data: &[f64],
) -> Bound<'py, PyArrayDyn<f64>> {
    let np = py.import("numpy").unwrap();
    let c_arr = np
        .call_method1("array", (data.to_vec(),))
        .unwrap()
        .call_method1("reshape", (shape.to_vec(),))
        .unwrap();
    let f_arr = np.call_method("asfortranarray", (&c_arr,), None).unwrap();
    f_arr.cast_into::<PyArrayDyn<f64>>().unwrap()
}

/// Evaluate a Python expression in which `np` is numpy.
#[allow(dead_code)]
pub fn eval_numpy<'py>(py: Python<'py>, expression: &CStr) -> Bound<'py, PyAny> {
    let globals = PyDict::new(py);
    globals.set_item("np", py.import("numpy").unwrap()).unwrap();
    py.eval(expression, Some(&globals), None).unwrap()
}
