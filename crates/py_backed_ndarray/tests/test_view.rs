mod common;

use ndarray::{Ix1, Ix2, IxDyn};
use numpy::PyArray2;
use pyo3::prelude::*;

use py_backed_ndarray::PyBackedArray;

#[test]
fn view_data_matches_c() {
    common::init_python();
    Python::attach(|py| {
        let data = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        let arr = common::make_array_c_f64(py, &[2, 3], &data);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();

        let view = backed.view();
        let flat: Vec<f64> = view.iter().copied().collect();
        assert_eq!(flat, data);
    });
}

#[test]
fn view_data_matches_f() {
    common::init_python();
    Python::attach(|py| {
        let data = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        let arr = common::make_array_f_f64(py, &[2, 3], &data);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();

        let view = backed.view();
        assert_eq!(view.len(), 6);
        let flat: Vec<f64> = view.iter().copied().collect();
        assert_eq!(flat, data);
    });
}

#[test]
fn view_shape_correct() {
    common::init_python();
    Python::attach(|py| {
        let arr =
            common::make_array_c_f64(py, &[3, 4], &(0..12).map(|i| i as f64).collect::<Vec<_>>());
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        assert_eq!(backed.view().shape(), backed.shape());
    });
}

#[test]
fn view_indexing_2d_c() {
    common::init_python();
    Python::attach(|py| {
        let data: Vec<f64> = (0..6).map(|i| i as f64).collect();
        let arr = common::make_array_c_f64(py, &[2, 3], &data);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        let view = backed.view();

        assert_eq!(view[[0, 0]], 0.0);
        assert_eq!(view[[0, 2]], 2.0);
        assert_eq!(view[[1, 0]], 3.0);
        assert_eq!(view[[1, 2]], 5.0);
    });
}

#[test]
fn view_indexing_2d_f() {
    common::init_python();
    Python::attach(|py| {
        let data: Vec<f64> = (0..6).map(|i| i as f64).collect();
        let arr = common::make_array_f_f64(py, &[2, 3], &data);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        let view = backed.view();

        assert_eq!(view[[0, 0]], 0.0);
        assert_eq!(view[[0, 2]], 2.0);
        assert_eq!(view[[1, 0]], 3.0);
        assert_eq!(view[[1, 2]], 5.0);
    });
}

#[test]
fn view_indexing_3d() {
    common::init_python();
    Python::attach(|py| {
        let data: Vec<f64> = (0..24).map(|i| i as f64).collect();
        let arr = common::make_array_c_f64(py, &[2, 3, 4], &data);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        let view = backed.view();

        assert_eq!(view[[0, 0, 0]], 0.0);
        assert_eq!(view[[0, 0, 3]], 3.0);
        assert_eq!(view[[0, 2, 3]], 11.0);
        assert_eq!(view[[1, 0, 0]], 12.0);
        assert_eq!(view[[1, 2, 3]], 23.0);
    });
}

#[test]
fn view_non_contiguous() {
    common::init_python();
    Python::attach(|py| {
        let data: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let np = py.import("numpy").unwrap();
        let arr = np
            .call_method1("array", (data,))
            .unwrap()
            .call_method1("reshape", ((4, 3),))
            .unwrap();
        let sliced = arr
            .get_item(py.eval(c"slice(None, None, 2)", None, None).unwrap())
            .unwrap();
        let sliced = sliced.cast::<PyArray2<f64>>().unwrap();

        let backed = PyBackedArray::<f64, Ix2>::new(sliced).unwrap();
        let view = backed.view();

        assert_eq!(view[[0, 0]], 0.0);
        assert_eq!(view[[0, 2]], 2.0);
        assert_eq!(view[[1, 0]], 6.0);
        assert_eq!(view[[1, 2]], 8.0);
    });
}

#[test]
fn view_i64() {
    common::init_python();
    Python::attach(|py| {
        let np = py.import("numpy").unwrap();
        let arr = np
            .call_method1("array", (vec![10_i64, 20, 30],))
            .unwrap()
            .cast_into::<numpy::PyArray1<i64>>()
            .unwrap();
        let backed = PyBackedArray::<i64, Ix1>::new(&arr).unwrap();
        let view = backed.view();
        let flat: Vec<i64> = view.iter().copied().collect();
        assert_eq!(flat, vec![10, 20, 30]);
    });
}
