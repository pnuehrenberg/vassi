mod common;

use ndarray::{Ix1, Ix2, IxDyn};
use numpy::{PyArray1, PyArray2, PyArrayDyn};
use pyo3::prelude::*;

use py_backed_ndarray::PyBackedArray;

#[test]
fn c_contiguous_1d() {
    common::init_python();
    Python::attach(|py| {
        let data = vec![1.0_f64, 2.0, 3.0, 4.0];
        let np = py.import("numpy").unwrap();
        let arr = np.call_method1("array", (data.clone(),)).unwrap();
        let arr = arr.cast::<PyArray1<f64>>().unwrap();

        let backed = PyBackedArray::<f64, Ix1>::new(arr).unwrap();
        assert_eq!(backed.shape(), &[4]);
        assert_eq!(backed.len(), 4);
        assert_eq!(backed.ndim(), 1);
        assert!(!backed.is_empty());
    });
}

#[test]
fn c_contiguous_2d() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::make_array_c_f64(py, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        assert_eq!(backed.shape(), &[2, 3]);
        assert_eq!(backed.len(), 6);
    });
}

#[test]
fn c_contiguous_3d() {
    common::init_python();
    Python::attach(|py| {
        let data: Vec<f64> = (0..24).map(|i| i as f64).collect();
        let arr = common::make_array_c_f64(py, &[2, 3, 4], &data);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        assert_eq!(backed.shape(), &[2, 3, 4]);
        assert_eq!(backed.len(), 24);
    });
}

#[test]
fn f_contiguous_2d() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::make_array_f_f64(py, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        assert_eq!(backed.shape(), &[2, 3]);
        assert_eq!(backed.len(), 6);
    });
}

#[test]
fn f_contiguous_3d() {
    common::init_python();
    Python::attach(|py| {
        let data: Vec<f64> = (0..24).map(|i| i as f64).collect();
        let arr = common::make_array_f_f64(py, &[2, 3, 4], &data);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        assert_eq!(backed.shape(), &[2, 3, 4]);
    });
}

#[test]
fn non_contiguous_view() {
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
        assert_eq!(backed.shape(), &[2, 3]);
    });
}

#[test]
fn negative_stride_rejected() {
    common::init_python();
    Python::attach(|py| {
        let np = py.import("numpy").unwrap();
        let arr = np
            .call_method1("array", (vec![1.0_f64, 2.0, 3.0],))
            .unwrap();
        let reversed = arr
            .get_item(py.eval(c"slice(None, None, -1)", None, None).unwrap())
            .unwrap();
        let reversed = reversed.cast::<PyArray1<f64>>().unwrap();

        let result = PyBackedArray::<f64, Ix1>::new(reversed);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("negative strides"),
            "error should mention negative strides, got: {err_msg}"
        );
    });
}

/// The error of wrapping the float64 array that `expression` evaluates to.
fn rejection<'py>(py: Python<'py>, expression: &std::ffi::CStr) -> (Bound<'py, PyAny>, PyErr) {
    let array = common::eval_numpy(py, expression);
    let error = PyBackedArray::<f64, IxDyn>::new(array.cast::<PyArrayDyn<f64>>().unwrap())
        .expect_err("the array should be rejected");
    (array, error)
}

#[test]
fn errors_start_with_the_name_of_the_array() {
    common::init_python();
    Python::attach(|py| {
        for (expression, reason) in [
            (
                c"np.zeros(3, dtype=[('x', 'f8'), ('l', 'f4')])['x']",
                "its elements are not aligned in memory, as in a field of a record array",
            ),
            (
                c"np.zeros(3)[::-1]",
                "it has negative strides, as in a reversed view",
            ),
            (
                c"np.zeros((2, 2))[::-1]",
                "it has negative strides, as in a reversed view",
            ),
        ] {
            let array = common::eval_numpy(py, expression);
            let error = PyBackedArray::<f64, IxDyn>::new_named(
                array.cast::<PyArrayDyn<f64>>().unwrap(),
                "data for source 'pose'",
            )
            .expect_err("the array should be rejected");
            assert_eq!(
                error.value(py).to_string(),
                format!(
                    "data for source 'pose' cannot be used in place: {reason}. \
                     Pass a copy (.copy()) instead"
                )
            );
        }
    });
}

/// The elements of the float64 array that `expression` evaluates to, read through the wrapper.
fn wrapped_elements(py: Python<'_>, expression: &std::ffi::CStr) -> Vec<f64> {
    let array = common::eval_numpy(py, expression);
    let backed =
        PyBackedArray::<f64, IxDyn>::new(array.cast::<PyArrayDyn<f64>>().unwrap()).unwrap();
    backed.view().iter().copied().collect()
}

#[test]
fn unaligned_elements_rejected() {
    common::init_python();
    Python::attach(|py| {
        for expression in [
            // Strides of 20 bytes, no whole number of elements.
            c"np.array([((0, 1), 9), ((2, 3), 9)], dtype=[('xy', 'f8', (2,)), ('l', 'f4')])['xy']",
            // The same field with its first element at an offset of 4 bytes.
            c"np.array([(9, (0, 1)), (9, (2, 3))], dtype=[('l', 'f4'), ('xy', 'f8', (2,))])['xy']",
            // Contiguous, but starting at an odd address.
            c"np.frombuffer(bytes(1) + np.arange(4.0).tobytes(), offset=1)",
        ] {
            let (_, error) = rejection(py, expression);
            assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            assert_eq!(
                error.value(py).to_string(),
                "the array cannot be used in place: its elements are not aligned in memory, \
                 as in a field of a record array. Pass a copy (.copy()) instead"
            );
        }
    });
}

#[test]
fn rejected_array_stays_writeable() {
    common::init_python();
    Python::attach(|py| {
        for expression in [
            c"np.zeros(3, dtype=[('x', 'f8'), ('l', 'f4')])['x']",
            c"np.zeros(3)[::-1]",
        ] {
            let (array, _) = rejection(py, expression);
            let writeable = array.getattr("flags").unwrap().getattr("writeable");
            assert!(writeable.unwrap().extract::<bool>().unwrap());
        }
    });
}

#[test]
fn aligned_record_field_is_read_in_place() {
    common::init_python();
    Python::attach(|py| {
        let elements = wrapped_elements(
            py,
            c"np.array([(9, 0), (9, 1), (9, 2)], dtype=[('l', 'f8'), ('x', 'f8')])['x']",
        );
        assert_eq!(elements, [0.0, 1.0, 2.0]);
    });
}

#[test]
fn stride_of_an_axis_with_one_element_is_ignored() {
    common::init_python();
    Python::attach(|py| {
        let elements = wrapped_elements(
            py,
            c"np.array([((0, 1), 9)], dtype=[('xy', 'f8', (2,)), ('l', 'f4')])['xy']",
        );
        assert_eq!(elements, [0.0, 1.0]);
    });
}

#[test]
fn zero_length_array() {
    common::init_python();
    Python::attach(|py| {
        let np = py.import("numpy").unwrap();
        let arr = np
            .call_method1("zeros", ((0, 3),))
            .unwrap()
            .cast_into::<PyArray2<f64>>()
            .unwrap();

        let backed = PyBackedArray::<f64, Ix2>::new(&arr).unwrap();
        assert_eq!(backed.shape(), &[0, 3]);
        assert_eq!(backed.len(), 0);
        assert!(backed.is_empty());
    });
}

#[test]
fn writeable_flag_cleared() {
    common::init_python();
    Python::attach(|py| {
        let np = py.import("numpy").unwrap();
        let arr = np
            .call_method1("array", (vec![1.0_f64, 2.0, 3.0],))
            .unwrap();
        let writeable: bool = arr
            .getattr("flags")
            .unwrap()
            .getattr("writeable")
            .unwrap()
            .extract()
            .unwrap();
        assert!(writeable);

        let arr_ref = arr.cast::<PyArray1<f64>>().unwrap();
        let _backed = PyBackedArray::<f64, Ix1>::new(arr_ref).unwrap();

        let writeable: bool = arr
            .getattr("flags")
            .unwrap()
            .getattr("writeable")
            .unwrap()
            .extract()
            .unwrap();
        assert!(!writeable);
    });
}

#[test]
fn already_readonly() {
    common::init_python();
    Python::attach(|py| {
        let np = py.import("numpy").unwrap();
        let arr = np
            .call_method1("array", (vec![1.0_f64, 2.0, 3.0],))
            .unwrap();
        arr.getattr("flags")
            .unwrap()
            .setattr("writeable", false)
            .unwrap();
        let arr_ref = arr.cast::<PyArray1<f64>>().unwrap();

        let backed = PyBackedArray::<f64, Ix1>::new(arr_ref).unwrap();
        assert_eq!(backed.len(), 3);
    });
}

#[test]
fn dtype_i64() {
    common::init_python();
    Python::attach(|py| {
        let np = py.import("numpy").unwrap();
        let arr = np
            .call_method1("array", (vec![1_i64, 2, 3],))
            .unwrap()
            .cast_into::<PyArray1<i64>>()
            .unwrap();
        let backed = PyBackedArray::<i64, Ix1>::new(&arr).unwrap();
        assert_eq!(backed.shape(), &[3]);
    });
}

#[test]
fn dtype_f32() {
    common::init_python();
    Python::attach(|py| {
        let np = py.import("numpy").unwrap();
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("dtype", "float32").unwrap();
        let arr = np
            .call_method("array", (vec![1.0_f64, 2.0, 3.0],), Some(&kwargs))
            .unwrap()
            .cast_into::<PyArray1<f32>>()
            .unwrap();
        let backed = PyBackedArray::<f32, Ix1>::new(&arr).unwrap();
        assert_eq!(backed.shape(), &[3]);
    });
}

#[test]
fn dtype_u64() {
    common::init_python();
    Python::attach(|py| {
        let np = py.import("numpy").unwrap();
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("dtype", "uint64").unwrap();
        let arr = np
            .call_method("array", (vec![1_u64, 2, 3],), Some(&kwargs))
            .unwrap()
            .cast_into::<PyArray1<u64>>()
            .unwrap();
        let backed = PyBackedArray::<u64, Ix1>::new(&arr).unwrap();
        assert_eq!(backed.shape(), &[3]);
    });
}

#[test]
fn dtype_bool() {
    common::init_python();
    Python::attach(|py| {
        let np = py.import("numpy").unwrap();
        let arr = np
            .call_method1("array", (vec![true, false, true],))
            .unwrap()
            .cast_into::<PyArray1<bool>>()
            .unwrap();
        let backed = PyBackedArray::<bool, Ix1>::new(&arr).unwrap();
        assert_eq!(backed.shape(), &[3]);
    });
}
