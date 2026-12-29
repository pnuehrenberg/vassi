mod common;

use ndarray::{Ix1, IxDyn};
use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use py_backed_ndarray::{
    addressable_or_copy, array_type_error, cast_array, cast_output, describe_array_like,
    extract_bool_mask, extract_indices, python_type_name, read_array,
};

/// The error a call was expected to fail with.
fn expect_error<T>(result: PyResult<T>) -> PyErr {
    match result {
        Ok(_) => panic!("expected a TypeError"),
        Err(err) => err,
    }
}

/// The text of a raised exception, without the exception class name.
fn message(py: Python<'_>, err: PyErr) -> String {
    err.value(py).to_string()
}

/// `np.array([1, 2, 3], dtype=dtype)`.
fn array_1d<'py>(py: Python<'py>, dtype: &str) -> Bound<'py, PyAny> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", dtype).unwrap();
    py.import("numpy")
        .unwrap()
        .call_method("array", (vec![1.0_f64, 2.0, 3.0],), Some(&kwargs))
        .unwrap()
}

/// `np.array([[1, 2], [3, 4]], dtype=dtype)`.
fn array_2d<'py>(py: Python<'py>, dtype: &str) -> Bound<'py, PyAny> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", dtype).unwrap();
    py.import("numpy")
        .unwrap()
        .call_method(
            "array",
            (vec![vec![1.0_f64, 2.0], vec![3.0, 4.0]],),
            Some(&kwargs),
        )
        .unwrap()
}

/// A Python list, to stand in for a caller who passed no array at all.
fn python_list(py: Python<'_>) -> Bound<'_, PyAny> {
    pyo3::types::PyList::new(py, [1.0_f64, 2.0, 3.0])
        .unwrap()
        .into_any()
}

#[test]
fn cast_array_names_the_expected_and_received_dtype() {
    common::init_python();
    Python::attach(|py| {
        let arr = array_1d(py, "int32");
        let err = expect_error(cast_array::<f64, Ix1>(&arr, "timestamps"));
        assert_eq!(
            message(py, err),
            "timestamps must be a 1-D array of dtype float64, \
             got a 1-D array of dtype int32"
        );
    });
}

#[test]
fn cast_array_names_the_received_rank() {
    common::init_python();
    Python::attach(|py| {
        let arr = array_2d(py, "float64");
        let err = expect_error(cast_array::<f64, Ix1>(&arr, "timestamps"));
        assert_eq!(
            message(py, err),
            "timestamps must be a 1-D array of dtype float64, \
             got a 2-D array of dtype float64"
        );
    });
}

#[test]
fn cast_array_names_a_non_array_by_its_python_type() {
    common::init_python();
    Python::attach(|py| {
        let values = python_list(py);
        let err = expect_error(cast_array::<f64, Ix1>(&values, "timestamps"));
        assert_eq!(
            message(py, err),
            "timestamps must be a 1-D array of dtype float64, got list"
        );
    });
}

#[test]
fn cast_array_omits_the_rank_when_any_rank_is_accepted() {
    common::init_python();
    Python::attach(|py| {
        let arr = array_2d(py, "int32");
        let err = expect_error(cast_array::<f64, IxDyn>(&arr, "data"));
        assert_eq!(
            message(py, err),
            "data must be an array of dtype float64, got a 2-D array of dtype int32"
        );
    });
}

#[test]
fn cast_array_raises_a_type_error() {
    common::init_python();
    Python::attach(|py| {
        let arr = array_1d(py, "int32");
        let err = expect_error(cast_array::<f64, Ix1>(&arr, "timestamps"));
        assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
    });
}

#[test]
fn cast_array_accepts_a_matching_array() {
    common::init_python();
    Python::attach(|py| {
        let arr = array_1d(py, "float64");
        let typed = cast_array::<f64, Ix1>(&arr, "timestamps").unwrap();
        assert_eq!(typed.readonly().as_array().to_vec(), vec![1.0, 2.0, 3.0]);
    });
}

#[test]
fn cast_array_rejects_unaligned_elements() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::eval_numpy(py, c"np.zeros(3, dtype=[('x', 'f8'), ('l', 'f4')])['x']");
        let err = expect_error(cast_array::<f64, Ix1>(&arr, "timestamps"));
        assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        assert_eq!(
            message(py, err),
            "timestamps cannot be used in place: its elements are not aligned in memory, \
             as in a field of a record array. Pass a copy (.copy()) instead"
        );
    });
}

#[test]
fn cast_array_accepts_a_reversed_array() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::eval_numpy(py, c"np.arange(3.0)[::-1]");
        let typed = cast_array::<f64, Ix1>(&arr, "timestamps").unwrap();
        assert_eq!(typed.readonly().as_array().to_vec(), vec![2.0, 1.0, 0.0]);
    });
}

#[test]
fn cast_output_returns_a_usable_array_itself() {
    common::init_python();
    Python::attach(|py| {
        let arr = array_1d(py, "float64");
        assert!(cast_output::<f64, Ix1>(&arr, "out").unwrap().is(&arr));
    });
}

#[test]
fn cast_output_asks_for_a_new_array_with_aligned_elements() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::eval_numpy(py, c"np.zeros(3, dtype=[('x', 'f8'), ('l', 'f4')])['x']");
        let err = expect_error(cast_output::<f64, Ix1>(&arr, "out"));
        assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        assert_eq!(
            message(py, err),
            "out cannot be written in place: its elements are not aligned in memory, \
             as in a field of a record array. Pass a new array (np.empty_like) instead \
             and copy the result back"
        );
    });
}

#[test]
fn addressable_or_copy_returns_a_usable_array_itself() {
    common::init_python();
    Python::attach(|py| {
        for expression in [
            c"np.arange(6.0).reshape(3, 2)",
            c"np.arange(6.0).reshape(3, 2)[::-1, ::2]",
            c"np.zeros(3, dtype=[('x', 'f8'), ('y', 'f8')])['y']",
        ] {
            let arr = common::eval_numpy(py, expression);
            let usable = addressable_or_copy(arr.cast::<PyArrayDyn<f64>>().unwrap()).unwrap();
            assert!(usable.is(&arr));
        }
    });
}

#[test]
fn addressable_or_copy_copies_unaligned_elements() {
    common::init_python();
    Python::attach(|py| {
        for expression in [
            c"np.array([((0, 1), 9), ((2, 3), 9)], dtype=[('p', 'f4', (2,)), ('c', 'u1')])['p']",
            c"np.array([((2, 3), 9), ((0, 1), 9)], dtype=[('p', 'f4', (2,)), ('c', 'u1')])['p'][::-1]",
            c"np.frombuffer(bytes(1) + np.arange(4, dtype='f4').tobytes(), 'f4', offset=1).reshape(2, 2)",
        ] {
            let arr = common::eval_numpy(py, expression);
            let usable = addressable_or_copy(arr.cast::<PyArrayDyn<f32>>().unwrap()).unwrap();
            let expected = ndarray::arr2(&[[0.0_f32, 1.0], [2.0, 3.0]]).into_dyn();
            assert_eq!(usable.readonly().as_array(), expected);
        }
    });
}

#[test]
fn read_array_returns_a_usable_array_itself() {
    common::init_python();
    Python::attach(|py| {
        let arr = array_1d(py, "float64");
        assert!(read_array::<f64, Ix1>(&arr, "timestamps").unwrap().is(&arr));
    });
}

#[test]
fn read_array_copies_unaligned_elements() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::eval_numpy(
            py,
            c"np.array([(1, 9), (2, 9), (3, 9)], dtype=[('x', 'f8'), ('l', 'f4')])['x']",
        );
        let readable = read_array::<f64, Ix1>(&arr, "timestamps").unwrap();
        assert_eq!(readable.readonly().as_array().to_vec(), [1.0, 2.0, 3.0]);
    });
}

#[test]
fn read_array_rejects_the_types_that_cast_array_rejects() {
    common::init_python();
    Python::attach(|py| {
        let arr = array_2d(py, "int32");
        let err = expect_error(read_array::<f64, Ix1>(&arr, "timestamps"));
        assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        assert_eq!(
            message(py, err),
            "timestamps must be a 1-D array of dtype float64, \
             got a 2-D array of dtype int32"
        );
    });
}

#[test]
fn array_type_error_names_a_multi_dtype_expectation() {
    common::init_python();
    Python::attach(|py| {
        let arr = array_1d(py, "float32");
        let err = array_type_error("y", "a 1-D array of dtype int64 or uint8", &arr);
        assert_eq!(
            message(py, err),
            "y must be a 1-D array of dtype int64 or uint8, got a 1-D array of dtype float32"
        );
    });
}

#[test]
fn python_type_name_names_the_type_of_any_object() {
    common::init_python();
    Python::attach(|py| {
        assert_eq!(python_type_name(&python_list(py)), "list");
        assert_eq!(python_type_name(&array_1d(py, "float64")), "ndarray");
    });
}

#[test]
fn describe_array_like_reports_rank_and_dtype() {
    common::init_python();
    Python::attach(|py| {
        assert_eq!(
            describe_array_like(&array_2d(py, "uint8")),
            "a 2-D array of dtype uint8"
        );
        assert_eq!(describe_array_like(&python_list(py)), "list");
    });
}

#[test]
fn extract_bool_mask_names_the_parameter_and_the_dtypes() {
    common::init_python();
    Python::attach(|py| {
        let arr = array_1d(py, "int64");
        let err = expect_error(extract_bool_mask(&arr, "mask"));
        assert_eq!(
            message(py, err),
            "mask must be a 1-D array of dtype bool, got a 1-D array of dtype int64"
        );
    });
}

#[test]
fn extract_indices_names_the_parameter_and_the_accepted_dtypes() {
    common::init_python();
    Python::attach(|py| {
        let arr = array_1d(py, "float64");
        let err = expect_error(extract_indices(&arr, "at"));
        assert_eq!(
            message(py, err),
            "at must be a 1-D array of dtype int64 or uint64, \
             got a 1-D array of dtype float64"
        );
    });
}

#[test]
fn extract_indices_accepts_int64_and_uint64() {
    common::init_python();
    Python::attach(|py| {
        for dtype in ["int64", "uint64"] {
            let arr = array_1d(py, dtype);
            let indices = extract_indices(&arr, "at").unwrap();
            assert_eq!(&*indices, &[1_usize, 2, 3]);
        }
    });
}

#[test]
fn extract_indices_reads_unaligned_elements() {
    common::init_python();
    Python::attach(|py| {
        for expression in [
            c"np.array([(1, 9), (2, 9), (3, 9)], dtype=[('i', 'i8'), ('l', 'f4')])['i']",
            c"np.array([(1, 9), (2, 9), (3, 9)], dtype=[('i', 'u8'), ('l', 'f4')])['i']",
            c"np.frombuffer(bytes(1) + np.arange(1, 4).tobytes(), 'i8', offset=1)",
            c"np.frombuffer(bytes(1) + np.arange(1, 4).tobytes(), 'u8', offset=1)",
        ] {
            let arr = common::eval_numpy(py, expression);
            let indices = extract_indices(&arr, "at").unwrap();
            assert_eq!(&*indices, &[1_usize, 2, 3]);
        }
    });
}
