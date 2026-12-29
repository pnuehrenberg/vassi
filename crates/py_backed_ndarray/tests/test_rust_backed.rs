mod common;

use std::ffi::CStr;
use std::sync::Arc;
use std::thread;

use ndarray::{Ix1, Ix2, Ix3, Ix4};
use numpy::{PyArray, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use py_backed_ndarray::rust_backed_numpy_array;

// ---------------------------------------------------------------------------
// Construction & data correctness
// ---------------------------------------------------------------------------

#[test]
fn contiguous_1d() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![1.0_f64, 2.0, 3.0, 4.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(4), Ix1(1)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        let flat: Vec<f64> = array.iter().copied().collect();
        assert_eq!(flat, vec![1.0, 2.0, 3.0, 4.0]);
    });
}

#[test]
fn contiguous_2d() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix2(2, 3), Ix2(3, 1)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        assert_eq!(array[[0, 0]], 1.0);
        assert_eq!(array[[0, 1]], 2.0);
        assert_eq!(array[[0, 2]], 3.0);
        assert_eq!(array[[1, 0]], 4.0);
        assert_eq!(array[[1, 1]], 5.0);
        assert_eq!(array[[1, 2]], 6.0);
    });
}

#[test]
fn contiguous_3d() {
    common::init_python();
    Python::attach(|py| {
        let data: Vec<f64> = (0..24).map(|i| i as f64).collect();
        let data = Arc::new(data);
        let ptr = data.as_ptr();
        let arr =
            unsafe { rust_backed_numpy_array(py, data, ptr, Ix3(2, 3, 4), Ix3(12, 4, 1)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        assert_eq!(array[[0, 0, 0]], 0.0);
        assert_eq!(array[[0, 0, 3]], 3.0);
        assert_eq!(array[[0, 2, 3]], 11.0);
        assert_eq!(array[[1, 0, 0]], 12.0);
        assert_eq!(array[[1, 2, 3]], 23.0);
    });
}

#[test]
fn f_contiguous_2d() {
    common::init_python();
    Python::attach(|py| {
        // F-order: columns are contiguous in memory.
        // Shape (2, 3), strides (1, 2) in element units.
        // Memory layout: [0, 1, 2, 3, 4, 5]
        // arr[0,0]=0, arr[1,0]=1, arr[0,1]=2, arr[1,1]=3, arr[0,2]=4, arr[1,2]=5
        let data = Arc::new(vec![0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix2(2, 3), Ix2(1, 2)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        assert_eq!(array[[0, 0]], 0.0);
        assert_eq!(array[[1, 0]], 1.0);
        assert_eq!(array[[0, 1]], 2.0);
        assert_eq!(array[[1, 1]], 3.0);
        assert_eq!(array[[0, 2]], 4.0);
        assert_eq!(array[[1, 2]], 5.0);
    });
}

#[test]
fn sub_slice_with_offset() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let ptr = unsafe { data.as_ptr().add(2) };
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        let flat: Vec<f64> = array.iter().copied().collect();
        assert_eq!(flat, vec![2.0, 3.0, 4.0]);
    });
}

#[test]
fn strided_view() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(4), Ix1(2)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        let flat: Vec<f64> = array.iter().copied().collect();
        assert_eq!(flat, vec![0.0, 2.0, 4.0, 6.0]);
    });
}

// ---------------------------------------------------------------------------
// Immutability
// ---------------------------------------------------------------------------

#[test]
fn array_not_writeable() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![1.0_f64, 2.0, 3.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)).unwrap() };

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
fn write_raises() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![1.0_f64, 2.0, 3.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)).unwrap() };

        let result = arr.call_method1("__setitem__", ((0,), 99.0));
        assert!(result.is_err(), "writing to a read-only array should raise");
    });
}

#[test]
fn array_cannot_be_made_writeable() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![1.0_f64, 2.0, 3.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)).unwrap() };

        let error = arr
            .getattr("flags")
            .unwrap()
            .setattr("writeable", true)
            .unwrap_err();
        assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
    });
}

// ---------------------------------------------------------------------------
// Use by numpy
// ---------------------------------------------------------------------------

/// Evaluate a Python expression in which `np` is numpy and `arr` is the array
/// `[[1, 2, 3], [4, 5, 6]]` in memory of Rust.
fn eval_with_rust_array(expression: &CStr) -> bool {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix2(2, 3), Ix2(3, 1)).unwrap() };

        let globals = PyDict::new(py);
        globals.set_item("np", py.import("numpy").unwrap()).unwrap();
        globals.set_item("arr", arr).unwrap();
        py.eval(expression, Some(&globals), None)
            .unwrap()
            .extract()
            .unwrap()
    })
}

#[test]
fn numpy_reads_shape_dtype_and_values() {
    assert!(eval_with_rust_array(
        c"arr.dtype == np.float64 and np.array_equal(arr, [[1, 2, 3], [4, 5, 6]])"
    ));
    assert!(eval_with_rust_array(
        c"np.sum(arr) == 21 and np.array_equal(arr.reshape(3, 2), [[1, 2], [3, 4], [5, 6]])"
    ));
}

#[test]
fn slice_is_a_view_and_copy_is_not() {
    assert!(eval_with_rust_array(
        c"arr[1:].base is arr and np.array_equal(arr[1:], [[4, 5, 6]])"
    ));
    assert!(eval_with_rust_array(
        c"arr.copy().flags.writeable and not np.shares_memory(arr, arr.copy())"
    ));
}

// ---------------------------------------------------------------------------
// Ownership & lifetime
// ---------------------------------------------------------------------------

#[test]
fn base_object_prevents_arc_drop() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![1.0_f64, 2.0, 3.0]);
        let data_clone = Arc::clone(&data);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)).unwrap() };

        // Drop the clone — the array should still hold the data alive.
        drop(data_clone);

        let view = arr.readonly();
        let array = view.as_array();
        let flat: Vec<f64> = array.iter().copied().collect();
        assert_eq!(flat, vec![1.0, 2.0, 3.0]);
    });
}

#[test]
fn base_object_is_set() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![1.0_f64, 2.0, 3.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)).unwrap() };

        let base = arr.getattr("base").unwrap();
        assert!(!base.is_none());
    });
}

#[test]
fn arc_refcount_reflects_numpy() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![1.0_f64, 2.0, 3.0]);
        assert_eq!(Arc::strong_count(&data), 1);

        let data_clone = Arc::clone(&data);
        assert_eq!(Arc::strong_count(&data), 2);

        let ptr = data_clone.as_ptr();
        // Move data_clone into the array — Arc count stays at 2 (data + array's ArcOwner).
        let arr = unsafe { rust_backed_numpy_array(py, data_clone, ptr, Ix1(3), Ix1(1)).unwrap() };
        assert_eq!(Arc::strong_count(&data), 2);

        // Drop the numpy array — the ArcOwner should be freed, leaving only `data`.
        drop(arr);
        assert_eq!(Arc::strong_count(&data), 1);
    });
}

#[test]
fn py_handle_survives_scope() {
    common::init_python();

    // Create array in one Python::attach scope, extract as Py handle.
    let py_arr: Py<PyArray<f64, Ix1>> = Python::attach(|py| {
        let data = Arc::new(vec![10.0_f64, 20.0, 30.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)).unwrap() };
        arr.unbind()
    });

    // Access in a new scope.
    Python::attach(|py| {
        let arr = py_arr.bind(py);
        let view = arr.readonly();
        let array = view.as_array();
        let flat: Vec<f64> = array.iter().copied().collect();
        assert_eq!(flat, vec![10.0, 20.0, 30.0]);
    });
}

// ---------------------------------------------------------------------------
// Multiple dtypes
// ---------------------------------------------------------------------------

#[test]
fn dtype_f32() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![1.0_f32, 2.0, 3.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        let flat: Vec<f32> = array.iter().copied().collect();
        assert_eq!(flat, vec![1.0_f32, 2.0, 3.0]);
    });
}

#[test]
fn dtype_i64() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![10_i64, 20, 30]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        let flat: Vec<i64> = array.iter().copied().collect();
        assert_eq!(flat, vec![10_i64, 20, 30]);
    });
}

#[test]
fn dtype_u64() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![100_u64, 200, 300]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        let flat: Vec<u64> = array.iter().copied().collect();
        assert_eq!(flat, vec![100_u64, 200, 300]);
    });
}

#[test]
fn dtype_bool() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![true, false, true]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(3), Ix1(1)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        let flat: Vec<bool> = array.iter().copied().collect();
        assert_eq!(flat, vec![true, false, true]);
    });
}

// ---------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------

#[test]
fn zero_length_array() {
    common::init_python();
    Python::attach(|py| {
        let data: Arc<Vec<f64>> = Arc::new(vec![]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix2(0, 3), Ix2(3, 1)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        assert_eq!(array.shape(), &[0, 3]);
        assert_eq!(array.len(), 0);
    });
}

#[test]
fn single_element() {
    common::init_python();
    Python::attach(|py| {
        let data = Arc::new(vec![42.0_f64]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(1), Ix1(1)).unwrap() };

        let view = arr.readonly();
        let array = view.as_array();
        assert_eq!(array[[0]], 42.0);
        assert_eq!(array.len(), 1);
    });
}

#[test]
fn large_ndim() {
    common::init_python();
    Python::attach(|py| {
        let data: Vec<f64> = (0..16).map(|i| i as f64).collect();
        let data = Arc::new(data);
        let ptr = data.as_ptr();
        let arr = unsafe {
            rust_backed_numpy_array(py, data, ptr, Ix4(2, 2, 2, 2), Ix4(8, 4, 2, 1)).unwrap()
        };

        let view = arr.readonly();
        let array = view.as_array();
        assert_eq!(array.shape(), &[2, 2, 2, 2]);
        assert_eq!(array[[0, 0, 0, 0]], 0.0);
        assert_eq!(array[[0, 0, 0, 1]], 1.0);
        assert_eq!(array[[0, 0, 1, 0]], 2.0);
        assert_eq!(array[[1, 0, 0, 0]], 8.0);
        assert_eq!(array[[1, 1, 1, 1]], 15.0);
    });
}

// ---------------------------------------------------------------------------
// Thread safety
// ---------------------------------------------------------------------------

#[test]
fn send_to_thread() {
    common::init_python();

    let py_arr: Py<PyArray<f64, Ix1>> = Python::attach(|py| {
        let data = Arc::new(vec![10.0_f64, 20.0, 30.0, 40.0]);
        let ptr = data.as_ptr();
        let arr = unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(4), Ix1(1)).unwrap() };
        arr.unbind()
    });

    let handle = thread::spawn(move || {
        Python::attach(|py| {
            let arr = py_arr.bind(py);
            let view = arr.readonly();
            let array = view.as_array();
            let flat: Vec<f64> = array.iter().copied().collect();
            flat
        })
    });

    let result = handle.join().unwrap();
    assert_eq!(result, vec![10.0, 20.0, 30.0, 40.0]);
}

#[test]
fn arc_shared_across_threads() {
    common::init_python();

    let data = Arc::new(vec![1.0_f64, 2.0, 3.0, 4.0]);
    let expected = vec![1.0_f64, 2.0, 3.0, 4.0];

    let handles: Vec<_> = (0..4)
        .map(|_| {
            let data = Arc::clone(&data);
            let expected = expected.clone();
            thread::spawn(move || {
                Python::attach(|py| {
                    let ptr = data.as_ptr();
                    let arr =
                        unsafe { rust_backed_numpy_array(py, data, ptr, Ix1(4), Ix1(1)).unwrap() };
                    let view = arr.readonly();
                    let array = view.as_array();
                    let flat: Vec<f64> = array.iter().copied().collect();
                    assert_eq!(flat, expected);
                });
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
}
