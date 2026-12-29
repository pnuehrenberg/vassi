mod common;

use ndarray::IxDyn;
use pyo3::prelude::*;

use py_backed_ndarray::PyBackedArray;

#[test]
fn clone_increments_refcount() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::make_array_c_f64(py, &[3], &[1.0, 2.0, 3.0]);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        assert_eq!(backed.rust_refcount(), 1);

        let clone = backed.clone();
        assert_eq!(backed.rust_refcount(), 2);
        assert_eq!(clone.rust_refcount(), 2);
    });
}

#[test]
fn drop_clone_decrements_refcount() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::make_array_c_f64(py, &[3], &[1.0, 2.0, 3.0]);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        let clone = backed.clone();
        assert_eq!(backed.rust_refcount(), 2);

        drop(clone);
        assert_eq!(backed.rust_refcount(), 1);
    });
}

#[test]
fn clones_hold_one_reference_to_the_numpy_array() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::make_array_c_f64(py, &[3], &[1.0, 2.0, 3.0]);
        let baseline = arr.get_refcnt();

        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        let clone = backed.clone();
        assert_eq!(arr.get_refcnt(), baseline + 1);

        drop(backed);
        assert_eq!(arr.get_refcnt(), baseline + 1);
        drop(clone);
        assert_eq!(arr.get_refcnt(), baseline);
    });
}

#[test]
fn clones_share_pointer() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::make_array_c_f64(py, &[3], &[1.0, 2.0, 3.0]);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        let clone = backed.clone();

        assert_eq!(backed.as_ptr(), clone.as_ptr());
    });
}

#[test]
fn data_survives_original_drop() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::make_array_c_f64(py, &[3], &[1.0, 2.0, 3.0]);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();
        let clone = backed.clone();

        drop(backed);
        assert_eq!(clone.rust_refcount(), 1);

        let view = clone.view();
        let flat: Vec<f64> = view.iter().copied().collect();
        assert_eq!(flat, vec![1.0, 2.0, 3.0]);
    });
}

#[test]
fn multiple_clones() {
    common::init_python();
    Python::attach(|py| {
        let arr = common::make_array_c_f64(py, &[3], &[1.0, 2.0, 3.0]);
        let backed = PyBackedArray::<f64, IxDyn>::new(&arr).unwrap();

        let clones: Vec<_> = (0..10).map(|_| backed.clone()).collect();
        assert_eq!(backed.rust_refcount(), 11);

        let view = clones[9].view();
        let flat: Vec<f64> = view.iter().copied().collect();
        assert_eq!(flat, vec![1.0, 2.0, 3.0]);
    });
}
