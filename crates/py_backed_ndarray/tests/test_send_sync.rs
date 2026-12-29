mod common;

use std::sync::Arc;
use std::thread;

use ndarray::IxDyn;
use pyo3::prelude::*;

use py_backed_ndarray::PyBackedArray;

#[test]
fn send_to_thread() {
    common::init_python();
    let backed = Python::attach(|py| {
        let arr = common::make_array_c_f64(py, &[4], &[10.0, 20.0, 30.0, 40.0]);
        PyBackedArray::<f64, IxDyn>::new(&arr).unwrap()
    });

    let handle = thread::spawn(move || {
        let view = backed.view();
        let flat: Vec<f64> = view.iter().copied().collect();
        flat
    });

    let result = handle.join().unwrap();
    assert_eq!(result, vec![10.0, 20.0, 30.0, 40.0]);
}

#[test]
fn share_across_threads() {
    common::init_python();
    let backed = Python::attach(|py| {
        let arr = common::make_array_c_f64(py, &[4], &[10.0, 20.0, 30.0, 40.0]);
        PyBackedArray::<f64, IxDyn>::new(&arr).unwrap()
    });

    let shared = Arc::new(backed);
    let expected = vec![10.0, 20.0, 30.0, 40.0];

    let handles: Vec<_> = (0..4)
        .map(|_| {
            let shared = Arc::clone(&shared);
            let expected = expected.clone();
            thread::spawn(move || {
                let view = shared.view();
                let flat: Vec<f64> = view.iter().copied().collect();
                assert_eq!(flat, expected);
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
}
