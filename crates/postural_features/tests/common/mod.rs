//! Shared test utilities for integration tests.

#![allow(dead_code)]

pub mod specialized;

use ndarray::{Array2, Array3, ArrayView3};
use postural_features::config::{ConfigKernel, load_config_str};
use postural_features::input::InputData;
use postural_features::kernel::Kernel;

/// Interpret a config source and return the temporal kernel it compiles to.
pub fn temporal_kernel(source: &str) -> Kernel {
    match load_config_str(source, "<test>").expect("config compiles") {
        ConfigKernel::Temporal(kernel) => kernel,
        ConfigKernel::Static(_) => panic!("expected Temporal kernel"),
    }
}

/// Compute a kernel over a single temporal source.
pub fn compute_one(kernel: &Kernel, input_name: &str, data: ArrayView3<'_, f64>) -> Array3<f64> {
    kernel
        .compute(&make_inputs(input_name, data), None)
        .expect("kernel computes")
}

/// Tolerance for floating-point comparisons.
pub const EPSILON: f64 = 1e-10;

/// Create test coordinate data with predictable values.
///
/// Values follow the pattern:
/// - x = (t * 0.1) + (n * 0.5)
/// - y = (t * 0.2) - (n * 0.3)
///
/// This ensures each (t, n) coordinate is unique and predictable.
pub fn make_test_data(t_len: usize, n_points: usize) -> Array3<f64> {
    let mut data = Array3::<f64>::zeros((t_len, n_points, 2));
    for t in 0..t_len {
        for n in 0..n_points {
            data[[t, n, 0]] = (t as f64 * 0.1) + (n as f64 * 0.5);
            data[[t, n, 1]] = (t as f64 * 0.2) - (n as f64 * 0.3);
        }
    }
    data
}

/// Create static test data (no time dimension).
///
/// Values follow the pattern:
/// - x = n * 0.5
/// - y = n * -0.3
pub fn make_static_test_data(n_points: usize) -> Array2<f64> {
    let mut data = Array2::<f64>::zeros((n_points, 2));
    for n in 0..n_points {
        data[[n, 0]] = n as f64 * 0.5;
        data[[n, 1]] = n as f64 * -0.3;
    }
    data
}

/// Create InputData with a single source.
pub fn make_inputs<'a>(name: &str, data: ArrayView3<'a, f64>) -> InputData<'a> {
    InputData::new().add(name, data).unwrap()
}

/// Compare Array3 scalar (T,N,1) with Array2 (T,N). Skips t=0 boundary row.
pub fn arrays_approx_equal_scalar(builder: &Array3<f64>, specialized: &Array2<f64>) {
    let (t_len, n_feat) = (specialized.shape()[0], specialized.shape()[1]);
    assert_eq!(builder.shape(), &[t_len, n_feat, 1]);
    for t in 1..t_len {
        for k in 0..n_feat {
            let (b, s) = (builder[[t, k, 0]], specialized[[t, k]]);
            assert!((b - s).abs() < EPSILON, "t={t}, k={k}: {b} vs {s}");
        }
    }
}

/// Compare Array3 scalar with Array2, all rows (including t=0).
pub fn arrays_approx_equal_scalar_full(builder: &Array3<f64>, specialized: &Array2<f64>) {
    let (t_len, n_feat) = (specialized.shape()[0], specialized.shape()[1]);
    assert_eq!(builder.shape(), &[t_len, n_feat, 1]);
    for t in 0..t_len {
        for k in 0..n_feat {
            let (b, s) = (builder[[t, k, 0]], specialized[[t, k]]);
            assert!((b - s).abs() < EPSILON, "t={t}, k={k}: {b} vs {s}");
        }
    }
}

/// Compare Array3 (T,N,2) with Array3 (T,N,2). Skips t=0 boundary row.
pub fn arrays_approx_equal_3d(builder: &Array3<f64>, specialized: &Array3<f64>) {
    let (t_len, n_feat) = (specialized.shape()[0], specialized.shape()[1]);
    assert_eq!(builder.shape(), &[t_len, n_feat, 2]);
    for t in 1..t_len {
        for k in 0..n_feat {
            for c in 0..2 {
                let (b, s) = (builder[[t, k, c]], specialized[[t, k, c]]);
                assert!((b - s).abs() < EPSILON, "t={t}, k={k}, c={c}: {b} vs {s}");
            }
        }
    }
}
