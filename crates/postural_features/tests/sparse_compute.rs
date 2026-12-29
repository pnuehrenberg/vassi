//! Integration tests for sparse computation (`at` parameter).

mod common;

use approx::assert_relative_eq;
use postural_features::builder::{ExprBuilder, cached_scalar, concatenate};
use postural_features::prelude::*;

fn make_test_data() -> ndarray::Array3<f64> {
    common::make_test_data(100, 5)
}

fn make_inputs(data: &ndarray::Array3<f64>) -> InputData<'_> {
    common::make_inputs("pose", data.view())
}

// =========================================================================
// Basic sparse
// =========================================================================

#[test]
fn test_sparse_basic() {
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let p1 = coords.select(&[0, 1]).unwrap();
    let p2 = coords.select(&[2, 3]).unwrap();
    let dist = p1.to(&p2, false).unwrap().magnitude();
    let kernel = dist.compile().unwrap();

    // Dense
    let dense = kernel.compute(&inputs, None).unwrap();
    assert_eq!(dense.shape(), &[100, 2, 1]);

    // Sparse
    let indices = [0, 5, 99];
    let sparse = kernel.compute(&inputs, Some(&indices)).unwrap();
    assert_eq!(sparse.shape(), &[3, 2, 1]);

    // Each sparse row should match corresponding dense row
    for (out_row, &t) in indices.iter().enumerate() {
        for k in 0..2 {
            assert_relative_eq!(
                sparse[[out_row, k, 0]],
                dense[[t, k, 0]],
                epsilon = common::EPSILON
            );
        }
    }
}

// =========================================================================
// Empty indices
// =========================================================================

#[test]
fn test_sparse_empty() {
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let dist = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let result = kernel.compute(&inputs, Some(&[])).unwrap();
    assert_eq!(result.shape(), &[0, 1, 1]);
}

// =========================================================================
// Out-of-range index
// =========================================================================

#[test]
fn test_sparse_out_of_range() {
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let dist = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let result = kernel.compute(&inputs, Some(&[0, 100]));
    assert!(result.is_err());
    let err = result.unwrap_err();
    match err {
        ComputeError::InvalidIndex { index, t_len } => {
            assert_eq!(index, 100);
            assert_eq!(t_len, 100);
        }
        other => panic!("Expected InvalidIndex, got {other:?}"),
    }
}

// =========================================================================
// Duplicate indices
// =========================================================================

#[test]
fn test_sparse_duplicate_indices() {
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let dist = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let dense = kernel.compute(&inputs, None).unwrap();
    let sparse = kernel.compute(&inputs, Some(&[5, 5, 10])).unwrap();
    assert_eq!(sparse.shape(), &[3, 1, 1]);

    // First two rows should be identical (both from t=5)
    assert_relative_eq!(
        sparse[[0, 0, 0]],
        sparse[[1, 0, 0]],
        epsilon = common::EPSILON
    );
    // And they should match the dense output at t=5
    assert_relative_eq!(
        sparse[[0, 0, 0]],
        dense[[5, 0, 0]],
        epsilon = common::EPSILON
    );
    // Third row matches dense at t=10
    assert_relative_eq!(
        sparse[[2, 0, 0]],
        dense[[10, 0, 0]],
        epsilon = common::EPSILON
    );
}

// =========================================================================
// With shift (boundary handling)
// =========================================================================

#[test]
fn test_sparse_with_shift() {
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let current = coords.select(&[0]).unwrap();
    let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let vel = current
        .to(&previous, false)
        .unwrap()
        .magnitude()
        .finalize_shift(FillMode::Edge);
    let kernel = vel.compile().unwrap();

    let dense = kernel.compute(&inputs, None).unwrap();

    // Test at boundaries: t=0 (shift boundary) and t=99 (last)
    let indices = [0, 1, 99];
    let sparse = kernel.compute(&inputs, Some(&indices)).unwrap();
    assert_eq!(sparse.shape(), &[3, 1, 1]);

    for (out_row, &t) in indices.iter().enumerate() {
        assert_relative_eq!(
            sparse[[out_row, 0, 0]],
            dense[[t, 0, 0]],
            epsilon = common::EPSILON
        );
    }
}

// =========================================================================
// With cache
// =========================================================================

#[test]
fn test_sparse_with_cache() {
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = ExprBuilder::<Point>::new("pose", 5).select(&[0]).unwrap();
    let mag = coords.to(&target, true).unwrap().magnitude().cache("m");
    let from_cache = cached_scalar("m", 5);

    let result_expr = concatenate([&mag, &from_cache]);
    let kernel = result_expr.compile().unwrap();

    let dense = kernel.compute(&inputs, None).unwrap();
    let indices = [0, 50, 99];
    let sparse = kernel.compute(&inputs, Some(&indices)).unwrap();

    assert_eq!(sparse.shape()[0], 3);
    assert_eq!(sparse.shape()[1], dense.shape()[1]);
    assert_eq!(sparse.shape()[2], dense.shape()[2]);

    let n_feats = dense.shape()[1];
    let dim = dense.shape()[2];
    for (out_row, &t) in indices.iter().enumerate() {
        for k in 0..n_feats {
            for d in 0..dim {
                assert_relative_eq!(
                    sparse[[out_row, k, d]],
                    dense[[t, k, d]],
                    epsilon = common::EPSILON,
                );
            }
        }
    }
}

// =========================================================================
// Dense compute (at = None)
// =========================================================================

#[test]
fn test_dense_compute() {
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let dist = coords
        .select(&[0, 1, 2])
        .unwrap()
        .to(&coords.select(&[3, 4, 0]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[100, 3, 1]);

    // Spot-check a few values are finite and non-negative
    for t in 0..100 {
        for k in 0..3 {
            let v = result[[t, k, 0]];
            assert!(v.is_finite(), "t={t}, k={k}: expected finite, got {v}");
            assert!(v >= 0.0, "t={t}, k={k}: magnitude should be >= 0");
        }
    }
}
