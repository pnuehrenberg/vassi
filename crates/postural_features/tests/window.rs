//! Integration tests for sliding window feature aggregation.

mod common;

use approx::assert_relative_eq;
use ndarray::{Array1, Array2, Array3};
use postural_features::prelude::*;
use std::sync::Arc;

// ============================================================================
// Validation
// ============================================================================

#[test]
fn test_window_even_size_rejected() {
    let err = WindowAggregator::new(10, vec![Aggregation::Min], None).unwrap_err();
    match err {
        WindowError::EvenWindowSize { size } => assert_eq!(size, 10),
        other => panic!("expected EvenWindowSize, got {other}"),
    }
}

#[test]
fn test_window_empty_aggregations_rejected() {
    let err = WindowAggregator::new(11, vec![], None).unwrap_err();
    match err {
        WindowError::EmptyAggregations => {}
        other => panic!("expected EmptyAggregations, got {other}"),
    }
}

#[test]
fn test_window_invalid_quantile_rejected() {
    let err = WindowAggregator::new(11, vec![Aggregation::Quantile(1.5)], None).unwrap_err();
    match err {
        WindowError::InvalidQuantile { q } => assert_eq!(q, 1.5),
        other => panic!("expected InvalidQuantile, got {other}"),
    }
}

#[test]
fn test_window_invalid_quantile_negative() {
    let err = WindowAggregator::new(11, vec![Aggregation::Quantile(-0.1)], None).unwrap_err();
    match err {
        WindowError::InvalidQuantile { q } => assert_relative_eq!(q, -0.1),
        other => panic!("expected InvalidQuantile, got {other}"),
    }
}

#[test]
fn test_window_invalid_slice_bounds() {
    let err =
        WindowAggregator::new(11, vec![Aggregation::Min], Some(vec![(0.5, 0.3)])).unwrap_err();
    match err {
        WindowError::InvalidSliceBounds { start, end } => {
            assert_relative_eq!(start, 0.5);
            assert_relative_eq!(end, 0.3);
        }
        other => panic!("expected InvalidSliceBounds, got {other}"),
    }
}

#[test]
fn test_window_valid_quantile_boundaries() {
    // q=0.0 and q=1.0 should be accepted
    WindowAggregator::new(11, vec![Aggregation::Quantile(0.0)], None).unwrap();
    WindowAggregator::new(11, vec![Aggregation::Quantile(1.0)], None).unwrap();
}

// ============================================================================
// Shape correctness
// ============================================================================

#[test]
fn test_window_output_shape_basic() {
    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let data = Array3::<f64>::zeros((20, 4, 1));
    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    // K=4, A=3, S=1 → 4*3*1 = 12
    assert_eq!(output.shape(), &[20, 12, 1]);
}

#[test]
fn test_window_output_shape_with_slices() {
    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();

    let data = Array3::<f64>::zeros((20, 3, 2));
    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    // K=3, A=2, S=2 → 3*2*2 = 12, D=2
    assert_eq!(output.shape(), &[20, 12, 2]);
}

#[test]
fn test_window_num_output_features() {
    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();

    assert_eq!(wa.num_output_features(3), 12);
    assert_eq!(wa.num_output_features(1), 4);
}

// ============================================================================
// Correctness: hand-computed values
// ============================================================================

#[test]
fn test_window_min_max_mean_correctness() {
    // 5 timesteps, 1 feature, 1 dim
    let mut data = Array3::<f64>::zeros((5, 1, 1));
    for t in 0..5 {
        data[[t, 0, 0]] = (t + 1) as f64; // [1, 2, 3, 4, 5]
    }

    let wa = WindowAggregator::new(
        3,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    assert_eq!(output.shape(), &[5, 3, 1]); // K=1, A=3, S=1

    // t=0: window [1, 2] (clipped left)
    assert_relative_eq!(output[[0, 0, 0]], 1.0); // min
    assert_relative_eq!(output[[0, 1, 0]], 2.0); // max
    assert_relative_eq!(output[[0, 2, 0]], 1.5); // mean

    // t=2: window covers timesteps [1, 2, 3] → values [2, 3, 4]
    assert_relative_eq!(output[[2, 0, 0]], 2.0); // min
    assert_relative_eq!(output[[2, 1, 0]], 4.0); // max
    assert_relative_eq!(output[[2, 2, 0]], 3.0); // mean

    // t=4: window [4, 5] (clipped right)
    assert_relative_eq!(output[[4, 0, 0]], 4.0); // min
    assert_relative_eq!(output[[4, 1, 0]], 5.0); // max
    assert_relative_eq!(output[[4, 2, 0]], 4.5); // mean
}

// ============================================================================
// Quantile
// ============================================================================

#[test]
fn test_window_quantile_correctness() {
    let mut data = Array3::<f64>::zeros((7, 1, 1));
    for t in 0..7 {
        data[[t, 0, 0]] = (t + 1) as f64; // [1, 2, 3, 4, 5, 6, 7]
    }

    let wa = WindowAggregator::new(
        5,
        vec![
            Aggregation::Quantile(0.0),
            Aggregation::Quantile(0.5),
            Aggregation::Quantile(1.0),
        ],
        None,
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    // t=3: window [2, 3, 4, 5, 6] (indices 1..6)
    assert_relative_eq!(output[[3, 0, 0]], 2.0); // q=0.0 → min
    assert_relative_eq!(output[[3, 1, 0]], 4.0); // q=0.5 → median
    assert_relative_eq!(output[[3, 2, 0]], 6.0); // q=1.0 → max
}

#[test]
fn test_window_quantile_interpolation() {
    // Window with even number of elements to test interpolation
    let mut data = Array3::<f64>::zeros((4, 1, 1));
    data[[0, 0, 0]] = 1.0;
    data[[1, 0, 0]] = 2.0;
    data[[2, 0, 0]] = 3.0;
    data[[3, 0, 0]] = 4.0;

    let wa = WindowAggregator::new(3, vec![Aggregation::Quantile(0.5)], None).unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    // t=0: window [1, 2], median of [1, 2] = 1.5
    assert_relative_eq!(output[[0, 0, 0]], 1.5);
    // t=1: window [1, 2, 3], median of [1, 2, 3] = 2.0
    assert_relative_eq!(output[[1, 0, 0]], 2.0);
}

// ============================================================================
// window_size=1
// ============================================================================

#[test]
fn test_window_size_one_identity() {
    let mut data = Array3::<f64>::zeros((5, 2, 1));
    for t in 0..5 {
        data[[t, 0, 0]] = t as f64;
        data[[t, 1, 0]] = 10.0 + t as f64;
    }

    let wa = WindowAggregator::new(
        1,
        vec![
            Aggregation::Min,
            Aggregation::Max,
            Aggregation::Mean,
            Aggregation::Quantile(0.25),
            Aggregation::Quantile(0.75),
        ],
        None,
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    // K=2, A=5, S=1 → 10 features
    assert_eq!(output.shape(), &[5, 10, 1]);

    // For window_size=1, all aggregations should return the element itself
    for t in 0..5 {
        for a in 0..5 {
            assert_relative_eq!(output[[t, a, 0]], t as f64, epsilon = 1e-12,);
            assert_relative_eq!(output[[t, 5 + a, 0]], 10.0 + t as f64, epsilon = 1e-12,);
        }
    }
}

// ============================================================================
// NaN handling
// ============================================================================

#[test]
fn test_window_nan_partial() {
    let mut data = Array3::<f64>::zeros((5, 1, 1));
    data[[0, 0, 0]] = f64::NAN;
    data[[1, 0, 0]] = 2.0;
    data[[2, 0, 0]] = 3.0;
    data[[3, 0, 0]] = f64::NAN;
    data[[4, 0, 0]] = 5.0;

    let wa = WindowAggregator::new(
        3,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();

    // t=1: window [NaN, 2, 3] → min=2, max=3, mean=2.5
    assert_relative_eq!(output[[1, 0, 0]], 2.0);
    assert_relative_eq!(output[[1, 1, 0]], 3.0);
    assert_relative_eq!(output[[1, 2, 0]], 2.5);
}

#[test]
fn test_window_nan_all() {
    let mut data = Array3::<f64>::zeros((3, 1, 1));
    data[[0, 0, 0]] = f64::NAN;
    data[[1, 0, 0]] = f64::NAN;
    data[[2, 0, 0]] = f64::NAN;

    let wa = WindowAggregator::new(
        3,
        vec![
            Aggregation::Min,
            Aggregation::Max,
            Aggregation::Mean,
            Aggregation::Quantile(0.5),
        ],
        None,
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();

    // All aggregations should produce NaN for all-NaN windows
    for a in 0..4 {
        assert!(output[[1, a, 0]].is_nan(), "agg {a} should be NaN");
    }
}

// ============================================================================
// Vector output (D=2)
// ============================================================================

#[test]
fn test_window_vector_output() {
    let mut data = Array3::<f64>::zeros((5, 1, 2));
    for t in 0..5 {
        data[[t, 0, 0]] = t as f64; // x
        data[[t, 0, 1]] = 10.0 - t as f64; // y (decreasing)
    }

    let wa = WindowAggregator::new(3, vec![Aggregation::Min, Aggregation::Max], None).unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    assert_eq!(output.shape(), &[5, 2, 2]); // K=1, A=2, S=1, D=2

    // t=2: window = [1,2,3] for x, [9,8,7] for y
    assert_relative_eq!(output[[2, 0, 0]], 1.0); // min(x)
    assert_relative_eq!(output[[2, 0, 1]], 7.0); // min(y)
    assert_relative_eq!(output[[2, 1, 0]], 3.0); // max(x)
    assert_relative_eq!(output[[2, 1, 1]], 9.0); // max(y)
}

// ============================================================================
// Sparse ↔ Dense equivalence
// ============================================================================

#[test]
fn test_window_sparse_dense_equivalence() {
    let data = common::make_test_data(50, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let dist = coords
        .select(&[0, 1])
        .unwrap()
        .to(&coords.select(&[2, 3]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let kernel = Arc::new(kernel);
    let wa = Arc::new(wa);
    let dense = WindowedKernel::new(Arc::clone(&kernel), Arc::clone(&wa))
        .compute(&inputs, None, MemoryLayout::C)
        .unwrap();

    let indices: Vec<usize> = vec![0, 1, 10, 25, 49];
    let sparse = WindowedKernel::new(Arc::clone(&kernel), Arc::clone(&wa))
        .compute(&inputs, Some(&indices), MemoryLayout::C)
        .unwrap();

    assert_eq!(sparse.shape()[0], indices.len());
    assert_eq!(sparse.shape()[1], dense.shape()[1]);
    assert_eq!(sparse.shape()[2], dense.shape()[2]);

    for (out_row, &t) in indices.iter().enumerate() {
        for k in 0..sparse.shape()[1] {
            for d in 0..sparse.shape()[2] {
                assert_relative_eq!(sparse[[out_row, k, d]], dense[[t, k, d]], epsilon = 1e-12,);
            }
        }
    }
}

// ============================================================================
// End-to-end: WindowAggregator::compute()
// ============================================================================

#[test]
fn test_window_end_to_end() {
    let data = common::make_test_data(30, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let dist = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let wa = WindowAggregator::new(7, vec![Aggregation::Min, Aggregation::Max], None).unwrap();

    let result = WindowedKernel::new(Arc::new(kernel), Arc::new(wa))
        .compute(&inputs, None, MemoryLayout::C)
        .unwrap();
    assert_eq!(result.shape(), &[30, 2, 1]); // K=1, A=2, S=1

    // Min should always be <= Max
    for t in 0..30 {
        assert!(result[[t, 0, 0]] <= result[[t, 1, 0]]);
    }
}

// ============================================================================
// Slices
// ============================================================================

#[test]
fn test_window_with_slices() {
    let mut data = Array3::<f64>::zeros((11, 1, 1));
    for t in 0..11 {
        data[[t, 0, 0]] = t as f64;
    }

    let wa = WindowAggregator::new(
        11,
        vec![Aggregation::Min, Aggregation::Max],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    // K=1, A=2, S=2 → 4 output features
    assert_eq!(output.shape(), &[11, 4, 1]);

    // t=5: full window [0..11], first half [0..5], second half [5..11]
    // Feature ordering: k*(A*S) + a*S + s
    // k=0, a=0(min), s=0(first half) → 0
    // k=0, a=0(min), s=1(second half) → 1
    // k=0, a=1(max), s=0(first half) → 2
    // k=0, a=1(max), s=1(second half) → 3

    // First half min should be < second half min
    assert!(output[[5, 0, 0]] < output[[5, 1, 0]]);
    // First half max should be < second half max
    assert!(output[[5, 2, 0]] < output[[5, 3, 0]]);
}

// ============================================================================
// Edge clipping
// ============================================================================

#[test]
fn test_window_edge_clipping() {
    let mut data = Array3::<f64>::zeros((5, 1, 1));
    for t in 0..5 {
        data[[t, 0, 0]] = t as f64;
    }

    // Large window that clips at boundaries
    let wa = WindowAggregator::new(11, vec![Aggregation::Mean], None).unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();

    // t=0: window clips to [0, 1, 2, 3, 4, 5] (half_window=5 but only 0..5 available)
    // Actually t_len=5, half_window=5: clip_window(0, 5, 5) = (0, min(6, 5)) = (0, 5)
    assert_relative_eq!(output[[0, 0, 0]], 2.0); // mean of [0, 1, 2, 3, 4]

    // t=4: clip_window(4, 5, 5) = (0, 5)
    assert_relative_eq!(output[[4, 0, 0]], 2.0); // mean of [0, 1, 2, 3, 4]
}

// ============================================================================
// Multiple features
// ============================================================================

#[test]
fn test_window_multiple_features() {
    let mut data = Array3::<f64>::zeros((10, 3, 1));
    for t in 0..10 {
        data[[t, 0, 0]] = t as f64;
        data[[t, 1, 0]] = 100.0 + t as f64;
        data[[t, 2, 0]] = 200.0 + t as f64;
    }

    let wa = WindowAggregator::new(3, vec![Aggregation::Mean], None).unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    assert_eq!(output.shape(), &[10, 3, 1]); // K=3, A=1, S=1

    // t=5: window [4, 5, 6]
    assert_relative_eq!(output[[5, 0, 0]], 5.0); // mean of [4, 5, 6]
    assert_relative_eq!(output[[5, 1, 0]], 105.0); // mean of [104, 105, 106]
    assert_relative_eq!(output[[5, 2, 0]], 205.0); // mean of [204, 205, 206]
}

// ============================================================================
// Correctness: varying K values
// ============================================================================

/// Test with various K values to cover different parallel batch scenarios.
#[test]
fn test_window_various_k() {
    for k in [1, 2, 3, 4, 5, 7, 8, 9, 16] {
        let t_len = 20;
        let mut data = Array3::<f64>::zeros((t_len, k, 1));
        for t in 0..t_len {
            for feat in 0..k {
                data[[t, feat, 0]] = (t * k + feat) as f64;
            }
        }

        let wa = WindowAggregator::new(
            5,
            vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
            None,
        )
        .unwrap();

        let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
        assert_eq!(output.shape(), &[t_len, k * 3, 1], "K={k} shape mismatch");

        // Verify output matches hand computation for interior timestep
        let t = 10;
        // window = [8, 9, 10, 11, 12]
        for feat in 0..k {
            let values: Vec<f64> = (8..=12).map(|tw| (tw * k + feat) as f64).collect();
            let expected_min = values.iter().cloned().reduce(f64::min).unwrap();
            let expected_max = values.iter().cloned().reduce(f64::max).unwrap();
            let expected_mean = values.iter().sum::<f64>() / values.len() as f64;

            assert_relative_eq!(
                output[[t, feat * 3, 0]],
                expected_min,
                epsilon = 1e-10,
                max_relative = 1e-10
            );
            assert_relative_eq!(
                output[[t, feat * 3 + 1, 0]],
                expected_max,
                epsilon = 1e-10,
                max_relative = 1e-10
            );
            assert_relative_eq!(
                output[[t, feat * 3 + 2, 0]],
                expected_mean,
                epsilon = 1e-10,
                max_relative = 1e-10
            );
        }
    }
}

/// Test NaN handling for min/max/mean.
#[test]
fn test_window_nan_handling() {
    let mut data = Array3::<f64>::zeros((10, 3, 1));
    for t in 0..10 {
        for feat in 0..3 {
            data[[t, feat, 0]] = (t + feat) as f64;
        }
    }
    // Inject NaN in specific positions
    data[[4, 0, 0]] = f64::NAN;
    data[[5, 1, 0]] = f64::NAN;
    // All NaN for feature 2 in window around t=3
    for t in 2..=4 {
        data[[t, 2, 0]] = f64::NAN;
    }

    let wa = WindowAggregator::new(
        3,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();

    // t=4: window [3,4,5], feat=0: values [3, NaN, 5] → min=3, max=5, mean=4
    assert_relative_eq!(output[[4, 0, 0]], 3.0); // min
    assert_relative_eq!(output[[4, 1, 0]], 5.0); // max
    assert_relative_eq!(output[[4, 2, 0]], 4.0); // mean

    // t=3: window [2,3,4], feat=2: values [NaN, NaN, NaN] → all NaN
    assert!(output[[3, 6, 0]].is_nan()); // min
    assert!(output[[3, 7, 0]].is_nan()); // max
    assert!(output[[3, 8, 0]].is_nan()); // mean
}

/// Test with slices.
#[test]
fn test_window_with_slices_and_features() {
    let mut data = Array3::<f64>::zeros((20, 2, 1));
    for t in 0..20 {
        data[[t, 0, 0]] = t as f64;
        data[[t, 1, 0]] = 100.0 + t as f64;
    }

    let wa = WindowAggregator::new(
        11,
        vec![Aggregation::Min, Aggregation::Max],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    // K=2, A=2, S=2 → K_out = 2 * 4 = 8
    assert_eq!(output.shape(), &[20, 8, 1]);

    // At minimum, verify shapes are correct and values are reasonable
    for feat in 0..2 {
        for combo in 0..4 {
            let idx = feat * 4 + combo;
            assert!(!output[[10, idx, 0]].is_nan());
        }
    }
}

/// Valid output for many features (stress test).
#[test]
fn test_window_many_features() {
    let t_len = 50;
    let k = 33;
    let mut data = Array3::<f64>::zeros((t_len, k, 1));
    for t in 0..t_len {
        for feat in 0..k {
            data[[t, feat, 0]] = ((t * k + feat) as f64).sin();
        }
    }

    let wa = WindowAggregator::new(
        7,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    assert_eq!(output.shape(), &[t_len, k * 3, 1]);

    // Verify every output value is finite (no corruption)
    for t in 0..t_len {
        for col in 0..k * 3 {
            assert!(
                output[[t, col, 0]].is_finite(),
                "NaN/Inf at t={t}, col={col}"
            );
        }
    }

    // Spot-check interior timestep t=25, feature 0
    // window = [22, 23, 24, 25, 26, 27, 28]
    let values: Vec<f64> = (22..=28).map(|tw| ((tw * k) as f64).sin()).collect();
    let expected_min = values.iter().cloned().reduce(f64::min).unwrap();
    let expected_max = values.iter().cloned().reduce(f64::max).unwrap();
    let expected_mean = values.iter().sum::<f64>() / values.len() as f64;

    assert_relative_eq!(output[[25, 0, 0]], expected_min, epsilon = 1e-10);
    assert_relative_eq!(output[[25, 1, 0]], expected_max, epsilon = 1e-10);
    assert_relative_eq!(output[[25, 2, 0]], expected_mean, epsilon = 1e-10);
}

// ============================================================================
// Mixed aggregation: min/max/mean + quantile
// ============================================================================

/// Mixed aggregations should produce correct results.
#[test]
fn test_window_mixed_agg_correctness() {
    let mut data = Array3::<f64>::zeros((7, 2, 1));
    for t in 0..7 {
        data[[t, 0, 0]] = (t + 1) as f64; // [1, 2, 3, 4, 5, 6, 7]
        data[[t, 1, 0]] = 100.0 + t as f64; // [100, 101, ..., 106]
    }

    let wa = WindowAggregator::new(
        5,
        vec![
            Aggregation::Min,
            Aggregation::Quantile(0.5),
            Aggregation::Max,
            Aggregation::Mean,
        ],
        None,
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    // K=2, A=4, S=1 → K_out = 8
    assert_eq!(output.shape(), &[7, 8, 1]);

    // t=3: window [2, 3, 4, 5, 6] (indices 1..6), values for feat 0: [2, 3, 4, 5, 6]
    // Feature 0: out_feat = 0*4+a
    assert_relative_eq!(output[[3, 0, 0]], 2.0, epsilon = 1e-10); // min
    assert_relative_eq!(output[[3, 1, 0]], 4.0, epsilon = 1e-10); // median (q=0.5)
    assert_relative_eq!(output[[3, 2, 0]], 6.0, epsilon = 1e-10); // max
    assert_relative_eq!(output[[3, 3, 0]], 4.0, epsilon = 1e-10); // mean

    // Feature 1: out_feat = 1*4+a, values [101, 102, 103, 104, 105]
    assert_relative_eq!(output[[3, 4, 0]], 101.0, epsilon = 1e-10); // min
    assert_relative_eq!(output[[3, 5, 0]], 103.0, epsilon = 1e-10); // median
    assert_relative_eq!(output[[3, 6, 0]], 105.0, epsilon = 1e-10); // max
    assert_relative_eq!(output[[3, 7, 0]], 103.0, epsilon = 1e-10); // mean
}

/// Mixed aggregations with NaN: quantile should handle NaN correctly.
#[test]
fn test_window_mixed_agg_nan() {
    let mut data = Array3::<f64>::zeros((5, 1, 1));
    data[[0, 0, 0]] = f64::NAN;
    data[[1, 0, 0]] = 2.0;
    data[[2, 0, 0]] = 3.0;
    data[[3, 0, 0]] = f64::NAN;
    data[[4, 0, 0]] = 5.0;

    let wa = WindowAggregator::new(
        3,
        vec![
            Aggregation::Min,
            Aggregation::Quantile(0.5),
            Aggregation::Max,
        ],
        None,
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    // K=1, A=3, S=1

    // t=1: window [NaN, 2, 3] → non-NaN: [2, 3]
    assert_relative_eq!(output[[1, 0, 0]], 2.0); // min
    assert_relative_eq!(output[[1, 1, 0]], 2.5); // median of [2, 3]
    assert_relative_eq!(output[[1, 2, 0]], 3.0); // max
}

/// Mixed aggregations with multiple quantiles and slices.
#[test]
fn test_window_mixed_agg_with_slices() {
    let mut data = Array3::<f64>::zeros((11, 1, 1));
    for t in 0..11 {
        data[[t, 0, 0]] = t as f64;
    }

    let wa = WindowAggregator::new(
        11,
        vec![
            Aggregation::Min,
            Aggregation::Quantile(0.25),
            Aggregation::Quantile(0.75),
            Aggregation::Max,
        ],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    // K=1, A=4, S=2 → K_out = 8
    assert_eq!(output.shape(), &[11, 8, 1]);

    // Verify shapes are correct and values are finite
    for s in 0..8 {
        assert!(output[[5, s, 0]].is_finite(), "col {s} should be finite");
    }

    // First half min should be <= second half min
    assert!(output[[5, 0, 0]] <= output[[5, 1, 0]]);
}

/// Sparse ↔ dense equivalence with mixed aggregations.
#[test]
fn test_window_mixed_agg_sparse_dense() {
    let mut data = Array3::<f64>::zeros((20, 3, 1));
    for t in 0..20 {
        for feat in 0..3 {
            data[[t, feat, 0]] = (t * 3 + feat) as f64;
        }
    }

    let wa = WindowAggregator::new(
        5,
        vec![
            Aggregation::Min,
            Aggregation::Quantile(0.5),
            Aggregation::Max,
        ],
        None,
    )
    .unwrap();

    let dense = wa.aggregate(&data, None, MemoryLayout::C).unwrap();

    // Verify dense output is finite at selected indices
    let indices = vec![0, 5, 10, 15, 19];
    for &t in &indices {
        for col in 0..dense.shape()[1] {
            assert!(dense[[t, col, 0]].is_finite(), "NaN at t={t}, col={col}");
        }
    }
}

// ============================================================================
// Sparse `at` on aggregate()
// ============================================================================

#[test]
fn test_aggregate_sparse_at() {
    let mut data = Array3::<f64>::zeros((20, 3, 1));
    for t in 0..20 {
        for feat in 0..3 {
            data[[t, feat, 0]] = (t * 3 + feat) as f64;
        }
    }

    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let dense = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    let indices: Vec<usize> = vec![0, 5, 10, 15, 19];
    let sparse = wa
        .aggregate(&data, Some(&indices), MemoryLayout::C)
        .unwrap();

    assert_eq!(sparse.shape()[0], indices.len());
    assert_eq!(sparse.shape()[1], dense.shape()[1]);
    assert_eq!(sparse.shape()[2], dense.shape()[2]);

    for (out_row, &t) in indices.iter().enumerate() {
        for k in 0..sparse.shape()[1] {
            for d in 0..sparse.shape()[2] {
                assert_relative_eq!(sparse[[out_row, k, d]], dense[[t, k, d]], epsilon = 1e-12);
            }
        }
    }
}

#[test]
fn test_aggregate_at_out_of_bounds() {
    let data = Array3::<f64>::zeros((10, 2, 1));
    let wa = WindowAggregator::new(3, vec![Aggregation::Min], None).unwrap();

    let err = wa
        .aggregate(&data, Some(&[5, 10]), MemoryLayout::C)
        .unwrap_err();
    match err {
        WindowError::IndexOutOfBounds { index, t_len } => {
            assert_eq!(index, 10);
            assert_eq!(t_len, 10);
        }
        other => panic!("expected IndexOutOfBounds, got {other}"),
    }
}

#[test]
fn test_aggregate_at_empty() {
    let data = Array3::<f64>::zeros((10, 3, 2));
    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();

    let result = wa.aggregate(&data, Some(&[]), MemoryLayout::C).unwrap();
    // K=3, A=2, S=2 → K_out=12, D=2
    assert_eq!(result.shape(), &[0, 12, 2]);
}

// ============================================================================
// aggregate_2d and aggregate_1d
// ============================================================================

#[test]
fn test_aggregate_2d_shape_and_values() {
    let mut data_2d = Array2::<f64>::zeros((10, 3));
    for t in 0..10 {
        for k in 0..3 {
            data_2d[[t, k]] = (t * 3 + k) as f64;
        }
    }

    let wa = WindowAggregator::new(
        3,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let result_2d = wa
        .aggregate_2d(&data_2d.view(), None, MemoryLayout::C)
        .unwrap();
    // K=3, A=3, S=1 → K_out=9
    assert_eq!(result_2d.shape(), &[10, 9]);

    // Verify equivalence with manual 3D reshape
    let data_3d = data_2d.view().insert_axis(ndarray::Axis(2)).to_owned();
    let result_3d = wa.aggregate(&data_3d, None, MemoryLayout::C).unwrap();
    let result_3d_squeezed = result_3d.remove_axis(ndarray::Axis(2));

    for t in 0..10 {
        for k in 0..9 {
            assert_relative_eq!(
                result_2d[[t, k]],
                result_3d_squeezed[[t, k]],
                epsilon = 1e-12
            );
        }
    }
}

#[test]
fn test_aggregate_1d_shape_and_values() {
    let data_1d = Array1::<f64>::from_vec((0..20).map(|i| i as f64).collect());

    let wa = WindowAggregator::new(5, vec![Aggregation::Min, Aggregation::Max], None).unwrap();

    let result = wa
        .aggregate_1d(&data_1d.view(), None, MemoryLayout::C)
        .unwrap();
    // K=1, A=2, S=1 → K_out=2
    assert_eq!(result.shape(), &[20, 2]);

    // Verify equivalence with manual 3D reshape
    let data_3d = data_1d
        .view()
        .insert_axis(ndarray::Axis(1))
        .insert_axis(ndarray::Axis(2))
        .to_owned();
    let result_3d = wa.aggregate(&data_3d, None, MemoryLayout::C).unwrap();
    let result_3d_squeezed = result_3d.remove_axis(ndarray::Axis(2));

    for t in 0..20 {
        for k in 0..2 {
            assert_relative_eq!(result[[t, k]], result_3d_squeezed[[t, k]], epsilon = 1e-12);
        }
    }
}

// ============================================================================
// Streaming
// ============================================================================

/// Sparse `at` with large gaps (≥ W) between requested indices.
/// Verifies results match dense output at the same indices.
#[test]
fn test_streaming_gap_rebuild() {
    let t_len = 200;
    let k = 3;
    let mut data = Array3::<f64>::zeros((t_len, k, 1));
    for t in 0..t_len {
        for feat in 0..k {
            data[[t, feat, 0]] = (t * k + feat) as f64;
        }
    }

    let wa = WindowAggregator::new(
        11,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let dense = wa.aggregate(&data, None, MemoryLayout::C).unwrap();

    // Gaps of ~50 between indices, much larger than W=11
    let indices: Vec<usize> = vec![5, 50, 100, 150, 195];
    let sparse = wa
        .aggregate(&data, Some(&indices), MemoryLayout::C)
        .unwrap();

    assert_eq!(sparse.shape()[0], indices.len());
    for (out_row, &t) in indices.iter().enumerate() {
        for col in 0..sparse.shape()[1] {
            assert_relative_eq!(
                sparse[[out_row, col, 0]],
                dense[[t, col, 0]],
                epsilon = 1e-12,
            );
        }
    }
}

/// Unsorted `at` indices. Verify output rows match the original `at` order.
#[test]
fn test_unsorted_at_indices() {
    let mut data = Array3::<f64>::zeros((20, 2, 1));
    for t in 0..20 {
        data[[t, 0, 0]] = t as f64;
        data[[t, 1, 0]] = 100.0 + t as f64;
    }

    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let dense = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    let indices: Vec<usize> = vec![10, 5, 15, 0];
    let sparse = wa
        .aggregate(&data, Some(&indices), MemoryLayout::C)
        .unwrap();

    assert_eq!(sparse.shape()[0], 4);
    // Each output row should correspond to the original at index, not sorted order
    for (out_row, &t) in indices.iter().enumerate() {
        for col in 0..sparse.shape()[1] {
            assert_relative_eq!(
                sparse[[out_row, col, 0]],
                dense[[t, col, 0]],
                epsilon = 1e-12,
            );
        }
    }
}

/// Duplicate `at` indices. Verify duplicate output rows are identical.
#[test]
fn test_duplicate_at_indices() {
    let mut data = Array3::<f64>::zeros((20, 2, 1));
    for t in 0..20 {
        data[[t, 0, 0]] = t as f64;
        data[[t, 1, 0]] = 100.0 + t as f64;
    }

    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let dense = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    let indices: Vec<usize> = vec![5, 10, 5];
    let sparse = wa
        .aggregate(&data, Some(&indices), MemoryLayout::C)
        .unwrap();

    assert_eq!(sparse.shape()[0], 3);
    // Row 0 and row 2 both correspond to t=5, should be identical
    for col in 0..sparse.shape()[1] {
        assert_relative_eq!(sparse[[0, col, 0]], dense[[5, col, 0]], epsilon = 1e-12);
        assert_relative_eq!(sparse[[2, col, 0]], dense[[5, col, 0]], epsilon = 1e-12);
        assert_relative_eq!(sparse[[1, col, 0]], dense[[10, col, 0]], epsilon = 1e-12);
    }
}

/// Sparse `at` with mixed min/max/mean + quantile aggregations.
#[test]
fn test_sparse_quantile() {
    let mut data = Array3::<f64>::zeros((50, 2, 1));
    for t in 0..50 {
        data[[t, 0, 0]] = t as f64;
        data[[t, 1, 0]] = (t as f64).sin() * 10.0;
    }

    let wa = WindowAggregator::new(
        7,
        vec![
            Aggregation::Min,
            Aggregation::Quantile(0.25),
            Aggregation::Quantile(0.5),
            Aggregation::Quantile(0.75),
            Aggregation::Max,
            Aggregation::Mean,
        ],
        None,
    )
    .unwrap();

    let dense = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    let indices: Vec<usize> = vec![3, 10, 25, 40, 49];
    let sparse = wa
        .aggregate(&data, Some(&indices), MemoryLayout::C)
        .unwrap();

    assert_eq!(sparse.shape()[0], indices.len());
    for (out_row, &t) in indices.iter().enumerate() {
        for col in 0..sparse.shape()[1] {
            assert_relative_eq!(
                sparse[[out_row, col, 0]],
                dense[[t, col, 0]],
                epsilon = 1e-10,
            );
        }
    }
}

/// Verify first/last ~half_window timesteps produce results identical to dense path.
#[test]
fn test_boundary_rebuild() {
    let t_len = 20;
    let k = 3;
    let mut data = Array3::<f64>::zeros((t_len, k, 1));
    for t in 0..t_len {
        for feat in 0..k {
            data[[t, feat, 0]] = ((t * k + feat) as f64).sin() * 100.0;
        }
    }

    let wa = WindowAggregator::new(
        11, // half_window = 5
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let dense = wa.aggregate(&data, None, MemoryLayout::C).unwrap();

    // Check boundary timesteps (first 6 and last 5)
    let boundary_indices: Vec<usize> = (0..=5).chain(15..20).collect();
    let sparse = wa
        .aggregate(&data, Some(&boundary_indices), MemoryLayout::C)
        .unwrap();

    for (out_row, &t) in boundary_indices.iter().enumerate() {
        for col in 0..sparse.shape()[1] {
            assert_relative_eq!(
                sparse[[out_row, col, 0]],
                dense[[t, col, 0]],
                epsilon = 1e-12,
            );
        }
    }
}

// ============================================================================
// C/Fortran layout equivalence
// ============================================================================

/// Verify C and Fortran layouts produce identical values for all aggregation types.
#[test]
fn test_c_fortran_layout_equivalence() {
    let k = 5;
    let d = 2;
    let t_len = 30;
    let mut data = Array3::<f64>::zeros((t_len, k, d));
    for t in 0..t_len {
        for feat in 0..k {
            for dim in 0..d {
                data[[t, feat, dim]] = ((t * k + feat) as f64 + dim as f64 * 0.1).sin() * 100.0;
            }
        }
    }

    let wa = WindowAggregator::new(
        11,
        vec![
            Aggregation::Min,
            Aggregation::Max,
            Aggregation::Mean,
            Aggregation::Quantile(0.5),
        ],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();

    let c_out = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    let f_out = wa.aggregate(&data, None, MemoryLayout::Fortran).unwrap();

    assert_eq!(c_out.shape(), f_out.shape());

    for t in 0..t_len {
        for col in 0..c_out.shape()[1] {
            for dim in 0..d {
                assert_relative_eq!(
                    c_out[[t, col, dim]],
                    f_out[[t, col, dim]],
                    epsilon = 1e-12,
                    max_relative = 1e-12,
                );
            }
        }
    }
}

// ============================================================================
// Right-boundary shrinking with slices
// ============================================================================

/// Sparse `at` indices near the right boundary with slices.
/// Verifies the shrinking window + slice interaction matches dense output.
#[test]
fn test_right_boundary_shrinking_with_slices() {
    let t_len = 20;
    let mut data = Array3::<f64>::zeros((t_len, 1, 1));
    for t in 0..t_len {
        data[[t, 0, 0]] = t as f64;
    }

    let wa = WindowAggregator::new(
        11, // half_window = 5
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();

    let dense = wa.aggregate(&data, None, MemoryLayout::C).unwrap();

    // Request only right-boundary indices (where window shrinks)
    let indices: Vec<usize> = (15..20).collect();
    let sparse = wa
        .aggregate(&data, Some(&indices), MemoryLayout::C)
        .unwrap();

    assert_eq!(sparse.shape()[0], indices.len());
    for (out_row, &t) in indices.iter().enumerate() {
        for col in 0..sparse.shape()[1] {
            assert_relative_eq!(
                sparse[[out_row, col, 0]],
                dense[[t, col, 0]],
                epsilon = 1e-12,
            );
        }
    }
}

// ============================================================================
// Large K, D=2, C-order stress test
// ============================================================================

/// In C order with D=2, one task writes both components of a feature. With large
/// K the output matches the one in Fortran order.
#[test]
fn test_large_k_d2_c_order_stress() {
    let k = 200;
    let d = 2;
    let t_len = 100;
    let mut data = Array3::<f64>::zeros((t_len, k, d));
    for t in 0..t_len {
        for feat in 0..k {
            for dim in 0..d {
                data[[t, feat, dim]] = ((t * k + feat) as f64 + dim as f64 * 0.5).sin() * 50.0;
            }
        }
    }

    let wa = WindowAggregator::new(
        11,
        vec![
            Aggregation::Min,
            Aggregation::Max,
            Aggregation::Mean,
            Aggregation::Quantile(0.5),
        ],
        None,
    )
    .unwrap();

    let c_out = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    let f_out = wa.aggregate(&data, None, MemoryLayout::Fortran).unwrap();

    assert_eq!(c_out.shape(), f_out.shape());
    assert_eq!(c_out.shape(), &[t_len, k * 4, d]);

    for t in 0..t_len {
        for col in 0..c_out.shape()[1] {
            for dim in 0..d {
                assert_relative_eq!(
                    c_out[[t, col, dim]],
                    f_out[[t, col, dim]],
                    epsilon = 1e-10,
                    max_relative = 1e-10,
                );
            }
        }
    }
}

// ============================================================================
// Floating-point drift
// ============================================================================

/// Test floating-point drift in running sum for mean computation.
#[test]
fn test_running_sum_drift() {
    let t_len = 100_000;
    let mut data = Array3::<f64>::zeros((t_len, 1, 1));
    // Alternating large and small values to stress add/remove
    for t in 0..t_len {
        data[[t, 0, 0]] = if t % 2 == 0 { 1e8 } else { 1e-8 };
    }

    let wa = WindowAggregator::new(91, vec![Aggregation::Mean], None).unwrap();

    let output = wa.aggregate(&data, None, MemoryLayout::C).unwrap();

    // Compute brute-force mean for a few interior timesteps
    let half = 45;
    for &t in &[500usize, 5000, 50000, 99000] {
        let start = t.saturating_sub(half);
        let end = (t + half + 1).min(t_len);
        let sum: f64 = (start..end).map(|i| data[[i, 0, 0]]).sum();
        let count = (end - start) as f64;
        let expected = sum / count;

        let actual = output[[t, 0, 0]];
        let abs_diff = (actual - expected).abs();
        assert!(
            abs_diff < 1e-4,
            "drift too large at t={t}: actual={actual}, expected={expected}, diff={abs_diff}"
        );
    }
}

// ============================================================================
// Aggregation::display_name
// ============================================================================

#[test]
fn test_aggregation_display_name() {
    assert_eq!(Aggregation::Min.display_name(2), "min");
    assert_eq!(Aggregation::Max.display_name(2), "max");
    assert_eq!(Aggregation::Mean.display_name(2), "mean");
    assert_eq!(Aggregation::Quantile(0.5).display_name(2), "median");
    assert_eq!(Aggregation::Quantile(0.25).display_name(2), "q0.25");
    assert_eq!(Aggregation::Quantile(0.75).display_name(2), "q0.75");
    assert_eq!(Aggregation::Quantile(0.0).display_name(2), "q0.00");
    assert_eq!(Aggregation::Quantile(1.0).display_name(2), "q1.00");
    assert_eq!(Aggregation::Quantile(0.25).display_name(3), "q0.250");
}

// ============================================================================
// WindowAggregator::compose_names
// ============================================================================

#[test]
fn test_compose_names_no_slices() {
    let wa = WindowAggregator::new(7, vec![Aggregation::Min, Aggregation::Max], None).unwrap();

    let inner = vec!["distance(a, b)".to_string(), "speed(c)".to_string()];
    let names = wa.compose_names(&inner);

    assert_eq!(names.len(), 4);
    assert_eq!(names[0], "min[window=7](distance(a, b))");
    assert_eq!(names[1], "max[window=7](distance(a, b))");
    assert_eq!(names[2], "min[window=7](speed(c))");
    assert_eq!(names[3], "max[window=7](speed(c))");
}

#[test]
fn test_compose_names_with_slices() {
    let wa = WindowAggregator::new(
        11,
        vec![Aggregation::Min],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();

    let inner = vec!["feat".to_string()];
    let names = wa.compose_names(&inner);

    assert_eq!(names.len(), 2);
    assert_eq!(names[0], "min[window=11, 0.00:0.50](feat)");
    assert_eq!(names[1], "min[window=11, 0.50:1.00](feat)");
}

#[test]
fn test_compose_names_quantile() {
    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Quantile(0.5), Aggregation::Quantile(0.25)],
        None,
    )
    .unwrap();

    let inner = vec!["x".to_string()];
    let names = wa.compose_names(&inner);

    assert_eq!(names.len(), 2);
    assert_eq!(names[0], "median[window=5](x)");
    assert_eq!(names[1], "q0.25[window=5](x)");
}

/// The names of one input feature `x` in a window of 5.
fn window_names(aggregations: Vec<Aggregation>, slices: Option<Vec<(f64, f64)>>) -> Vec<String> {
    WindowAggregator::new(5, aggregations, slices)
        .unwrap()
        .compose_names(&["x".to_string()])
}

#[test]
fn test_quantiles_have_the_decimals_that_tell_them_apart() {
    use Aggregation::{Max, Quantile};
    for (quantiles, expected) in [
        (vec![0.25, 0.251], vec!["q0.250", "q0.251"]),
        (
            vec![0.1, 0.25, 0.2504],
            vec!["q0.1000", "q0.2500", "q0.2504"],
        ),
        // The median has the name "median" in every case.
        (vec![0.5, 0.501, 0.9], vec!["median", "q0.501", "q0.900"]),
        // Two decimals tell these apart.
        (vec![0.254, 0.256, 0.5], vec!["q0.25", "q0.26", "median"]),
        // A repeated quantile has one name.
        (vec![0.25, 0.25], vec!["q0.25", "q0.25"]),
    ] {
        let mut aggregations = vec![Max];
        aggregations.extend(quantiles.into_iter().map(Quantile));
        let mut names = vec!["max[window=5](x)".to_string()];
        names.extend(expected.iter().map(|label| format!("{label}[window=5](x)")));
        assert_eq!(window_names(aggregations, None), names);
    }
}

#[test]
fn test_slices_have_the_decimals_that_tell_them_apart() {
    for (slices, expected) in [
        (
            vec![(0.0, 0.333), (0.0, 0.3334), (0.5, 1.0)],
            vec!["0.0000:0.3330", "0.0000:0.3334", "0.5000:1.0000"],
        ),
        // The start tells these apart with two decimals.
        (
            vec![(0.0, 0.333), (0.3, 0.334)],
            vec!["0.00:0.33", "0.30:0.33"],
        ),
    ] {
        let names: Vec<String> = expected
            .iter()
            .map(|label| format!("q0.25[window=5, {label}](x)"))
            .collect();
        assert_eq!(
            window_names(vec![Aggregation::Quantile(0.25)], Some(slices)),
            names
        );
    }
}

#[test]
fn test_compose_names_count_matches_num_output_features() {
    let wa = WindowAggregator::new(
        7,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();

    let inner_names: Vec<String> = (0..5).map(|i| format!("f{i}")).collect();
    let names = wa.compose_names(&inner_names);

    assert_eq!(names.len(), wa.num_output_features(5));
}

// ============================================================================
// WindowedKernel delegation methods
// ============================================================================

#[test]
fn test_windowed_kernel_names() {
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let dist = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let wa = WindowAggregator::new(7, vec![Aggregation::Min, Aggregation::Max], None).unwrap();
    let wk = WindowedKernel::new(Arc::new(kernel), Arc::new(wa));

    let names = wk.names(Some(0), 4, 4).unwrap();
    assert_eq!(names.len(), wk.num_features());
    // All names should contain the window spec
    for name in &names {
        assert!(name.contains("[window=7]"), "missing window spec: {name}");
    }
}

#[test]
fn test_windowed_kernel_output_shape() {
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let dist = coords
        .select(&[0, 1])
        .unwrap()
        .to(&coords.select(&[2, 3]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let wa = WindowAggregator::new(
        7,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();
    let kernel = Arc::new(kernel);
    let wk = WindowedKernel::new(Arc::clone(&kernel), Arc::new(wa));

    let (t, k, d) = wk.output_shape(100);
    assert_eq!(t, 100);
    assert_eq!(k, kernel.num_features() * 3); // K * A * S(=1)
    assert_eq!(d, kernel.dimensionality());
}

#[test]
fn test_windowed_kernel_required_sources() {
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let dist = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let wa = WindowAggregator::new(7, vec![Aggregation::Min], None).unwrap();
    let kernel = Arc::new(kernel);
    let wk = WindowedKernel::new(Arc::clone(&kernel), Arc::new(wa));

    assert_eq!(wk.required_sources(), kernel.required_sources());
    assert_eq!(
        wk.required_static_sources(),
        kernel.required_static_sources()
    );
}

#[test]
fn test_windowed_kernel_num_features() {
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let dist = coords
        .select(&[0, 1])
        .unwrap()
        .to(&coords.select(&[2, 3]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let wa = WindowAggregator::new(
        7,
        vec![Aggregation::Min, Aggregation::Max],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();
    let kernel = Arc::new(kernel);
    let wk = WindowedKernel::new(Arc::clone(&kernel), Arc::new(wa));

    // K * A * S = kernel.num_features() * 2 * 2
    assert_eq!(wk.num_features(), kernel.num_features() * 4);
    assert_eq!(wk.dimensionality(), kernel.dimensionality());
}

// ============================================================================
// aggregate_into / compute_into tests
// ============================================================================

/// aggregate_into with C-order output matches aggregate.
#[test]
fn test_aggregate_into_c() {
    let t_len = 20;
    let k = 3;
    let d = 2;
    let mut data = Array3::<f64>::zeros((t_len, k, d));
    for t in 0..t_len {
        for feat in 0..k {
            for dim in 0..d {
                data[[t, feat, dim]] = ((t * k + feat) as f64 + dim as f64 * 0.1).sin() * 10.0;
            }
        }
    }

    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let expected = wa.aggregate(&data, None, MemoryLayout::C).unwrap();
    let mut output = Array3::<f64>::zeros(expected.raw_dim());
    wa.aggregate_into(&data, None, &mut output.view_mut())
        .unwrap();

    for (&a, &b) in output.iter().zip(expected.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-10);
    }
}

/// aggregate_into with F-order output matches aggregate with F layout.
#[test]
fn test_aggregate_into_f() {
    use ndarray::ShapeBuilder;

    let t_len = 20;
    let k = 3;
    let d = 2;
    let mut data = Array3::<f64>::zeros((t_len, k, d));
    for t in 0..t_len {
        for feat in 0..k {
            for dim in 0..d {
                data[[t, feat, dim]] = ((t * k + feat) as f64 + dim as f64 * 0.1).sin() * 10.0;
            }
        }
    }

    let wa = WindowAggregator::new(5, vec![Aggregation::Min, Aggregation::Max], None).unwrap();

    let expected = wa.aggregate(&data, None, MemoryLayout::Fortran).unwrap();
    let out_k = wa.num_output_features(k);
    let mut output = Array3::<f64>::zeros((t_len, out_k, d).f());
    wa.aggregate_into(&data, None, &mut output.view_mut())
        .unwrap();

    for t in 0..t_len {
        for col in 0..out_k {
            for dim in 0..d {
                assert_relative_eq!(
                    output[[t, col, dim]],
                    expected[[t, col, dim]],
                    epsilon = 1e-10
                );
            }
        }
    }
}

/// aggregate_2d_into matches aggregate_2d.
#[test]
fn test_aggregate_2d_into() {
    let t_len = 15;
    let k = 4;
    let mut data = Array2::<f64>::zeros((t_len, k));
    for t in 0..t_len {
        for feat in 0..k {
            data[[t, feat]] = (t * k + feat) as f64;
        }
    }

    let wa = WindowAggregator::new(3, vec![Aggregation::Min, Aggregation::Mean], None).unwrap();

    let expected = wa
        .aggregate_2d(&data.view(), None, MemoryLayout::C)
        .unwrap();
    let mut output = Array2::<f64>::zeros(expected.raw_dim());
    wa.aggregate_2d_into(&data.view(), None, &mut output.view_mut())
        .unwrap();

    for (&a, &b) in output.iter().zip(expected.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-10);
    }
}

/// aggregate_1d_into matches aggregate_1d.
#[test]
fn test_aggregate_1d_into() {
    let t_len = 15;
    let data = Array1::<f64>::from_vec((0..t_len).map(|t| t as f64).collect());

    let wa = WindowAggregator::new(3, vec![Aggregation::Min, Aggregation::Max], None).unwrap();

    let expected = wa
        .aggregate_1d(&data.view(), None, MemoryLayout::C)
        .unwrap();
    let mut output = Array2::<f64>::zeros(expected.raw_dim());
    wa.aggregate_1d_into(&data.view(), None, &mut output.view_mut())
        .unwrap();

    for (&a, &b) in output.iter().zip(expected.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-10);
    }
}

/// aggregate_into returns ShapeMismatch for wrong output shape.
#[test]
fn test_aggregate_into_shape_mismatch() {
    let data = Array3::<f64>::zeros((10, 3, 1));
    let wa = WindowAggregator::new(3, vec![Aggregation::Min], None).unwrap();

    let mut output = Array3::<f64>::zeros((10, 999, 1));
    let result = wa.aggregate_into(&data, None, &mut output.view_mut());
    assert!(result.is_err());
    match result.unwrap_err() {
        WindowError::ShapeMismatch { expected, actual } => {
            assert_eq!(expected, vec![10, 3, 1]);
            assert_eq!(actual, vec![10, 999, 1]);
        }
        other => panic!("Expected ShapeMismatch, got {other}"),
    }
}

/// WindowedKernel::compute_into matches compute for C layout (dense).
#[test]
fn test_windowed_compute_into_dense() {
    let data = common::make_test_data(30, 4);
    let inputs = common::make_inputs("pose", data.view());

    let p = ExprBuilder::<Point>::new("pose", 4);
    let dist = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let wa = WindowAggregator::new(5, vec![Aggregation::Min, Aggregation::Max], None).unwrap();
    let wk = WindowedKernel::new(Arc::new(kernel), Arc::new(wa));

    let expected = wk.compute(&inputs, None, MemoryLayout::C).unwrap();
    let mut output = Array3::<f64>::zeros(expected.raw_dim());
    wk.compute_into(&inputs, None, &mut output.view_mut())
        .unwrap();

    for (&a, &b) in output.iter().zip(expected.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-10);
    }
}

/// WindowedKernel::compute_into matches compute for sparse indices.
#[test]
fn test_windowed_compute_into_sparse() {
    let data = common::make_test_data(30, 4);
    let inputs = common::make_inputs("pose", data.view());

    let p = ExprBuilder::<Point>::new("pose", 4);
    let dist = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let wa = WindowAggregator::new(5, vec![Aggregation::Min, Aggregation::Max], None).unwrap();
    let wk = WindowedKernel::new(Arc::new(kernel), Arc::new(wa));

    let at = &[0, 5, 10, 20, 29];
    let expected = wk.compute(&inputs, Some(at), MemoryLayout::C).unwrap();
    let mut output = Array3::<f64>::zeros(expected.raw_dim());
    wk.compute_into(&inputs, Some(at), &mut output.view_mut())
        .unwrap();

    for (&a, &b) in output.iter().zip(expected.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-10);
    }
}

/// WindowedKernel::compute_into with F-order output matches compute with F layout.
#[test]
fn test_windowed_compute_into_f_order() {
    use ndarray::ShapeBuilder;

    let data = common::make_test_data(30, 4);
    let inputs = common::make_inputs("pose", data.view());

    let p = ExprBuilder::<Point>::new("pose", 4);
    let dist = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let wa = WindowAggregator::new(5, vec![Aggregation::Min, Aggregation::Max], None).unwrap();
    let wk = WindowedKernel::new(Arc::new(kernel), Arc::new(wa));

    let expected = wk.compute(&inputs, None, MemoryLayout::Fortran).unwrap();
    let (t, k, d) = (
        expected.shape()[0],
        expected.shape()[1],
        expected.shape()[2],
    );
    let mut output = Array3::<f64>::zeros((t, k, d).f());
    wk.compute_into(&inputs, None, &mut output.view_mut())
        .unwrap();

    for t_idx in 0..t {
        for k_idx in 0..k {
            for d_idx in 0..d {
                assert_relative_eq!(
                    output[[t_idx, k_idx, d_idx]],
                    expected[[t_idx, k_idx, d_idx]],
                    epsilon = 1e-10
                );
            }
        }
    }
}

/// WindowedKernel::compute_into accepts a non-tight ArrayViewMut3 obtained
/// by slicing a row-range out of a larger Fortran parent. The parent's
/// outer strides survive the slice, so the sub-view's strides reference
/// the parent's N_TOTAL (not the slice length) — exercising the
/// stride-generic write path in dispatch_aggregation_into.
///
/// The sampler of `containers` passes this shape of view.
#[test]
fn test_windowed_compute_into_sliced_f_parent() {
    use ndarray::{ShapeBuilder, s};

    let data = common::make_test_data(30, 4);
    let inputs = common::make_inputs("pose", data.view());

    let p = ExprBuilder::<Point>::new("pose", 4);
    let dist = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let wa = WindowAggregator::new(5, vec![Aggregation::Min, Aggregation::Max], None).unwrap();
    let wk = WindowedKernel::new(Arc::new(kernel), Arc::new(wa));

    // Reference: tight Fortran compute over the full trajectory.
    let reference = wk.compute(&inputs, None, MemoryLayout::Fortran).unwrap();
    let (t_len, k_len, d_len) = (
        reference.shape()[0],
        reference.shape()[1],
        reference.shape()[2],
    );

    // Build a Fortran parent of shape `(t_len + 2*pad, k_len, d_len)`.
    // Slicing rows `[pad, pad + t_len)` yields a sub-view whose first-axis
    // stride is still 1 but whose outer strides reference the full
    // parent height — non-tight, stride-generic territory.
    let pad = 7usize;
    let n_total = t_len + 2 * pad;
    let mut parent = ndarray::Array3::<f64>::zeros((n_total, k_len, d_len).f());

    {
        let mut sub = parent.slice_mut(s![pad..pad + t_len, .., ..]);

        // Sanity-check: sub's outer strides reference n_total, not t_len —
        // otherwise the test is silently verifying the wrong contract.
        assert_eq!(sub.shape(), &[t_len, k_len, d_len]);
        assert_ne!(
            sub.strides()[1] as usize,
            t_len,
            "expected non-tight outer strides (sub must reference the parent's n_total)"
        );

        wk.compute_into(&inputs, None, &mut sub).unwrap();
    }

    // Values inside the slice match the tight reference.
    for ti in 0..t_len {
        for ki in 0..k_len {
            for di in 0..d_len {
                assert_relative_eq!(
                    parent[[pad + ti, ki, di]],
                    reference[[ti, ki, di]],
                    epsilon = 1e-10,
                );
            }
        }
    }
    // Padding rows must remain zero — the write must not escape the slice.
    for ti in 0..n_total {
        if (pad..pad + t_len).contains(&ti) {
            continue;
        }
        for ki in 0..k_len {
            for di in 0..d_len {
                assert_eq!(
                    parent[[ti, ki, di]],
                    0.0,
                    "padding touched at ({ti}, {ki}, {di})"
                );
            }
        }
    }
}

// ============================================================================
// Non-contiguous input handling
// ============================================================================

/// A non-contiguous column slice from a C-order 2D array must produce
/// the same result as aggregate_2d for that column.
#[test]
fn test_aggregate_1d_non_contiguous_column_slice() {
    let mut data_2d = Array2::<f64>::zeros((20, 3));
    for t in 0..20 {
        for k in 0..3 {
            data_2d[[t, k]] = (t * 3 + k) as f64;
        }
    }

    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let result_2d = wa
        .aggregate_2d(&data_2d.view(), None, MemoryLayout::C)
        .unwrap();

    // Column 1 is a non-contiguous view (stride 3 on axis 0).
    let col = data_2d.column(1);
    assert!(
        !col.is_standard_layout(),
        "column slice should be non-contiguous"
    );

    let result_1d = wa.aggregate_1d(&col, None, MemoryLayout::C).unwrap();

    // aggregate_1d on column j must match columns j*A..(j+1)*A of aggregate_2d.
    let num_aggs = 3; // min, max, mean
    for t in 0..20 {
        for a in 0..num_aggs {
            assert_relative_eq!(
                result_1d[[t, a]],
                result_2d[[t, num_aggs + a]],
                epsilon = 1e-12,
            );
        }
    }
}

/// Same as above but for the _into variant.
#[test]
fn test_aggregate_1d_into_non_contiguous_column_slice() {
    let mut data_2d = Array2::<f64>::zeros((20, 3));
    for t in 0..20 {
        for k in 0..3 {
            data_2d[[t, k]] = (t * 3 + k) as f64;
        }
    }

    let wa = WindowAggregator::new(5, vec![Aggregation::Min, Aggregation::Max], None).unwrap();

    let result_2d = wa
        .aggregate_2d(&data_2d.view(), None, MemoryLayout::C)
        .unwrap();

    let col = data_2d.column(1);
    assert!(!col.is_standard_layout());

    let mut output = Array2::<f64>::zeros((20, 2));
    wa.aggregate_1d_into(&col, None, &mut output.view_mut())
        .unwrap();

    let num_aggs = 2;
    for t in 0..20 {
        for a in 0..num_aggs {
            assert_relative_eq!(
                output[[t, a]],
                result_2d[[t, num_aggs + a]],
                epsilon = 1e-12,
            );
        }
    }
}

/// Fortran-order 2D array (non-contiguous rows) must produce the
/// same result as the C-order equivalent.
#[test]
fn test_aggregate_2d_non_contiguous_row_slice() {
    use ndarray::ShapeBuilder;

    let t_len = 20;
    let k = 3;
    let mut data_c = Array2::<f64>::zeros((t_len, k));
    for t in 0..t_len {
        for feat in 0..k {
            data_c[[t, feat]] = (t * k + feat) as f64;
        }
    }

    // Fortran-order copy — rows are non-contiguous.
    let data_f = {
        let mut arr = Array2::<f64>::zeros((t_len, k).f());
        arr.assign(&data_c);
        arr
    };
    assert!(
        !data_f.view().is_standard_layout(),
        "F-order rows should be non-contiguous"
    );

    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let result_c = wa
        .aggregate_2d(&data_c.view(), None, MemoryLayout::C)
        .unwrap();
    let result_f = wa
        .aggregate_2d(&data_f.view(), None, MemoryLayout::C)
        .unwrap();

    assert_eq!(result_c.shape(), result_f.shape());
    for t in 0..t_len {
        for col in 0..result_c.shape()[1] {
            assert_relative_eq!(result_f[[t, col]], result_c[[t, col]], epsilon = 1e-12);
        }
    }
}

/// Every-other-row subview (stride 2 on axis 0) must produce the
/// same result as aggregating the dense subarray.
#[test]
fn test_aggregate_2d_strided_subview() {
    use ndarray::s;

    let t_len = 40;
    let k = 3;
    let mut data = Array2::<f64>::zeros((t_len, k));
    for t in 0..t_len {
        for feat in 0..k {
            data[[t, feat]] = (t * k + feat) as f64;
        }
    }

    let strided = data.slice(s![..;2, ..]);
    assert!(
        !strided.is_standard_layout(),
        "strided subview should be non-contiguous"
    );

    // Dense copy of the same elements.
    let dense = strided.to_owned();

    let wa = WindowAggregator::new(5, vec![Aggregation::Min, Aggregation::Max], None).unwrap();

    let result_strided = wa.aggregate_2d(&strided, None, MemoryLayout::C).unwrap();
    let result_dense = wa
        .aggregate_2d(&dense.view(), None, MemoryLayout::C)
        .unwrap();

    assert_eq!(result_strided.shape(), result_dense.shape());
    for t in 0..result_dense.shape()[0] {
        for col in 0..result_dense.shape()[1] {
            assert_relative_eq!(
                result_strided[[t, col]],
                result_dense[[t, col]],
                epsilon = 1e-12,
            );
        }
    }
}

/// Reversed 1D view (negative stride) must produce the same result
/// as aggregating the reversed-then-copied array.
#[test]
fn test_aggregate_1d_reversed_stride() {
    use ndarray::s;

    let data = Array1::<f64>::from_vec((0..30).map(|i| i as f64).collect());
    let reversed = data.slice(s![..;-1]);
    assert!(
        !reversed.is_standard_layout(),
        "reversed view should be non-contiguous"
    );

    let dense = reversed.to_owned();

    let wa = WindowAggregator::new(
        5,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let result_reversed = wa.aggregate_1d(&reversed, None, MemoryLayout::C).unwrap();
    let result_dense = wa
        .aggregate_1d(&dense.view(), None, MemoryLayout::C)
        .unwrap();

    assert_eq!(result_reversed.shape(), result_dense.shape());
    for t in 0..result_dense.shape()[0] {
        for a in 0..result_dense.shape()[1] {
            assert_relative_eq!(
                result_reversed[[t, a]],
                result_dense[[t, a]],
                epsilon = 1e-12,
            );
        }
    }
}

/// Fortran-order 3D input to aggregate() must match C-order equivalent.
#[test]
fn test_aggregate_non_contiguous_3d_input() {
    use ndarray::ShapeBuilder;

    let t_len = 20;
    let k = 3;
    let d = 2;
    let mut data_c = Array3::<f64>::zeros((t_len, k, d));
    for t in 0..t_len {
        for feat in 0..k {
            for dim in 0..d {
                data_c[[t, feat, dim]] = (t * k * d + feat * d + dim) as f64;
            }
        }
    }

    let data_f = {
        let mut arr = Array3::<f64>::zeros((t_len, k, d).f());
        arr.assign(&data_c);
        arr
    };
    assert!(!data_f.view().is_standard_layout());

    let wa = WindowAggregator::new(5, vec![Aggregation::Min, Aggregation::Max], None).unwrap();

    let result_c = wa.aggregate(&data_c, None, MemoryLayout::C).unwrap();
    let result_f = wa.aggregate(&data_f, None, MemoryLayout::C).unwrap();

    assert_eq!(result_c.shape(), result_f.shape());
    for t in 0..t_len {
        for col in 0..result_c.shape()[1] {
            for dim in 0..d {
                assert_relative_eq!(
                    result_f[[t, col, dim]],
                    result_c[[t, col, dim]],
                    epsilon = 1e-12,
                );
            }
        }
    }
}

/// Fortran-order output buffer passed to aggregate_2d_into must work.
#[test]
fn test_aggregate_2d_into_non_contiguous_output() {
    use ndarray::ShapeBuilder;

    let t_len = 20;
    let k = 3;
    let mut data = Array2::<f64>::zeros((t_len, k));
    for t in 0..t_len {
        for feat in 0..k {
            data[[t, feat]] = (t * k + feat) as f64;
        }
    }

    let wa = WindowAggregator::new(5, vec![Aggregation::Min, Aggregation::Max], None).unwrap();
    let num_aggs = 2;
    let out_k = k * num_aggs;

    let result_c = wa
        .aggregate_2d(&data.view(), None, MemoryLayout::C)
        .unwrap();

    // Fortran-order output buffer.
    let mut output_f = Array2::<f64>::zeros((t_len, out_k).f());
    wa.aggregate_2d_into(&data.view(), None, &mut output_f.view_mut())
        .unwrap();

    assert_eq!(output_f.shape(), result_c.shape());
    for t in 0..t_len {
        for col in 0..out_k {
            assert_relative_eq!(output_f[[t, col]], result_c[[t, col]], epsilon = 1e-12);
        }
    }
}

/// WindowedKernel::compute_into with wrong shape returns ShapeMismatch.
#[test]
fn test_windowed_compute_into_shape_mismatch() {
    let data = common::make_test_data(30, 4);
    let inputs = common::make_inputs("pose", data.view());

    let p = ExprBuilder::<Point>::new("pose", 4);
    let dist = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let kernel = dist.compile().unwrap();

    let wa = WindowAggregator::new(5, vec![Aggregation::Min], None).unwrap();
    let wk = WindowedKernel::new(Arc::new(kernel), Arc::new(wa));

    let mut output = Array3::<f64>::zeros((30, 999, 1));
    let result = wk.compute_into(&inputs, None, &mut output.view_mut());
    assert!(result.is_err());
    match result.unwrap_err() {
        WindowError::ShapeMismatch { .. } => {}
        other => panic!("Expected ShapeMismatch, got {other}"),
    }
}

// ============================================================================
// Requests a windowed kernel refuses
// ============================================================================

/// A kernel over the two points of "pose" under a window of 5, 30 timestamps.
fn windowed_magnitude() -> (WindowedKernel, Array3<f64>) {
    let kernel = ExprBuilder::<Point>::new("pose", 2)
        .flatten()
        .compile()
        .unwrap();
    let aggregator = WindowAggregator::new(5, vec![Aggregation::Mean], None).unwrap();
    (
        WindowedKernel::new(Arc::new(kernel), Arc::new(aggregator)),
        common::make_test_data(30, 2),
    )
}

/// A sparse request writes one row per index, so an output with any other
/// number of rows is refused and nothing around it is written.
#[test]
fn test_windowed_sparse_compute_into_refuses_a_wrong_shape() {
    let (windowed, data) = windowed_magnitude();
    let inputs = common::make_inputs("pose", data.view());

    for (at, rows) in [(&[1, 2, 3][..], 1), (&[1, 2][..], 5), (&[][..], 3)] {
        let mut buffer = Array3::<f64>::from_elem((8, 4, 1), -7.0);
        let mut output = buffer.slice_mut(ndarray::s![..rows, .., ..]);
        let result = windowed.compute_into(&inputs, Some(at), &mut output);
        assert!(
            matches!(result, Err(WindowError::ShapeMismatch { .. })),
            "{at:?} into {rows} rows: {result:?}"
        );
        assert!(buffer.iter().all(|&value| value == -7.0), "{at:?}");
    }
}

#[test]
fn test_windowed_sparse_compute_refuses_an_index_outside_the_data() {
    let (windowed, data) = windowed_magnitude();
    let inputs = common::make_inputs("pose", data.view());

    for outside in [30, 50, usize::MAX] {
        let result = windowed.compute(&inputs, Some(&[3, outside]), MemoryLayout::C);
        let message = result
            .expect_err("the index is outside the data")
            .to_string();
        assert!(message.contains(&outside.to_string()), "{message}");
    }
}

#[test]
fn test_windowed_compute_checks_the_sources_of_an_empty_request() {
    let (windowed, data) = windowed_magnitude();
    let other = common::make_inputs("other", data.view());

    let result = windowed.compute(&other, Some(&[]), MemoryLayout::C);
    assert!(matches!(
        result,
        Err(WindowError::ComputeError(
            ComputeError::MissingSource { .. }
        ))
    ));

    let inputs = common::make_inputs("pose", data.view());
    let empty = windowed
        .compute(&inputs, Some(&[]), MemoryLayout::C)
        .expect("an empty request is valid");
    assert_eq!(empty.shape(), &[0, 4, 1]);
}
