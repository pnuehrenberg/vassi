//! Integration tests for the absolute() operation.

use approx::assert_relative_eq;
use ndarray::{array, s};
use postural_features::builder::ExprBuilder;
use postural_features::builder::StaticPoint;
use postural_features::input::InputData;
use postural_features::primitives::{BroadcastMode, FillMode};
use postural_features::types::Point;

/// Helper to create test data with known values.
fn make_test_data() -> ndarray::Array3<f64> {
    // 3 timesteps, 4 points
    // Points chosen to give predictable x-y components when flattened
    array![
        [[-1.0, 2.0], [3.0, -4.0], [-5.0, -6.0], [7.0, 8.0]],
        [[-2.0, 3.0], [4.0, -5.0], [-6.0, -7.0], [8.0, 9.0]],
        [[-3.0, 4.0], [5.0, -6.0], [-7.0, -8.0], [9.0, 10.0]],
    ]
}

// ============================================================================
// Basic Functionality Tests (Scalar, dim=0)
// ============================================================================

#[test]
fn test_absolute_all_components() {
    // Apply absolute value to all components
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    let flattened = points.flatten(); // 8 scalar components
    let abs_all = flattened.absolute(None, None).unwrap();

    let result = abs_all.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // Check t=0: original values were [-1, 2, 3, -4, -5, -6, 7, 8]
    // After abs: [1, 2, 3, 4, 5, 6, 7, 8]
    assert_relative_eq!(output[[0, 0, 0]], 1.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 1, 0]], 2.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 2, 0]], 3.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 3, 0]], 4.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 4, 0]], 5.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 5, 0]], 6.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 6, 0]], 7.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 7, 0]], 8.0, epsilon = 1e-10);
}

#[test]
fn test_absolute_selective_indices() {
    // Apply absolute value only to indices 0, 2, 4
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    let flattened = points.flatten(); // 8 scalar components
    let abs_selective = flattened.absolute(Some(&[0, 2, 4]), None).unwrap();

    let result = abs_selective.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // Check t=0: original values were [-1, 2, 3, -4, -5, -6, 7, 8]
    // After selective abs at [0, 2, 4]: [1, 2, 3, -4, 5, -6, 7, 8]
    assert_relative_eq!(output[[0, 0, 0]], 1.0, epsilon = 1e-10); // abs applied
    assert_relative_eq!(output[[0, 1, 0]], 2.0, epsilon = 1e-10); // unchanged (positive)
    assert_relative_eq!(output[[0, 2, 0]], 3.0, epsilon = 1e-10); // abs applied (was positive)
    assert_relative_eq!(output[[0, 3, 0]], -4.0, epsilon = 1e-10); // unchanged
    assert_relative_eq!(output[[0, 4, 0]], 5.0, epsilon = 1e-10); // abs applied
    assert_relative_eq!(output[[0, 5, 0]], -6.0, epsilon = 1e-10); // unchanged
    assert_relative_eq!(output[[0, 6, 0]], 7.0, epsilon = 1e-10); // unchanged (positive)
    assert_relative_eq!(output[[0, 7, 0]], 8.0, epsilon = 1e-10); // unchanged (positive)
}

#[test]
fn test_absolute_single_index() {
    // Apply absolute value to a single index
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    let flattened = points.flatten();
    let abs_single = flattened.absolute(Some(&[4]), None).unwrap();

    let result = abs_single.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // Check t=0: original values were [-1, 2, 3, -4, -5, -6, 7, 8]
    // After abs at [4]: [-1, 2, 3, -4, 5, -6, 7, 8]
    assert_relative_eq!(output[[0, 0, 0]], -1.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 4, 0]], 5.0, epsilon = 1e-10); // abs applied
    assert_relative_eq!(output[[0, 5, 0]], -6.0, epsilon = 1e-10);
}

#[test]
fn test_absolute_empty_indices_noop() {
    // Empty indices should be a no-op
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    let flattened = points.flatten();
    let abs_empty = flattened.absolute(Some(&[]), None).unwrap();

    let result = abs_empty.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // Values should be unchanged
    assert_relative_eq!(output[[0, 0, 0]], -1.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 3, 0]], -4.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 4, 0]], -5.0, epsilon = 1e-10);
}

// ============================================================================
// IEEE 754 Edge Cases
// ============================================================================

#[test]
fn test_absolute_nan_passthrough() {
    // NaN should pass through unchanged (fabs(NaN) = NaN)
    let data = array![[[f64::NAN, 1.0], [-2.0, f64::NAN]]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 2);
    let flattened = points.flatten();
    let abs_all = flattened.absolute(None, None).unwrap();

    let result = abs_all.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // NaN stays NaN
    assert!(output[[0, 0, 0]].is_nan());
    assert_relative_eq!(output[[0, 1, 0]], 1.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 2, 0]], 2.0, epsilon = 1e-10);
    assert!(output[[0, 3, 0]].is_nan());
}

#[test]
fn test_absolute_negative_zero() {
    // fabs(-0.0) should return +0.0
    let data = array![[[-0.0, 0.0]]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 1);
    let flattened = points.flatten();
    let abs_all = flattened.absolute(None, None).unwrap();

    let result = abs_all.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // Both should be +0.0
    assert_eq!(output[[0, 0, 0]], 0.0);
    assert_eq!(output[[0, 1, 0]], 0.0);
    // Check sign bit: +0.0 should not be negative
    assert!(!output[[0, 0, 0]].is_sign_negative());
    assert!(!output[[0, 1, 0]].is_sign_negative());
}

#[test]
fn test_absolute_infinity() {
    // fabs(-inf) = +inf, fabs(+inf) = +inf
    let data = array![[[f64::NEG_INFINITY, f64::INFINITY]]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 1);
    let flattened = points.flatten();
    let abs_all = flattened.absolute(None, None).unwrap();

    let result = abs_all.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    assert_eq!(output[[0, 0, 0]], f64::INFINITY);
    assert_eq!(output[[0, 1, 0]], f64::INFINITY);
}

// ============================================================================
// Multi-Timestep Behavior
// ============================================================================

#[test]
fn test_absolute_multi_timestep() {
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    let flattened = points.flatten();
    let abs_all = flattened.absolute(None, None).unwrap();

    let result = abs_all.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // Verify all 3 timesteps have correct absolute values
    assert_eq!(output.shape(), &[3, 8, 1]);

    // t=0: [-1, 2, 3, -4, -5, -6, 7, 8] -> [1, 2, 3, 4, 5, 6, 7, 8]
    assert_relative_eq!(output[[0, 0, 0]], 1.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 3, 0]], 4.0, epsilon = 1e-10);

    // t=1: [-2, 3, 4, -5, -6, -7, 8, 9] -> [2, 3, 4, 5, 6, 7, 8, 9]
    assert_relative_eq!(output[[1, 0, 0]], 2.0, epsilon = 1e-10);
    assert_relative_eq!(output[[1, 3, 0]], 5.0, epsilon = 1e-10);

    // t=2: [-3, 4, 5, -6, -7, -8, 9, 10] -> [3, 4, 5, 6, 7, 8, 9, 10]
    assert_relative_eq!(output[[2, 0, 0]], 3.0, epsilon = 1e-10);
    assert_relative_eq!(output[[2, 3, 0]], 6.0, epsilon = 1e-10);
}

// ============================================================================
// K-Context Integration Tests
// ============================================================================

#[test]
fn test_absolute_after_flatten() {
    // absolute() after flatten() should respect k-context transformation
    let data = make_test_data().slice(s![.., 0..2, ..]).to_owned();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 2); // 2 points
    let flattened = points.flatten(); // 4 scalar values
    let abs_selective = flattened.absolute(Some(&[1, 3]), None).unwrap(); // abs on odd indices (y components)

    let result = abs_selective.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // t=0, points 0,1: [(-1, 2), (3, -4)]
    // flattened: [-1, 2, 3, -4]
    // abs on [1, 3]: [-1, 2, 3, 4]
    assert_relative_eq!(output[[0, 0, 0]], -1.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 1, 0]], 2.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 2, 0]], 3.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 3, 0]], 4.0, epsilon = 1e-10); // abs applied
}

#[test]
fn test_absolute_after_concatenate() {
    // absolute() after concatenate() should work correctly
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    let flattened = points.flatten(); // 8 values

    // Concatenate with a constant
    let with_const = flattened.concatenate(-10.0); // 9 values

    // Apply abs to index 8 (the constant)
    let abs_const = with_const.absolute(Some(&[8]), None).unwrap();

    let result = abs_const.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // The constant at index 8 should be 10.0 (abs of -10.0)
    assert_relative_eq!(output[[0, 8, 0]], 10.0, epsilon = 1e-10);
    // Other values unchanged
    assert_relative_eq!(output[[0, 0, 0]], -1.0, epsilon = 1e-10);
}

// ============================================================================
// Chained Operations
// ============================================================================

#[test]
fn test_absolute_chain_with_arithmetic() {
    // absolute() can be chained with other operations
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    let flattened = points.flatten();

    // Chain: flatten -> abs -> add constant -> multiply
    let abs_all = flattened.absolute(None, None).unwrap();
    let added = abs_all.add(1.0).unwrap();
    let multiplied = added.multiply(2.0).unwrap();

    let result = multiplied.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // t=0: original [-1, 2, ...] -> abs [1, 2, ...] -> add [2, 3, ...] -> mul [4, 6, ...]
    assert_relative_eq!(output[[0, 0, 0]], 4.0, epsilon = 1e-10); // (1 + 1) * 2
    assert_relative_eq!(output[[0, 1, 0]], 6.0, epsilon = 1e-10); // (2 + 1) * 2
}

#[test]
fn test_absolute_chain_with_reduce() {
    // absolute() followed by reduce
    let data = make_test_data().slice(s![.., 0..2, ..]).to_owned();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 2); // 2 points
    let flattened = points.flatten(); // 4 values
    let abs_all = flattened.absolute(None, None).unwrap();
    let sum = abs_all.reduce_sum();

    let result = sum.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // t=0: flattened = [-1, 2, 3, -4], abs = [1, 2, 3, 4], sum = 10
    assert_relative_eq!(output[[0, 0, 0]], 10.0, epsilon = 1e-10);
}

// ============================================================================
// Error Handling
// ============================================================================

#[test]
fn test_absolute_index_out_of_bounds() {
    let points = ExprBuilder::<Point>::new("pose", 4);
    let flattened = points.flatten(); // 8 components

    // Index 10 is out of bounds for cardinality 8
    let result = flattened.absolute(Some(&[10]), None);
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("out of bounds"));
}

#[test]
fn test_absolute_preserves_cardinality() {
    let points = ExprBuilder::<Point>::new("pose", 5);
    let flattened = points.flatten(); // 10 components
    assert_eq!(flattened.cardinality(), 10);

    let abs_all = flattened.absolute(None, None).unwrap();
    assert_eq!(abs_all.cardinality(), 10);

    let abs_selective = flattened.absolute(Some(&[1, 3, 5]), None).unwrap();
    assert_eq!(abs_selective.cardinality(), 10);
}

// ============================================================================
// Shift State Tests
// ============================================================================

#[test]
fn test_absolute_with_shifted_scalar() {
    // absolute() should work with HasShift scalars
    let data = make_test_data().slice(s![.., 0..2, ..]).to_owned();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 2);
    let shifted = points.shift(&[-1], BroadcastMode::ElementWise).unwrap();

    // Compute displacement from shifted to current (velocity vector)
    let velocity = shifted.to(&points, false).unwrap();
    let flattened = velocity.flatten(); // Still HasShift

    // Apply absolute value to velocity components
    let abs_vel = flattened.absolute(None, None).unwrap();

    // Finalize shift and compile
    let finalized = abs_vel.finalize_shift(FillMode::Edge);
    let result = finalized.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // Should produce valid absolute velocity values
    assert_eq!(output.shape(), &[3, 4, 1]);
    // All values should be non-negative (absolute velocities)
    for t in 0..3 {
        for k in 0..4 {
            assert!(output[[t, k, 0]] >= 0.0 || output[[t, k, 0]].is_nan());
        }
    }
}

// ============================================================================
// Static Scalar Tests
// ============================================================================

#[test]
fn test_absolute_static_scalar() {
    // absolute() should work with static data
    let static_data = array![[-1.0, 2.0], [3.0, -4.0], [-5.0, -6.0]];
    let inputs = InputData::new()
        .add_static("ref_points", static_data.view())
        .unwrap();

    let static_points = StaticPoint::new("ref_points", 3);
    let flattened = static_points.flatten(); // 6 static scalar values
    let abs_all = flattened.absolute(None, None).unwrap();

    let result = abs_all.compile().unwrap();
    let output = result.compute(&inputs).unwrap();

    // Static output has no time dimension
    assert_eq!(output.shape(), &[6, 1]);

    // Check absolute values: [-1, 2, 3, -4, -5, -6] -> [1, 2, 3, 4, 5, 6]
    assert_relative_eq!(output[[0, 0]], 1.0, epsilon = 1e-10);
    assert_relative_eq!(output[[1, 0]], 2.0, epsilon = 1e-10);
    assert_relative_eq!(output[[2, 0]], 3.0, epsilon = 1e-10);
    assert_relative_eq!(output[[3, 0]], 4.0, epsilon = 1e-10);
    assert_relative_eq!(output[[4, 0]], 5.0, epsilon = 1e-10);
    assert_relative_eq!(output[[5, 0]], 6.0, epsilon = 1e-10);
}

// ============================================================================
// Large Cardinality Test
// ============================================================================

#[test]
fn test_absolute_large_cardinality() {
    // Test with cardinality > SIMD width to ensure partial batches work
    let n_points = 17; // 34 scalar values = 8*4 + 2 (tests partial batch)
    let mut data_vec = Vec::with_capacity(n_points * 2);
    for i in 0..n_points {
        // Alternate positive and negative values
        let x = if i % 2 == 0 {
            -(i as f64 + 1.0)
        } else {
            i as f64 + 1.0
        };
        let y = -(i as f64 + 1.0) * 0.5; // Always negative for y
        data_vec.push([x, y]);
    }

    let data: ndarray::Array3<f64> =
        ndarray::Array3::from_shape_vec((1, n_points, 2), data_vec.into_iter().flatten().collect())
            .unwrap();

    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", n_points);
    let flattened = points.flatten();
    let abs_all = flattened.absolute(None, None).unwrap();

    let result = abs_all.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    assert_eq!(output.shape(), &[1, n_points * 2, 1]);

    // All values should be positive after absolute
    for k in 0..(n_points * 2) {
        assert!(
            output[[0, k, 0]] >= 0.0,
            "Expected positive value at k={}, got {}",
            k,
            output[[0, k, 0]]
        );
    }
}

// ============================================================================
// Vector absolute (dim=0): abs selected K features, both components
// ============================================================================

#[test]
fn test_vector_abs_all_dim0() {
    // dim=0 on Vector with no indices: fabs both components for all K
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    // Displacement gives us a Vector with known negative values
    let shifted = points.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let velocity = shifted.to(&points, false).unwrap();

    // Apply absolute value to all K, both components (dim=0, default)
    let abs_vel = velocity.absolute(None, None).unwrap();
    let finalized = abs_vel.finalize_shift(FillMode::Edge);

    let result = finalized.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    // Output shape: (T, K, 2) — vector output
    assert_eq!(output.shape(), &[3, 4, 2]);

    // All values should be non-negative
    for t in 0..3 {
        for k in 0..4 {
            assert!(
                output[[t, k, 0]] >= 0.0 || output[[t, k, 0]].is_nan(),
                "x at t={t}, k={k}: {}",
                output[[t, k, 0]]
            );
            assert!(
                output[[t, k, 1]] >= 0.0 || output[[t, k, 1]].is_nan(),
                "y at t={t}, k={k}: {}",
                output[[t, k, 1]]
            );
        }
    }
}

#[test]
fn test_vector_abs_selective_dim0() {
    // dim=0 on Vector with selective indices: fabs both components for selected K only
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // Use points directly as vectors (they have both positive and negative components)
    let points = ExprBuilder::<Point>::new("pose", 4);
    // Convert points to vectors via displacement from origin-like reference
    let shifted = points.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let velocity = shifted.to(&points, false).unwrap();

    // abs only K=0 and K=2 (dim=0)
    let abs_selective = velocity.absolute(Some(&[0, 2]), Some(0)).unwrap();
    let finalized = abs_selective.finalize_shift(FillMode::Edge);

    let result = finalized.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    assert_eq!(output.shape(), &[3, 4, 2]);

    // At t=1 (first non-edge timestep), velocity = [pose[1] - pose[0]]
    // K=0: velocity = (-2-(-1), 3-2) = (-1, 1) -> abs -> (1, 1) ✓
    // K=1: velocity = (4-3, -5-(-4)) = (1, -1) -> NOT abs'd -> (1, -1)
    // K=2: velocity = (-6-(-5), -7-(-6)) = (-1, -1) -> abs -> (1, 1) ✓
    // K=3: velocity = (8-7, 9-8) = (1, 1) -> NOT abs'd -> (1, 1)
    assert_relative_eq!(output[[1, 0, 0]], 1.0, epsilon = 1e-10); // abs'd
    assert_relative_eq!(output[[1, 0, 1]], 1.0, epsilon = 1e-10); // abs'd
    assert_relative_eq!(output[[1, 1, 1]], -1.0, epsilon = 1e-10); // NOT abs'd
    assert_relative_eq!(output[[1, 2, 0]], 1.0, epsilon = 1e-10); // abs'd
    assert_relative_eq!(output[[1, 2, 1]], 1.0, epsilon = 1e-10); // abs'd
}

// ============================================================================
// Vector absolute (dim=1): abs selected D components, all K
// ============================================================================

#[test]
fn test_vector_abs_y_only_dim1() {
    // dim=1, indices=[1]: fabs y only, leave x unchanged
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    let shifted = points.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let velocity = shifted.to(&points, false).unwrap();

    // abs y component only (dim=1, indices=[1])
    let abs_y = velocity.absolute(Some(&[1]), Some(1)).unwrap();
    let finalized = abs_y.finalize_shift(FillMode::Edge);

    let result = finalized.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    assert_eq!(output.shape(), &[3, 4, 2]);

    // At t=1: velocity K=1 = (1, -1)
    // After abs y: x unchanged (1), y abs'd (1)
    assert_relative_eq!(output[[1, 1, 0]], 1.0, epsilon = 1e-10); // x unchanged
    assert_relative_eq!(output[[1, 1, 1]], 1.0, epsilon = 1e-10); // y abs'd from -1

    // At t=1: velocity K=0 = (-1, 1)
    // After abs y: x unchanged (-1), y unchanged (already positive)
    assert_relative_eq!(output[[1, 0, 0]], -1.0, epsilon = 1e-10); // x unchanged
    assert_relative_eq!(output[[1, 0, 1]], 1.0, epsilon = 1e-10); // y unchanged
}

#[test]
fn test_vector_abs_x_only_dim1() {
    // dim=1, indices=[0]: fabs x only, leave y unchanged
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    let shifted = points.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let velocity = shifted.to(&points, false).unwrap();

    // abs x component only (dim=1, indices=[0])
    let abs_x = velocity.absolute(Some(&[0]), Some(1)).unwrap();
    let finalized = abs_x.finalize_shift(FillMode::Edge);

    let result = finalized.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    assert_eq!(output.shape(), &[3, 4, 2]);

    // At t=1: velocity K=0 = (-1, 1)
    // After abs x: x abs'd (1), y unchanged (1)
    assert_relative_eq!(output[[1, 0, 0]], 1.0, epsilon = 1e-10); // x abs'd from -1
    assert_relative_eq!(output[[1, 0, 1]], 1.0, epsilon = 1e-10); // y unchanged

    // At t=1: velocity K=1 = (1, -1)
    // After abs x: x unchanged (already positive), y unchanged (-1)
    assert_relative_eq!(output[[1, 1, 0]], 1.0, epsilon = 1e-10); // x unchanged
    assert_relative_eq!(output[[1, 1, 1]], -1.0, epsilon = 1e-10); // y unchanged
}

#[test]
fn test_vector_abs_both_dim1() {
    // dim=1, indices=None: fabs both components for all K
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    let shifted = points.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let velocity = shifted.to(&points, false).unwrap();

    // abs both components (dim=1, no indices = all D)
    let abs_both = velocity.absolute(None, Some(1)).unwrap();
    let finalized = abs_both.finalize_shift(FillMode::Edge);

    let result = finalized.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    assert_eq!(output.shape(), &[3, 4, 2]);

    // All values should be non-negative
    for t in 0..3 {
        for k in 0..4 {
            assert!(
                output[[t, k, 0]] >= 0.0 || output[[t, k, 0]].is_nan(),
                "x at t={t}, k={k}: {}",
                output[[t, k, 0]]
            );
            assert!(
                output[[t, k, 1]] >= 0.0 || output[[t, k, 1]].is_nan(),
                "y at t={t}, k={k}: {}",
                output[[t, k, 1]]
            );
        }
    }
}

// ============================================================================
// Point absolute (dim=1)
// ============================================================================

#[test]
fn test_point_abs_dim1() {
    // dim=1 on Point: fabs y component for all K
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    // abs y component of points (dim=1, indices=[1])
    let abs_y = points.absolute(Some(&[1]), Some(1)).unwrap();

    let result = abs_y.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    assert_eq!(output.shape(), &[3, 4, 2]);

    // t=0: points = [(-1,2), (3,-4), (-5,-6), (7,8)]
    // After abs y: x unchanged, y abs'd
    assert_relative_eq!(output[[0, 0, 0]], -1.0, epsilon = 1e-10); // x unchanged
    assert_relative_eq!(output[[0, 0, 1]], 2.0, epsilon = 1e-10); // y unchanged (positive)
    assert_relative_eq!(output[[0, 1, 0]], 3.0, epsilon = 1e-10); // x unchanged
    assert_relative_eq!(output[[0, 1, 1]], 4.0, epsilon = 1e-10); // y abs'd from -4
    assert_relative_eq!(output[[0, 2, 0]], -5.0, epsilon = 1e-10); // x unchanged
    assert_relative_eq!(output[[0, 2, 1]], 6.0, epsilon = 1e-10); // y abs'd from -6
    assert_relative_eq!(output[[0, 3, 0]], 7.0, epsilon = 1e-10); // x unchanged
    assert_relative_eq!(output[[0, 3, 1]], 8.0, epsilon = 1e-10); // y unchanged (positive)
}

#[test]
fn test_point_abs_dim0_all() {
    // dim=0 on Point with no indices: fabs both components for all K
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let points = ExprBuilder::<Point>::new("pose", 4);
    let abs_all = points.absolute(None, None).unwrap();

    let result = abs_all.compile().unwrap();
    let output = result.compute(&inputs, None).unwrap();

    assert_eq!(output.shape(), &[3, 4, 2]);

    // t=0: points = [(-1,2), (3,-4), (-5,-6), (7,8)]
    // After abs all: all absolute
    assert_relative_eq!(output[[0, 0, 0]], 1.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 0, 1]], 2.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 1, 0]], 3.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 1, 1]], 4.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 2, 0]], 5.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 2, 1]], 6.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 3, 0]], 7.0, epsilon = 1e-10);
    assert_relative_eq!(output[[0, 3, 1]], 8.0, epsilon = 1e-10);
}

// ============================================================================
// Error Cases for dim
// ============================================================================

#[test]
fn test_abs_dim1_on_scalar_error() {
    // dim=1 on Scalar should error (D=1 has no spatial axis)
    let points = ExprBuilder::<Point>::new("pose", 4);
    let flattened = points.flatten(); // Scalar
    let result = flattened.absolute(None, Some(1));
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("dim=1"));
}

#[test]
fn test_abs_dim2_error() {
    // dim=2 should error
    let points = ExprBuilder::<Point>::new("pose", 4);
    let result = points.absolute(None, Some(2));
    assert!(result.is_err());
}

#[test]
fn test_abs_dim1_index_oob() {
    // dim=1, index=2 should error (D axis only has 0 and 1)
    let points = ExprBuilder::<Point>::new("pose", 4);
    let result = points.absolute(Some(&[2]), Some(1));
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("out of bounds"));
}
