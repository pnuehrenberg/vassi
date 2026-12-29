//! Integration tests for alignment (cosine similarity) operation.

use approx::assert_relative_eq;
use ndarray::array;
use postural_features::prelude::*;

/// Test data with known vectors for alignment verification.
///
/// 3 timesteps, 5 points:
/// - Point 0: origin (0, 0) at all times
/// - Point 1: (3, 4)  — general vector
/// - Point 2: (1, 0)  — x-axis unit vector
/// - Point 3: (0, 1)  — y-axis unit vector
/// - Point 4: (6, 8)  — parallel to point 1 (same direction, 2x magnitude)
fn make_test_data() -> ndarray::Array3<f64> {
    array![
        [[0.0, 0.0], [3.0, 4.0], [1.0, 0.0], [0.0, 1.0], [6.0, 8.0]],
        [[0.0, 0.0], [3.0, 4.0], [1.0, 0.0], [0.0, 1.0], [6.0, 8.0]],
        [[0.0, 0.0], [3.0, 4.0], [1.0, 0.0], [0.0, 1.0], [6.0, 8.0]],
    ]
}

fn make_inputs(data: &ndarray::Array3<f64>) -> InputData<'_> {
    InputData::new().add("pose", data.view()).unwrap()
}

// ---------------------------------------------------------------------------
// Basic correctness
// ---------------------------------------------------------------------------

#[test]
fn test_alignment_parallel_vectors() {
    // (3,4) and (6,8) are parallel → cosine similarity = 1.0
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let v1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let v2 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[4]).unwrap(), false)
        .unwrap(); // (6, 8)

    let alignment = v1.alignment(&v2, false).unwrap();
    let kernel = alignment.compile().unwrap();

    assert_eq!(kernel.num_features(), 1);
    assert_eq!(kernel.dimensionality(), 1);

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[3, 1, 1]);

    for t in 0..3 {
        assert_relative_eq!(result[[t, 0, 0]], 1.0, epsilon = 1e-10);
    }
}

#[test]
fn test_alignment_perpendicular_vectors() {
    // (1,0) and (0,1) are perpendicular → cosine similarity = 0.0
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let v1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)
    let v2 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[3]).unwrap(), false)
        .unwrap(); // (0, 1)

    let alignment = v1.alignment(&v2, false).unwrap();
    let kernel = alignment.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    for t in 0..3 {
        assert_relative_eq!(result[[t, 0, 0]], 0.0, epsilon = 1e-10);
    }
}

#[test]
fn test_alignment_anti_parallel_vectors() {
    // (1,0) and (-1,0) are anti-parallel → cosine similarity = -1.0
    let data = array![
        [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]],
        [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]],
    ];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 3);
    let v1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (1, 0)
    let v2 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (-1, 0)

    let alignment = v1.alignment(&v2, false).unwrap();
    let kernel = alignment.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    for t in 0..2 {
        assert_relative_eq!(result[[t, 0, 0]], -1.0, epsilon = 1e-10);
    }
}

#[test]
fn test_alignment_known_angle() {
    // (1,0) and (1,1): cos(45°) = 1/sqrt(2) ≈ 0.7071
    let data = array![[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 3);
    let v1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (1, 0)
    let v2 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 1)

    let alignment = v1.alignment(&v2, false).unwrap();
    let kernel = alignment.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    let expected = 1.0 / 2.0_f64.sqrt(); // cos(45°)
    assert_relative_eq!(result[[0, 0, 0]], expected, epsilon = 1e-10);
}

// ---------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------

#[test]
fn test_alignment_zero_vector_returns_nan() {
    // A zero-length operand divides 0 by 0, so the cosine is NaN.
    let data = array![[[0.0, 0.0], [1.0, 0.0]]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 2);
    // v1 = (0,0) - (0,0) = zero vector (point 0 to itself)
    let v1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[0]).unwrap(), false)
        .unwrap();
    let v2 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (1, 0)

    let alignment = v1.alignment(&v2, false).unwrap();
    let kernel = alignment.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert!(result[[0, 0, 0]].is_nan());
}

// ---------------------------------------------------------------------------
// Mathematical properties
// ---------------------------------------------------------------------------

#[test]
fn test_alignment_symmetry() {
    // alignment(a, b) == alignment(b, a)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let v1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let v2 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    let ab = v1.alignment(&v2, false).unwrap();
    let ba = v2.alignment(&v1, false).unwrap();

    let kernel_ab = ab.compile().unwrap();
    let kernel_ba = ba.compile().unwrap();
    let result_ab = kernel_ab.compute(&inputs, None).unwrap();
    let result_ba = kernel_ba.compute(&inputs, None).unwrap();

    for t in 0..3 {
        assert_relative_eq!(result_ab[[t, 0, 0]], result_ba[[t, 0, 0]], epsilon = 1e-10);
    }
}

#[test]
fn test_alignment_magnitude_independent() {
    // alignment((3,4), (1,0)) == alignment((6,8), (1,0)) (same direction, different magnitude)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let x_axis = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)
    let v_short = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let v_long = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[4]).unwrap(), false)
        .unwrap(); // (6, 8)

    let short_align = v_short.alignment(&x_axis, false).unwrap();
    let long_align = v_long.alignment(&x_axis, false).unwrap();

    let kernel_short = short_align.compile().unwrap();
    let kernel_long = long_align.compile().unwrap();
    let result_short = kernel_short.compute(&inputs, None).unwrap();
    let result_long = kernel_long.compute(&inputs, None).unwrap();

    for t in 0..3 {
        assert_relative_eq!(
            result_short[[t, 0, 0]],
            result_long[[t, 0, 0]],
            epsilon = 1e-10
        );
    }
}

#[test]
fn test_alignment_bounded() {
    // -1 ≤ alignment ≤ 1 for any input
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let v1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let v2 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    let alignment = v1.alignment(&v2, false).unwrap();
    let kernel = alignment.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    for t in 0..3 {
        assert!(result[[t, 0, 0]] >= -1.0 - 1e-10);
        assert!(result[[t, 0, 0]] <= 1.0 + 1e-10);
    }
}

// ---------------------------------------------------------------------------
// Cross mode (broadcast)
// ---------------------------------------------------------------------------

#[test]
fn test_alignment_cross_mode() {
    // 2 vectors x 2 vectors with cross = 4 output features
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let origins = coords.select(&[0, 0]).unwrap();
    let v1 = origins.to(&coords.select(&[1, 2]).unwrap(), false).unwrap(); // [(3,4), (1,0)]
    let v2 = origins.to(&coords.select(&[2, 3]).unwrap(), false).unwrap(); // [(1,0), (0,1)]

    let alignment = v1.alignment(&v2, true).unwrap(); // cross = true
    let kernel = alignment.compile().unwrap();

    assert_eq!(kernel.num_features(), 4); // 2 x 2

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[3, 4, 1]);

    // Expected cosine similarities:
    // (3,4)·(1,0) / (5*1) = 3/5 = 0.6
    // (3,4)·(0,1) / (5*1) = 4/5 = 0.8
    // (1,0)·(1,0) / (1*1) = 1.0
    // (1,0)·(0,1) / (1*1) = 0.0
    assert_relative_eq!(result[[0, 0, 0]], 0.6, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 1, 0]], 0.8, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 2, 0]], 1.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 3, 0]], 0.0, epsilon = 1e-10);
}

// ---------------------------------------------------------------------------
// Name generation
// ---------------------------------------------------------------------------

#[test]
fn test_alignment_names() {
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let v1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap();
    let v2 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap();

    let alignment = v1.alignment(&v2, false).unwrap();
    let names = alignment.names(None, 4, 4).unwrap();

    assert_eq!(names.len(), 1);
    assert!(names[0].starts_with("alignment("));
}

// ---------------------------------------------------------------------------
// Varying data (time-dependent)
// ---------------------------------------------------------------------------

#[test]
fn test_alignment_with_varying_data() {
    let data = array![
        [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]],  // t=0: parallel → 1.0
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],  // t=1: perpendicular → 0.0
        [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]], // t=2: anti-parallel → -1.0
    ];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 3);
    let v1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap();
    let v2 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap();

    let alignment = v1.alignment(&v2, false).unwrap();
    let kernel = alignment.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert_relative_eq!(result[[0, 0, 0]], 1.0, epsilon = 1e-10);
    assert_relative_eq!(result[[1, 0, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[2, 0, 0]], -1.0, epsilon = 1e-10);
}
