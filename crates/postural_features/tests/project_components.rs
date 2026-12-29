//! Integration tests for project_components and reject operations.

use approx::assert_relative_eq;
use ndarray::array;
use postural_features::prelude::*;

/// Test data with known vectors for projection/rejection verification.
///
/// 3 timesteps, 5 points:
/// - Point 0: origin (0, 0) at all times
/// - Point 1: (3, 4)  — target vector (from origin)
/// - Point 2: (1, 0)  — x-axis unit vector (from origin)
/// - Point 3: (0, 1)  — y-axis unit vector (from origin)
/// - Point 4: (3, 0)  — x-axis scaled vector (from origin)
fn make_test_data() -> ndarray::Array3<f64> {
    array![
        [[0.0, 0.0], [3.0, 4.0], [1.0, 0.0], [0.0, 1.0], [3.0, 0.0]],
        [[0.0, 0.0], [3.0, 4.0], [1.0, 0.0], [0.0, 1.0], [3.0, 0.0]],
        [[0.0, 0.0], [3.0, 4.0], [1.0, 0.0], [0.0, 1.0], [3.0, 0.0]],
    ]
}

fn make_inputs(data: &ndarray::Array3<f64>) -> InputData<'_> {
    InputData::new().add("pose", data.view()).unwrap()
}

// ---------------------------------------------------------------------------
// project_components tests
// ---------------------------------------------------------------------------

#[test]
fn test_project_components_basic() {
    // Decompose (3,4) relative to x-axis (1,0)
    // Parallel component (projection onto x-axis): 3
    // Perpendicular component (rejection): 4
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    let components = target.project_components(&onto, false).unwrap();
    let kernel = components.compile().unwrap();

    assert_eq!(kernel.num_features(), 1);
    assert_eq!(kernel.dimensionality(), 2);

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[3, 1, 2]);

    // x = signed parallel (projection scalar) = dot(target, onto) / |onto| = 3
    // y = signed perpendicular = cross(onto, target) / |onto|
    //   = (1*4 - 0*3) / 1 = 4, positive because (3,4) is counter-clockwise
    //   from the x-axis
    assert_relative_eq!(result[[0, 0, 0]], 3.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], 4.0, epsilon = 1e-10);
}

#[test]
fn test_project_components_onto_y_axis() {
    // Decompose (3,4) relative to y-axis (0,1)
    // Parallel (along y): 4
    // Perpendicular (across y): -3
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[3]).unwrap(), false)
        .unwrap(); // (0, 1)

    let components = target.project_components(&onto, false).unwrap();
    let kernel = components.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Along y-axis: dot((3,4),(0,1))/|(0,1)| = 4
    // Perpendicular: cross(onto, target)/|onto| = (0*4 - 1*3)/1 = -3,
    // negative because (3,4) is clockwise from the y-axis
    assert_relative_eq!(result[[0, 0, 0]], 4.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], -3.0, epsilon = 1e-10);
    // The two components also satisfy the Pythagorean identity
    let par = result[[0, 0, 0]];
    let perp = result[[0, 0, 1]];
    let target_mag_sq = 3.0f64 * 3.0 + 4.0 * 4.0; // 25
    assert_relative_eq!(par * par + perp * perp, target_mag_sq, epsilon = 1e-10);
}

#[test]
fn test_project_components_perpendicular_vectors() {
    // Target (1,0) onto (0,1): proj=0, rej=-1
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[3]).unwrap(), false)
        .unwrap(); // (0, 1)

    let components = target.project_components(&onto, false).unwrap();
    let kernel = components.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Parallel: dot((1,0),(0,1))/|(0,1)| = 0
    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10);
    // Perpendicular: cross(onto, target)/|onto| = (0*0 - 1*1)/1 = -1
    assert_relative_eq!(result[[0, 0, 1]], -1.0, epsilon = 1e-10);
}

#[test]
fn test_project_components_parallel_vectors() {
    // Target (3,0) onto (1,0): proj=3, rej=0
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[4]).unwrap(), false)
        .unwrap(); // (3, 0)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    let components = target.project_components(&onto, false).unwrap();
    let kernel = components.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Parallel: dot((3,0),(1,0))/|(1,0)| = 3
    assert_relative_eq!(result[[0, 0, 0]], 3.0, epsilon = 1e-10);
    // Perpendicular: 0
    assert_relative_eq!(result[[0, 0, 1]], 0.0, epsilon = 1e-10);
}

#[test]
fn test_project_components_zero_onto_vector() {
    // Both components divide by |onto|, which is 0 here, so both are NaN.
    let data = array![[[0.0, 0.0], [3.0, 4.0]]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 2);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[0]).unwrap(), false)
        .unwrap(); // (0, 0)

    let components = target.project_components(&onto, false).unwrap();
    let kernel = components.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert!(result[[0, 0, 0]].is_nan());
    assert!(result[[0, 0, 1]].is_nan());
}

#[test]
fn test_project_components_cross_mode() {
    // Cross mode: 2 targets x 2 onto vectors = 4 output features
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    // Targets: (3,4) and (1,0)
    let target = coords
        .select(&[0, 0])
        .unwrap()
        .to(&coords.select(&[1, 2]).unwrap(), false)
        .unwrap();
    // Onto: (1,0) and (0,1)
    let onto = coords
        .select(&[0, 0])
        .unwrap()
        .to(&coords.select(&[2, 3]).unwrap(), false)
        .unwrap();

    let components = target.project_components(&onto, true).unwrap();
    let kernel = components.compile().unwrap();

    assert_eq!(kernel.num_features(), 4); // 2 x 2

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[3, 4, 2]);

    // k=0: (3,4) onto (1,0) -> par=3, perp = cross(onto, target)/|onto| = (1*4-0*3)/1 = 4
    assert_relative_eq!(result[[0, 0, 0]], 3.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], 4.0, epsilon = 1e-10);

    // k=1: (3,4) onto (0,1) -> par=4
    assert_relative_eq!(result[[0, 1, 0]], 4.0, epsilon = 1e-10);

    // k=2: (1,0) onto (1,0) -> par=1, perp=0
    assert_relative_eq!(result[[0, 2, 0]], 1.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 2, 1]], 0.0, epsilon = 1e-10);

    // k=3: (1,0) onto (0,1) -> par=0, perp = (0*0 - 1*1)/1 = -1
    assert_relative_eq!(result[[0, 3, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 3, 1]], -1.0, epsilon = 1e-10);
}

#[test]
fn test_project_components_pythagorean_identity() {
    // For any target and onto: par^2 + perp^2 = |target|^2
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4), |target|^2 = 25

    // Test against multiple onto vectors
    for onto_idx in [2usize, 3, 4] {
        let onto = coords
            .select(&[0])
            .unwrap()
            .to(&coords.select(&[onto_idx]).unwrap(), false)
            .unwrap();

        let components = target.project_components(&onto, false).unwrap();
        let kernel = components.compile().unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        let par = result[[0, 0, 0]];
        let perp = result[[0, 0, 1]];
        let target_mag_sq = 25.0; // 3^2 + 4^2

        assert_relative_eq!(par * par + perp * perp, target_mag_sq, epsilon = 1e-10,);
    }
}

#[test]
fn test_project_components_timestep_consistency() {
    // Verify the same result at each timestep (constant data)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap();
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap();

    let components = target.project_components(&onto, false).unwrap();
    let kernel = components.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    for t in 0..3 {
        assert_relative_eq!(result[[t, 0, 0]], 3.0, epsilon = 1e-10);
        assert_relative_eq!(result[[t, 0, 1]], 4.0, epsilon = 1e-10);
    }
}

// ---------------------------------------------------------------------------
// reject tests
// ---------------------------------------------------------------------------

#[test]
fn test_reject_basic() {
    // reject((3,4), (1,0)) = (3,4) - proj((3,4),(1,0))
    //                      = (3,4) - (3,0) = (0,4)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    let rej = target.reject(&onto, false).unwrap();
    let kernel = rej.compile().unwrap();

    assert_eq!(kernel.num_features(), 1);
    assert_eq!(kernel.dimensionality(), 2);

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[3, 1, 2]);

    // Rejection of (3,4) from (1,0) = (0, 4)
    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], 4.0, epsilon = 1e-10);
}

#[test]
fn test_reject_perpendicular_vectors() {
    // reject((1,0), (0,1)) = (1,0) - proj((1,0),(0,1))
    //                      = (1,0) - (0,0) = (1,0)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[3]).unwrap(), false)
        .unwrap(); // (0, 1)

    let rej = target.reject(&onto, false).unwrap();
    let kernel = rej.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Perpendicular: rejection = full target vector
    assert_relative_eq!(result[[0, 0, 0]], 1.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], 0.0, epsilon = 1e-10);
}

#[test]
fn test_reject_parallel_vectors() {
    // reject((3,0), (1,0)) = (3,0) - (3,0) = (0,0)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[4]).unwrap(), false)
        .unwrap(); // (3, 0)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    let rej = target.reject(&onto, false).unwrap();
    let kernel = rej.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Parallel: rejection = zero vector
    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], 0.0, epsilon = 1e-10);
}

#[test]
fn test_reject_equivalence_to_target_minus_project() {
    // reject(target, onto) == target - project(target, onto)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    // Method 1: reject()
    let rej = target.reject(&onto, false).unwrap();
    let kernel1 = rej.compile().unwrap();
    let result1 = kernel1.compute(&inputs, None).unwrap();

    // Method 2: target - project(target, onto)
    let proj = target.project(&onto, false).unwrap();
    let manual_rej = target.subtract(&proj).unwrap();
    let kernel2 = manual_rej.compile().unwrap();
    let result2 = kernel2.compute(&inputs, None).unwrap();

    for t in 0..3 {
        assert_relative_eq!(result1[[t, 0, 0]], result2[[t, 0, 0]], epsilon = 1e-10);
        assert_relative_eq!(result1[[t, 0, 1]], result2[[t, 0, 1]], epsilon = 1e-10);
    }
}

#[test]
fn test_reject_dot_onto_approximately_zero() {
    // dot(reject(target, onto), onto) should be approximately 0
    // We compute this by flattening the rejection and onto vectors to get
    // their components, then manually checking the dot product.
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    // Compute rejection vector
    let rej = target.reject(&onto, false).unwrap();
    let kernel_rej = rej.compile().unwrap();
    let result_rej = kernel_rej.compute(&inputs, None).unwrap();

    // Compute onto vector
    let kernel_onto = onto.compile().unwrap();
    let result_onto = kernel_onto.compute(&inputs, None).unwrap();

    // Manual dot product: rej.x * onto.x + rej.y * onto.y
    for t in 0..3 {
        let dot = result_rej[[t, 0, 0]] * result_onto[[t, 0, 0]]
            + result_rej[[t, 0, 1]] * result_onto[[t, 0, 1]];
        assert_relative_eq!(dot, 0.0, epsilon = 1e-10);
    }
}

#[test]
fn test_project_onto_zero_vector() {
    // The projection scale is 0/0 here, so both components come out NaN.
    let data = array![[[0.0, 0.0], [3.0, 4.0]]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 2);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[0]).unwrap(), false)
        .unwrap(); // (0, 0)

    let proj = target.project(&onto, false).unwrap();
    let kernel = proj.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert!(result[[0, 0, 0]].is_nan());
    assert!(result[[0, 0, 1]].is_nan());
}

#[test]
fn test_reject_zero_onto_vector() {
    // A zero-length onto makes the projection NaN, and target - NaN is NaN.
    let data = array![[[0.0, 0.0], [3.0, 4.0]]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 2);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[0]).unwrap(), false)
        .unwrap(); // (0, 0)

    let rej = target.reject(&onto, false).unwrap();
    let kernel_rej = rej.compile().unwrap();
    let result_rej = kernel_rej.compute(&inputs, None).unwrap();

    assert!(result_rej[[0, 0, 0]].is_nan());
    assert!(result_rej[[0, 0, 1]].is_nan());
}

#[test]
fn test_reject_cross_mode_single_cardinality() {
    // Cross mode with cardinality-1 vectors works fine (1x1 = 1 output)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    let rej = target.reject(&onto, true).unwrap();
    let kernel = rej.compile().unwrap();

    assert_eq!(kernel.num_features(), 1);

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[3, 1, 2]);

    // reject((3,4), (1,0)) = (0, 4)
    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], 4.0, epsilon = 1e-10);
}

#[test]
fn test_reject_cross_mode() {
    // target cardinality=2, onto cardinality=2 -> 4 output features (2x2 cross product)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let origin = coords.select(&[0]).unwrap();

    // target: (3,4) and (1,0) — displacements from p0 to p1 and p0 to p2
    let target = origin.to(&coords.select(&[1, 2]).unwrap(), true).unwrap(); // cardinality 2: (3,4), (1,0)

    // onto: (1,0) and (0,1) — displacements from p0 to p2 and p0 to p3
    let onto = origin.to(&coords.select(&[2, 3]).unwrap(), true).unwrap(); // cardinality 2: (1,0), (0,1)

    let rej = target.reject(&onto, true).unwrap();
    let kernel = rej.compile().unwrap();

    assert_eq!(kernel.num_features(), 4); // 2x2 cross product

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[3, 4, 2]);

    // At t=0:
    // target[0] = (3,4), target[1] = (1,0)
    // onto[0] = (1,0), onto[1] = (0,1)
    //
    // k=0: reject((3,4), (1,0)) = (3,4) - proj((3,4),(1,0)) = (3,4) - (3,0) = (0,4)
    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], 4.0, epsilon = 1e-10);

    // k=1: reject((3,4), (0,1)) = (3,4) - proj((3,4),(0,1)) = (3,4) - (0,4) = (3,0)
    assert_relative_eq!(result[[0, 1, 0]], 3.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 1, 1]], 0.0, epsilon = 1e-10);

    // k=2: reject((1,0), (1,0)) = (1,0) - proj((1,0),(1,0)) = (1,0) - (1,0) = (0,0)
    assert_relative_eq!(result[[0, 2, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 2, 1]], 0.0, epsilon = 1e-10);

    // k=3: reject((1,0), (0,1)) = (1,0) - proj((1,0),(0,1)) = (1,0) - (0,0) = (1,0)
    assert_relative_eq!(result[[0, 3, 0]], 1.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 3, 1]], 0.0, epsilon = 1e-10);
}

// ---------------------------------------------------------------------------
// Combined / relationship tests
// ---------------------------------------------------------------------------

#[test]
fn test_project_plus_reject_equals_target() {
    // project(target, onto) + reject(target, onto) == target
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    // Compute target, project, reject separately
    let kernel_target = target.compile().unwrap();
    let result_target = kernel_target.compute(&inputs, None).unwrap();

    let proj = target.project(&onto, false).unwrap();
    let kernel_proj = proj.compile().unwrap();
    let result_proj = kernel_proj.compute(&inputs, None).unwrap();

    let rej = target.reject(&onto, false).unwrap();
    let kernel_rej = rej.compile().unwrap();
    let result_rej = kernel_rej.compute(&inputs, None).unwrap();

    for t in 0..3 {
        // proj + rej should equal the original target vector
        let sum_x = result_proj[[t, 0, 0]] + result_rej[[t, 0, 0]];
        let sum_y = result_proj[[t, 0, 1]] + result_rej[[t, 0, 1]];
        assert_relative_eq!(sum_x, result_target[[t, 0, 0]], epsilon = 1e-10);
        assert_relative_eq!(sum_y, result_target[[t, 0, 1]], epsilon = 1e-10);
    }
}

#[test]
fn test_project_components_consistency_with_project_and_reject_magnitudes() {
    // project_components gives (par, perp) where:
    // |par| = |project(target, onto)| (magnitude of vector projection)
    // |perp| = |reject(target, onto)| (magnitude of vector rejection)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    // project_components
    let components = target.project_components(&onto, false).unwrap();
    let kernel_pc = components.compile().unwrap();
    let result_pc = kernel_pc.compute(&inputs, None).unwrap();

    // Vector projection magnitude
    let proj = target.project(&onto, false).unwrap();
    let proj_mag = proj.magnitude();
    let kernel_pm = proj_mag.compile().unwrap();
    let result_pm = kernel_pm.compute(&inputs, None).unwrap();

    // Vector rejection magnitude
    let rej = target.reject(&onto, false).unwrap();
    let rej_mag = rej.magnitude();
    let kernel_rm = rej_mag.compile().unwrap();
    let result_rm = kernel_rm.compute(&inputs, None).unwrap();

    let par = result_pc[[0, 0, 0]]; // signed parallel
    let perp = result_pc[[0, 0, 1]]; // signed perpendicular

    // |par| should equal |proj|
    assert_relative_eq!(par.abs(), result_pm[[0, 0, 0]], epsilon = 1e-10);
    // |perp| should equal |rej|
    assert_relative_eq!(perp.abs(), result_rm[[0, 0, 0]], epsilon = 1e-10);
}

#[test]
fn test_project_components_parallel_equals_project_scalar_times_onto_magnitude() {
    // project_components.x (parallel) should equal project_scalar * |onto|.
    //
    // project_scalar = dot(target, onto) / |onto|^2
    // project_components.x = dot(target, onto) / |onto|
    // Therefore: project_components.x = project_scalar * |onto|
    //
    // The Pythagorean identity test already covers the round-trip property
    // (par^2 + perp^2 = |target|^2), so this test focuses on the scalar
    // coefficient relationship.
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap(); // (1, 0)

    // project_components
    let components = target.project_components(&onto, false).unwrap();
    let kernel_pc = components.compile().unwrap();
    let result_pc = kernel_pc.compute(&inputs, None).unwrap();

    // project_scalar
    let coeff = target.project_scalar(&onto, false).unwrap();
    let kernel_ps = coeff.compile().unwrap();
    let result_ps = kernel_ps.compute(&inputs, None).unwrap();

    // |onto|
    let onto_mag = onto.magnitude();
    let kernel_mag = onto_mag.compile().unwrap();
    let result_mag = kernel_mag.compute(&inputs, None).unwrap();

    for t in 0..3 {
        let par = result_pc[[t, 0, 0]];
        let scalar_coeff = result_ps[[t, 0, 0]];
        let onto_len = result_mag[[t, 0, 0]];
        assert_relative_eq!(par, scalar_coeff * onto_len, epsilon = 1e-10);
    }
}

#[test]
fn test_project_components_parallel_equals_project_scalar_times_onto_magnitude_non_unit() {
    // Same relationship with a non-unit onto vector: (3,0) has |onto| = 3.
    // target = (3,4), onto = (3,0)
    // project_scalar = dot((3,4),(3,0)) / |(3,0)|^2 = 9/9 = 1
    // project_components.x = dot((3,4),(3,0)) / |(3,0)| = 9/3 = 3
    // Verify: project_components.x == project_scalar * |onto| = 1 * 3 = 3
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (3, 4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[4]).unwrap(), false)
        .unwrap(); // (3, 0)

    let components = target.project_components(&onto, false).unwrap();
    let kernel_pc = components.compile().unwrap();
    let result_pc = kernel_pc.compute(&inputs, None).unwrap();

    let coeff = target.project_scalar(&onto, false).unwrap();
    let kernel_ps = coeff.compile().unwrap();
    let result_ps = kernel_ps.compute(&inputs, None).unwrap();

    let onto_mag = onto.magnitude();
    let kernel_mag = onto_mag.compile().unwrap();
    let result_mag = kernel_mag.compute(&inputs, None).unwrap();

    // Verify exact values
    assert_relative_eq!(result_ps[[0, 0, 0]], 1.0, epsilon = 1e-10); // scalar coeff
    assert_relative_eq!(result_mag[[0, 0, 0]], 3.0, epsilon = 1e-10); // |onto|
    assert_relative_eq!(result_pc[[0, 0, 0]], 3.0, epsilon = 1e-10); // parallel

    // Verify the relationship
    for t in 0..3 {
        let par = result_pc[[t, 0, 0]];
        let scalar_coeff = result_ps[[t, 0, 0]];
        let onto_len = result_mag[[t, 0, 0]];
        assert_relative_eq!(par, scalar_coeff * onto_len, epsilon = 1e-10);
    }
}

#[test]
fn test_project_components_with_varying_data() {
    // Test with data that changes over time to ensure temporal correctness
    let data = array![
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], // t=0: target=(1,0), onto=(0,1)
        [[0.0, 0.0], [1.0, 1.0], [1.0, 0.0]], // t=1: target=(1,1), onto=(1,0)
        [[0.0, 0.0], [0.0, 5.0], [0.0, 1.0]], // t=2: target=(0,5), onto=(0,1)
    ];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 3);
    let target = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap();
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[2]).unwrap(), false)
        .unwrap();

    let components = target.project_components(&onto, false).unwrap();
    let kernel = components.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // t=0: (1,0) onto (0,1) -> par = dot/|onto| = 0/1 = 0
    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10);
    // perp = cross(onto, target)/|onto| = (0*0 - 1*1)/1 = -1
    assert_relative_eq!(result[[0, 0, 1]], -1.0, epsilon = 1e-10);

    // t=1: (1,1) onto (1,0) -> par = dot/|onto| = 1/1 = 1
    assert_relative_eq!(result[[1, 0, 0]], 1.0, epsilon = 1e-10);
    // perp = cross(onto, target)/|onto| = (1*1 - 0*1)/1 = 1
    assert_relative_eq!(result[[1, 0, 1]], 1.0, epsilon = 1e-10);
    // Pythagorean: par^2 + perp^2 = |target|^2 = 2
    let par1 = result[[1, 0, 0]];
    let perp1 = result[[1, 0, 1]];
    assert_relative_eq!(par1 * par1 + perp1 * perp1, 2.0, epsilon = 1e-10);

    // t=2: (0,5) onto (0,1) -> par = dot/|onto| = 5/1 = 5
    assert_relative_eq!(result[[2, 0, 0]], 5.0, epsilon = 1e-10);
    assert_relative_eq!(result[[2, 0, 1]], 0.0, epsilon = 1e-10);
}
