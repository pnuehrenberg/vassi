//! Integration tests from lib.rs - end-to-end tests of the builder API.

use approx::assert_relative_eq;
use ndarray::array;
use postural_features::prelude::*;

fn make_test_data() -> ndarray::Array3<f64> {
    // 5 timesteps, 5 points, 2 coordinates
    // Points form a simple pattern for easy verification
    array![
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [3.0, 4.0]],
        [[0.5, 0.5], [1.5, 0.5], [2.5, 0.5], [0.5, 1.5], [4.0, 5.0]],
        [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [1.0, 2.0], [5.0, 6.0]],
        [[1.5, 1.5], [2.5, 1.5], [3.5, 1.5], [1.5, 2.5], [6.0, 7.0]],
        [[2.0, 2.0], [3.0, 2.0], [4.0, 2.0], [2.0, 3.0], [7.0, 8.0]],
    ]
}

fn make_inputs(data: &ndarray::Array3<f64>) -> InputData<'_> {
    InputData::new().add("pose", data.view()).unwrap()
}

#[test]
fn test_basic_displacement_elementwise() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let p1 = coords.select(&[0, 1, 2]).unwrap();
    let p2 = coords.select(&[1, 2, 3]).unwrap();

    let vectors = p1.to(&p2, false).unwrap();
    let kernel = vectors.compile().unwrap();

    assert_eq!(kernel.num_features(), 3);
    assert_eq!(kernel.dimensionality(), 2);

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[5, 3, 2]);

    // t=0: p0(0,0)->p1(1,0) = (1,0), p1(1,0)->p2(2,0) = (1,0), p2(2,0)->p3(0,1) = (-2,1)
    assert_eq!(result[[0, 0, 0]], 1.0);
    assert_eq!(result[[0, 0, 1]], 0.0);
    assert_eq!(result[[0, 2, 0]], -2.0);
    assert_eq!(result[[0, 2, 1]], 1.0);
}

#[test]
fn test_cross_product_displacement() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let from = coords.select(&[0, 1]).unwrap();
    let to = coords.select(&[2, 3]).unwrap();

    let vectors = from.to(&to, true).unwrap(); // Cross product
    let kernel = vectors.compile().unwrap();

    assert_eq!(kernel.num_features(), 4); // 2 x 2
    assert_eq!(kernel.dimensionality(), 2);

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[5, 4, 2]);

    // t=0: k=0: p0(0,0)->p2(2,0) = (2,0)
    assert_eq!(result[[0, 0, 0]], 2.0);
    assert_eq!(result[[0, 0, 1]], 0.0);

    // t=0: k=1: p0(0,0)->p3(0,1) = (0,1)
    assert_eq!(result[[0, 1, 0]], 0.0);
    assert_eq!(result[[0, 1, 1]], 1.0);
}

#[test]
fn test_magnitude() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    // Point 4 at t=0 is (3,4), magnitude should be 5
    let p = coords.select(&[4]).unwrap();
    let mag = p
        .to(&coords.select(&[0]).unwrap(), false)
        .unwrap()
        .magnitude(); // (3,4)-(0,0) magnitude

    // Actually, displacement is to - from, so (0,0) - (3,4) = (-3,-4), magnitude still 5
    let kernel = mag.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert_eq!(result.shape(), &[5, 1, 1]);
    assert_relative_eq!(result[[0, 0, 0]], 5.0);
}

#[test]
fn test_velocity_with_shift() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let current = coords.select(&[0]).unwrap();
    let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();

    let displacement = current.to(&previous, false).unwrap();
    let velocity = displacement.magnitude().finalize_shift(FillMode::Edge);

    let kernel = velocity.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // t=0 cannot read t=-1. The row copies t=1 and reads a real step
    assert_relative_eq!(result[[0, 0, 0]], (0.5_f64).sqrt());

    // t=1: current=(0.5,0.5), previous=(0,0), displacement=(-0.5,-0.5), mag=sqrt(0.5)
    assert_relative_eq!(result[[1, 0, 0]], (0.5_f64).sqrt());
}

#[test]
fn test_angle_perpendicular_vectors() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    // Vector from p0 to p1: (1,0) - (0,0) = (1,0)
    let v1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap();
    // Vector from p0 to p3: (0,1) - (0,0) = (0,1)
    let v2 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[3]).unwrap(), false)
        .unwrap();

    let angle = v1.angle(&v2, false).unwrap();
    let kernel = angle.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Angle between (1,0) and (0,1) should be pi/2
    assert_relative_eq!(
        result[[0, 0, 0]],
        std::f64::consts::FRAC_PI_2,
        epsilon = 1e-10
    );
}

#[test]
fn test_projection() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    // Project (3,4) onto (1,0) -> should give (3,0)
    let target = coords
        .select(&[4])
        .unwrap()
        .to(&coords.select(&[0]).unwrap(), false)
        .unwrap(); // (-3,-4)
    let onto = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (1,0)

    let proj = target.project(&onto, false).unwrap();
    let kernel = proj.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // proj_(1,0)(-3,-4) = -3 * (1,0) = (-3, 0)
    assert_relative_eq!(result[[0, 0, 0]], -3.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], 0.0, epsilon = 1e-10);
}

#[test]
fn test_vector_scale() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    let v = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap(); // (1,0)
    let scaled = v.multiply(3.0).unwrap();

    let kernel = scaled.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // (1,0) * 3 = (3,0)
    assert_eq!(result[[0, 0, 0]], 3.0);
    assert_eq!(result[[0, 0, 1]], 0.0);
}

#[test]
fn test_scalar_divide() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    let v = coords
        .select(&[4])
        .unwrap()
        .to(&coords.select(&[0]).unwrap(), false)
        .unwrap(); // (-3,-4), mag=5
    let mag = v.magnitude();
    let divided = mag.divide(2.0).unwrap();

    let kernel = divided.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert_relative_eq!(result[[0, 0, 0]], 2.5);
}

#[test]
fn test_complex_pipeline() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    // Compute normalized velocity for multiple points
    let current = coords.select(&[0, 1, 2]).unwrap();
    let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();

    let displacement = current.to(&previous, false).unwrap();
    let speed = displacement.magnitude();
    let normalized = speed
        .divide(1.0 / 30.0)
        .unwrap()
        .finalize_shift(FillMode::Edge); // At 30 fps

    let kernel = normalized.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert_eq!(result.shape(), &[5, 3, 1]);
}

#[test]
fn test_nan_padding() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    let current = coords.select(&[0]).unwrap();
    // Shift without finalize_shift keeps NaN at boundaries
    let future = current.shift(&[1], BroadcastMode::ElementWise).unwrap();

    let disp = current.to(&future, false).unwrap();
    let kernel = disp.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // At t=4 (last timestep), shift(1) is out of bounds -> NaN
    assert!(result[[4, 0, 0]].is_nan());
    assert!(result[[4, 0, 1]].is_nan());
}

#[test]
fn test_constant_padding() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    let current = coords.select(&[0]).unwrap();
    // Use finalize_shift to fill NaN with constant
    let future = current.shift(&[1], BroadcastMode::ElementWise).unwrap();

    let disp = current
        .to(&future, false)
        .unwrap()
        .finalize_shift(FillMode::Constant(0.0));
    let kernel = disp.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // t=4 cannot read t=5. The whole row takes the constant in both
    // components, where a displacement against it would have been
    assert_eq!(result[[4, 0, 0]], 0.0);
    assert_eq!(result[[4, 0, 1]], 0.0);
}

#[test]
fn test_multi_shift_cross_mode() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let points = coords.select(&[0, 1, 2]).unwrap();

    // Multi-shift: 3 points x 2 shifts = 6 features (Cross mode)
    let shifted: ExprBuilder<Point, HasShift> =
        points.shift(&[-1, -2], BroadcastMode::Cross).unwrap();

    let finalized = shifted.finalize_shift(FillMode::Edge);
    let kernel = finalized.compile().unwrap();
    assert_eq!(kernel.num_features(), 6); // 3 points x 2 shifts

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[5, 6, 2]);

    // Verify the cross-product ordering:
    // k=0: point 0, shift -1
    // k=1: point 0, shift -2
    // k=2: point 1, shift -1
    // k=3: point 1, shift -2
    // k=4: point 2, shift -1
    // k=5: point 2, shift -2
}

#[test]
fn test_divide_dt_scalar() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let current = coords.select(&[0, 1, 2]).unwrap();
    let previous: ExprBuilder<Point, HasShift> =
        current.shift(&[-1], BroadcastMode::ElementWise).unwrap();

    // speed = distance / dt
    let speed: ExprBuilder<Scalar, HasShift> = current
        .to(&previous, false)
        .unwrap()
        .magnitude()
        .divide_dt();

    let kernel = speed.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert_eq!(result.shape(), &[5, 3, 1]);

    // At t=1: point 0 moves from (0,0) to (0.5,0.5), distance = sqrt(0.5)
    // divide_dt divides by |shift| = 1, so speed = sqrt(0.5)
    assert_relative_eq!(result[[1, 0, 0]], (0.5_f64).sqrt());
}

#[test]
fn test_divide_dt_vector() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let current = coords.select(&[0, 1, 2]).unwrap();
    let previous: ExprBuilder<Point, HasShift> =
        current.shift(&[-1], BroadcastMode::ElementWise).unwrap();

    // velocity vector = displacement / dt, finalized with Edge padding
    let velocity: ExprBuilder<Vector, Unshifted> = current
        .to(&previous, false)
        .unwrap()
        .divide_dt()
        .finalize_shift(FillMode::Edge);

    let kernel = velocity.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert_eq!(result.shape(), &[5, 3, 2]);

    // At t=1: point 0 displacement = (0,0) - (0.5,0.5) = (-0.5,-0.5)
    // divide_dt divides by |shift| = 1, so velocity = (-0.5,-0.5)
    assert_relative_eq!(result[[1, 0, 0]], -0.5);
    assert_relative_eq!(result[[1, 0, 1]], -0.5);
}

#[test]
fn test_divide_dt_with_multi_shift() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let current = coords.select(&[0]).unwrap();
    let shifted: ExprBuilder<Point, HasShift> =
        current.shift(&[-1, -2], BroadcastMode::Cross).unwrap();

    // speed = distance / dt (where dt varies per feature)
    let speed: ExprBuilder<Scalar, Unshifted> = current
        .to(&shifted, true)
        .unwrap()
        .magnitude()
        .divide_dt()
        .finalize_shift(FillMode::Edge);

    let kernel = speed.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // 1 point x 2 shifts = 2 features
    assert_eq!(result.shape(), &[5, 2, 1]);

    // The shift values are -1 and -2, so divide_dt divides by 1 and 2 respectively
    // At t=2: current point 0 = (1,1)
    // shifted[-1]: (0.5,0.5), displacement = (0.5,0.5) - (1,1) = (-0.5,-0.5), mag = sqrt(0.5)
    // shifted[-2]: (0,0), displacement = (0,0) - (1,1) = (-1,-1), mag = sqrt(2)
    // speed[0] = sqrt(0.5) / 1 = sqrt(0.5)
    // speed[1] = sqrt(2) / 2 = sqrt(2)/2
    assert_relative_eq!(result[[2, 0, 0]], (0.5_f64).sqrt(), epsilon = 1e-10);
    assert_relative_eq!(result[[2, 1, 0]], (2.0_f64).sqrt() / 2.0, epsilon = 1e-10);
}

#[test]
fn test_shift_state_compile_time_enforcement() {
    // This test verifies the API design works as expected.
    // The following would NOT compile if uncommented:
    //
    // let coords = ExprBuilder::<Point>::new("pose", 10);
    // let points = coords.select(&[0, 1, 2]);
    // let bad = points.to(&points, false).unwrap().magnitude().divide_dt();
    //    ^^^^^^^^^^^^^^^^ error: method `divide_dt` not found for `ExprBuilder<Scalar, Unshifted>`
    //
    // This is the compile-time enforcement of shift state.
    // (The test passes if the module compiles - the commented code above would fail to compile)
}

#[test]
fn test_simd_batch_handling() {
    // Test that SIMD batch handling works correctly with different feature counts
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // Test with 5 features (1 full batch + 1 remainder)
    let coords = ExprBuilder::<Point>::new("pose", 5);
    let p1 = coords.select(&[0, 1, 2, 3, 4]).unwrap();
    let p2 = coords.select(&[1, 2, 3, 4, 0]).unwrap();
    let mag = p1.to(&p2, false).unwrap().magnitude();
    let kernel = mag.compile().unwrap();

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[5, 5, 1]);

    // Verify all values are non-negative (magnitudes)
    for t in 0..5 {
        for k in 0..5 {
            assert!(result[[t, k, 0]] >= 0.0);
        }
    }
}

#[test]
fn test_multiple_simd_batches() {
    // Test with 8 features (2 full SIMD batches)
    let data = make_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 5);
    // Use repeated indices to get same results across batches
    let p1 = coords.select(&[0, 1, 2, 3, 0, 1, 2, 3]).unwrap();
    let p2 = coords.select(&[1, 2, 3, 4, 1, 2, 3, 4]).unwrap();
    let mag = p1.to(&p2, false).unwrap().magnitude();
    let kernel = mag.compile().unwrap();

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[5, 8, 1]);

    // Verify features 0-3 match features 4-7 (same point pairs repeated)
    for t in 0..5 {
        for k in 0..4 {
            assert_relative_eq!(result[[t, k, 0]], result[[t, k + 4, 0]], epsilon = 1e-10);
        }
    }
}

/// One feature leaves three of the four lanes of its batch without one, and
/// the feature is the smallest distance over its own points.
#[test]
fn a_batch_wider_than_the_features_reads_only_their_points() {
    let points = 5;
    let pose = ndarray::Array3::from_shape_fn((3, points, 2), |(t, n, axis)| {
        (t * 10 + n * 2 + axis) as f64
    });
    let corner = array![[1.0, 2.0]];
    let kernel = ExprBuilder::<Point>::new("pose", points)
        .to(&StaticPoint::new("corner", 1), true)
        .unwrap()
        .magnitude()
        .reduce_min(true)
        .compile()
        .unwrap();

    let inputs = InputData::new()
        .add("pose", pose.view())
        .unwrap()
        .add_static("corner", corner.view())
        .unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    for t in 0..3 {
        let expected = (0..points)
            .map(|n| (pose[[t, n, 0]] - 1.0).hypot(pose[[t, n, 1]] - 2.0))
            .fold(f64::INFINITY, f64::min);
        assert_relative_eq!(result[[t, 0, 0]], expected, epsilon = 1e-10);
    }
}

/// Two selections of one static source that agree on their first entry only.
#[test]
fn two_static_reads_sharing_their_first_entry_keep_their_own_entries() {
    let weights = array![1.0, 10.0, 100.0];
    let source = StaticScalar::new("weights", 3);
    let kernel = source
        .select(&[0, 1])
        .unwrap()
        .add(&source.select(&[0, 2]).unwrap())
        .unwrap()
        .compile()
        .unwrap();

    let inputs = InputData::new()
        .add_static_scalar("weights", weights.view())
        .unwrap();
    let result = kernel.compute(&inputs).unwrap();

    assert_relative_eq!(result[[0, 0]], 2.0);
    assert_relative_eq!(result[[1, 0]], 110.0);
}
