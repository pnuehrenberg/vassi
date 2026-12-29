//! divide_dt over a concatenation: each feature must be divided by its own dt.

use approx::assert_relative_eq;
use ndarray::array;
use postural_features::prelude::*;

fn make_test_data() -> ndarray::Array3<f64> {
    // 5 timesteps, 5 points, 2 coordinates. Points 0..3 move (0.5, 0.5) per
    // step; point 4 moves (1, 1) per step, so its speed differs from point 0's.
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
fn test_divide_dt_over_concatenate_uses_per_feature_dt() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    // Leg 1: speed of point 0 over 1 step (shift -1).
    let p0 = coords.select(&[0]).unwrap();
    let p0_prev: ExprBuilder<Point, HasShift> =
        p0.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let mag_1 = p0.to(&p0_prev, false).unwrap().magnitude();

    // Leg 2: distance covered by point 4 over 3 steps (shift -3).
    let p4 = coords.select(&[4]).unwrap();
    let p4_prev: ExprBuilder<Point, HasShift> =
        p4.shift(&[-3], BroadcastMode::ElementWise).unwrap();
    let mag_3 = p4.to(&p4_prev, false).unwrap().magnitude();

    let combined = concatenate_shifted([&mag_1, &mag_3]);
    let speed = combined.divide_dt().finalize_shift(FillMode::Edge);

    let kernel = speed.compile().unwrap();
    assert_eq!(kernel.num_features(), 2);

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[5, 2, 1]);

    // At t=3:
    // Feature 0: |p0(t=2) - p0(t=3)| = |(1,1)-(1.5,1.5)| = sqrt(0.5); dt = 1.
    // Feature 1: |p4(t=0) - p4(t=3)| = |(3,4)-(6,7)|   = 3*sqrt(2);  dt = 3.
    assert_relative_eq!(result[[3, 0, 0]], (0.5_f64).sqrt(), epsilon = 1e-10);
    assert_relative_eq!(result[[3, 1, 0]], (2.0_f64).sqrt(), epsilon = 1e-10);
}

#[test]
fn test_divide_dt_over_three_leg_concatenate_uses_each_legs_dt() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    // Three legs at three different offsets. The tree is
    // Concatenate{leg_0, Concatenate{leg_1, leg_2}}, and every feature must
    // still resolve the dt of its own leg.
    let p0 = coords.select(&[0]).unwrap();
    let p0_prev: ExprBuilder<Point, HasShift> =
        p0.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let mag_1 = p0.to(&p0_prev, false).unwrap().magnitude();

    let p1 = coords.select(&[1]).unwrap();
    let p1_prev: ExprBuilder<Point, HasShift> =
        p1.shift(&[-2], BroadcastMode::ElementWise).unwrap();
    let mag_2 = p1.to(&p1_prev, false).unwrap().magnitude();

    let p4 = coords.select(&[4]).unwrap();
    let p4_prev: ExprBuilder<Point, HasShift> =
        p4.shift(&[-3], BroadcastMode::ElementWise).unwrap();
    let mag_3 = p4.to(&p4_prev, false).unwrap().magnitude();

    let combined = concatenate_shifted([&mag_1, &mag_2, &mag_3]);
    let speed = combined.divide_dt().finalize_shift(FillMode::Edge);

    let kernel = speed.compile().unwrap();
    assert_eq!(kernel.num_features(), 3);

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[5, 3, 1]);

    // At t=3:
    // Feature 0: |p0(t=2) - p0(t=3)| / 1 = sqrt(0.5).
    // Feature 1: |p1(t=1) - p1(t=3)| / 2 = sqrt(2) / 2.
    // Feature 2: |p4(t=0) - p4(t=3)| / 3 = 3*sqrt(2) / 3 = sqrt(2).
    assert_relative_eq!(result[[3, 0, 0]], (0.5_f64).sqrt(), epsilon = 1e-10);
    assert_relative_eq!(result[[3, 1, 0]], (2.0_f64).sqrt() / 2.0, epsilon = 1e-10);
    assert_relative_eq!(result[[3, 2, 0]], (2.0_f64).sqrt(), epsilon = 1e-10);
}

#[test]
fn test_divide_dt_through_unary_node_over_concatenate() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    // Same two legs as the first test, but with a unary node (absolute, a
    // numeric no-op on magnitudes) between the concatenation and divide_dt.
    let p0 = coords.select(&[0]).unwrap();
    let p0_prev: ExprBuilder<Point, HasShift> =
        p0.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let mag_1 = p0.to(&p0_prev, false).unwrap().magnitude();

    let p4 = coords.select(&[4]).unwrap();
    let p4_prev: ExprBuilder<Point, HasShift> =
        p4.shift(&[-3], BroadcastMode::ElementWise).unwrap();
    let mag_3 = p4.to(&p4_prev, false).unwrap().magnitude();

    let combined = concatenate_shifted([&mag_1, &mag_3])
        .absolute(None, None)
        .unwrap();
    let speed = combined.divide_dt().finalize_shift(FillMode::Edge);

    let kernel = speed.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Same expectations as the direct-concatenate test.
    assert_relative_eq!(result[[3, 0, 0]], (0.5_f64).sqrt(), epsilon = 1e-10);
    assert_relative_eq!(result[[3, 1, 0]], (2.0_f64).sqrt(), epsilon = 1e-10);
}

#[test]
fn test_divide_dt_over_concatenate_with_equal_leg_offsets() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    // Two legs at the same offset: each feature divides by the shared
    // |offset|, one leg's dt per feature — not a left-minus-right pairing,
    // which would be a zero time delta.
    let p0 = coords.select(&[0]).unwrap();
    let p0_prev: ExprBuilder<Point, HasShift> =
        p0.shift(&[-2], BroadcastMode::ElementWise).unwrap();
    let mag_a = p0.to(&p0_prev, false).unwrap().magnitude();

    let p4 = coords.select(&[4]).unwrap();
    let p4_prev: ExprBuilder<Point, HasShift> =
        p4.shift(&[-2], BroadcastMode::ElementWise).unwrap();
    let mag_b = p4.to(&p4_prev, false).unwrap().magnitude();

    let combined = concatenate_shifted([&mag_a, &mag_b]);
    let speed = combined.divide_dt().finalize_shift(FillMode::Edge);

    let kernel = speed.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // At t=3:
    // Feature 0: |p0(t=1) - p0(t=3)| / 2 = sqrt(2) / 2.
    // Feature 1: |p4(t=1) - p4(t=3)| / 2 = 2*sqrt(2) / 2 = sqrt(2).
    assert_relative_eq!(result[[3, 0, 0]], (2.0_f64).sqrt() / 2.0, epsilon = 1e-10);
    assert_relative_eq!(result[[3, 1, 0]], (2.0_f64).sqrt(), epsilon = 1e-10);
}

#[test]
fn test_divide_dt_over_multi_offset_shift_of_derived_scalar() {
    let data = make_test_data();
    let inputs = make_inputs(&data);
    let coords = ExprBuilder::<Point>::new("pose", 5);

    // A derived scalar (magnitude of a displacement between two unshifted
    // points), shifted as a whole at two offsets, then divide_dt.
    let p0 = coords.select(&[0]).unwrap();
    let p4 = coords.select(&[4]).unwrap();
    let mag = p0.to(&p4, false).unwrap().magnitude();

    let shifted = mag.shift(&[-1, -2], BroadcastMode::Cross).unwrap();
    let speed = shifted.divide_dt().finalize_shift(FillMode::Edge);

    let kernel = speed.compile().unwrap();
    assert_eq!(kernel.num_features(), 2);

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[5, 2, 1]);

    // |p4 - p0| = |(3 + 0.5t, 4 + 0.5t)|.
    // At t=3: mag(t=2) = |(4,5)| = sqrt(41), mag(t=1) = |(3.5,4.5)| = sqrt(32.5).
    // Feature 0: mag@-1 / 1 = sqrt(41).
    // Feature 1: mag@-2 / 2 = sqrt(32.5) / 2.
    assert_relative_eq!(result[[3, 0, 0]], (41.0_f64).sqrt(), epsilon = 1e-10);
    assert_relative_eq!(result[[3, 1, 0]], (32.5_f64).sqrt() / 2.0, epsilon = 1e-10);
}
