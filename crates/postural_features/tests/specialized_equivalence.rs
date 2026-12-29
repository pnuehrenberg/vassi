//! Tests verifying that the builder API produces the same results as
//! hand-optimized specialized kernels.

mod common;

use postural_features::prelude::*;

use common::{
    arrays_approx_equal_3d, arrays_approx_equal_scalar, arrays_approx_equal_scalar_full,
    make_test_data, specialized,
};

#[test]
fn test_speed_equivalence() {
    let data = make_test_data(100, 20);
    let point_indices: Vec<usize> = (0..10).collect();
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let specialized_result = specialized::speed(&data, &point_indices);

    let coords = ExprBuilder::<Point>::new("pose", 20);
    let current = coords.select(&point_indices).unwrap();
    let kernel = current
        .shift(&[-1], BroadcastMode::ElementWise)
        .unwrap() // previous
        .to(&current, false)
        .unwrap() // P(t) - P(t-1)
        .magnitude()
        .compile()
        .unwrap();

    arrays_approx_equal_scalar(&kernel.compute(&inputs, None).unwrap(), &specialized_result);
}

#[test]
fn test_velocity_equivalence() {
    let data = make_test_data(100, 20);
    let point_indices: Vec<usize> = (0..10).collect();
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let specialized_result = specialized::velocity(&data, &point_indices);

    let coords = ExprBuilder::<Point>::new("pose", 20);
    let current = coords.select(&point_indices).unwrap();
    let kernel = current
        .shift(&[-1], BroadcastMode::ElementWise)
        .unwrap() // previous
        .to(&current, false)
        .unwrap() // P(t) - P(t-1)
        .compile()
        .unwrap();

    arrays_approx_equal_3d(&kernel.compute(&inputs, None).unwrap(), &specialized_result);
}

#[test]
fn test_distance_equivalence() {
    let data = make_test_data(100, 20);
    let from_indices: Vec<usize> = (0..5).collect();
    let to_indices: Vec<usize> = (5..10).collect();
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let specialized_result = specialized::distance(&data, &from_indices, &to_indices);

    let coords = ExprBuilder::<Point>::new("pose", 20);
    let kernel = coords
        .select(&from_indices)
        .unwrap()
        .to(&coords.select(&to_indices).unwrap(), false)
        .unwrap()
        .magnitude()
        .compile()
        .unwrap();

    arrays_approx_equal_scalar_full(&kernel.compute(&inputs, None).unwrap(), &specialized_result);
}

#[test]
fn test_posture_angle_equivalence() {
    let data = make_test_data(100, 20);
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let specialized_result = specialized::posture_angle(
        &data,
        &[(0, 1), (2, 3), (4, 5)],
        &[(6, 7), (8, 9), (10, 11)],
    );

    let coords = ExprBuilder::<Point>::new("pose", 20);
    let kernel = coords
        .select(&[0, 2, 4])
        .unwrap()
        .to(&coords.select(&[1, 3, 5]).unwrap(), false)
        .unwrap() // seg1 vectors
        .angle(
            &coords
                .select(&[6, 8, 10])
                .unwrap()
                .to(&coords.select(&[7, 9, 11]).unwrap(), false)
                .unwrap(), // seg2
            false,
        )
        .unwrap()
        .compile()
        .unwrap();

    arrays_approx_equal_scalar_full(&kernel.compute(&inputs, None).unwrap(), &specialized_result);
}

#[test]
fn test_angular_change_equivalence() {
    let data = make_test_data(100, 20);
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let specialized_result = specialized::orientation_change(&data, &[(0, 1), (2, 3), (4, 5)]);

    let coords = ExprBuilder::<Point>::new("pose", 20);
    let (axis_from, axis_to) = (
        coords.select(&[0, 2, 4]).unwrap(),
        coords.select(&[1, 3, 5]).unwrap(),
    );
    let kernel = axis_from
        .shift(&[-1], BroadcastMode::ElementWise)
        .unwrap()
        .to(
            &axis_to.shift(&[-1], BroadcastMode::ElementWise).unwrap(),
            false,
        )
        .unwrap() // axis(t-1)
        .angle(
            &axis_from.to(&axis_to, false).unwrap(), // axis(t)
            false,
        )
        .unwrap()
        .compile()
        .unwrap();

    arrays_approx_equal_scalar(&kernel.compute(&inputs, None).unwrap(), &specialized_result);
}

#[test]
fn test_target_angle_equivalence() {
    let data = make_test_data(100, 20);
    let target_indices: Vec<usize> = vec![10, 11, 12, 13, 14];
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let specialized_result = specialized::target_angle(&data, 0, 1, 0, &target_indices);

    let coords = ExprBuilder::<Point>::new("pose", 20);
    let kernel = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[1]).unwrap(), false)
        .unwrap() // body axis
        .angle(
            &coords
                .select(&[0])
                .unwrap()
                .to(&coords.select(&target_indices).unwrap(), true)
                .unwrap(), // target dirs
            true,
        )
        .unwrap()
        .compile()
        .unwrap();

    arrays_approx_equal_scalar_full(&kernel.compute(&inputs, None).unwrap(), &specialized_result);
}

#[test]
fn test_projected_velocity_equivalence() {
    let data = make_test_data(100, 20);
    let velocity_pts: Vec<usize> = (0..5).collect();
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let specialized_result =
        specialized::projected_velocity(&data, &velocity_pts, &[0], &[1, 1, 1, 1, 1], false);

    let coords = ExprBuilder::<Point>::new("pose", 20);
    let pts = coords.select(&velocity_pts).unwrap();
    let kernel = pts
        .shift(&[-1], BroadcastMode::ElementWise)
        .unwrap()
        .to(&pts, false)
        .unwrap() // velocity
        .project(
            &coords
                .select(&[0])
                .unwrap()
                .to(&coords.select(&[1]).unwrap(), false)
                .unwrap(), // body axis
            true,
        )
        .unwrap()
        .compile()
        .unwrap();

    arrays_approx_equal_3d(&kernel.compute(&inputs, None).unwrap(), &specialized_result);
}
