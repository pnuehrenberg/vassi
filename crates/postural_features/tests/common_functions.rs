//! Integration tests for common convenience functions.
//!
//! Tests the public API: distance(), velocity(), speed() — verifying
//! correct compilation, numerical output, and name derivation.

use approx::assert_relative_eq;
use ndarray::array;
use postural_features::common::{
    angular_change, angular_speed, angular_velocity, clamped_projection, projected_velocity,
    segment, segment_distance, target_angles,
};
use postural_features::prelude::*;

// =========================================================================
// distance() — numerical correctness
// =========================================================================

#[test]
fn test_distance_computes_correctly() {
    // Two points: (0,0) and (3,4) → distance = 5.0
    let data = array![[[0.0, 0.0], [3.0, 4.0]], [[1.0, 1.0], [4.0, 5.0]],];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 2);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let dist = distance(&from, &to, false).unwrap();

    let kernel = dist.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert_eq!(result.shape(), &[2, 1, 1]);
    assert_relative_eq!(result[[0, 0, 0]], 5.0, epsilon = 1e-10);
    assert_relative_eq!(result[[1, 0, 0]], 5.0, epsilon = 1e-10);
}

#[test]
fn test_distance_matches_manual_composition() {
    let data = array![
        [[1.0, 2.0], [4.0, 6.0], [7.0, 8.0]],
        [[2.0, 3.0], [5.0, 7.0], [8.0, 9.0]],
    ];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 3);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1, 2]).unwrap();

    // Manual composition
    let manual = from.to(&to, true).unwrap().magnitude();
    let kernel_manual = manual.compile().unwrap();
    let result_manual = kernel_manual.compute(&inputs, None).unwrap();

    // Via distance()
    let dist = distance(&from, &to, true).unwrap();
    let kernel_dist = dist.compile().unwrap();
    let result_dist = kernel_dist.compute(&inputs, None).unwrap();

    assert_eq!(result_manual.shape(), result_dist.shape());
    for t in 0..2 {
        for k in 0..2 {
            assert_relative_eq!(
                result_manual[[t, k, 0]],
                result_dist[[t, k, 0]],
                epsilon = 1e-10,
            );
        }
    }
}

#[test]
fn test_distance_kernel_names() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1, 2]).unwrap();
    let dist = distance(&from, &to, true).unwrap();

    let kernel = dist.compile().unwrap();

    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        vec!["distance(<pose.0, pose.1>)", "distance(<pose.0, pose.2>)",]
    );
    assert_eq!(
        kernel.names(None, 4, 4).unwrap(),
        vec![
            "magnitude(displacement(pose.0, pose.1))",
            "magnitude(displacement(pose.0, pose.2))",
        ]
    );
}

// =========================================================================
// velocity() — numerical correctness
// =========================================================================

#[test]
fn test_velocity_computes_correctly() {
    let data = array![[[0.0, 0.0]], [[3.0, 4.0]], [[3.0, 4.0]],];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 1);
    let vel = velocity(
        &p,
        &[-3],
        FillMode::Constant(0.0),
        BroadcastMode::ElementWise,
    )
    .unwrap();

    let kernel = vel.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // window=-3 → from_shift=-1, to_shift=+1, dt=2. The window fits at t=1
    // alone. The other two rows are boundary rows and take the fill in both
    // components, where half a window would have been read.
    // t=1: from[0]=(0,0), to[2]=(3,4) → disp=(3,4)/2=(1.5, 2.0)
    assert_eq!(result.shape(), &[3, 1, 2]);
    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[1, 0, 0]], 1.5, epsilon = 1e-10);
    assert_relative_eq!(result[[1, 0, 1]], 2.0, epsilon = 1e-10);
    assert_relative_eq!(result[[2, 0, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[2, 0, 1]], 0.0, epsilon = 1e-10);
}

#[test]
fn test_velocity_matches_manual_composition() {
    let data = array![
        [[0.0, 0.0], [1.0, 0.0]],
        [[1.0, 1.0], [2.0, 1.0]],
        [[3.0, 3.0], [4.0, 3.0]],
    ];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 2);

    // Manual composition: centered shifts matching window=-3
    let from = p.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let to = p.shift(&[1], BroadcastMode::ElementWise).unwrap();
    let manual = from
        .to(&to, false)
        .unwrap()
        .divide_dt()
        .finalize_shift(FillMode::Edge);
    let kernel_manual = manual.compile().unwrap();
    let result_manual = kernel_manual.compute(&inputs, None).unwrap();

    // Via velocity()
    let vel = velocity(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();
    let kernel_vel = vel.compile().unwrap();
    let result_vel = kernel_vel.compute(&inputs, None).unwrap();

    assert_eq!(result_manual.shape(), result_vel.shape());
    for t in 0..3 {
        for k in 0..2 {
            for d in 0..2 {
                assert_relative_eq!(
                    result_manual[[t, k, d]],
                    result_vel[[t, k, d]],
                    epsilon = 1e-10,
                );
            }
        }
    }
}

#[test]
fn test_velocity_kernel_names() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let vel = velocity(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();
    let kernel = vel.compile().unwrap();

    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        vec!["velocity(pose.0.dt(2))", "velocity(pose.1.dt(2))",]
    );
    // Expanded names should not contain "velocity"
    let expanded = kernel.names(None, 4, 4).unwrap();
    assert_eq!(expanded.len(), 2);
    for name in &expanded {
        assert!(
            !name.contains("velocity"),
            "expanded should not have alias: {name}"
        );
        assert!(
            name.contains("displacement"),
            "expanded should have displacement: {name}"
        );
    }
}

// =========================================================================
// speed() — numerical correctness
// =========================================================================

#[test]
fn test_speed_computes_correctly() {
    let data = array![[[0.0, 0.0]], [[3.0, 4.0]], [[3.0, 4.0]],];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 1);
    let spd = speed(
        &p,
        &[-3],
        FillMode::Constant(0.0),
        BroadcastMode::ElementWise,
    )
    .unwrap();

    let kernel = spd.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // The window fits at t=1 alone.
    // t=1: vel=(1.5, 2.0), speed=2.5
    assert_eq!(result.shape(), &[3, 1, 1]);
    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[1, 0, 0]], 2.5, epsilon = 1e-10);
    assert_relative_eq!(result[[2, 0, 0]], 0.0, epsilon = 1e-10);
}

#[test]
fn a_float_fills_the_speed_itself() {
    let data = array![[[0.0, 0.0]], [[3.0, 4.0]], [[3.0, 4.0]],];
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let p = ExprBuilder::<Point>::new("pose", 1);

    for fill in [9.0, -1.0] {
        let spd = speed(
            &p,
            &[-3],
            FillMode::Constant(fill),
            BroadcastMode::ElementWise,
        )
        .unwrap();
        let result = spd.compile().unwrap().compute(&inputs, None).unwrap();
        assert_eq!(result.iter().collect::<Vec<_>>(), [&fill, &2.5, &fill]);
    }
}

#[test]
fn the_name_of_a_speed_expands_through_the_velocity() {
    let p = ExprBuilder::<Point>::new("pose", 1);
    let spd = speed(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();
    assert_eq!(
        spd.names(Some(1), 4, 4).unwrap(),
        ["magnitude(velocity(pose.0.dt(2)))"]
    );
    assert_eq!(
        spd.names(Some(2), 4, 4).unwrap(),
        ["magnitude(gradient(pose.0.dt(2)))"]
    );
}

#[test]
fn test_speed_matches_manual_composition() {
    let data = array![
        [[0.0, 0.0], [1.0, 0.0]],
        [[1.0, 1.0], [2.0, 1.0]],
        [[3.0, 3.0], [4.0, 3.0]],
    ];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 2);

    // Manual composition: centered shifts matching window=-3
    let from = p.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let to = p.shift(&[1], BroadcastMode::ElementWise).unwrap();
    let manual = from
        .to(&to, false)
        .unwrap()
        .divide_dt()
        .finalize_shift(FillMode::Edge)
        .magnitude();
    let kernel_manual = manual.compile().unwrap();
    let result_manual = kernel_manual.compute(&inputs, None).unwrap();

    // Via speed()
    let spd = speed(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();
    let kernel_spd = spd.compile().unwrap();
    let result_spd = kernel_spd.compute(&inputs, None).unwrap();

    assert_eq!(result_manual.shape(), result_spd.shape());
    for t in 0..3 {
        for k in 0..2 {
            assert_relative_eq!(
                result_manual[[t, k, 0]],
                result_spd[[t, k, 0]],
                epsilon = 1e-10,
            );
        }
    }
}

#[test]
fn test_speed_kernel_names() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let spd = speed(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();
    let kernel = spd.compile().unwrap();

    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        vec!["speed(pose.0.dt(2))", "speed(pose.1.dt(2))",]
    );
    // Expanded names should contain magnitude
    let expanded = kernel.names(None, 4, 4).unwrap();
    assert_eq!(expanded.len(), 2);
    for name in &expanded {
        assert!(
            name.contains("magnitude"),
            "expanded should have magnitude: {name}"
        );
    }
}

// =========================================================================
// Cross-mode with multiple shifts
// =========================================================================

#[test]
fn test_velocity_cross_multi_shift_compiles() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let vel = velocity(&p, &[-3, -5], FillMode::Edge, BroadcastMode::Cross).unwrap();

    let kernel = vel.compile().unwrap();
    assert_eq!(kernel.num_features(), 4);
    assert_eq!(kernel.dimensionality(), 2);
    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        vec![
            "velocity(pose.0.dt(2))",
            "velocity(pose.0.dt(4))",
            "velocity(pose.1.dt(2))",
            "velocity(pose.1.dt(4))",
        ]
    );
}

#[test]
fn test_speed_cross_multi_shift_compiles() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let spd = speed(&p, &[-3, -5], FillMode::Edge, BroadcastMode::Cross).unwrap();

    let kernel = spd.compile().unwrap();
    assert_eq!(kernel.num_features(), 4);
    assert_eq!(kernel.dimensionality(), 1);
}

// =========================================================================
// num_features matches name count
// =========================================================================

#[test]
fn test_names_count_matches_features() {
    let p = ExprBuilder::<Point>::new("pose", 5);

    let dist = distance(
        &p.select(&[0, 1]).unwrap(),
        &p.select(&[2, 3, 4]).unwrap(),
        true,
    )
    .unwrap();
    let kernel = dist.compile().unwrap();
    assert_eq!(kernel.num_features(), 6);
    assert_eq!(kernel.names(Some(0), 4, 4).unwrap().len(), 6);
    assert_eq!(kernel.names(None, 4, 4).unwrap().len(), 6);

    let spd = speed(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();
    let kernel = spd.compile().unwrap();
    assert_eq!(kernel.num_features(), 5);
    assert_eq!(kernel.names(Some(0), 4, 4).unwrap().len(), 5);
    assert_eq!(kernel.names(None, 4, 4).unwrap().len(), 5);
}

// =========================================================================
// Layout flows through
// =========================================================================

#[test]
fn test_distance_with_layout_kernel_names() {
    let layout = Layout::new()
        .entry("nose")
        .unwrap()
        .entry("left_eye")
        .unwrap()
        .entry("right_eye")
        .unwrap();
    let p = ExprBuilder::<Point>::new("pose", &layout);
    let dist = distance(
        &p.select(&["nose"]).unwrap(),
        &p.select(&["left_eye", "right_eye"]).unwrap(),
        true,
    )
    .unwrap();

    let kernel = dist.compile().unwrap();
    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        vec![
            "distance(<pose.nose, pose.left_eye>)",
            "distance(<pose.nose, pose.right_eye>)",
        ]
    );
    assert_eq!(
        kernel.names(None, 4, 4).unwrap(),
        vec![
            "magnitude(displacement(pose.nose, pose.left_eye))",
            "magnitude(displacement(pose.nose, pose.right_eye))",
        ]
    );
}

#[test]
fn test_speed_with_layout_kernel_names() {
    let layout = Layout::new().entry("nose").unwrap().entry("hip").unwrap();
    let p = ExprBuilder::<Point>::new("pose", &layout);
    let spd = speed(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();

    let kernel = spd.compile().unwrap();
    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        vec!["speed(pose.nose.dt(2))", "speed(pose.hip.dt(2))",]
    );
}

// =========================================================================
// angular_change() — numerical correctness
// =========================================================================

#[test]
fn test_angular_change_computes_correctly() {
    // Edge rotates 90° counterclockwise each timestep
    // t=0: (0,0)→(1,0)  edge=(1,0)
    // t=1: (0,0)→(0,1)  edge=(0,1)  — 90° from t=0
    // t=2: (0,0)→(-1,0) edge=(-1,0) — 90° from t=1
    let data = array![
        [[0.0, 0.0], [1.0, 0.0]],
        [[0.0, 0.0], [0.0, 1.0]],
        [[0.0, 0.0], [-1.0, 0.0]],
    ];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 2);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let direction = from.to(&to, false).unwrap();
    let oc = angular_change(
        &direction,
        &[-3],
        FillMode::Constant(0.0),
        BroadcastMode::ElementWise,
    )
    .unwrap();

    let kernel = oc.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // window=-3 → from_shift=-1, to_shift=+1
    // t=0: dir[t-1]=OOB → fill=0.0
    // t=1: angle from dir[0]=(1,0) to dir[2]=(-1,0) = π
    // t=2: dir[t+1]=OOB → fill=0.0
    assert_eq!(result.shape(), &[3, 1, 1]);
    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10); // fill
    assert_relative_eq!(result[[1, 0, 0]], std::f64::consts::PI, epsilon = 1e-10);
    assert_relative_eq!(result[[2, 0, 0]], 0.0, epsilon = 1e-10); // fill
}

#[test]
fn test_angular_change_kernel_names() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let direction = from.to(&to, false).unwrap();
    let oc = angular_change(
        &direction,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
    )
    .unwrap();

    let kernel = oc.compile().unwrap();
    let names = kernel.names(Some(0), 4, 4).unwrap();
    assert_eq!(names.len(), 1);
    assert!(names[0].starts_with("angular_change("), "got: {}", names[0]);

    let expanded = kernel.names(None, 4, 4).unwrap();
    assert_eq!(expanded.len(), 1);
    assert!(
        !expanded[0].contains("angular_change"),
        "expanded should not have alias: {}",
        expanded[0]
    );
}

#[test]
fn test_angular_change_cross_multi_shift() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let direction = from.to(&to, false).unwrap();
    let oc = angular_change(&direction, &[-3, -5], FillMode::Edge, BroadcastMode::Cross).unwrap();

    let kernel = oc.compile().unwrap();
    assert_eq!(kernel.num_features(), 2); // 1 edge × 2 shifts
    assert_eq!(kernel.dimensionality(), 1);
}

// =========================================================================
// angular_velocity() — signed angular rate of change
// =========================================================================

#[test]
fn test_angular_velocity_computes_correctly() {
    // Same edge rotation: 90° per step.
    // window=-3 → from_shift=-1, to_shift=+1, dt=2
    // t=1: angle from dir[0]=(1,0) to dir[2]=(-1,0) = π
    // angular_velocity = π / 2
    let data = array![
        [[0.0, 0.0], [1.0, 0.0]],
        [[0.0, 0.0], [0.0, 1.0]],
        [[0.0, 0.0], [-1.0, 0.0]],
    ];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 2);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let direction = from.to(&to, false).unwrap();
    let as_ = angular_velocity(
        &direction,
        &[-3],
        FillMode::Constant(0.0),
        BroadcastMode::ElementWise,
    )
    .unwrap();

    let kernel = as_.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert_eq!(result.shape(), &[3, 1, 1]);
    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10); // fill
    assert_relative_eq!(
        result[[1, 0, 0]],
        std::f64::consts::PI / 2.0,
        epsilon = 1e-10
    );
    assert_relative_eq!(result[[2, 0, 0]], 0.0, epsilon = 1e-10); // fill
}

#[test]
fn test_angular_velocity_kernel_names() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let direction = from.to(&to, false).unwrap();
    let as_ = angular_velocity(
        &direction,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
    )
    .unwrap();

    let kernel = as_.compile().unwrap();
    let names = kernel.names(Some(0), 4, 4).unwrap();
    assert_eq!(
        names,
        vec!["angular_velocity(<pose.0.dt(2), pose.1.dt(2)>)"]
    );
}

// =========================================================================
// angular_speed() — unsigned angular magnitude
// =========================================================================

#[test]
fn test_angular_speed_computes_correctly() {
    // angular_speed = |angular_velocity|
    // window=-3: from_shift=-1, to_shift=+1, dt=2. The window fits at t=1
    // alone. The other two rows copy it, where one real direction and one
    // clamped against it would have been read.
    // t=1: angle(dir[0]=(1,0), dir[2]=(-1,0))=π, ang_vel=π/2, speed=π/2
    let data = array![
        [[0.0, 0.0], [1.0, 0.0]],
        [[0.0, 0.0], [0.0, 1.0]],
        [[0.0, 0.0], [-1.0, 0.0]],
    ];
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let p = ExprBuilder::<Point>::new("pose", 2);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let direction = from.to(&to, false).unwrap();
    let as_ = angular_speed(
        &direction,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
    )
    .unwrap();
    let kernel = as_.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Result should always be non-negative
    for t in 0..3 {
        assert!(result[[t, 0, 0]] >= 0.0);
        assert_relative_eq!(
            result[[t, 0, 0]],
            std::f64::consts::FRAC_PI_2,
            epsilon = 1e-10
        );
    }
}

#[test]
fn a_float_fills_the_angular_speed_itself() {
    let data = array![[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, -1.0]]];
    let inputs = InputData::new().add("heading", data.view()).unwrap();
    let heading = ExprBuilder::<Vector>::new("heading", 1);

    let turning = angular_speed(
        &heading,
        &[-3],
        FillMode::Constant(-1.0),
        BroadcastMode::ElementWise,
    )
    .unwrap();
    let result = turning.compile().unwrap().compute(&inputs, None).unwrap();
    assert_eq!(result[[0, 0, 0]], -1.0);
    assert_relative_eq!(result[[1, 0, 0]], std::f64::consts::FRAC_PI_4);
    assert_eq!(result[[2, 0, 0]], -1.0);
}

#[test]
fn test_angular_speed_kernel_names() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let direction = from.to(&to, false).unwrap();
    let as_ = angular_speed(
        &direction,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
    )
    .unwrap();
    let kernel = as_.compile().unwrap();
    let names = kernel.names(Some(0), 4, 4).unwrap();
    assert_eq!(names, vec!["angular_speed(<pose.0.dt(2), pose.1.dt(2)>)"]);
}

// =========================================================================
// projected_velocity() — matches manual composition
// =========================================================================

#[test]
fn test_projected_velocity_matches_manual_composition() {
    // kp0: moving right, kp1→kp2: reference vector pointing up
    let data = array![
        [[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
        [[2.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
        [[4.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
    ];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 3);
    let point = p.select(&[0]).unwrap();
    let origin = p.select(&[1]).unwrap();
    let target = p.select(&[2]).unwrap();

    // Build direction vector from origin → target
    let direction = origin.to(&target, false).unwrap();

    // Via projected_velocity() — cross=false means ElementWise everywhere
    let pv = projected_velocity(&point, &direction, &[-3], FillMode::Edge, false).unwrap();

    // Manual composition (ElementWise shift, ElementWise edge, ElementWise projection)
    let vel = velocity(&point, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();
    let manual = vel.project_components(&direction, false).unwrap();

    let kernel_pv = pv.compile().unwrap();
    let kernel_manual = manual.compile().unwrap();
    let result_pv = kernel_pv.compute(&inputs, None).unwrap();
    let result_manual = kernel_manual.compute(&inputs, None).unwrap();

    assert_eq!(result_pv.shape(), result_manual.shape());
    for t in 0..3 {
        for d in 0..2 {
            assert_relative_eq!(
                result_pv[[t, 0, d]],
                result_manual[[t, 0, d]],
                epsilon = 1e-10,
            );
        }
    }

    // Both sides route through project_components, so pin the lateral component to
    // a hand-computed value as well. Window -3 is a centered width-3 difference
    // over dt = 2, which fits without edge fill at t=1:
    //   velocity = (kp0(2) - kp0(0)) / 2 = ((4,0) - (0,0)) / 2 = (2,0)
    // The reference direction is kp1 -> kp2 = (0,1), so
    //   parallel = dot((2,0),(0,1)) / |(0,1)| = 0
    //   lateral  = cross(onto, velocity) / |onto| = (0*0 - 1*2) / 1 = -2
    // The lateral is negative because moving east is a clockwise turn from north.
    assert_relative_eq!(result_pv[[1, 0, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result_pv[[1, 0, 1]], -2.0, epsilon = 1e-10);
}

#[test]
fn test_projected_velocity_kernel_names() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let direction = p
        .select(&[1])
        .unwrap()
        .to(&p.select(&[2]).unwrap(), false)
        .unwrap();
    let pv = projected_velocity(
        &p.select(&[0]).unwrap(),
        &direction,
        &[-3],
        FillMode::Edge,
        false,
    )
    .unwrap();

    let kernel = pv.compile().unwrap();
    let names = kernel.names(Some(0), 4, 4).unwrap();
    assert_eq!(names.len(), 1);
    assert!(
        names[0].starts_with("projected_velocity("),
        "got: {}",
        names[0]
    );
    assert_eq!(kernel.dimensionality(), 2); // vector
}

#[test]
fn test_projected_velocity_cross_multi_shift() {
    // 3 points, 2 shifts, cross=true: vel=3*2=6, direction=1, projection=6*1=6
    let p = ExprBuilder::<Point>::new("pose", 4);
    let direction = p
        .select(&[3])
        .unwrap()
        .to(&p.select(&[0]).unwrap(), true)
        .unwrap();
    let pv = projected_velocity(
        &p.select(&[0, 1, 2]).unwrap(),
        &direction,
        &[-3, -5],
        FillMode::Edge,
        true,
    )
    .unwrap();

    assert_eq!(pv.cardinality(), 6);
    let names = pv.names(Some(0), 4, 4).unwrap();
    assert_eq!(names.len(), 6);
    for name in &names {
        assert!(name.starts_with("projected_velocity("), "got: {name}");
    }
}

// =========================================================================
// target_angles() — numerical correctness
// =========================================================================

#[test]
fn test_target_angles_computes_correctly() {
    // Edge (0,0)→(1,0): orientation = (1,0)
    // Target (1,1): target vector from (1,0) to (1,1) = (0,1)
    // Signed angle from (1,0) to (0,1) = π/2
    let data = array![[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 3);
    let ef = p.select(&[0]).unwrap();
    let et = p.select(&[1]).unwrap();
    let tgt = p.select(&[2]).unwrap();

    let seg = segment(&ef, &et, false).unwrap();
    let ta = target_angles(&seg, &tgt, false).unwrap();

    let kernel = ta.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert_eq!(result.shape(), &[1, 1, 1]);
    assert_relative_eq!(
        result[[0, 0, 0]],
        std::f64::consts::FRAC_PI_2,
        epsilon = 1e-10
    );
}

#[test]
fn test_target_angles_cross_mode() {
    // N=2 edges, M=3 targets → 6 output features
    let p = ExprBuilder::<Point>::new("pose", 7);
    let ef = p.select(&[0, 1]).unwrap();
    let et = p.select(&[2, 3]).unwrap();
    let tgt = p.select(&[4, 5, 6]).unwrap();

    let seg = segment(&ef, &et, false).unwrap();
    let ta = target_angles(&seg, &tgt, true).unwrap();

    let kernel = ta.compile().unwrap();
    assert_eq!(kernel.num_features(), 6); // 2 edges × 3 targets
    assert_eq!(kernel.dimensionality(), 1);
}

#[test]
fn a_segment_that_shares_an_endpoint_pairs_like_one_built_with_cross() {
    let p = ExprBuilder::<Point>::new("pose", 6);
    let one = p.select(&[0]).unwrap();
    let three = p.select(&[1, 2, 3]).unwrap();
    let points = p.select(&[4, 5]).unwrap();

    for (from, to) in [(&one, &three), (&three, &one)] {
        let paired = segment(from, to, false).unwrap();
        let crossed = segment(from, to, true).unwrap();

        for expressions in [
            [&paired, &crossed].map(|seg| target_angles(seg, &points, true).unwrap()),
            [&paired, &crossed].map(|seg| segment_distance(&points, seg, true).unwrap()),
        ] {
            let [names, expected] = expressions.map(|e| e.names(Some(0), 4, 4).unwrap());
            assert_eq!(names.len(), 6);
            assert_eq!(names, expected);
        }
    }
}

#[test]
fn test_target_angles_kernel_names() {
    let p = ExprBuilder::<Point>::new("pose", 4);
    let ef = p.select(&[0]).unwrap();
    let et = p.select(&[1]).unwrap();
    let tgt = p.select(&[2, 3]).unwrap();

    let seg = segment(&ef, &et, false).unwrap();
    let ta = target_angles(&seg, &tgt, true).unwrap();

    let kernel = ta.compile().unwrap();
    let names = kernel.names(Some(0), 4, 4).unwrap();
    assert_eq!(names.len(), 2); // 1 edge × 2 targets
    for name in &names {
        assert!(name.starts_with("target_angle("), "got: {name}");
    }
}

// =========================================================================
// Degenerate reference directions
// =========================================================================

#[test]
fn test_clamped_projection_onto_zero_length_reports_nan() {
    // Keypoint 0 to itself is a zero-length reference, so the coefficient is
    // 0/0. The clamp keeps it NaN rather than reporting a genuine 0.0.
    let data = array![[[1.0, 1.0], [4.0, 5.0]]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 2);
    let target = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap();
    let onto = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[0]).unwrap(), false)
        .unwrap();

    let t = clamped_projection(&target, &onto, false).unwrap();
    let result = t.compile().unwrap().compute(&inputs, None).unwrap();

    assert!(result[[0, 0, 0]].is_nan());
}

#[test]
fn test_clamped_projection_clamps_finite_coefficients() {
    // The reference runs from (0,0) to (1,0). Target A projects to -2, target
    // B to +3, and both clamp into [0, 1].
    let data = array![[[0.0, 0.0], [1.0, 0.0], [-2.0, 0.0], [3.0, 0.0],]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 4);
    let onto = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap();
    let targets = p
        .select(&[0, 0])
        .unwrap()
        .to(&p.select(&[2, 3]).unwrap(), false)
        .unwrap();

    let t = clamped_projection(&targets, &onto, false).unwrap();
    let result = t.compile().unwrap().compute(&inputs, None).unwrap();

    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 1, 0]], 1.0, epsilon = 1e-10);
}

#[test]
fn test_segment_distance_to_a_zero_length_segment() {
    // A segment whose endpoints coincide is a point, and the distance to it is
    // the distance to that point: (1,1) to (4,5) is 5.0.
    let data = array![[[1.0, 1.0], [1.0, 1.0], [4.0, 5.0]]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 3);
    let degenerate = segment(&p.select(&[0]).unwrap(), &p.select(&[1]).unwrap(), false).unwrap();
    let point = p.select(&[2]).unwrap();

    let d = segment_distance(&point, &degenerate, false).unwrap();
    let result = d.compile().unwrap().compute(&inputs, None).unwrap();

    assert_relative_eq!(result[[0, 0, 0]], 5.0, epsilon = 1e-10);
}
