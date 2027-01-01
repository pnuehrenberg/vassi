//! Integration tests for gradient functions.

mod common;

use std::f64::consts::PI;

use approx::assert_relative_eq;
use common::{make_inputs, make_test_data};
use ndarray::Array2;
use postural_features::builder::ExprBuilder;
use postural_features::common::{
    gradient_angle, gradient_diff, gradient_displacement, gradient_wrapped,
};
use postural_features::prelude::*;
use postural_features::primitives::GradientMode;

#[test]
fn test_gradient_displacement_constant_velocity() {
    // make_test_data has linear trajectories: x = 0.1*t + 0.5*n, y = 0.2*t - 0.3*n
    // With window -3 (half_shift=1), displacement spans 2 frames, dt = 2.
    // gradient(Derivative) = (pos[t+1] - pos[t-1]) / 2 = [0.2, 0.4] / 2 = [0.1, 0.2]
    let p = ExprBuilder::<Point>::new("pose", 2);
    let grad = gradient_displacement(
        &p,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
        GradientMode::Derivative,
        1,
    )
    .unwrap();

    let kernel = grad.compile().unwrap();
    let data = make_test_data(10, 2);
    let inputs = make_inputs("pose", data.view());
    let result = kernel.compute(&inputs, None).unwrap();

    assert_eq!(result.shape(), &[10, 2, 2]);
    // Interior frames (t=1..9) should have the constant velocity [0.1, 0.2]
    for t in 1..9 {
        for k in 0..2 {
            assert_relative_eq!(result[[t, k, 0]], 0.1, epsilon = 1e-10);
            assert_relative_eq!(result[[t, k, 1]], 0.2, epsilon = 1e-10);
        }
    }
}

#[test]
fn test_gradient_displacement_change_vs_derivative() {
    // Change mode = raw displacement (no dt division).
    // For linear data with window -3: Change = [0.2, 0.4], Derivative = [0.1, 0.2].
    // So Change = Derivative * dt, where dt = 2.
    let p = ExprBuilder::<Point>::new("pose", 2);

    let deriv = gradient_displacement(
        &p,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
        GradientMode::Derivative,
        1,
    )
    .unwrap();
    let change = gradient_displacement(
        &p,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
        GradientMode::Change,
        1,
    )
    .unwrap();

    let deriv_kernel = deriv.compile().unwrap();
    let change_kernel = change.compile().unwrap();

    let data = make_test_data(10, 2);
    let inputs = make_inputs("pose", data.view());
    let deriv_result = deriv_kernel.compute(&inputs, None).unwrap();
    let change_result = change_kernel.compute(&inputs, None).unwrap();

    assert_eq!(deriv_result.shape(), change_result.shape());
    // dt = 2 for window -3, so change should be 2x derivative at interior frames
    for t in 1..9 {
        for k in 0..2 {
            for d in 0..2 {
                assert_relative_eq!(
                    change_result[[t, k, d]],
                    deriv_result[[t, k, d]] * 2.0,
                    epsilon = 1e-10
                );
            }
        }
    }
}

#[test]
fn test_gradient_diff_computes_correct_values() {
    // For a scalar that is linear in t, gradient_diff(Derivative) = constant slope / dt.
    // magnitude of direction (0.5, -0.3) = sqrt(0.34), constant across t.
    // So gradient_diff = 0 for all interior frames.
    let p = ExprBuilder::<Point>::new("pose", 2);
    let scalar = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();

    let grad = gradient_diff(
        &scalar,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
        GradientMode::Derivative,
        1,
    )
    .unwrap();

    let kernel = grad.compile().unwrap();
    let data = make_test_data(10, 2);
    let inputs = make_inputs("pose", data.view());
    let result = kernel.compute(&inputs, None).unwrap();

    assert_eq!(result.shape()[2], 1); // scalar
    // Direction (0.5, -0.3) is constant in t, so magnitude is constant, so diff = 0.
    for t in 1..9 {
        assert_relative_eq!(result[[t, 0, 0]], 0.0, epsilon = 1e-10);
    }
}

#[test]
fn test_gradient_displacement_order_2_compiles_and_runs() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let result = gradient_displacement(
        &p,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
        GradientMode::Derivative,
        2,
    )
    .unwrap();

    let kernel = result.compile().unwrap();
    let data = make_test_data(20, 2);
    let inputs = make_inputs("pose", data.view());
    let output = kernel.compute(&inputs, None).unwrap();
    // Order 2: point -> vector -> vector, still D=2 output
    assert_eq!(output.shape()[2], 2);
}

#[test]
fn test_gradient_wrapped_across_pi() {
    // Angles, the order of the gradient and the expected change. A row has the change
    // from the row before it to the row after it. The first and the last row copy the
    // nearest one.
    let turn = 2.0 * PI;
    let cases = [
        // The angle grows from 3.0 to 3.6 and falls to 2.7. It crosses pi both times.
        (
            vec![3.0, 3.1, 3.3 - turn, 3.6 - turn, 3.4 - turn, 3.1, 2.7],
            1,
            vec![0.3, 0.3, 0.5, 0.1, -0.5, -0.7, -0.7],
        ),
        // The range is [-pi, pi): half a turn is -pi in both directions.
        (
            vec![0.0, 0.0, PI, 0.0, 0.0],
            1,
            vec![-PI, -PI, 0.0, -PI, -PI],
        ),
        // The first order is 3, 3, 0, -3, -3. The second one is not wrapped.
        (
            vec![0.0, 0.0, 3.0, 0.0, 0.0],
            2,
            vec![-3.0, -3.0, -6.0, -3.0, -3.0],
        ),
    ];

    for (angles, order, expected) in cases {
        let data = Array2::from_shape_vec((angles.len(), 1), angles).unwrap();
        let inputs = InputData::new().add_scalar("angle", data.view()).unwrap();
        for (mode, timesteps) in [(GradientMode::Change, 1.0), (GradientMode::Derivative, 2.0)] {
            let kernel = gradient_wrapped(
                &ExprBuilder::<Scalar>::new("angle", 1),
                &[-3],
                FillMode::Edge,
                BroadcastMode::ElementWise,
                mode,
                order,
            )
            .unwrap()
            .compile()
            .unwrap();
            let result = kernel.compute(&inputs, None).unwrap();

            assert_eq!(result.shape(), &[expected.len(), 1, 1]);
            let divisor = f64::powi(timesteps, order as i32);
            for (t, change) in expected.iter().enumerate() {
                assert_relative_eq!(result[[t, 0, 0]], change / divisor, epsilon = 1e-10);
            }
        }
    }
}

// --- Order > 1 naming tests ---

#[test]
fn test_gradient_displacement_order_2_short_names() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let result = gradient_displacement(
        &p,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
        GradientMode::Derivative,
        2,
    )
    .unwrap();

    let names = result.names(Some(0), 4, 4).unwrap();
    assert_eq!(names.len(), 2);
    // Each order adds a "gradient" define -- outer wraps inner
    for name in &names {
        assert!(
            name.starts_with("gradient("),
            "expected gradient(...), got: {name}"
        );
    }
}

#[test]
fn test_gradient_angle_order_2_short_names() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let dir = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap();
    let result = gradient_angle(
        &dir,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
        GradientMode::Derivative,
        2,
    )
    .unwrap();

    let names = result.names(Some(0), 4, 4).unwrap();
    assert_eq!(names.len(), 1);
    assert!(
        names[0].starts_with("gradient("),
        "expected gradient(...), got: {}",
        names[0]
    );
}

#[test]
fn test_gradient_displacement_order_1_vs_2_different_names() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let order1 = gradient_displacement(
        &p,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
        GradientMode::Derivative,
        1,
    )
    .unwrap();
    let order2 = gradient_displacement(
        &p,
        &[-3],
        FillMode::Edge,
        BroadcastMode::ElementWise,
        GradientMode::Derivative,
        2,
    )
    .unwrap();

    // At depth 0, both show "gradient(...)" — use depth 1 to see inner nesting
    let names1 = order1.names(Some(1), 4, 4).unwrap();
    let names2 = order2.names(Some(1), 4, 4).unwrap();
    // Order 2 names should be different from order 1 (nested gradient)
    assert_ne!(names1[0], names2[0]);
}
