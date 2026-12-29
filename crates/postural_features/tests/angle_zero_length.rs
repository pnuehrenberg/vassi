//! A zero-length operand gives `angle` the value `0.0` whatever the sign of
//! the other operand's components.

use approx::assert_relative_eq;
use ndarray::array;
use postural_features::prelude::*;

/// One timestep, three points: the origin twice and one point in the third
/// quadrant. Point 0 -> point 1 is a vector with two negative components;
/// point 0 -> point 2 has zero length.
fn angle_between(from_index: usize, to_index: usize) -> f64 {
    let data = array![[[0.0, 0.0], [-3.0, -4.0], [0.0, 0.0]]];
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let coords = ExprBuilder::<Point>::new("pose", 3);
    let origin = coords.select(&[0]).unwrap();
    let left = origin
        .to(&coords.select(&[from_index]).unwrap(), false)
        .unwrap();
    let right = origin
        .to(&coords.select(&[to_index]).unwrap(), false)
        .unwrap();
    let kernel = left.angle(&right, false).unwrap().compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();
    result[[0, 0, 0]]
}

// atan2(cross, dot) with a zero operand sees signed zeros: a negative
// component on the other operand makes dot -0.0 and atan2(0.0, -0.0) is pi.
// The contract is 0.0 in every case.

#[test]
fn zero_length_right_operand_gives_zero() {
    assert_relative_eq!(angle_between(1, 2), 0.0, epsilon = 1e-12);
}

#[test]
fn zero_length_left_operand_gives_zero() {
    assert_relative_eq!(angle_between(2, 1), 0.0, epsilon = 1e-12);
}

#[test]
fn two_zero_length_operands_give_zero() {
    assert_relative_eq!(angle_between(2, 2), 0.0, epsilon = 1e-12);
}
