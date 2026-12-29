//! Integration tests for project_scalar operation.

use approx::assert_relative_eq;
use ndarray::array;
use postural_features::prelude::*;

fn make_test_data() -> ndarray::Array3<f64> {
    // 3 timesteps, 4 points, 2 coordinates
    // Point 0: (0, 0)
    // Point 1: (3, 4) - target vector
    // Point 2: (1, 0) - onto vector (x-axis)
    // Point 3: (0, 1) - onto vector (y-axis)
    array![
        [[0.0, 0.0], [3.0, 4.0], [1.0, 0.0], [0.0, 1.0]],
        [[0.0, 0.0], [6.0, 8.0], [2.0, 0.0], [0.0, 2.0]],
        [[0.0, 0.0], [9.0, 12.0], [3.0, 0.0], [0.0, 3.0]],
    ]
}

fn make_inputs(data: &ndarray::Array3<f64>) -> InputData<'_> {
    InputData::new().add("pose", data.view()).unwrap()
}

#[test]
fn test_project_scalar_basic() {
    // Project (3,4) onto (1,0) -> t = 3
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 4);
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

    let coeff = target.project_scalar(&onto, false).unwrap();
    let kernel = coeff.compile().unwrap();

    assert_eq!(kernel.num_features(), 1);
    assert_eq!(kernel.dimensionality(), 1);

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[3, 1, 1]);

    // t = dot((3,4), (1,0)) / dot((1,0), (1,0)) = 3 / 1 = 3
    assert_relative_eq!(result[[0, 0, 0]], 3.0, epsilon = 1e-10);
}

#[test]
fn test_project_scalar_perpendicular() {
    // Project (1,0) onto (0,1) -> t = 0 (perpendicular vectors)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 4);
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

    let coeff = target.project_scalar(&onto, false).unwrap();
    let kernel = coeff.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Perpendicular vectors: dot product is 0, so coefficient is 0
    assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10);
}

#[test]
fn test_project_scalar_onto_zero() {
    // Project onto a zero-length vector -> 0/0 -> NaN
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

    let coeff = target.project_scalar(&onto, false).unwrap();
    let kernel = coeff.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // The coefficient is dot(target, onto) / dot(onto, onto), which is 0/0 here.
    assert!(result[[0, 0, 0]].is_nan());
}

#[test]
fn test_project_scalar_cross_mode() {
    // Cross mode: 2 targets x 2 onto vectors = 4 outputs
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 4);
    // Targets: (3,4), (1,0)
    let target = coords
        .select(&[0, 0])
        .unwrap()
        .to(&coords.select(&[1, 2]).unwrap(), false)
        .unwrap();
    // Onto: (1,0), (0,1)
    let onto = coords
        .select(&[0, 0])
        .unwrap()
        .to(&coords.select(&[2, 3]).unwrap(), false)
        .unwrap();

    let coeff = target.project_scalar(&onto, true).unwrap(); // Cross mode
    let kernel = coeff.compile().unwrap();

    assert_eq!(kernel.num_features(), 4); // 2 x 2

    let result = kernel.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[3, 4, 1]);

    // k=0: (3,4) onto (1,0) -> 3
    assert_relative_eq!(result[[0, 0, 0]], 3.0, epsilon = 1e-10);
    // k=1: (3,4) onto (0,1) -> 4
    assert_relative_eq!(result[[0, 1, 0]], 4.0, epsilon = 1e-10);
    // k=2: (1,0) onto (1,0) -> 1
    assert_relative_eq!(result[[0, 2, 0]], 1.0, epsilon = 1e-10);
    // k=3: (1,0) onto (0,1) -> 0
    assert_relative_eq!(result[[0, 3, 0]], 0.0, epsilon = 1e-10);
}

#[test]
fn test_project_scalar_vs_project() {
    // Verify that project_scalar(target, onto) * onto == project(target, onto)
    let data = make_test_data();
    let inputs = make_inputs(&data);

    let coords = ExprBuilder::<Point>::new("pose", 4);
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

    // project_scalar * onto
    let coeff = target.project_scalar(&onto, false).unwrap();
    let scaled = onto.multiply(&coeff).unwrap();
    let kernel1 = scaled.compile().unwrap();
    let result1 = kernel1.compute(&inputs, None).unwrap();

    // project (vector projection)
    let proj = target.project(&onto, false).unwrap();
    let kernel2 = proj.compile().unwrap();
    let result2 = kernel2.compute(&inputs, None).unwrap();

    // Both should give (3, 0)
    assert_relative_eq!(result1[[0, 0, 0]], result2[[0, 0, 0]], epsilon = 1e-10);
    assert_relative_eq!(result1[[0, 0, 1]], result2[[0, 0, 1]], epsilon = 1e-10);
}
