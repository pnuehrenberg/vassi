//! Integration tests for the fill_non_finite operation.

mod common;

use common::make_inputs;
use ndarray::array;
use postural_features::prelude::*;

#[test]
fn test_fill_replaces_nan_and_both_infinities_per_component() {
    // Keypoint 0 is finite, keypoint 1 has a non-finite x only, keypoint 2 is
    // non-finite in both components.
    let data = array![[
        [1.0, 2.0],
        [f64::NAN, 3.0],
        [f64::INFINITY, f64::NEG_INFINITY],
    ]];
    let inputs = make_inputs("pose", data.view());

    let filled = ExprBuilder::<Point>::new("pose", 3)
        .fill_non_finite(-1.0)
        .unwrap();
    let result = filled.compile().unwrap().compute(&inputs, None).unwrap();

    assert_eq!(result[[0, 0, 0]], 1.0);
    assert_eq!(result[[0, 0, 1]], 2.0);
    // The finite component of a partly non-finite keypoint is left alone.
    assert_eq!(result[[0, 1, 0]], -1.0);
    assert_eq!(result[[0, 1, 1]], 3.0);
    assert_eq!(result[[0, 2, 0]], -1.0);
    assert_eq!(result[[0, 2, 1]], -1.0);
}

#[test]
fn test_fill_repairs_a_degenerate_projection() {
    // Projecting onto a zero-length vector gives NaN, which the fill replaces.
    let data = array![[[0.0, 0.0], [3.0, 4.0]]];
    let inputs = make_inputs("pose", data.view());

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

    let coefficient = target
        .project_scalar(&onto, false)
        .unwrap()
        .fill_non_finite(0.0)
        .unwrap();
    let result = coefficient
        .compile()
        .unwrap()
        .compute(&inputs, None)
        .unwrap();

    assert_eq!(result[[0, 0, 0]], 0.0);
}

#[test]
fn test_fill_preserves_cardinality_and_names() {
    let point = ExprBuilder::<Point>::new("pose", 2);
    let filled = point.fill_non_finite(0.0).unwrap();

    assert_eq!(filled.cardinality(), point.cardinality());
    assert_eq!(
        filled.names(Some(0), 4, 4).unwrap(),
        point.names(Some(0), 4, 4).unwrap()
    );
}

#[test]
fn test_fill_rejects_a_non_finite_value() {
    let point = ExprBuilder::<Point>::new("pose", 1);
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let message = point
            .fill_non_finite(value)
            .expect_err("a non-finite fill value must be rejected");
        assert!(message.contains("finite"), "unexpected message: {message}");
    }
}
