//! Integration tests for the `exclude_nan` flag on min and max.

use ndarray::array;
use postural_features::concatenate;
use postural_features::prelude::*;
use postural_features::primitives::BroadcastMode;

const ELEMENT_WISE: BroadcastMode = BroadcastMode::ElementWise;

/// One timestamp, two features: the first is NaN, the second finite.
fn inputs() -> (ndarray::Array2<f64>, ndarray::Array2<f64>) {
    (array![[f64::NAN, 3.0]], array![[1.0, 5.0]])
}

#[test]
fn test_binary_min_excludes_nan_by_default() {
    let (a, b) = inputs();
    let data = InputData::new()
        .add_scalar("a", a.view())
        .unwrap()
        .add_scalar("b", b.view())
        .unwrap();

    let sa = ExprBuilder::<Scalar>::new("a", 2);
    let sb = ExprBuilder::<Scalar>::new("b", 2);
    let expr = sa.min(&sb, ELEMENT_WISE, true).unwrap();
    let result = expr.compile().unwrap().compute(&data, None).unwrap();

    assert_eq!(result[[0, 0, 0]], 1.0);
    assert_eq!(result[[0, 1, 0]], 3.0);
}

#[test]
fn test_binary_min_propagates_nan_when_asked() {
    let (a, b) = inputs();
    let data = InputData::new()
        .add_scalar("a", a.view())
        .unwrap()
        .add_scalar("b", b.view())
        .unwrap();

    let sa = ExprBuilder::<Scalar>::new("a", 2);
    let sb = ExprBuilder::<Scalar>::new("b", 2);
    let expr = sa.min(&sb, ELEMENT_WISE, false).unwrap();
    let result = expr.compile().unwrap().compute(&data, None).unwrap();

    assert!(result[[0, 0, 0]].is_nan());
    assert_eq!(result[[0, 1, 0]], 3.0);
}

#[test]
fn test_binary_max_follows_the_same_rule() {
    let (a, b) = inputs();
    let data = InputData::new()
        .add_scalar("a", a.view())
        .unwrap()
        .add_scalar("b", b.view())
        .unwrap();

    let sa = ExprBuilder::<Scalar>::new("a", 2);
    let sb = ExprBuilder::<Scalar>::new("b", 2);

    let excluded = sa.max(&sb, ELEMENT_WISE, true).unwrap();
    let result = excluded.compile().unwrap().compute(&data, None).unwrap();
    assert_eq!(result[[0, 0, 0]], 1.0);

    let propagated = sa.max(&sb, ELEMENT_WISE, false).unwrap();
    let result = propagated.compile().unwrap().compute(&data, None).unwrap();
    assert!(result[[0, 0, 0]].is_nan());
}

#[test]
fn test_reduction_over_features_follows_the_flag() {
    let (a, _) = inputs();
    let data = InputData::new().add_scalar("a", a.view()).unwrap();
    let sa = ExprBuilder::<Scalar>::new("a", 2);

    let excluded = sa.reduce_min(true);
    let result = excluded.compile().unwrap().compute(&data, None).unwrap();
    assert_eq!(result[[0, 0, 0]], 3.0);

    let propagated = sa.reduce_min(false);
    let result = propagated.compile().unwrap().compute(&data, None).unwrap();
    assert!(result[[0, 0, 0]].is_nan());
}

#[test]
fn test_both_forms_in_one_kernel_stay_apart() {
    // The two halves are the same subexpression under different flags. They
    // must keep their own values and their own feature names.
    let (a, b) = inputs();
    let data = InputData::new()
        .add_scalar("a", a.view())
        .unwrap()
        .add_scalar("b", b.view())
        .unwrap();

    let sa = ExprBuilder::<Scalar>::new("a", 2);
    let sb = ExprBuilder::<Scalar>::new("b", 2);
    let expr = concatenate![
        &sa.min(&sb, ELEMENT_WISE, true).unwrap(),
        &sa.min(&sb, ELEMENT_WISE, false).unwrap(),
    ];

    let names = expr.names(Some(0), 4, 4).unwrap();
    assert_eq!(names.len(), 4);
    assert_ne!(names[0], names[2], "the two forms share a feature name");
    assert_ne!(names[1], names[3], "the two forms share a feature name");

    let result = expr.compile().unwrap().compute(&data, None).unwrap();
    assert_eq!(result[[0, 0, 0]], 1.0);
    assert_eq!(result[[0, 1, 0]], 3.0);
    assert!(result[[0, 2, 0]].is_nan());
    assert_eq!(result[[0, 3, 0]], 3.0);
}
