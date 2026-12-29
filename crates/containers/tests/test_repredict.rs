mod common;

use containers::*;
use ndarray::Array2;
use std::sync::Arc;

fn make_predicted_individual() -> Individual<Raw, Predicted> {
    let traj = common::make_trajectory(0, 9);
    let ind = Individual::new(traj);
    let config =
        Arc::new(CategoryConfig::new(vec!["a".into(), "b".into(), "c".into()], "b").unwrap());
    let y_proba = Array2::from_shape_fn((10, 3), |(i, j)| if j == (i % 3) { 0.8 } else { 0.1 });
    ind.with_predictions(y_proba.into(), config).unwrap()
}

#[test]
fn individual_repredict_replaces_y_proba() {
    let predicted = make_predicted_individual();
    let new_config = Arc::new(CategoryConfig::new(vec!["x".into(), "y".into()], "y").unwrap());
    let new_proba = Array2::from_shape_fn((10, 2), |(_, j)| if j == 0 { 0.7 } else { 0.3 });
    let repredicted = predicted
        .with_predictions(new_proba.into(), new_config.clone())
        .unwrap();
    assert_eq!(repredicted.prediction_category_config(), &new_config);
    assert_eq!(repredicted.y_proba().to_array().shape(), &[10, 2]);
}

#[test]
fn individual_repredict_clears_y_pred() {
    let predicted = make_predicted_individual();
    let discretized = predicted.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());
    let new_config =
        Arc::new(CategoryConfig::new(vec!["a".into(), "b".into(), "c".into()], "b").unwrap());
    let new_proba = Array2::from_shape_fn((10, 3), |(_, _)| 1.0 / 3.0);
    let repredicted = discretized
        .with_predictions(new_proba.into(), new_config)
        .unwrap();
    assert!(repredicted.y_pred().is_none());
}
