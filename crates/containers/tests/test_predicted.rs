mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::{DiscreteDType, F64, I64, TypedKey};
use containers::{
    Aggregation, CategoryConfig, Dataset, Dyad, ElementIterable, Group, HasMetadata,
    HasPredictions, Id, Individual, PredictionPriority,
};
use ndarray::{Array2, Ix2};
use tabular_intervals::{Integer, IntervalTable};

fn annotated_predicted_individual() -> Individual<containers::Annotated, containers::Predicted> {
    let traj = common::make_trajectory(0, 9); // 10 samples
    let ind = Individual::new(traj);

    let config = common::sample_category_config(); // approach, background, groom
    let obs = IntervalTable::<Integer>::new(vec![2, 7], vec![4, 8])
        .unwrap()
        .with_column(
            "category",
            common::categorical_column_from_labels(config.dtype(), &["approach", "groom"]),
        )
        .unwrap();
    let annotated = ind.with_annotations(&obs, config).unwrap();
    assert_eq!(annotated.num_samples(), 10);

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let y_proba = Array2::from_shape_fn((10, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap()
}

#[test]
fn f1_score_returns_not_discretized_without_discretize() {
    let predicted = annotated_predicted_individual();
    let result = predicted.f1_score_timestamps(0.0, &[]);
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("discretize"));
}

#[test]
fn annotate_predict_discretize_score() {
    let predicted = annotated_predicted_individual();
    let discretized = predicted.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());
    let scores = discretized.f1_score_timestamps(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!((0.0..=1.0).contains(&s), "F1 score out of range: {s}");
    }
}

#[test]
fn group_individual_predict_discretize_score() {
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 4)); // 5 samples
    trajs.insert(Id::I64(2), common::make_trajectory(0, 9)); // 10 samples
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();
    // total: 15 samples

    let config = common::sample_category_config();
    let obs = common::make_empty_observations_with_actor(config.dtype());
    let annotated = group.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let y_proba = Array2::from_shape_fn((15, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    let discretized = predicted.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());
    let scores = discretized.f1_score_timestamps(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!((0.0..=1.0).contains(&s));
    }
}

#[test]
fn group_dyad_predict_discretize_score() {
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 9));
    trajs.insert(Id::I64(2), common::make_trajectory(0, 9));
    trajs.insert(Id::I64(3), common::make_trajectory(0, 9));
    let group = Group::<Dyad>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let config = common::sample_category_config();
    let obs = IntervalTable::<Integer>::new(vec![], vec![])
        .unwrap()
        .with_column(
            "category",
            common::categorical_column_from_labels(config.dtype(), &[]),
        )
        .unwrap()
        .with_column("actor", common::i64_column(vec![]))
        .unwrap()
        .with_column("recipient", common::i64_column(vec![]))
        .unwrap();
    let annotated = group.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let n = annotated.num_samples();
    let y_proba = Array2::from_shape_fn((n, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    let discretized = predicted.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());
    let scores = discretized.f1_score_timestamps(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!((0.0..=1.0).contains(&s));
    }
}

#[test]
fn dataset_individual_predict_discretize_score() {
    let mut all_trajs = BTreeMap::new();
    let mut g1 = BTreeMap::new();
    g1.insert(Id::I64(1), common::make_trajectory(0, 4));
    g1.insert(Id::I64(2), common::make_trajectory(0, 4));
    all_trajs.insert(Id::I64(100), g1);
    let mut g2 = BTreeMap::new();
    g2.insert(Id::I64(3), common::make_trajectory(0, 9));
    all_trajs.insert(Id::I64(200), g2);
    let dataset =
        Dataset::<Individual>::from_trajectories(all_trajs, DiscreteDType::I64, DiscreteDType::I64)
            .unwrap();

    let config = common::sample_category_config();
    let obs = common::make_empty_observations_with_actor_group(config.dtype());
    let annotated = dataset.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let n = annotated.num_samples();
    let y_proba = Array2::from_shape_fn((n, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    let discretized = predicted.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());
    let scores = discretized.f1_score_timestamps(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!((0.0..=1.0).contains(&s));
    }
}

#[test]
fn dataset_dyad_predict_discretize_score() {
    let mut all_trajs = BTreeMap::new();
    let mut g1 = BTreeMap::new();
    g1.insert(Id::I64(1), common::make_trajectory(0, 4));
    g1.insert(Id::I64(2), common::make_trajectory(0, 4));
    all_trajs.insert(Id::I64(100), g1);
    let mut g2 = BTreeMap::new();
    g2.insert(Id::I64(3), common::make_trajectory(0, 9));
    g2.insert(Id::I64(4), common::make_trajectory(0, 9));
    all_trajs.insert(Id::I64(200), g2);
    let dataset =
        Dataset::<Dyad>::from_trajectories(all_trajs, DiscreteDType::I64, DiscreteDType::I64)
            .unwrap();

    let config = common::sample_category_config();
    let obs = IntervalTable::<Integer>::new(vec![], vec![])
        .unwrap()
        .with_column(
            "category",
            common::categorical_column_from_labels(config.dtype(), &[]),
        )
        .unwrap()
        .with_column("actor", common::i64_column(vec![]))
        .unwrap()
        .with_column("recipient", common::i64_column(vec![]))
        .unwrap()
        .with_column("group", common::i64_column(vec![]))
        .unwrap();
    let annotated = dataset.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let n = annotated.num_samples();
    let y_proba = Array2::from_shape_fn((n, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    let discretized = predicted.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());
    let scores = discretized.f1_score_timestamps(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!((0.0..=1.0).contains(&s));
    }
}

#[test]
fn rediscretize_changes_y_pred() {
    let predicted = annotated_predicted_individual();
    // y_proba is [0.1, 0.8, 0.1] per row → argmax picks background (code 1)
    let d1 = predicted.discretize(None).unwrap();

    // Threshold background at 0.99, so 0.8 < 0.99 and it is zeroed out. That leaves
    // approach (0.1) and groom (0.1) tied, and argmax takes the first, so
    // every row discretizes to approach.
    let mut thresholds = BTreeMap::new();
    thresholds.insert("background".to_string(), 0.99);
    let d2 = predicted.discretize(Some(&thresholds)).unwrap();

    let config = common::sample_category_config();
    let approach = config.dtype().encode("approach").unwrap();
    let background = config.dtype().encode("background").unwrap();

    let y1 = d1.y_pred().expect("discretized");
    let y2 = d2.y_pred().expect("discretized");
    for i in 0..y1.len() {
        assert_eq!(y1.code(i), Some(background), "row {i}");
        assert_eq!(y2.code(i), Some(approach), "row {i}");
    }
}

#[test]
fn smooth_individual_mean_then_discretize_score() {
    let predicted = annotated_predicted_individual();
    let smoothed = predicted.smooth(3, Aggregation::Mean).unwrap();

    // y_pred should be absent after smooth without thresholds
    assert!(smoothed.y_pred().is_none());
    // y_proba should still be present with correct shape
    assert_eq!(smoothed.y_proba().shape(), vec![10, 3]);

    // Discretize and score
    let discretized = smoothed.discretize(None).unwrap();
    let scores = discretized.f1_score_timestamps(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!((0.0..=1.0).contains(&s));
    }
}

#[test]
fn smooth_then_discretize() {
    let predicted = annotated_predicted_individual();
    let smoothed = predicted.smooth(3, Aggregation::Mean).unwrap();
    assert!(smoothed.y_pred().is_none());

    // Chain discretize explicitly
    let discretized = smoothed.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());
}

#[test]
fn smooth_after_discretize_drops_y_pred() {
    let predicted = annotated_predicted_individual();
    let discretized = predicted.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());

    let smoothed = discretized.smooth(3, Aggregation::Mean).unwrap();
    assert!(smoothed.y_pred().is_none());
}

#[test]
fn to_predictions_individual_correct_intervals() {
    let predicted = annotated_predicted_individual();
    let discretized = predicted.discretize(None).unwrap();
    let predictions = discretized.predictions().unwrap();

    assert!(!predictions.is_empty());

    let table = predictions.table();
    let mean_key = TypedKey::<F64>::new("mean_probability");
    let max_key = TypedKey::<F64>::new("max_probability");
    assert!(table.column(&mean_key).is_ok());
    assert!(table.column(&max_key).is_ok());

    let mean_col = table.column(&mean_key).unwrap();
    for i in 0..mean_col.len() {
        let v = mean_col.get(i).unwrap();
        assert!(*v >= 0.0 && *v <= 1.0, "mean_probability out of range: {v}");
    }
}

#[test]
fn to_predictions_requires_discretize() {
    let predicted = annotated_predicted_individual();
    let result = predicted.predictions();
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("discretize"));
}

#[test]
fn f1_score_timestamps_gives_one_score_per_category() {
    let predicted = annotated_predicted_individual();
    let discretized = predicted.discretize(None).unwrap();
    let scores = discretized.f1_score_timestamps(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
}

#[test]
fn f1_score_annotations_valid() {
    let predicted = annotated_predicted_individual();
    let discretized = predicted.discretize(None).unwrap();
    let scores = discretized.f1_score_annotations(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!(
            (0.0..=1.0).contains(&s),
            "f1_score_annotations out of range: {s}"
        );
    }
}

#[test]
fn f1_score_predictions_valid() {
    let predicted = annotated_predicted_individual();
    let discretized = predicted.discretize(None).unwrap();
    let scores = discretized.f1_score_predictions(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!(
            (0.0..=1.0).contains(&s),
            "f1_score_predictions out of range: {s}"
        );
    }
}

#[test]
fn group_to_predictions_has_actor_column() {
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 4)); // 5 samples
    trajs.insert(Id::I64(2), common::make_trajectory(0, 9)); // 10 samples
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let config = common::sample_category_config();
    let obs = common::make_empty_observations_with_actor(config.dtype());
    let annotated = group.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let y_proba = Array2::from_shape_fn((15, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    let discretized = predicted.discretize(None).unwrap();
    let predictions = discretized.predictions().unwrap();
    assert!(!predictions.is_empty());

    let actor_key = TypedKey::<I64>::new("actor");
    assert!(predictions.table().column(&actor_key).is_ok());
}

#[test]
fn group_f1_score_annotations_valid() {
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 4)); // 5 samples
    trajs.insert(Id::I64(2), common::make_trajectory(0, 9)); // 10 samples
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let config = common::sample_category_config();
    let obs = common::make_empty_observations_with_actor(config.dtype());
    let annotated = group.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let y_proba = Array2::from_shape_fn((15, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    let discretized = predicted.discretize(None).unwrap();
    let scores = discretized.f1_score_annotations(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!(
            (0.0..=1.0).contains(&s),
            "f1_score_annotations out of range: {s}"
        );
    }
}

#[test]
fn dataset_to_predictions_has_group_and_actor_columns() {
    let mut all_trajs = BTreeMap::new();
    let mut g1 = BTreeMap::new();
    g1.insert(Id::I64(1), common::make_trajectory(0, 4));
    g1.insert(Id::I64(2), common::make_trajectory(0, 4));
    all_trajs.insert(Id::I64(100), g1);
    let mut g2 = BTreeMap::new();
    g2.insert(Id::I64(3), common::make_trajectory(0, 9));
    all_trajs.insert(Id::I64(200), g2);
    let dataset =
        Dataset::<Individual>::from_trajectories(all_trajs, DiscreteDType::I64, DiscreteDType::I64)
            .unwrap();

    let config = common::sample_category_config();
    let obs = common::make_empty_observations_with_actor_group(config.dtype());
    let annotated = dataset.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let n = annotated.num_samples();
    let y_proba = Array2::from_shape_fn((n, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    let discretized = predicted.discretize(None).unwrap();
    let predictions = discretized.predictions().unwrap();
    assert!(!predictions.is_empty());

    let actor_key = TypedKey::<I64>::new("actor");
    let group_key = TypedKey::<I64>::new("group");
    assert!(predictions.table().column(&actor_key).is_ok());
    assert!(predictions.table().column(&group_key).is_ok());
}

#[test]
fn container_to_predictions_respects_element_boundaries() {
    // Two actors, both get all-background y_proba.
    // After discretize, each element has one all-same-code interval.
    // to_predictions must produce at least 2 intervals (one per element),
    // not 1 merged interval across the boundary.
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 4)); // 5 samples
    trajs.insert(Id::I64(2), common::make_trajectory(0, 4)); // 5 samples
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let config = common::sample_category_config();
    let obs = common::make_empty_observations_with_actor(config.dtype());
    let annotated = group.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    // All background: j==1 always dominant
    let y_proba = Array2::from_shape_fn((10, 3), |(_, j)| if j == 1 { 0.9 } else { 0.05 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    let discretized = predicted.discretize(None).unwrap();
    let predictions = discretized.predictions().unwrap();
    assert!(
        predictions.len() >= 2,
        "element boundaries should prevent interval merging, got {} intervals",
        predictions.len()
    );
}

#[test]
fn full_pipeline_predict_smooth_discretize_to_predictions_f1_annotations() {
    let predicted = annotated_predicted_individual();
    let smoothed = predicted.smooth(3, Aggregation::Mean).unwrap();
    let discretized = smoothed.discretize(None).unwrap();
    let predictions = discretized.predictions().unwrap();
    assert!(!predictions.is_empty());
    let scores = discretized.f1_score_annotations(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!(
            (0.0..=1.0).contains(&s),
            "f1_score_annotations out of range: {s}"
        );
    }
}

#[test]
fn group_individual_smooth_discretize_score() {
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 4)); // 5 samples
    trajs.insert(Id::I64(2), common::make_trajectory(0, 9)); // 10 samples
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let config = common::sample_category_config();
    let obs = common::make_empty_observations_with_actor(config.dtype());
    let annotated = group.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let y_proba = Array2::from_shape_fn((15, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    let smoothed = predicted.smooth(3, Aggregation::Mean).unwrap();
    assert!(smoothed.y_pred().is_none());

    let discretized = smoothed.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());
    let scores = discretized.f1_score_timestamps(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!((0.0..=1.0).contains(&s));
    }
}

#[test]
fn dataset_individual_smooth_discretize_score() {
    let mut all_trajs = BTreeMap::new();
    let mut g1 = BTreeMap::new();
    g1.insert(Id::I64(1), common::make_trajectory(0, 4));
    g1.insert(Id::I64(2), common::make_trajectory(0, 4));
    all_trajs.insert(Id::I64(100), g1);
    let mut g2 = BTreeMap::new();
    g2.insert(Id::I64(3), common::make_trajectory(0, 9));
    all_trajs.insert(Id::I64(200), g2);
    let dataset =
        Dataset::<Individual>::from_trajectories(all_trajs, DiscreteDType::I64, DiscreteDType::I64)
            .unwrap();

    let config = common::sample_category_config();
    let obs = common::make_empty_observations_with_actor_group(config.dtype());
    let annotated = dataset.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let n = annotated.num_samples();
    let y_proba = Array2::from_shape_fn((n, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    let smoothed = predicted.smooth(3, Aggregation::Mean).unwrap();
    assert!(smoothed.y_pred().is_none());

    let discretized = smoothed.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());
    let scores = discretized.f1_score_timestamps(0.0, &[]).unwrap();
    assert_eq!(scores.len(), 3);
    for &s in &scores {
        assert!((0.0..=1.0).contains(&s));
    }
}

#[test]
fn resolve_overlapping_predictions_group_dyad() {
    let discretized = common::predicted_three_actor_dyad_group(9)
        .discretize(None)
        .unwrap();

    let resolved = discretized
        .resolve_overlapping_predictions(PredictionPriority::MeanProbability, None, false)
        .unwrap();
    assert_eq!(resolved.num_samples(), discretized.num_samples());
    assert!(resolved.y_pred().is_some());
    let predictions = resolved.predictions().unwrap();
    assert!(!predictions.is_empty() || discretized.num_samples() == 0);

    let resolved_duration = discretized
        .resolve_overlapping_predictions(PredictionPriority::Duration, None, false)
        .unwrap();
    assert_eq!(resolved_duration.num_samples(), discretized.num_samples());
    assert!(resolved_duration.y_pred().is_some());
    let predictions_dur = resolved_duration.predictions().unwrap();
    assert!(!predictions_dur.is_empty() || discretized.num_samples() == 0);
}

#[test]
fn resolve_overlapping_returns_self_group_dyad() {
    let discretized = common::predicted_three_actor_dyad_group(9)
        .discretize(None)
        .unwrap();

    let resolved = discretized
        .resolve_overlapping_predictions(PredictionPriority::MeanProbability, None, false)
        .unwrap();

    // Returns a Group, not Observations
    assert_eq!(resolved.num_samples(), discretized.num_samples());

    // y_pred is present on the resolved container
    assert!(resolved.y_pred().is_some());

    // y_proba is unchanged
    assert_eq!(resolved.y_proba().shape(), discretized.y_proba().shape());

    // predictions() works (precache is warm or computable)
    let predictions = resolved.predictions().unwrap();
    assert!(!predictions.is_empty() || resolved.num_samples() == 0);

    // No bout_id or _priority in the predictions table
    let table = predictions.table();
    assert!(
        table
            .view()
            .schema()
            .dtype_for(&columnar_store::ColumnKey::new("bout_id"))
            .is_err(),
        "bout_id should be stripped from predictions"
    );
    assert!(
        table
            .view()
            .schema()
            .dtype_for(&columnar_store::ColumnKey::new("_priority"))
            .is_err(),
        "_priority should be stripped from predictions"
    );
}

#[test]
fn resolve_overlapping_returns_self_dataset_dyad() {
    let discretized = common::predicted_two_group_dyad_dataset()
        .discretize(None)
        .unwrap();

    let resolved = discretized
        .resolve_overlapping_predictions(PredictionPriority::MeanProbability, None, false)
        .unwrap();

    assert_eq!(resolved.num_samples(), discretized.num_samples());
    assert!(resolved.y_pred().is_some());
    assert_eq!(resolved.y_proba().shape(), discretized.y_proba().shape());

    let predictions = resolved.predictions().unwrap();
    assert!(!predictions.is_empty() || resolved.num_samples() == 0);
}

#[test]
fn resolve_overlapping_preserves_y_proba() {
    let discretized = common::predicted_three_actor_dyad_group(9)
        .discretize(None)
        .unwrap();

    // Capture y_proba before resolve
    let proba_before = discretized.y_proba();
    let proba_before_arr = proba_before.to_array();

    let resolved = discretized
        .resolve_overlapping_predictions(PredictionPriority::MeanProbability, None, false)
        .unwrap();

    // y_proba values are identical after resolve
    let proba_after = resolved.y_proba();
    let proba_after_arr = proba_after.to_array();
    assert_eq!(proba_before_arr.shape(), proba_after_arr.shape());
    assert_eq!(proba_before_arr, proba_after_arr);
}

#[test]
fn predict_smooth_discretize_resolve_pipeline() {
    let predicted = common::predicted_three_actor_dyad_group(19);

    // Full pipeline: smooth -> discretize -> resolve
    let smoothed = predicted.smooth(3, Aggregation::Mean).unwrap();
    let discretized = smoothed.discretize(None).unwrap();
    let resolved = discretized
        .resolve_overlapping_predictions(PredictionPriority::MeanProbability, None, false)
        .unwrap();

    assert_eq!(resolved.num_samples(), discretized.num_samples());
    assert!(resolved.y_pred().is_some());

    // y_proba is the smoothed version, not the original
    let smoothed_proba = discretized.y_proba().to_array();
    let resolved_proba = resolved.y_proba().to_array();
    assert_eq!(smoothed_proba, resolved_proba);

    // predictions() is callable
    let predictions = resolved.predictions().unwrap();
    assert!(!predictions.is_empty() || resolved.num_samples() == 0);
}

#[test]
fn resolve_overlapping_with_max_bout_gap() {
    let discretized = common::predicted_three_actor_dyad_group(19)
        .discretize(None)
        .unwrap();

    let resolved = discretized
        .resolve_overlapping_predictions(PredictionPriority::Duration, Some(2), false)
        .unwrap();

    assert!(resolved.y_pred().is_some());

    // The internal columns must not reach the final predictions, whatever the
    // bout phase did.
    let predictions = resolved.predictions().unwrap();
    assert!(
        predictions
            .table()
            .view()
            .schema()
            .dtype_for(&columnar_store::ColumnKey::new("bout_id"))
            .is_err(),
        "bout_id should be stripped"
    );
    assert!(
        predictions
            .table()
            .view()
            .schema()
            .dtype_for(&columnar_store::ColumnKey::new("_priority"))
            .is_err(),
        "_priority should be stripped"
    );
    assert_eq!(resolved.num_samples(), discretized.num_samples());
    assert_no_actor_overlaps(predictions, background_code_of(&resolved));
}

#[test]
fn resolve_overlapping_drop_partial_changes_y_pred() {
    let discretized = common::predicted_three_actor_dyad_group(19)
        .discretize(None)
        .unwrap();

    let resolved_keep = discretized
        .resolve_overlapping_predictions(PredictionPriority::MeanProbability, None, false)
        .unwrap();
    let resolved_drop = discretized
        .resolve_overlapping_predictions(PredictionPriority::MeanProbability, None, true)
        .unwrap();

    // Both have same number of samples (y_pred is always full length)
    assert_eq!(resolved_keep.num_samples(), resolved_drop.num_samples());

    // Both have y_pred
    assert!(resolved_keep.y_pred().is_some());
    assert!(resolved_drop.y_pred().is_some());

    // With drop_partial=true, more timestamps may be background (dropped partials
    // become background-filled gaps). We verify both produce valid containers.
    let _ = resolved_keep.predictions().unwrap();
    let _ = resolved_drop.predictions().unwrap();

    // With a gap set, the flag governs the clipping too.
    let gapped_keep = discretized
        .resolve_overlapping_predictions(PredictionPriority::MeanProbability, Some(2), false)
        .unwrap();
    let gapped_drop = discretized
        .resolve_overlapping_predictions(PredictionPriority::MeanProbability, Some(2), true)
        .unwrap();

    assert_eq!(gapped_keep.num_samples(), gapped_drop.num_samples());
    assert_no_actor_overlaps(
        gapped_keep.predictions().unwrap(),
        background_code_of(&gapped_keep),
    );
    assert_no_actor_overlaps(
        gapped_drop.predictions().unwrap(),
        background_code_of(&gapped_drop),
    );

    let keep = foreground_timestamps(&gapped_keep);
    let drop = foreground_timestamps(&gapped_drop);
    assert!(
        drop <= keep,
        "dropping a clipped interval cannot leave more foreground than trimming it"
    );
    assert!(
        keep < gapped_keep.num_samples(),
        "the counter must distinguish foreground from background"
    );
}

#[test]
fn group_f1_perfect_prediction_on_overlapping_elements() {
    // Two individuals with OVERLAPPING timestamps [0, 9]. This is the common
    // case (multiple individuals recorded simultaneously) where interval starts,
    // when concatenated in element order, are NOT globally sorted.
    //
    // Annotations:
    //   actor 1: approach [0, 4], groom [5, 9]
    //   actor 2: groom    [0, 4], approach [5, 9]
    //
    // Predictions: constructed to perfectly match the annotations on every sample.
    // Therefore every per-category F1 must be exactly 1.0 at timestamp,
    // annotation, AND prediction level.
    //
    // Counting must run per element: `match_intervals` over the concatenated
    // intervals returns category 0 for all targets of the second element.

    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 9)); // 10 samples
    trajs.insert(Id::I64(2), common::make_trajectory(0, 9)); // 10 samples (overlapping)
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let config = common::sample_category_config(); // ["approach", "background", "groom"]

    // Annotation observations: 4 intervals total, distinct per actor.
    let obs = IntervalTable::<Integer>::new(vec![0, 5, 0, 5], vec![4, 9, 4, 9])
        .unwrap()
        .with_column(
            "category",
            common::categorical_column_from_labels(
                config.dtype(),
                &["approach", "groom", "groom", "approach"],
            ),
        )
        .unwrap()
        .with_column("actor", common::i64_column(vec![1, 1, 2, 2]))
        .unwrap();
    let annotated = group.with_annotations(&obs, config).unwrap();

    // Prediction config must match annotation config exactly for this test.
    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let pred_dtype = Arc::clone(pred_config.dtype());
    let approach_code = pred_dtype.encode("approach").unwrap() as usize;
    let groom_code = pred_dtype.encode("groom").unwrap() as usize;

    // Sample layout in container order:
    //   actor 1 samples 0..10: approach for idx 0..5, groom for idx 5..10
    //   actor 2 samples 10..20: groom for idx 0..5, approach for idx 5..10
    let n = annotated.num_samples();
    assert_eq!(n, 20);
    let target_code = |i: usize| -> usize {
        if i < 5 {
            approach_code
        } else if i < 15 {
            groom_code
        } else {
            approach_code
        }
    };
    let y_proba =
        Array2::from_shape_fn((n, 3), |(i, j)| if j == target_code(i) { 1.0 } else { 0.0 });

    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();
    let discretized = predicted.discretize(None).unwrap();

    // Background is annotated and predicted nowhere in this fixture; scoring
    // it at 1.0 keeps every category's expected score 1.0.
    let ts_scores = discretized.f1_score_timestamps(1.0, &[]).unwrap();
    for (i, &s) in ts_scores.iter().enumerate() {
        assert!(
            (s - 1.0).abs() < 1e-12,
            "timestamp F1 cat {i} should be 1.0 under perfect prediction, got {s}"
        );
    }

    let anno_scores = discretized.f1_score_annotations(1.0, &[]).unwrap();
    for (i, &s) in anno_scores.iter().enumerate() {
        assert!(
            (s - 1.0).abs() < 1e-12,
            "annotation F1 cat {i} should be 1.0 under perfect prediction, got {s}"
        );
    }
    let pred_scores = discretized.f1_score_predictions(1.0, &[]).unwrap();
    for (i, &s) in pred_scores.iter().enumerate() {
        assert!(
            (s - 1.0).abs() < 1e-12,
            "prediction F1 cat {i} should be 1.0 under perfect prediction, got {s}"
        );
    }
}

#[test]
fn group_f1_overlapping_elements_one_wrong_prediction() {
    // Identical setup to group_f1_perfect_prediction_on_overlapping_elements,
    // but actor 2's second interval is predicted as background instead of
    // approach. Lets us pin down exact per-category F1 values.
    //
    // Interval-level confusion:
    //   annotation level (4 anno intervals, match each to best pred):
    //     a1 approach [0,4] -> approach  (TP approach)
    //     a1 groom    [5,9] -> groom     (TP groom)
    //     a2 groom    [0,4] -> groom     (TP groom)
    //     a2 approach [5,9] -> background (FN approach, FP background)
    //   counts: tp=[1,0,2], fp=[0,1,0], fn=[1,0,0]
    //   F1 approach    = 2*1 / (2*1 + 0 + 1) = 2/3
    //   F1 background  = 2*0 / (2*0 + 1 + 0) = 0
    //   F1 groom       = 2*2 / (2*2 + 0 + 0) = 1
    //
    //   prediction level (4 pred intervals after the wrong one splits the
    //   final actor-2 pred interval): the pred side holds the intervals
    //   of y_pred per element:
    //     a1 approach [0,4] -> approach
    //     a1 groom    [5,9] -> groom
    //     a2 groom    [0,4] -> groom
    //     a2 background [5,9] -> approach (best-overlap anno)
    //   counts: tp=[1,0,2], fp=[1,0,0], fn=[0,1,0]
    //   F1 approach    = 2/3
    //   F1 background  = 0
    //   F1 groom       = 1

    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 9));
    trajs.insert(Id::I64(2), common::make_trajectory(0, 9));
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let config = common::sample_category_config();
    let obs = IntervalTable::<Integer>::new(vec![0, 5, 0, 5], vec![4, 9, 4, 9])
        .unwrap()
        .with_column(
            "category",
            common::categorical_column_from_labels(
                config.dtype(),
                &["approach", "groom", "groom", "approach"],
            ),
        )
        .unwrap()
        .with_column("actor", common::i64_column(vec![1, 1, 2, 2]))
        .unwrap();
    let annotated = group.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let pred_dtype = Arc::clone(pred_config.dtype());
    let approach = pred_dtype.encode("approach").unwrap() as usize;
    let background = pred_dtype.encode("background").unwrap() as usize;
    let groom = pred_dtype.encode("groom").unwrap() as usize;

    // Same targets as the perfect test, except actor 2 samples 15..20 are bg.
    let n = annotated.num_samples();
    assert_eq!(n, 20);
    let target_code = |i: usize| -> usize {
        if i < 5 {
            approach
        } else if i < 15 {
            groom
        } else {
            background
        }
    };
    let y_proba =
        Array2::from_shape_fn((n, 3), |(i, j)| if j == target_code(i) { 1.0 } else { 0.0 });

    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();
    let discretized = predicted.discretize(None).unwrap();

    let anno_scores = discretized.f1_score_annotations(0.0, &[]).unwrap();
    assert!((anno_scores[approach] - 2.0 / 3.0).abs() < 1e-12);
    assert!((anno_scores[background] - 0.0).abs() < 1e-12);
    assert!((anno_scores[groom] - 1.0).abs() < 1e-12);

    let pred_scores = discretized.f1_score_predictions(0.0, &[]).unwrap();
    assert!((pred_scores[approach] - 2.0 / 3.0).abs() < 1e-12);
    assert!((pred_scores[background] - 0.0).abs() < 1e-12);
    assert!((pred_scores[groom] - 1.0).abs() < 1e-12);
}

/// Build a discretized individual over timestamps [0, 9] from inclusive
/// annotation interval bounds and a per-sample predicted category, both read
/// in the shared ["approach", "background", "groom"] configuration.
///
/// `predicted_category_at` returns the code to make certain for that sample,
/// so the discretized prediction reproduces it exactly.
fn discretized_individual_over_ten_samples(
    annotation_starts: Vec<i64>,
    annotation_stops: Vec<i64>,
    annotation_labels: &[&str],
    predicted_category_at: impl Fn(usize) -> usize,
) -> Individual<containers::Annotated, containers::Predicted> {
    let individual = Individual::new(common::make_trajectory(0, 9));
    let config = common::sample_category_config();
    let obs = IntervalTable::<Integer>::new(annotation_starts, annotation_stops)
        .unwrap()
        .with_column(
            "category",
            common::categorical_column_from_labels(config.dtype(), annotation_labels),
        )
        .unwrap();
    let annotated = individual
        .with_annotations(&obs, Arc::clone(&config))
        .unwrap();
    assert_eq!(annotated.num_samples(), 10);

    let y_proba = Array2::from_shape_fn((10, 3), |(i, j)| {
        if j == predicted_category_at(i) {
            1.0
        } else {
            0.0
        }
    });
    annotated
        .with_predictions(y_proba.into_shared(), config)
        .unwrap()
        .discretize(None)
        .unwrap()
}

#[test]
fn f1_score_annotations_gives_an_even_split_to_the_lowest_predicted_code() {
    // One "groom" annotation over the whole span, predicted "approach" for
    // five timestamps and "groom" for the other five. Both predicted
    // categories tally 5, and the tie goes to the lower code, "approach".
    //
    // The annotation therefore scores as a miss on both sides: "approach" is
    // predicted where nothing was annotated, and "groom" is annotated where
    // nothing was matched. Handing the tie to "groom" instead would make this
    // a hit and drive both scores to 1.0.
    let config = common::sample_category_config();
    let approach = config.dtype().encode("approach").unwrap() as usize;
    let background = config.dtype().encode("background").unwrap() as usize;
    let groom = config.dtype().encode("groom").unwrap() as usize;

    let discretized = discretized_individual_over_ten_samples(vec![0], vec![9], &["groom"], |i| {
        if i < 5 { approach } else { groom }
    });

    let scores = discretized.f1_score_annotations(0.0, &[]).unwrap();
    assert!((scores[approach] - 0.0).abs() < 1e-12, "{scores:?}");
    assert!((scores[groom] - 0.0).abs() < 1e-12, "{scores:?}");
    // Absent from both sides: the zero_division value.
    assert!((scores[background] - 0.0).abs() < 1e-12, "{scores:?}");
}

#[test]
fn f1_score_predictions_gives_an_even_split_to_the_lowest_annotated_code() {
    // The mirror of the annotation-level tie: one "groom" prediction over the
    // whole span against annotations split evenly between "approach" and
    // "groom". Here the tie is broken in annotation-config order, and it
    // again resolves to "approach", the lower code.
    let config = common::sample_category_config();
    let approach = config.dtype().encode("approach").unwrap() as usize;
    let background = config.dtype().encode("background").unwrap() as usize;
    let groom = config.dtype().encode("groom").unwrap() as usize;

    let discretized = discretized_individual_over_ten_samples(
        vec![0, 5],
        vec![4, 9],
        &["approach", "groom"],
        |_| groom,
    );

    let scores = discretized.f1_score_predictions(0.0, &[]).unwrap();
    assert!((scores[approach] - 0.0).abs() < 1e-12, "{scores:?}");
    assert!((scores[groom] - 0.0).abs() < 1e-12, "{scores:?}");
    // Absent from both sides: the zero_division value.
    assert!((scores[background] - 0.0).abs() < 1e-12, "{scores:?}");
}

#[test]
fn smooth_with_element_identity_closure_preserves_y_proba() {
    let predicted = annotated_predicted_individual();
    let original = {
        let col = predicted.y_proba();
        col.to_array().into_owned()
    };

    let new_elem = predicted
        .smooth_with(|_elem_idx, _cat_idx, input, mut output| {
            output.assign(&input);
            Ok(())
        })
        .expect("identity smooth_with succeeds");

    let after = {
        let col = new_elem.y_proba();
        col.to_array().into_owned()
    };
    assert_eq!(after, original);
    assert!(new_elem.y_pred().is_none());
}

#[test]
fn smooth_with_element_constant_fill_overwrites_columns() {
    let predicted = annotated_predicted_individual();
    let n_categories = predicted.prediction_category_config().dtype().len();

    let new_elem = predicted
        .smooth_with(|_elem_idx, cat_idx, _input, mut output| {
            output.fill(cat_idx as f64 * 0.1);
            Ok(())
        })
        .expect("constant fill succeeds");

    let y_proba_col = new_elem.y_proba();
    let y_proba_cow = y_proba_col.to_array();
    let after_2d = y_proba_cow.view().into_dimensionality::<Ix2>().unwrap();
    for row in 0..after_2d.nrows() {
        for j in 0..n_categories {
            assert_eq!(after_2d[[row, j]], j as f64 * 0.1);
        }
    }
}

#[test]
fn smooth_with_element_closure_error_aborts_iteration() {
    let predicted = annotated_predicted_individual();
    let mut call_count = 0;
    let result = predicted.smooth_with(|_elem_idx, cat_idx, _input, mut output| {
        call_count += 1;
        if cat_idx == 1 {
            return Err(containers::Error::NotFitted);
        }
        output.fill(0.0);
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(call_count, 2);
}

#[test]
fn smooth_with_element_drops_y_pred_after_discretize() {
    let predicted = annotated_predicted_individual();
    let discretized = predicted.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());

    let smoothed = discretized
        .smooth_with(|_elem_idx, _cat_idx, input, mut output| {
            output.assign(&input);
            Ok(())
        })
        .expect("smooth_with succeeds");
    assert!(smoothed.y_pred().is_none());
}

#[test]
fn group_individual_smooth_with_identity_preserves_y_proba() {
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 4)); // 5 samples
    trajs.insert(Id::I64(2), common::make_trajectory(0, 9)); // 10 samples
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let n = group.num_samples();
    let y_proba =
        Array2::<f64>::from_shape_fn((n, 3), |(i, j)| ((i * 3 + j) as f64) / (n * 3) as f64);

    let predicted = group
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();
    // Collect per-element y_proba snapshots. Use two-step binding to avoid the
    // dangling-borrow footgun: `y_proba()` returns a temporary ColumnSlice and
    // `to_array()` returns a Cow borrowing from it; we call `into_owned()` to
    // detach before the slice drops.
    let original: Vec<ndarray::Array<f64, ndarray::IxDyn>> = predicted
        .elements()
        .iter()
        .map(|e| {
            let col = e.y_proba();
            col.to_array().into_owned()
        })
        .collect();

    let new_group = predicted
        .smooth_with(|_elem_idx, _cat_idx, input, mut output| {
            output.assign(&input);
            Ok(())
        })
        .expect("identity succeeds");

    let after: Vec<ndarray::Array<f64, ndarray::IxDyn>> = new_group
        .elements()
        .iter()
        .map(|e| {
            let col = e.y_proba();
            col.to_array().into_owned()
        })
        .collect();
    assert_eq!(after.len(), original.len());
    for (a, b) in after.iter().zip(original.iter()) {
        assert_eq!(a, b);
    }
}

/// Closure-mid-error: container stays immutable when the closure fails partway through.
#[test]
fn smooth_with_container_mid_error_preserves_original() {
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 4)); // 5 samples
    trajs.insert(Id::I64(2), common::make_trajectory(0, 9)); // 10 samples
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let n = group.num_samples();
    let y_proba = Array2::from_shape_fn((n, 3), |(i, j)| ((i * 3 + j) as f64) / (n * 3) as f64);
    let predicted = group
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    // Snapshot original y_proba.
    let original: Vec<ndarray::Array<f64, ndarray::IxDyn>> = predicted
        .elements()
        .iter()
        .map(|e| {
            let col = e.y_proba();
            col.to_array().into_owned()
        })
        .collect();

    // Closure that fails on the second element.
    let mut call_count = 0_usize;
    let result = predicted.smooth_with(|elem_idx, _cat_idx, input, mut output| {
        call_count += 1;
        if elem_idx == 1 {
            return Err(containers::Error::NotFitted);
        }
        output.assign(&input);
        Ok(())
    });

    assert!(result.is_err());
    assert!(call_count > 0);

    // Original container is unchanged (immutability contract).
    let after: Vec<ndarray::Array<f64, ndarray::IxDyn>> = predicted
        .elements()
        .iter()
        .map(|e| {
            let col = e.y_proba();
            col.to_array().into_owned()
        })
        .collect();
    assert_eq!(after.len(), original.len());
    for (a, b) in after.iter().zip(original.iter()) {
        assert_eq!(a, b);
    }
}

/// elem_idx iteration order: elements are visited in order 0, 1, 2, ...
#[test]
fn smooth_with_container_elem_idx_order() {
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 4)); // 5 samples
    trajs.insert(Id::I64(2), common::make_trajectory(0, 9)); // 10 samples
    trajs.insert(Id::I64(3), common::make_trajectory(0, 2)); // 3 samples
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let n = group.num_samples();
    let y_proba = Array2::<f64>::ones((n, 3)) / 3.0;
    let predicted = group
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();

    let mut seen_elem_indices = Vec::new();
    let _result = predicted
        .smooth_with(|elem_idx, cat_idx, input, mut output| {
            if cat_idx == 0 {
                // Record only once per element (first category).
                seen_elem_indices.push(elem_idx);
            }
            output.assign(&input);
            Ok(())
        })
        .unwrap();

    assert_eq!(seen_elem_indices, vec![0, 1, 2]);
}

/// No two *foreground* intervals of one actor share a timestamp.
///
/// The background filter is load-bearing, not a convenience. Rebuilding a
/// container densifies each element over its whole timeline, so `predictions()`
/// carries a background interval for every uncovered stretch of every dyad. An
/// actor appears in one dyad per recipient, so its background intervals on two
/// channels necessarily overlap and always will. The invariant the resolution
/// establishes is about the foreground.
fn assert_no_actor_overlaps(predictions: &containers::Observations, background_code: u8) {
    let table = predictions.table();
    let codes = predictions.category_codes();
    let actors = table.column_values(&TypedKey::<I64>::new("actor")).unwrap();
    let starts = table.start();
    let stops = table.stop();
    let foreground: Vec<usize> = (0..table.len())
        .filter(|&i| codes[i] != background_code)
        .collect();
    for (position, &i) in foreground.iter().enumerate() {
        for &j in &foreground[position + 1..] {
            if actors[i] != actors[j] {
                continue;
            }
            assert!(
                stops[i] < starts[j] || stops[j] < starts[i],
                "actor {} has overlapping foreground intervals [{}, {}] and [{}, {}]",
                actors[i],
                starts[i],
                stops[i],
                starts[j],
                stops[j]
            );
        }
    }
}

/// The background code of a container's prediction categories.
fn background_code_of<C: HasPredictions>(container: &C) -> u8 {
    container
        .prediction_category_config()
        .background_code()
        .expect("CategoryConfig::new guarantees background")
}

/// Timestamps whose resolved prediction is not the background category.
fn foreground_timestamps<C: HasPredictions>(container: &C) -> usize {
    let y_pred = container.y_pred().expect("discretized");
    let background = background_code_of(container);
    (0..y_pred.len())
        .filter(|&i| y_pred.code(i).expect("in bounds") != background)
        .count()
}

#[test]
fn no_foreground_overlaps_remain_for_any_actor() {
    // Three actors, six dyads, 40 timestamps each, over a deterministic
    // pseudorandom probability field so the fixture is reproducible without a
    // random-number dependency. The shared fixture's cyclic field is too
    // regular to exercise the bout phase broadly, so this one builds its
    // own probabilities on top of the same group.
    let annotated = common::annotated_three_actor_dyad_group(39);

    let n = annotated.num_samples();
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let y_proba = Array2::from_shape_fn((n, 3), |_| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f64) / ((1u64 << 24) as f64)
    });
    let discretized = annotated
        .with_predictions(y_proba.into_shared(), common::sample_category_config())
        .unwrap()
        .discretize(None)
        .unwrap();

    for gap in [None, Some(0), Some(2)] {
        for drop_partial in [false, true] {
            for priority in [
                PredictionPriority::MeanProbability,
                PredictionPriority::MaxProbability,
                PredictionPriority::Duration,
            ] {
                let resolved = discretized
                    .resolve_overlapping_predictions(priority, gap, drop_partial)
                    .unwrap();
                assert_no_actor_overlaps(
                    resolved.predictions().unwrap(),
                    background_code_of(&resolved),
                );
            }
        }
    }
}
