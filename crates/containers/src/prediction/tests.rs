use crate::category_config::CategoryConfig;
use crate::element::HasMetadata;
use crate::error::Error;
use crate::prediction::discretize::{argmax_first_wins, discretize_into, encode_thresholds};
use crate::prediction::postprocessing::smooth_into;
use crate::prediction::postprocessing::upsert_column;
use crate::prediction::{HasPredictions, Predicted};
use columnar_store::{
    CategoricalDtype, ColumnBuffer, ColumnShape, ColumnWriter, DType, DiscreteDType, F64,
};
use ndarray::{Array2, IxDyn};
use postural_features::window::Aggregation;
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn has_predictions_accessors() {
    use crate::element::{Individual, make_trajectory};
    use ndarray::Array2;

    let traj = make_trajectory(0, 4); // 5 samples
    let ind = Individual::new(traj);
    let cat_config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let y_proba = Array2::from_shape_vec(
        (5, 2),
        vec![0.8, 0.2, 0.3, 0.7, 0.6, 0.4, 0.1, 0.9, 0.5, 0.5],
    )
    .unwrap();
    let predicted = ind
        .with_predictions(y_proba.into_shared(), cat_config.clone())
        .unwrap();

    let proba = predicted.y_proba();
    assert_eq!(proba.shape(), &[5, 2]);

    assert!(predicted.y_pred().is_none());

    assert!(Arc::ptr_eq(
        predicted.prediction_category_config(),
        &cat_config
    ));
}

#[test]
fn predicted_individual_from_raw() {
    use crate::annotation::Raw;
    use crate::element::{Individual, make_trajectory};
    use ndarray::Array2;

    let traj = make_trajectory(0, 4); // 5 samples
    let ind = Individual::new(traj);
    let cat_config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let y_proba = Array2::from_shape_vec(
        (5, 2),
        vec![0.8, 0.2, 0.3, 0.7, 0.6, 0.4, 0.1, 0.9, 0.5, 0.5],
    )
    .unwrap();
    let predicted: Individual<Raw, Predicted> = ind
        .with_predictions(y_proba.into_shared(), cat_config)
        .unwrap();

    assert_eq!(predicted.num_samples(), 5);
}

#[test]
fn predicted_individual_wrong_shape_errors() {
    use crate::element::{Individual, make_trajectory};

    let traj = make_trajectory(0, 4);
    let ind = Individual::new(traj);
    let cat_config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let y_proba = Array2::from_shape_vec((3, 2), vec![0.8, 0.2, 0.3, 0.7, 0.6, 0.4]).unwrap(); // 3 samples, need 5
    assert!(
        ind.with_predictions(y_proba.into_shared(), cat_config)
            .is_err()
    );
}

#[test]
fn upsert_column_y_proba_from_empty() {
    let cat_config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let schema = Arc::new(columnar_store::Schema::new());
    let existing_store = columnar_store::DataStore::new(schema);

    let n_categories = cat_config.dtype().len();
    let proba_buf = ColumnBuffer::from_vec(vec![0.8, 0.2, 0.3, 0.7, 0.6, 0.4]);
    let col = proba_buf.into_column(IxDyn(&[3, n_categories])).unwrap();
    let store = upsert_column(
        &existing_store,
        "y_proba",
        col,
        DType::F64,
        ColumnShape::Fixed(vec![n_categories]),
    )
    .unwrap();
    assert_eq!(store.len(), 3);
}

#[test]
fn upsert_column_y_pred_first_time() {
    let cat_config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let schema = Arc::new(columnar_store::Schema::new());
    let existing_store = columnar_store::DataStore::new(schema);

    let n_categories = cat_config.dtype().len();
    let proba_buf = ColumnBuffer::from_vec(vec![0.8, 0.2, 0.3, 0.7]);
    let col = proba_buf.into_column(IxDyn(&[2, n_categories])).unwrap();
    let store = upsert_column(
        &existing_store,
        "y_proba",
        col,
        DType::F64,
        ColumnShape::Fixed(vec![n_categories]),
    )
    .unwrap();

    let cat_dtype = Arc::clone(cat_config.dtype());
    let mut pred_buf = ColumnBuffer::<u8>::new(&[2], None).unwrap();
    pred_buf.push(0).unwrap();
    pred_buf.push(1).unwrap();
    let col = pred_buf
        .into_categorical_column(IxDyn(&[2]), cat_dtype.clone())
        .unwrap();
    let store = upsert_column(
        &store,
        "y_pred",
        col,
        DType::Categorical(cat_dtype),
        ColumnShape::Scalar,
    )
    .unwrap();
    assert_eq!(store.len(), 2);
}

#[test]
fn predicted_group_accessors() {
    use crate::element::{Individual, make_trajectory};
    use crate::group::Group;
    use columnar_store::DiscreteScalar;
    use ndarray::Array2;

    let mut trajs = BTreeMap::new();
    trajs.insert(DiscreteScalar::I64(1), make_trajectory(0, 4));
    trajs.insert(DiscreteScalar::I64(2), make_trajectory(0, 4));
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let cat_config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let y_proba = Array2::from_elem((10, 2), 0.5);
    let predicted = group
        .with_predictions(y_proba.into_shared(), cat_config)
        .unwrap();

    assert_eq!(predicted.y_proba().shape(), &[10, 2]);

    assert!(predicted.y_pred().is_none());
}

#[test]
fn predicted_group_individual() {
    use crate::element::{HasMetadata, Individual, make_trajectory};
    use crate::group::Group;
    use columnar_store::DiscreteScalar;
    use ndarray::Array2;
    use std::collections::BTreeMap;

    let mut trajs = BTreeMap::new();
    trajs.insert(DiscreteScalar::I64(1), make_trajectory(0, 9)); // 10 samples
    trajs.insert(DiscreteScalar::I64(2), make_trajectory(0, 4)); // 5 samples
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();
    assert_eq!(group.num_samples(), 15);

    let cat_config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());

    let mut proba_data = Vec::new();
    for _ in 0..15 {
        proba_data.push(0.7);
        proba_data.push(0.3);
    }
    let y_proba = Array2::from_shape_vec((15, 2), proba_data).unwrap();

    let predicted = group
        .with_predictions(y_proba.into_shared(), cat_config.clone())
        .unwrap();
    assert_eq!(predicted.num_samples(), 15);

    let elem1 = predicted.get(&DiscreteScalar::I64(1)).unwrap();
    assert_eq!(elem1.num_samples(), 10);

    let elem2 = predicted.get(&DiscreteScalar::I64(2)).unwrap();
    assert_eq!(elem2.num_samples(), 5);
}

#[test]
fn upsert_column_y_pred_rediscretize() {
    let cat_config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let schema = Arc::new(columnar_store::Schema::new());
    let existing_store = columnar_store::DataStore::new(schema);

    let n_categories = cat_config.dtype().len();
    let proba_buf = ColumnBuffer::from_vec(vec![0.8, 0.2, 0.3, 0.7]);
    let col = proba_buf.into_column(IxDyn(&[2, n_categories])).unwrap();
    let store = upsert_column(
        &existing_store,
        "y_proba",
        col,
        DType::F64,
        ColumnShape::Fixed(vec![n_categories]),
    )
    .unwrap();

    let cat_dtype = Arc::clone(cat_config.dtype());
    let mut pred_buf1 = ColumnBuffer::<u8>::new(&[2], None).unwrap();
    pred_buf1.push(0).unwrap();
    pred_buf1.push(1).unwrap();
    let col = pred_buf1
        .into_categorical_column(IxDyn(&[2]), cat_dtype.clone())
        .unwrap();
    let store = upsert_column(
        &store,
        "y_pred",
        col,
        DType::Categorical(cat_dtype.clone()),
        ColumnShape::Scalar,
    )
    .unwrap();

    let mut pred_buf2 = ColumnBuffer::<u8>::new(&[2], None).unwrap();
    pred_buf2.push(1).unwrap();
    pred_buf2.push(0).unwrap();
    let col = pred_buf2
        .into_categorical_column(IxDyn(&[2]), cat_dtype.clone())
        .unwrap();
    let store = upsert_column(
        &store,
        "y_pred",
        col,
        DType::Categorical(cat_dtype),
        ColumnShape::Scalar,
    )
    .unwrap();
    assert_eq!(store.len(), 2);
}

#[test]
fn predicted_dataset_individual() {
    use crate::dataset::Dataset;
    use crate::element::{HasMetadata, Individual, make_trajectory};
    use columnar_store::DiscreteScalar;
    use ndarray::Array2;
    use std::collections::BTreeMap;

    // 2 groups: group 100 has 2 individuals (10+5=15), group 200 has 1 individual (5)
    // Total: 20 samples
    let mut trajs = BTreeMap::new();
    let mut group100 = BTreeMap::new();
    group100.insert(DiscreteScalar::I64(1), make_trajectory(0, 9)); // 10
    group100.insert(DiscreteScalar::I64(2), make_trajectory(0, 4)); // 5
    let mut group200 = BTreeMap::new();
    group200.insert(DiscreteScalar::I64(3), make_trajectory(0, 4)); // 5
    trajs.insert(DiscreteScalar::I64(100), group100);
    trajs.insert(DiscreteScalar::I64(200), group200);
    let dataset =
        Dataset::<Individual>::from_trajectories(trajs, DiscreteDType::I64, DiscreteDType::I64)
            .unwrap();
    assert_eq!(dataset.num_samples(), 20);

    let cat_config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let y_proba = Array2::from_elem((20, 2), 0.5);
    let predicted = dataset
        .with_predictions(y_proba.into_shared(), cat_config)
        .unwrap();

    assert_eq!(predicted.num_samples(), 20);

    let g100 = predicted.get(&DiscreteScalar::I64(100)).unwrap();
    assert_eq!(g100.num_samples(), 15);

    let g200 = predicted.get(&DiscreteScalar::I64(200)).unwrap();
    assert_eq!(g200.num_samples(), 5);

    let elem1 = g100.get(&DiscreteScalar::I64(1)).unwrap();
    assert_eq!(elem1.num_samples(), 10);
}

#[test]
fn smooth_into_mean_smooths_correctly() {
    use ndarray::{Array2, ArrayViewMut2};
    use postural_features::window::{Aggregation, WindowAggregator};

    // 5 samples, 2 categories. Step function in category 0.
    let data = Array2::from_shape_vec(
        (5, 2),
        vec![0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    )
    .unwrap();

    let aggregator = WindowAggregator::new(3, vec![Aggregation::Mean], None).unwrap();
    let mut output_data = vec![0.0f64; 10];
    let mut output = ArrayViewMut2::from_shape((5, 2), &mut output_data).unwrap();
    smooth_into(&data.view(), &aggregator, &mut output).unwrap();

    // At index 2 (center of step), window [0.0, 1.0, 1.0] for cat 0 → mean ≈ 0.667
    let smoothed_cat0_idx2 = output_data[2 * 2]; // row 2, col 0
    assert!((smoothed_cat0_idx2 - 2.0 / 3.0).abs() < 1e-10);
}

fn discretize_collect(
    y_proba: &Array2<f64>,
    background_code: u8,
    thresholds: Option<&BTreeMap<u8, f64>>,
) -> Vec<u8> {
    let n_samples = y_proba.nrows();
    let mut buf = ColumnBuffer::<u8>::new(&[n_samples], None).unwrap();
    discretize_into(y_proba.view(), background_code, thresholds, &mut buf).unwrap();
    let cat_dtype = Arc::new(
        CategoricalDtype::new((0..y_proba.ncols()).map(|i| i.to_string()).collect()).unwrap(),
    );
    let col = buf
        .into_categorical_column(IxDyn(&[n_samples]), cat_dtype)
        .unwrap();
    let view = col.as_u8_view().unwrap();
    view.as_slice().unwrap().to_vec()
}

#[test]
fn argmax_first_wins_basic() {
    assert_eq!(argmax_first_wins(&[0.1, 0.7, 0.2]), 1);
    assert_eq!(argmax_first_wins(&[0.8, 0.1, 0.1]), 0);
    assert_eq!(argmax_first_wins(&[0.1, 0.2, 0.7]), 2);
}

#[test]
fn argmax_first_wins_tie() {
    assert_eq!(argmax_first_wins(&[0.5, 0.5]), 0);
    assert_eq!(argmax_first_wins(&[0.3, 0.5, 0.5]), 1);
}

#[test]
fn discretize_argmax() {
    let y_proba =
        Array2::from_shape_vec((3, 3), vec![0.1, 0.7, 0.2, 0.8, 0.1, 0.1, 0.1, 0.2, 0.7]).unwrap();
    let codes = discretize_collect(&y_proba, 1, None);
    assert_eq!(codes, vec![1u8, 0, 2]);
}

#[test]
fn discretize_single_category() {
    let y_proba = Array2::from_shape_vec((3, 1), vec![1.0, 1.0, 1.0]).unwrap();
    let codes = discretize_collect(&y_proba, 0, None);
    assert_eq!(codes, vec![0u8, 0, 0]);
}

#[test]
fn discretize_tie_goes_to_first() {
    let y_proba = Array2::from_shape_vec((2, 2), vec![0.5, 0.5, 0.5, 0.5]).unwrap();
    let codes = discretize_collect(&y_proba, 1, None);
    assert_eq!(codes, vec![0u8, 0]);
}

#[test]
fn discretize_with_thresholds() {
    let thresholds = BTreeMap::from([(0u8, 0.6)]);
    let y_proba = Array2::from_shape_vec((3, 2), vec![0.8, 0.2, 0.5, 0.5, 0.7, 0.3]).unwrap();
    let codes = discretize_collect(&y_proba, 1, Some(&thresholds));
    assert_eq!(codes, vec![0u8, 1, 0]);
}

#[test]
fn discretize_all_below_threshold_falls_back_to_background() {
    let thresholds = BTreeMap::from([(0u8, 0.9), (1u8, 0.9)]);
    let y_proba = Array2::from_shape_vec((1, 2), vec![0.3, 0.3]).unwrap();
    let codes = discretize_collect(&y_proba, 1, Some(&thresholds));
    assert_eq!(codes, vec![1u8]);
}

#[test]
fn discretize_threshold_is_inclusive() {
    let thresholds = BTreeMap::from([(0u8, 0.5)]);
    // Row 0: cat0 prob == threshold -> kept -> wins argmax -> code 0.
    // Row 1: cat0 prob < threshold  -> dropped -> background -> code 1.
    let y_proba = Array2::from_shape_vec((2, 2), vec![0.5, 0.4, 0.49, 0.4]).unwrap();
    let codes = discretize_collect(&y_proba, 1, Some(&thresholds));
    assert_eq!(codes, vec![0u8, 1]);
}

#[test]
fn discretize_all_at_threshold_keeps_first() {
    let thresholds = BTreeMap::from([(0u8, 0.5), (1u8, 0.5)]);
    // Both categories exactly at their thresholds -> both kept -> first-wins argmax.
    let y_proba = Array2::from_shape_vec((1, 2), vec![0.5, 0.5]).unwrap();
    let codes = discretize_collect(&y_proba, 1, Some(&thresholds));
    assert_eq!(codes, vec![0u8]);
}

/// Two foreground categories over one background, for the threshold-encoding
/// tests below.
fn threshold_config() -> CategoryConfig {
    CategoryConfig::new(
        vec!["alpha".into(), "beta".into(), "background".into()],
        "background",
    )
    .expect("valid config")
}

#[test]
fn encode_thresholds_accepts_an_ordinary_threshold() {
    let config = threshold_config();
    let thresholds = BTreeMap::from([("alpha".to_string(), 0.6)]);
    let coded = encode_thresholds(Some(&thresholds), &config)
        .expect("a threshold inside [0, 1] is accepted")
        .expect("a threshold map in produces a threshold map out");
    assert_eq!(coded, BTreeMap::from([(0u8, 0.6)]));
}

#[test]
fn encode_thresholds_rejects_a_non_finite_threshold() {
    let config = threshold_config();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let thresholds = BTreeMap::from([("alpha".to_string(), 0.5), ("beta".to_string(), value)]);
        let err = encode_thresholds(Some(&thresholds), &config)
            .expect_err("a non-finite threshold is rejected");
        match &err {
            Error::NonFiniteThreshold { label, value: got } => {
                assert_eq!(label, "beta");
                assert_eq!(got.to_bits(), value.to_bits());
            }
            other => panic!("expected NonFiniteThreshold, got {other:?}"),
        }
        // The offending entry has to be identifiable inside a large map.
        let message = err.to_string();
        assert!(message.contains("beta"), "{message}");
        assert!(!message.contains("alpha"), "{message}");
    }
}

#[test]
fn encode_thresholds_accepts_a_finite_threshold_outside_the_unit_interval() {
    let config = threshold_config();
    let thresholds = BTreeMap::from([("alpha".to_string(), 1.5), ("beta".to_string(), -0.5)]);
    let coded = encode_thresholds(Some(&thresholds), &config)
        .expect("a finite threshold outside [0, 1] is accepted")
        .expect("a threshold map in produces a threshold map out");
    assert_eq!(coded, BTreeMap::from([(0u8, 1.5), (1u8, -0.5)]));
}

#[test]
fn discretize_threshold_above_one_masks_the_category_on_every_timestamp() {
    // No probability reaches 1.5, so category 0 is masked on every timestamp
    // and the argmax falls to whatever survives.
    let thresholds = BTreeMap::from([(0u8, 1.5)]);
    let y_proba = Array2::from_shape_vec((2, 3), vec![0.9, 0.05, 0.05, 0.6, 0.3, 0.1]).unwrap();
    let codes = discretize_collect(&y_proba, 2, Some(&thresholds));
    assert_eq!(codes, vec![1u8, 1]);
}

#[test]
fn discretize_threshold_at_or_below_zero_never_masks_the_category() {
    // Every probability is at or above -0.5 and 0.0, so both categories
    // survive and the result matches a plain argmax.
    let y_proba = Array2::from_shape_vec((2, 3), vec![0.0, 0.9, 0.1, 0.7, 0.2, 0.1]).unwrap();
    let unmasked = discretize_collect(&y_proba, 2, None);
    for threshold in [-0.5, 0.0] {
        let thresholds = BTreeMap::from([(0u8, threshold), (1u8, threshold)]);
        let codes = discretize_collect(&y_proba, 2, Some(&thresholds));
        assert_eq!(codes, unmasked, "threshold {threshold}");
    }
}

#[test]
fn smooth_individual_mean_drops_y_pred() {
    use crate::element::{Individual, make_trajectory};

    let traj = make_trajectory(0, 9); // 10 samples
    let ind = Individual::new(traj);
    let cat_config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let y_proba = ndarray::Array2::from_shape_fn((10, 2), |(_, j)| if j == 0 { 0.8 } else { 0.2 });
    let predicted = ind
        .with_predictions(y_proba.into_shared(), cat_config)
        .unwrap();

    let discretized = predicted.discretize(None).unwrap();
    assert!(discretized.y_pred().is_some());

    let smoothed = discretized.smooth(3, Aggregation::Mean).unwrap();
    assert!(smoothed.y_pred().is_none());
    assert_eq!(smoothed.y_proba().shape(), vec![10, 2]);
}

#[test]
fn smooth_individual_median() {
    use crate::element::{Individual, make_trajectory};

    let traj = make_trajectory(0, 9);
    let ind = Individual::new(traj);
    let cat_config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let y_proba = ndarray::Array2::from_shape_fn((10, 2), |(_, j)| if j == 0 { 0.8 } else { 0.2 });
    let predicted = ind
        .with_predictions(y_proba.into_shared(), cat_config)
        .unwrap();

    let smoothed = predicted.smooth(3, Aggregation::Quantile(0.5)).unwrap();
    assert_eq!(smoothed.y_proba().shape(), vec![10, 2]);
    assert!(smoothed.y_pred().is_none());
}

#[test]
fn aggregate_segment_probabilities_single_segment_per_row() {
    use crate::sample_description::{IntervalInfo, SampleDescription};
    use crate::segments::{RowSegments, aggregate_segment_probabilities};
    use columnar_store::{ColumnShape, DataStore, Schema, TypedKey};

    // 6 samples, 3 categories. Two rows: samples [0, 3) code=1, [3, 6) code=2.
    //   row 0 probabilities of code 1: 0.7, 0.5, 0.8
    //   row 1 probabilities of code 2: 0.8, 0.6, 1.0
    let data = vec![
        0.1, 0.7, 0.2, 0.2, 0.5, 0.3, 0.1, 0.8, 0.1, 0.1, 0.1, 0.8, 0.2, 0.2, 0.6, 0.0, 0.0, 1.0,
    ];
    let col = ColumnBuffer::from_vec(data)
        .into_column(IxDyn(&[6, 3]))
        .unwrap();
    let schema = Arc::new(
        Schema::new()
            .column("y_proba", DType::F64, ColumnShape::Fixed(vec![3]))
            .unwrap(),
    );
    let store = Arc::new(DataStore::new(schema).with_column("y_proba", col).unwrap());
    let view = columnar_store::CollectionView::new(store);
    let y_proba = view.column(&TypedKey::<F64>::new("y_proba")).unwrap();

    let description = SampleDescription::new(vec![
        IntervalInfo {
            global_start: 0,
            len: 3,
            category_code: Some(1),
        },
        IntervalInfo {
            global_start: 3,
            len: 3,
            category_code: Some(2),
        },
    ]);
    let segments = RowSegments::one_per_row(&description, &[0, 3], &[2, 5]);

    let (means, maxes) = aggregate_segment_probabilities(&y_proba, &segments).unwrap();

    assert_eq!(means.len(), 2);
    assert_eq!(maxes.len(), 2);
    assert!((means[0] - 2.0 / 3.0).abs() < 1e-10);
    assert!((maxes[0] - 0.8).abs() < 1e-10);
    assert!((means[1] - 2.4 / 3.0).abs() < 1e-10);
    assert!((maxes[1] - 1.0).abs() < 1e-10);
}

#[test]
fn aggregate_segment_probabilities_weights_by_segment_length() {
    use crate::segments::{RowSegments, Segment, aggregate_segment_probabilities};
    use columnar_store::{ColumnShape, DataStore, Schema, TypedKey};

    // 5 samples, 1 category. Sample 0 carries 1.0; samples 1 to 4 carry 0.5.
    let data = vec![1.0, 0.5, 0.5, 0.5, 0.5];
    let col = ColumnBuffer::from_vec(data)
        .into_column(IxDyn(&[5, 1]))
        .unwrap();
    let schema = Arc::new(
        Schema::new()
            .column("y_proba", DType::F64, ColumnShape::Fixed(vec![1]))
            .unwrap(),
    );
    let store = Arc::new(DataStore::new(schema).with_column("y_proba", col).unwrap());
    let view = columnar_store::CollectionView::new(store);
    let y_proba = view.column(&TypedKey::<F64>::new("y_proba")).unwrap();

    // One row over two segments of different lengths: 1 sample at 1.0, 4 at 0.5.
    let segments = RowSegments::from_rows(vec![vec![
        Segment {
            start: 0,
            stop: 0,
            sample_start: 0,
            num_samples: 1,
            category_code: 0,
        },
        Segment {
            start: 2,
            stop: 5,
            sample_start: 1,
            num_samples: 4,
            category_code: 0,
        },
    ]]);

    let (means, maxes) = aggregate_segment_probabilities(&y_proba, &segments).unwrap();

    // Weighted by covered samples: (1.0 + 4 * 0.5) / 5 = 0.6.
    // The mean of the two per-segment means would be (1.0 + 0.5) / 2 = 0.75.
    assert!((means[0] - 0.6).abs() < 1e-10);
    assert!((maxes[0] - 1.0).abs() < 1e-10);
}

/// A three-row interval table, its one-segment-per-row map, and a probability
/// view whose rows the segments index.
///
/// Nine samples, one category. The rows cover samples [0, 2), [2, 5) and
/// [5, 9). The first two carry 0.8 and 0.6 at every one of their samples, so
/// each of them has that probability as both its mean and its max. The third
/// carries 0.5, 0.75, 1.0 and 0.75, so its mean of 0.75 and its max of 1.0
/// differ and a rule reading one cannot pass for a rule reading the other.
fn priority_fixture() -> (
    tabular_intervals::IntervalTable<tabular_intervals::Integer>,
    crate::segments::RowSegments,
    columnar_store::CollectionView,
) {
    use crate::segments::{RowSegments, Segment};
    use columnar_store::{CollectionView, DataStore, Schema};
    use tabular_intervals::{Integer, IntervalTable};

    let data: Vec<f64> = vec![0.8, 0.8, 0.6, 0.6, 0.6, 0.5, 0.75, 1.0, 0.75];
    let col = ColumnBuffer::from_vec(data)
        .into_column(IxDyn(&[9, 1]))
        .unwrap();
    let schema = Arc::new(
        Schema::new()
            .column("y_proba", DType::F64, ColumnShape::Fixed(vec![1]))
            .unwrap(),
    );
    let store = Arc::new(DataStore::new(schema).with_column("y_proba", col).unwrap());

    let table = IntervalTable::<Integer>::new(vec![0, 10, 20], vec![1, 12, 23]).unwrap();
    let segments = RowSegments::from_rows(vec![
        vec![Segment {
            start: 0,
            stop: 1,
            sample_start: 0,
            num_samples: 2,
            category_code: 0,
        }],
        vec![Segment {
            start: 10,
            stop: 12,
            sample_start: 2,
            num_samples: 3,
            category_code: 0,
        }],
        vec![Segment {
            start: 20,
            stop: 23,
            sample_start: 5,
            num_samples: 4,
            category_code: 0,
        }],
    ]);
    (table, segments, CollectionView::new(store))
}

/// Attach the `mean_probability` and `max_probability` columns every prediction
/// table carries, at the values given.
fn with_probability_columns(
    table: tabular_intervals::IntervalTable<tabular_intervals::Integer>,
    means: Vec<f64>,
    maxes: Vec<f64>,
) -> tabular_intervals::IntervalTable<tabular_intervals::Integer> {
    let n = table.len();
    table
        .with_column(
            "mean_probability",
            ColumnBuffer::from_vec(means)
                .into_column(IxDyn(&[n]))
                .unwrap(),
        )
        .unwrap()
        .with_column(
            "max_probability",
            ColumnBuffer::from_vec(maxes)
                .into_column(IxDyn(&[n]))
                .unwrap(),
        )
        .unwrap()
}

fn priority_values(
    table: &tabular_intervals::IntervalTable<tabular_intervals::Integer>,
) -> Vec<f64> {
    table
        .column_values(&columnar_store::TypedKey::<F64>::new("_priority"))
        .unwrap()
}

#[test]
fn materialize_priority_custom_happy_path() {
    use crate::prediction::{
        PredictionPriority, PriorityInput, PriorityLevel, PriorityScorer, materialize_priority,
    };
    use columnar_store::TypedKey;

    let (table, segments, view) = priority_fixture();
    let y_proba = view.column(&TypedKey::<F64>::new("y_proba")).unwrap();

    let scorer: PriorityScorer = Box::new(|input: &PriorityInput<'_, '_>| {
        assert_eq!(input.level, PriorityLevel::Interval);
        assert_eq!(input.segments.num_rows(), input.table.len());
        Ok(vec![1.0; input.table.len()])
    });
    let (result, key) = materialize_priority(
        table,
        &PredictionPriority::Custom(scorer),
        &y_proba,
        &segments,
        PriorityLevel::Interval,
    )
    .unwrap();

    assert_eq!(key.as_str(), "_priority");
    assert_eq!(priority_values(&result), vec![1.0, 1.0, 1.0]);
}

#[test]
fn materialize_priority_custom_wrong_length() {
    use crate::prediction::{
        PredictionPriority, PriorityInput, PriorityLevel, PriorityScorer, materialize_priority,
    };
    use columnar_store::TypedKey;

    let (table, segments, view) = priority_fixture();
    let y_proba = view.column(&TypedKey::<F64>::new("y_proba")).unwrap();

    let scorer: PriorityScorer = Box::new(|_input: &PriorityInput<'_, '_>| Ok(vec![1.0, 2.0]));
    let err = materialize_priority(
        table,
        &PredictionPriority::Custom(scorer),
        &y_proba,
        &segments,
        PriorityLevel::Interval,
    )
    .unwrap_err();

    assert!(
        matches!(err, crate::error::Error::PriorityCount { rows: 3, got: 2 }),
        "expected a length mismatch naming both counts, got: {err:?}"
    );
}

#[test]
fn materialize_priority_propagates_a_failing_scorer() {
    use crate::prediction::{
        PredictionPriority, PriorityInput, PriorityLevel, PriorityScorer, materialize_priority,
    };
    use columnar_store::TypedKey;

    let (table, segments, view) = priority_fixture();
    let y_proba = view.column(&TypedKey::<F64>::new("y_proba")).unwrap();

    let scorer: PriorityScorer = Box::new(|_input: &PriorityInput<'_, '_>| {
        Err(crate::error::Error::LengthMismatch {
            expected: 7,
            got: 0,
        })
    });
    let err = materialize_priority(
        table,
        &PredictionPriority::Custom(scorer),
        &y_proba,
        &segments,
        PriorityLevel::Interval,
    )
    .unwrap_err();

    assert!(
        matches!(
            err,
            crate::error::Error::LengthMismatch {
                expected: 7,
                got: 0
            }
        ),
        "the scorer's own error must reach the caller, got: {err:?}"
    );
}

#[test]
fn materialize_priority_never_calls_the_scorer_on_an_empty_table() {
    use crate::prediction::{
        PredictionPriority, PriorityInput, PriorityLevel, PriorityScorer, materialize_priority,
    };
    use crate::segments::RowSegments;
    use columnar_store::TypedKey;
    use tabular_intervals::{Integer, IntervalTable};

    let (_table, _segments, view) = priority_fixture();
    let y_proba = view.column(&TypedKey::<F64>::new("y_proba")).unwrap();

    let empty_table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    let empty_segments = RowSegments::from_rows(vec![]);
    let scorer: PriorityScorer = Box::new(|_input: &PriorityInput<'_, '_>| {
        panic!("the scorer must not be invoked for a zero-row table")
    });

    let (result, key) = materialize_priority(
        empty_table,
        &PredictionPriority::Custom(scorer),
        &y_proba,
        &empty_segments,
        PriorityLevel::Bout,
    )
    .unwrap();

    assert_eq!(key.as_str(), "_priority");
    assert!(priority_values(&result).is_empty());
}

#[test]
fn materialize_priority_writes_a_priority_column_for_every_variant() {
    use crate::prediction::{PredictionPriority, PriorityLevel, materialize_priority};
    use columnar_store::TypedKey;

    let scored = |priority: &PredictionPriority| {
        let (table, segments, view) = priority_fixture();
        let y_proba = view.column(&TypedKey::<F64>::new("y_proba")).unwrap();
        let (means, maxes) =
            crate::segments::aggregate_segment_probabilities(&y_proba, &segments).unwrap();
        let (result, key) = materialize_priority(
            with_probability_columns(table, means, maxes),
            priority,
            &y_proba,
            &segments,
            PriorityLevel::Interval,
        )
        .unwrap();
        assert_eq!(key.as_str(), "_priority");
        priority_values(&result)
    };

    // The third row's samples vary, so it separates the two probability rules:
    // its timestamp-weighted mean is (0.5 + 0.75 + 1.0 + 0.75) / 4 and its max
    // is 1.0.
    assert_eq!(
        scored(&PredictionPriority::MeanProbability),
        vec![0.8, 0.6, 0.75]
    );
    assert_eq!(
        scored(&PredictionPriority::MaxProbability),
        vec![0.8, 0.6, 1.0]
    );
    // Durations are stop - start + 1: 2, 3 and 4.
    assert_eq!(scored(&PredictionPriority::Duration), vec![2.0, 3.0, 4.0]);
}

#[test]
fn materialize_priority_scores_intervals_from_their_stored_aggregates() {
    use crate::prediction::{PredictionPriority, PriorityLevel, materialize_priority};
    use columnar_store::TypedKey;

    // No samples of these segments give the stored values.
    let scored = |priority: &PredictionPriority| {
        let (table, segments, view) = priority_fixture();
        let y_proba = view.column(&TypedKey::<F64>::new("y_proba")).unwrap();
        let (result, _key) = materialize_priority(
            with_probability_columns(table, vec![0.1, 0.2, 0.3], vec![0.4, 0.5, 0.6]),
            priority,
            &y_proba,
            &segments,
            PriorityLevel::Interval,
        )
        .unwrap();
        priority_values(&result)
    };

    assert_eq!(
        scored(&PredictionPriority::MeanProbability),
        vec![0.1, 0.2, 0.3]
    );
    assert_eq!(
        scored(&PredictionPriority::MaxProbability),
        vec![0.4, 0.5, 0.6]
    );
}

/// Samples per category name, resolved through `config`.
fn totals_by_category(
    description: &crate::sample_description::SampleDescription,
    config: &CategoryConfig,
) -> BTreeMap<String, usize> {
    description
        .samples_per_category()
        .unwrap()
        .into_iter()
        .map(|(code, total)| (config.decode(code).unwrap().to_string(), total))
        .collect()
}

#[test]
fn describe_predictions_counts_the_discretized_labels() {
    use crate::annotation::categorical_column_from_labels;
    use crate::element::{Individual, make_trajectory};
    use crate::sample_description::Describable;
    use tabular_intervals::{Integer, IntervalTable};

    // Five samples. The annotation labels samples 0..=1 "a" and 2..=4 "b",
    // while the probabilities put the argmax on "a" through sample 2, so the
    // two sides split the same timestamps 2/3 against 3/2.
    let config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let observations = IntervalTable::<Integer>::new(vec![0, 2], vec![1, 4])
        .unwrap()
        .with_column(
            "category",
            categorical_column_from_labels(config.dtype(), &["a", "b"]),
        )
        .unwrap();
    let annotated = Individual::new(make_trajectory(0, 4))
        .with_annotations(&observations, Arc::clone(&config))
        .unwrap();
    let y_proba = Array2::from_shape_vec(
        (5, 2),
        vec![0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.1, 0.9, 0.1, 0.9],
    )
    .unwrap();
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), Arc::clone(&config))
        .unwrap()
        .discretize(None)
        .unwrap();

    assert_eq!(
        totals_by_category(&predicted.describe(), &config),
        BTreeMap::from([("a".to_string(), 2), ("b".to_string(), 3)])
    );
    assert_eq!(
        totals_by_category(&predicted.describe_predictions().unwrap(), &config),
        BTreeMap::from([("a".to_string(), 3), ("b".to_string(), 2)])
    );
}

#[test]
fn describe_predictions_breaks_intervals_at_element_boundaries() {
    use crate::element::{Individual, make_trajectory};
    use crate::group::Group;
    use columnar_store::DiscreteScalar;

    // Two individuals of 5 and 3 samples, every timestamp predicted "a". The
    // element boundary splits the single run into one interval per element, and
    // the per-category total covers all 8 timestamps either way.
    let mut trajectories = BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), make_trajectory(0, 4));
    trajectories.insert(DiscreteScalar::I64(2), make_trajectory(0, 2));
    let group = Group::<Individual>::from_trajectories(trajectories, DiscreteDType::I64).unwrap();
    let config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let y_proba = Array2::from_shape_vec((8, 2), [0.9, 0.1].repeat(8)).unwrap();
    let predicted = group
        .with_predictions(y_proba.into_shared(), Arc::clone(&config))
        .unwrap()
        .discretize(None)
        .unwrap();

    let description = predicted.describe_predictions().unwrap();
    assert_eq!(description.num_intervals(), 2);
    assert_eq!(description.num_samples(), 8);
    assert_eq!(
        totals_by_category(&description, &config),
        BTreeMap::from([("a".to_string(), 8)])
    );
    assert_eq!(
        description.intervals_per_category().unwrap(),
        BTreeMap::from([(0, 2)])
    );
}

#[test]
fn describe_predictions_errors_before_discretize() {
    use crate::element::{Individual, make_trajectory};

    let config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let y_proba = Array2::from_shape_vec((5, 2), [0.9, 0.1].repeat(5)).unwrap();
    let predicted = Individual::new(make_trajectory(0, 4))
        .with_predictions(y_proba.into_shared(), config)
        .unwrap();

    assert!(matches!(
        predicted.describe_predictions(),
        Err(Error::NotDiscretized)
    ));
}
