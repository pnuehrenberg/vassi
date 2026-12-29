mod common;

use columnar_store::{CollectionView, ColumnShape, DType, DataStore};
use std::sync::Arc;
use trajectory::{Error, Schema, TimestampTransform, TimestampedView};

// --- Tests that construct stores inline ---

#[test]
fn timestamped_view_missing_column_data() {
    // Schema has timestamp key but store has no column data for it
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema"),
    );
    // Only add "x", omit "timestamp" column data
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("x", common::col_f64(&[1.0]))
            .expect("col"),
    );
    let view = CollectionView::new(store);
    let result = TimestampedView::new(view, schema);
    assert!(result.is_err());
}

#[test]
fn timestamped_view_no_timestamp_key() {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("x", common::col_f64(&[1.0]))
            .expect("col"),
    );
    let view = CollectionView::new(store);
    assert!(TimestampedView::new(view, schema).is_err());
}

#[test]
fn map_timestamps_applies_transform() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(&[0.1, 0.3, 0.5, 0.7, 0.9]))
            .expect("col")
            .with_column("x", common::col_f64(&[10.0, 30.0, 50.0, 70.0, 90.0]))
            .expect("col"),
    );

    let view = CollectionView::new(store);
    let tv = TimestampedView::new(view, schema).expect("new");

    // Apply grid transform: (t - 0.1) / 0.2 maps to [0, 1, 2, 3, 4]
    let transform = TimestampTransform::grid(0.1, 0.2);
    let transformed = tv.map_timestamps(transform);

    let ts: Vec<f64> = transformed.timestamps().to_vec();
    for (i, &t) in ts.iter().enumerate() {
        assert!((t - i as f64).abs() < 1e-9);
    }
}

#[test]
fn raw_timestamps_returns_original() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(&[0.1, 0.3, 0.5, 0.7, 0.9]))
            .expect("col")
            .with_column("x", common::col_f64(&[10.0, 30.0, 50.0, 70.0, 90.0]))
            .expect("col"),
    );

    let view = CollectionView::new(store);
    let tv = TimestampedView::new(view, schema).expect("new");

    // Apply transform
    let transform = TimestampTransform::grid(0.1, 0.2);
    let transformed = tv.map_timestamps(transform);

    // timestamps() returns transformed values
    let ts: Vec<f64> = transformed.timestamps().to_vec();
    assert!((ts[0] - 0.0).abs() < 1e-9);

    // raw_timestamps() returns original values
    let raw: Vec<f64> = transformed
        .raw_timestamps()
        .to_vec()
        .expect("scalar column");
    assert!((raw[0] - 0.1).abs() < 1e-9);
}

// --- the scale of a sorted view ---

/// An unsorted view over `timestamps` under a transform with `scale`.
fn scaled_view(timestamps: &[f64], scale: f64) -> TimestampedView {
    let schema = common::simple_schema();
    let store = DataStore::new(schema.store_schema().clone())
        .with_column("timestamp", common::col_f64(timestamps))
        .and_then(|store| store.with_column("x", common::col_f64(timestamps)))
        .expect("store");
    TimestampedView::new(CollectionView::new(Arc::new(store)), schema)
        .expect("view")
        .map_timestamps(TimestampTransform::new(0.0, scale))
}

#[test]
fn sort_refuses_a_scale_that_is_not_positive_and_finite() {
    for scale in common::INVALID_SCALES {
        for timestamps in [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]] {
            let result = scaled_view(&timestamps, scale).sort();
            assert!(
                matches!(result, Err(Error::InvalidScale { .. })),
                "{timestamps:?} at {scale}: {result:?}"
            );
        }
    }
}

#[test]
fn sort_accepts_a_positive_scale_composed_of_negative_ones() {
    let sorted = scaled_view(&[3.0, 1.0, 2.0], -1.0)
        .map_timestamps(TimestampTransform::new(0.0, -0.5))
        .sort()
        .expect("sort");
    assert_eq!(sorted.timestamps().to_vec(), vec![0.5, 1.0, 1.5]);
}

#[test]
fn a_sorted_view_refuses_the_composed_scale() {
    let sorted = scaled_view(&[1.0, 2.0, 3.0], 1e-200).sort().expect("sort");
    for (scale, composed) in [(-2.0, -2e-200), (1e-200, 0.0)] {
        assert_eq!(
            sorted
                .map_timestamps(TimestampTransform::new(0.0, scale))
                .map(|view| view.len()),
            Err(Error::InvalidScale { scale: composed })
        );
    }
    let mapped = sorted
        .map_timestamps(TimestampTransform::new(0.0, 5e199))
        .expect("map");
    assert_eq!(mapped.len(), 3);
}
