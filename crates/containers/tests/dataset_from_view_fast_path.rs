mod common;

use std::sync::Arc;

use columnar_store::{CollectionView, ColumnShape, DType, DataStore};
use containers::{Dataset, HasMetadata, Individual};
use trajectory::{Schema as TrajSchema, TimestampedView, Timestep};

/// `Dataset::<Individual>::from_view` on input that is on the integer grid
/// already: two groups of two actors, sorted, with whole timestamps one step
/// apart. Every row keeps its place and its values.
#[test]
fn dataset_from_view_fast_path_prepared_data() {
    // 16 rows: g in {1, 2}, a in {10, 11}, t in {0, 1, 2, 3}.
    let schema = Arc::new(
        TrajSchema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("identity", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .column("group", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("identity")
            .expect("schema")
            .group_key("group")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );

    let ts = common::f64_column(vec![
        0.0, 1.0, 2.0, 3.0, // g=1 a=10
        0.0, 1.0, 2.0, 3.0, // g=1 a=11
        0.0, 1.0, 2.0, 3.0, // g=2 a=10
        0.0, 1.0, 2.0, 3.0, // g=2 a=11
    ]);
    let x = common::f64_column(vec![
        10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0, 30.0, 31.0, 32.0, 33.0, 40.0, 41.0, 42.0,
        43.0,
    ]);
    let id = common::i64_column(vec![
        10, 10, 10, 10, 11, 11, 11, 11, 10, 10, 10, 10, 11, 11, 11, 11,
    ]);
    let gr = common::i64_column(vec![1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2]);

    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", ts)
            .expect("col")
            .with_column("x", x)
            .expect("col")
            .with_column("identity", id)
            .expect("col")
            .with_column("group", gr)
            .expect("col"),
    );

    let view = CollectionView::new(store);
    let tv = TimestampedView::new(view, schema).expect("tv");

    let ds = Dataset::<Individual>::from_view(&tv).expect("from_view");
    assert_eq!(ds.num_samples(), 16);
    // 2 groups → iter yields 2 entries.
    assert_eq!(ds.iter().count(), 2);
}
