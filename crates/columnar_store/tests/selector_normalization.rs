mod common;

use columnar_store::{CollectionView, ColumnShape, DType, DataStore, F64, Schema, TypedKey};
use std::sync::Arc;

/// 5-row store with x column.
fn store_5_rows() -> Arc<DataStore> {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&[10.0, 20.0, 30.0, 40.0, 50.0]))
            .unwrap(),
    )
}

#[test]
fn to_store_on_full_range_returns_same_arc() {
    let store = store_5_rows();
    let view = CollectionView::new(Arc::clone(&store));
    let sliced = view.slice(0..5).unwrap(); // full range -> normalizes to All
    let materialized = sliced.to_store().unwrap();
    assert!(
        Arc::ptr_eq(&store, &materialized),
        "full-range slice should return same Arc via All normalization"
    );
}

#[test]
fn to_store_on_full_indices_returns_same_arc() {
    let store = store_5_rows();
    let view = CollectionView::new(Arc::clone(&store));
    let selected = view.select_indices(&[0, 1, 2, 3, 4]).unwrap();
    let materialized = selected.to_store().unwrap();
    assert!(
        Arc::ptr_eq(&store, &materialized),
        "full-indices selection should return same Arc via All normalization"
    );
}

#[test]
fn to_store_on_contiguous_indices_uses_slice_range() {
    let store = store_5_rows();
    let view = CollectionView::new(Arc::clone(&store));
    let selected = view.select_indices(&[1, 2, 3]).unwrap();
    assert!(selected.selector().as_range().is_some());
    let materialized = selected.to_store().unwrap();
    let x = TypedKey::<F64>::new("x");
    let mat_view = CollectionView::new(materialized);
    assert_eq!(mat_view.column_values(&x).unwrap(), vec![20.0, 30.0, 40.0]);
}

#[test]
fn to_store_on_adjacent_ranges_merges() {
    let store = store_5_rows();
    let view = CollectionView::new(Arc::clone(&store));
    let selected = view.select_ranges(&[0..2, 2..5]).unwrap();
    let materialized = selected.to_store().unwrap();
    assert!(
        Arc::ptr_eq(&store, &materialized),
        "adjacent ranges covering full store should return same Arc"
    );
}
