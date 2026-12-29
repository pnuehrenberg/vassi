use std::sync::Arc;

use columnar_store::*;
use ndarray::IxDyn;

/// Helper: build a 1D f64 Column from a slice.
fn col_f64(data: &[f64]) -> Column {
    let mut buf = ColumnBuffer::<f64>::new(&[data.len()], None).unwrap();
    buf.extend_from_slice(data).unwrap();
    buf.into_column(IxDyn(&[data.len()])).unwrap()
}

/// Helper: build a 1D i64 Column from a slice.
fn col_i64(data: &[i64]) -> Column {
    let mut buf = ColumnBuffer::<i64>::new(&[data.len()], None).unwrap();
    buf.extend_from_slice(data).unwrap();
    buf.into_column(IxDyn(&[data.len()])).unwrap()
}

fn sample_store() -> Arc<DataStore> {
    let schema = Arc::new(
        Schema::new()
            .column("ts", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("id", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    Arc::new(
        DataStore::new(schema)
            .with_column("ts", col_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .unwrap()
            .with_column("x", col_f64(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]))
            .unwrap()
            .with_column("id", col_i64(&[1, 1, 2, 2, 3, 3]))
            .unwrap(),
    )
}

#[test]
fn ranges_roundtrip_via_select_ranges() {
    let store = sample_store();
    let view = CollectionView::new(store);

    // Select non-contiguous ranges
    let ranged = view.select_ranges(&[0..2, 4..6]).unwrap();
    assert_eq!(ranged.len(), 4);

    // Column access
    let x = TypedKey::<F64>::new("x");
    let vals: Vec<f64> = ranged.column_values(&x).unwrap();
    assert_eq!(vals, vec![10.0, 20.0, 50.0, 60.0]);

    // Materialize to new store
    let materialized = ranged.to_store().unwrap();
    assert_eq!(materialized.len(), 4);
    let mat_view = CollectionView::new(materialized);
    let mat_vals: Vec<f64> = mat_view.column_values(&x).unwrap();
    assert_eq!(mat_vals, vec![10.0, 20.0, 50.0, 60.0]);
}

#[test]
fn ranges_from_partition_by_sorted_recombine() {
    // Simulate the annotated container split/exclude pattern:
    // 1. Build a sorted store
    // 2. partition_by_sorted -> get Range-based sub-views
    // 3. Combine surviving sub-views via select_ranges
    let store = sample_store();
    let view = CollectionView::new(store);

    let groups = view.partition_by_sorted(&[ColumnKey::new("id")]).unwrap();
    assert_eq!(groups.len(), 3); // id=1, id=2, id=3

    // "Exclude" id=2: keep groups 0 and 2
    let keep = [&groups[0].1, &groups[2].1];
    let ranges: Vec<std::ops::Range<usize>> = keep
        .iter()
        .filter_map(|v| v.selector().as_range().cloned())
        .collect();
    assert_eq!(ranges.len(), 2);

    let recombined = CollectionView::with_selector(
        Arc::clone(view.store()),
        Selector::ranges(ranges, view.store().len()).expect("valid ranges"),
    )
    .unwrap();
    assert_eq!(recombined.len(), 4);

    let x = TypedKey::<F64>::new("x");
    let vals: Vec<f64> = recombined.column_values(&x).unwrap();
    assert_eq!(vals, vec![10.0, 20.0, 50.0, 60.0]);
}

#[test]
fn ranges_slice_then_column_access() {
    let store = sample_store();
    let view = CollectionView::new(store);

    let ranged = view.select_ranges(&[0..2, 4..6]).unwrap();
    // Virtual: [10, 20, 50, 60], slice(1..3) -> [20, 50]
    let sliced = ranged.slice(1..3).unwrap();
    assert_eq!(sliced.len(), 2);

    let x = TypedKey::<F64>::new("x");
    let vals: Vec<f64> = sliced.column_values(&x).unwrap();
    assert_eq!(vals, vec![20.0, 50.0]);
}

#[test]
fn ranges_concatenate_with_ranges_views() {
    let store = sample_store();
    let view = CollectionView::new(Arc::clone(&store));
    let r1: Vec<std::ops::Range<usize>> = std::iter::once(0..2).collect();
    let r2: Vec<std::ops::Range<usize>> = std::iter::once(4..6).collect();
    let v1 = view.select_ranges(&r1).unwrap();
    let v2 = view.select_ranges(&r2).unwrap();

    // concatenate still works (same store fast path)
    let combined = CollectionView::concatenate(&[&v1, &v2]).unwrap();
    assert_eq!(combined.len(), 4);

    let x = TypedKey::<F64>::new("x");
    let combined_view = CollectionView::new(combined);
    let vals: Vec<f64> = combined_view.column_values(&x).unwrap();
    assert_eq!(vals, vec![10.0, 20.0, 50.0, 60.0]);
}

#[test]
fn ranges_on_indices_view() {
    // select_ranges on a view that already has an Indices selector
    let store = sample_store();
    let view = CollectionView::new(store);
    // Indices: pick rows [0, 2, 4, 5] -> values [10, 30, 50, 60]
    let indexed = view.select_indices(&[0, 2, 4, 5]).unwrap();
    // Ranges within that: [0..1, 2..4] -> virtual [10, 50, 60]
    let ranged = indexed.select_ranges(&[0..1, 2..4]).unwrap();
    assert_eq!(ranged.len(), 3);

    let x = TypedKey::<F64>::new("x");
    let vals: Vec<f64> = ranged.column_values(&x).unwrap();
    assert_eq!(vals, vec![10.0, 50.0, 60.0]);

    let materialized = ranged.to_store().unwrap();
    let mat_view = CollectionView::new(materialized);
    let mat_vals: Vec<f64> = mat_view.column_values(&x).unwrap();
    assert_eq!(mat_vals, vec![10.0, 50.0, 60.0]);
}

#[test]
fn select_composed_preserves_data() {
    let store = sample_store(); // 6 rows: ts=[1..6], x=[10..60], id=[1,1,2,2,3,3]
    let view = CollectionView::new(Arc::clone(&store));

    // 3 children of 2 rows each: [0..2], [2..4], [4..6]
    // Keep child 0 and child 2
    let child0 = Selector::range(0..2, view.len()).expect("valid range");
    let child2 = Selector::range(4..6, view.len()).expect("valid range");
    let composed = view
        .select_composed(&[&child0, &child2])
        .expect("compose succeeds");

    assert_eq!(composed.len(), 4);

    // Verify column values
    let x = TypedKey::<F64>::new("x");
    let vals: Vec<f64> = composed.column_values(&x).unwrap();
    assert_eq!(vals, vec![10.0, 20.0, 50.0, 60.0]);

    // Materialize and verify roundtrip
    let materialized = composed.to_store().expect("materialization succeeds");
    assert_eq!(materialized.len(), 4);
    let mat_view = CollectionView::new(materialized);
    let mat_vals: Vec<f64> = mat_view.column_values(&x).unwrap();
    assert_eq!(mat_vals, vec![10.0, 20.0, 50.0, 60.0]);
}

#[test]
fn ranges_in_any_order_keep_that_order() {
    let x = TypedKey::<F64>::new("x");
    let view = CollectionView::new(sample_store());
    let picked = view.select_ranges(&[5..6, 0..2, 1..3]).unwrap();
    assert_eq!(
        picked.column_values(&x).unwrap(),
        [60.0, 10.0, 20.0, 20.0, 30.0]
    );
    for start in 0..picked.len() {
        let inner = picked.slice(start..picked.len()).unwrap();
        let relative = picked.relative_selector(&inner).unwrap();
        let rebuilt = picked.select_composed(&[&relative]).unwrap();
        assert_eq!(
            rebuilt.column_values(&x).unwrap(),
            inner.column_values(&x).unwrap()
        );
    }
}

#[test]
#[allow(clippy::reversed_empty_ranges)]
fn a_reversed_range_is_refused() {
    let error = Error::ReversedRange { start: 3, stop: 1 };
    let view = CollectionView::new(sample_store());
    assert_eq!(view.slice(3..1).unwrap_err(), error);
    assert_eq!(view.select_ranges(&[0..1, 3..1]).unwrap_err(), error);
    assert_eq!(Selector::range(3..1, 6).unwrap_err(), error);
    assert_eq!(Selector::ranges(vec![0..1, 3..1], 6).unwrap_err(), error);
}

#[test]
fn a_row_index_that_wraps_around_is_refused() {
    let view = CollectionView::new(sample_store());
    for selected in [
        view.slice(2..5).unwrap(),
        view.select_ranges(&[1..2, 3..5]).unwrap(),
        view.select_indices(&[4, 2]).unwrap(),
        view,
    ] {
        for index in [selected.len(), usize::MAX - 1, usize::MAX] {
            assert!(selected.row(index).is_err());
        }
    }
}
