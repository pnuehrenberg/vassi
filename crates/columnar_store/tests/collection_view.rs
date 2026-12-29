mod common;

use columnar_store::{
    CategoricalDtype, CollectionView, ColumnKey, ColumnShape, DType, DataStore, DiscreteScalar,
    Error, F64, I64, Schema, Selector, TypedKey,
};
use std::sync::Arc;

// --- column_values tests ---

#[test]
fn column_values_names_a_non_scalar_column() {
    let schema = Arc::new(
        Schema::new()
            .column("kp", DType::F64, ColumnShape::Fixed(vec![3]))
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("kp", common::col_f64_shaped(&[2, 3], &[0.0; 6]))
            .unwrap(),
    );
    let view = CollectionView::new(store);

    let err = view
        .column_values(&TypedKey::<F64>::new("kp"))
        .expect_err("a column with trailing dimensions is not scalar");
    assert!(matches!(&err, Error::NonScalarSlice { key: Some(k), shape }
                 if k == &ColumnKey::new("kp") && shape == &vec![2, 3]));
    assert!(err.to_string().contains("kp"));
}

#[test]
fn a_column_of_another_dtype_is_named() {
    let schema = Schema::new()
        .column("speed", DType::F64, ColumnShape::Scalar)
        .unwrap();
    let store = DataStore::new(Arc::new(schema))
        .with_column("speed", common::col_f64(&[0.5]))
        .unwrap();
    let view = CollectionView::new(Arc::new(store));

    let int = view.column(&TypedKey::<I64>::new("speed")).err();
    let categorical = view
        .column(&TypedKey::<CategoricalDtype>::new("speed"))
        .err();
    assert_eq!(
        [int, categorical].map(|err| err.unwrap().to_string()),
        ["int64", "categorical"]
            .map(|expected| format!("column 'speed' has dtype float64, expected {expected}"))
    );
}

#[test]
fn column_values_reads_categorical_codes_through_the_selector() {
    let dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let schema = Arc::new(
        Schema::new()
            .column(
                "label",
                DType::Categorical(Arc::clone(&dtype)),
                ColumnShape::Scalar,
            )
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("label", common::col_codes(&[0, 1, 1, 0], dtype))
            .unwrap(),
    );
    let view = CollectionView::new(store).select_indices(&[3, 1]).unwrap();

    let codes = view
        .column_values(&TypedKey::<CategoricalDtype>::new("label"))
        .unwrap();
    assert_eq!(codes, vec![0, 1]);
}

// --- N-D column tests ---

#[test]
fn view_nd_column() {
    let kp = TypedKey::<F64>::new("kp");

    let schema = Arc::new(
        Schema::new()
            .column("ts", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("kp", DType::F64, ColumnShape::Fixed(vec![2, 3]))
            .unwrap(),
    );
    let kp_data: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("ts", common::col_f64(&[1.0, 2.0, 3.0, 4.0]))
            .unwrap()
            .with_column("kp", common::col_f64_shaped(&[4, 2, 3], &kp_data))
            .unwrap(),
    );

    let view = CollectionView::new(store);
    let kp_col = view.column(&kp).unwrap();
    assert_eq!(kp_col.shape(), vec![4, 2, 3]);
    assert_eq!(kp_col.ndim(), 3);
}

#[test]
fn view_nd_slice_preserves_shape() {
    let kp = TypedKey::<F64>::new("kp");

    let schema = Arc::new(
        Schema::new()
            .column("ts", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("kp", DType::F64, ColumnShape::Fixed(vec![2]))
            .unwrap(),
    );
    let kp_data: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("ts", common::col_f64(&[1.0, 2.0, 3.0, 4.0]))
            .unwrap()
            .with_column("kp", common::col_f64_shaped(&[4, 2], &kp_data))
            .unwrap(),
    );

    let view = CollectionView::new(store);
    let sliced = view.slice(1..3).unwrap();
    let kp_col = sliced.column(&kp).unwrap();
    assert_eq!(kp_col.shape(), vec![2, 2]);
    assert_eq!(kp_col.len(), 2);
}

#[test]
fn view_nd_to_array() {
    let kp = TypedKey::<F64>::new("kp");

    let schema = Arc::new(
        Schema::new()
            .column("ts", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("kp", DType::F64, ColumnShape::Fixed(vec![2]))
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("ts", common::col_f64(&[1.0, 2.0, 3.0, 4.0]))
            .unwrap()
            .with_column(
                "kp",
                common::col_f64_shaped(&[4, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
            )
            .unwrap(),
    );

    let view = CollectionView::new(store);
    let indexed = view.select_indices(&[3, 1]).unwrap();
    let kp_col = indexed.column(&kp).unwrap();
    let arr = kp_col.to_array();
    assert_eq!(arr.shape(), &[2, 2]);
    // Row 3: [6, 7], Row 1: [2, 3]
    assert_eq!(arr[[0, 0]], 6.0);
    assert_eq!(arr[[0, 1]], 7.0);
    assert_eq!(arr[[1, 0]], 2.0);
    assert_eq!(arr[[1, 1]], 3.0);
}

// --- generic column access test ---

#[test]
fn generic_column_access() {
    use columnar_store::ColumnSlice;

    let ts_key = TypedKey::<F64>::new("timestamp");
    let id_key = TypedKey::<I64>::new("identity");

    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("identity", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );

    let store = Arc::new(
        DataStore::new(schema)
            .with_column("timestamp", common::col_f64(&[1.0, 2.0, 3.0]))
            .unwrap()
            .with_column("x", common::col_f64(&[10.0, 20.0, 30.0]))
            .unwrap()
            .with_column("identity", common::col_i64(&[1, 2, 3]))
            .unwrap(),
    );

    let view = CollectionView::new(store);

    let ts: ColumnSlice<'_, F64> = view.column(&ts_key).unwrap();
    let id: ColumnSlice<'_, I64> = view.column(&id_key).unwrap();

    assert_eq!(ts.len(), 3);
    assert_eq!(id.len(), 3);

    let ts_vals: Vec<f64> = ts.to_vec().unwrap();
    let id_vals: Vec<i64> = id.to_vec().unwrap();

    assert_eq!(ts_vals, vec![1.0, 2.0, 3.0]);
    assert_eq!(id_vals, vec![1, 2, 3]);
}

// --- partition_by_multi_key ---

#[test]
fn partition_by_multi_key() {
    let schema = Arc::new(
        Schema::new()
            .column("val", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("g1", DType::I64, ColumnShape::Scalar)
            .unwrap()
            .column("g2", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("val", common::col_f64(&[1.0, 2.0, 3.0, 4.0]))
            .unwrap()
            .with_column("g1", common::col_i64(&[1, 1, 2, 2]))
            .unwrap()
            .with_column("g2", common::col_i64(&[10, 20, 10, 20]))
            .unwrap(),
    );
    let view = CollectionView::new(store);
    let groups = view
        .partition_by(&[ColumnKey::new("g1"), ColumnKey::new("g2")])
        .unwrap();
    assert_eq!(groups.len(), 4); // (1,10), (1,20), (2,10), (2,20)
    for (_, sub_view) in &groups {
        assert_eq!(sub_view.len(), 1);
    }
}

// --- partition_by_sorted tests ---

#[test]
fn partition_by_sorted_single_key() {
    // Data sorted by group: [1, 1, 1, 2, 2]
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("g", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&[10.0, 20.0, 30.0, 40.0, 50.0]))
            .unwrap()
            .with_column("g", common::col_i64(&[1, 1, 1, 2, 2]))
            .unwrap(),
    );
    let view = CollectionView::new(store);
    let groups = view.partition_by_sorted(&[ColumnKey::new("g")]).unwrap();

    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].0, vec![DiscreteScalar::I64(1)]);
    assert_eq!(groups[0].1.len(), 3);
    assert_eq!(groups[1].0, vec![DiscreteScalar::I64(2)]);
    assert_eq!(groups[1].1.len(), 2);

    let x = TypedKey::<F64>::new("x");
    let vals: Vec<f64> = groups[0].1.column_values(&x).unwrap();
    assert_eq!(vals, vec![10.0, 20.0, 30.0]);
    let vals: Vec<f64> = groups[1].1.column_values(&x).unwrap();
    assert_eq!(vals, vec![40.0, 50.0]);
}

#[test]
fn partition_by_sorted_multi_key() {
    let schema = Arc::new(
        Schema::new()
            .column("val", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("g1", DType::I64, ColumnShape::Scalar)
            .unwrap()
            .column("g2", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("val", common::col_f64(&[1.0, 2.0, 3.0, 4.0]))
            .unwrap()
            .with_column("g1", common::col_i64(&[1, 1, 2, 2]))
            .unwrap()
            .with_column("g2", common::col_i64(&[10, 20, 10, 20]))
            .unwrap(),
    );
    let view = CollectionView::new(store);
    let groups = view
        .partition_by_sorted(&[ColumnKey::new("g1"), ColumnKey::new("g2")])
        .unwrap();

    // (1,10), (1,20), (2,10), (2,20) — each has 1 row
    assert_eq!(groups.len(), 4);
    for (_, sub_view) in &groups {
        assert_eq!(sub_view.len(), 1);
    }
}

#[test]
fn partition_by_sorted_single_group() {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("g", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&[1.0, 2.0, 3.0]))
            .unwrap()
            .with_column("g", common::col_i64(&[5, 5, 5]))
            .unwrap(),
    );
    let view = CollectionView::new(store);
    let groups = view.partition_by_sorted(&[ColumnKey::new("g")]).unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].1.len(), 3);
}

#[test]
fn partition_by_sorted_uses_range_selector() {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("g", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&[1.0, 2.0, 3.0, 4.0]))
            .unwrap()
            .with_column("g", common::col_i64(&[1, 1, 2, 2]))
            .unwrap(),
    );
    let view = CollectionView::new(store);
    let groups = view.partition_by_sorted(&[ColumnKey::new("g")]).unwrap();

    for (_, sub_view) in &groups {
        assert!(sub_view.selector().as_range().is_some());
        let materialized = sub_view.to_store().unwrap();
        assert!(!materialized.is_empty());
    }
}

#[test]
fn partition_by_sorted_on_sliced_view() {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("g", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]))
            .unwrap()
            .with_column("g", common::col_i64(&[1, 1, 2, 2, 3, 3]))
            .unwrap(),
    );
    let view = CollectionView::new(store);
    let sliced = view.slice(1..5).unwrap(); // rows 1..5 → groups [1, 2, 2, 3]
    let groups = sliced.partition_by_sorted(&[ColumnKey::new("g")]).unwrap();

    assert_eq!(groups.len(), 3);
    assert_eq!(groups[0].1.len(), 1); // group 1: 1 row
    assert_eq!(groups[1].1.len(), 2); // group 2: 2 rows
    assert_eq!(groups[2].1.len(), 1); // group 3: 1 row

    for (_, sub_view) in &groups {
        assert!(sub_view.selector().as_range().is_some());
    }

    let x = TypedKey::<F64>::new("x");
    let vals: Vec<f64> = groups[1].1.column_values(&x).unwrap();
    assert_eq!(vals, vec![2.0, 3.0]);
}

// --- concatenate_different_stores ---

#[test]
fn concatenate_different_stores() {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store1 = Arc::new(
        DataStore::new(Arc::clone(&schema))
            .with_column("x", common::col_f64(&[1.0, 2.0]))
            .unwrap(),
    );
    let store2 = Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&[3.0, 4.0]))
            .unwrap(),
    );
    let v1 = CollectionView::new(store1);
    let v2 = CollectionView::new(store2);
    let combined = CollectionView::concatenate(&[&v1, &v2]).unwrap();
    assert_eq!(combined.len(), 4);

    let x = TypedKey::<F64>::new("x");
    let combined_view = CollectionView::new(combined);
    let vals: Vec<f64> = combined_view.column_values(&x).unwrap();
    assert_eq!(vals, vec![1.0, 2.0, 3.0, 4.0]);
}

// --- select_ranges N-D column ---

#[test]
fn view_select_ranges_nd_column() {
    let kp = TypedKey::<F64>::new("kp");

    let schema = Arc::new(
        Schema::new()
            .column("ts", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("kp", DType::F64, ColumnShape::Fixed(vec![2]))
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("ts", common::col_f64(&[1.0, 2.0, 3.0, 4.0]))
            .unwrap()
            .with_column(
                "kp",
                common::col_f64_shaped(&[4, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
            )
            .unwrap(),
    );

    let view = CollectionView::new(store);
    let ranged = view.select_ranges(&[0..1, 2..4]).unwrap();
    let kp_col = ranged.column(&kp).unwrap();
    let arr = kp_col.to_array();
    assert_eq!(arr.shape(), &[3, 2]);
    // Row 0: [0,1], Row 2: [4,5], Row 3: [6,7]
    assert_eq!(arr[[0, 0]], 0.0);
    assert_eq!(arr[[1, 0]], 4.0);
    assert_eq!(arr[[2, 0]], 6.0);
}

#[test]
fn relative_selector_roundtrip_with_select_composed() {
    // Store: 12 rows, x = [0,10,20,...,110]
    // Dataset view: Ranges([0..4, 8..12]) → 8 logical rows
    //   Group 0: Range(0..4)  (store-relative)
    //   Group 2: Range(8..12) (store-relative)
    //
    // dataset.relative_selector(group0) → Range(0..4)
    // dataset.relative_selector(group2) → Range(4..8)
    // dataset.select_composed(&[rel0, rel2]) → same as dataset
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let data: Vec<f64> = (0..12).map(|i| i as f64 * 10.0).collect();
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&data))
            .unwrap(),
    );

    let dataset = CollectionView::with_selector(
        Arc::clone(&store),
        Selector::ranges(vec![0..4, 8..12], 12).unwrap(),
    )
    .unwrap();
    assert_eq!(dataset.len(), 8);

    let group0 =
        CollectionView::with_selector(Arc::clone(&store), Selector::range(0..4, 12).unwrap())
            .unwrap();
    let group2 =
        CollectionView::with_selector(Arc::clone(&store), Selector::range(8..12, 12).unwrap())
            .unwrap();

    let rel0 = dataset.relative_selector(&group0).unwrap();
    assert_eq!(rel0.as_range(), Some(&(0..4)));

    let rel2 = dataset.relative_selector(&group2).unwrap();
    assert_eq!(rel2.as_range(), Some(&(4..8)));

    // Roundtrip: select_composed with relative selectors reproduces dataset
    let result = dataset.select_composed(&[&rel0, &rel2]).unwrap();
    assert_eq!(result.len(), 8);
    let x = TypedKey::<F64>::new("x");
    let vals: Vec<f64> = result.column(&x).unwrap().iter().unwrap().collect();
    assert_eq!(vals, vec![0.0, 10.0, 20.0, 30.0, 80.0, 90.0, 100.0, 110.0]);
}

#[test]
fn relative_selector_partial_children_roundtrip() {
    // Store: 9 rows. Parent: All.
    // 3 children of 3 rows each. Keep child 0 and 2.
    // Roundtrip: parent.select_composed(relative selectors) gives correct data.
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column(
                "x",
                common::col_f64(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]),
            )
            .unwrap(),
    );

    let parent = CollectionView::new(Arc::clone(&store));
    let child0 =
        CollectionView::with_selector(Arc::clone(&store), Selector::range(0..3, 9).unwrap())
            .unwrap();
    let child2 =
        CollectionView::with_selector(Arc::clone(&store), Selector::range(6..9, 9).unwrap())
            .unwrap();

    let rel0 = parent.relative_selector(&child0).unwrap();
    let rel2 = parent.relative_selector(&child2).unwrap();

    let result = parent.select_composed(&[&rel0, &rel2]).unwrap();
    assert_eq!(result.len(), 6);
    let x = TypedKey::<F64>::new("x");
    let vals: Vec<f64> = result.column(&x).unwrap().iter().unwrap().collect();
    assert_eq!(vals, vec![10.0, 20.0, 30.0, 70.0, 80.0, 90.0]);
}

#[test]
fn relative_selector_different_stores_integration() {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store1 = Arc::new(
        DataStore::new(Arc::clone(&schema))
            .with_column("x", common::col_f64(&[1.0, 2.0]))
            .unwrap(),
    );
    let store2 = Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&[1.0, 2.0]))
            .unwrap(),
    );

    let v1 = CollectionView::new(store1);
    let v2 = CollectionView::new(store2);
    let err = v1.relative_selector(&v2).unwrap_err();
    assert_eq!(err, Error::StoreMismatch);
}

#[test]
fn relative_selector_empty_child() {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&[1.0, 2.0, 3.0]))
            .unwrap(),
    );
    let parent = CollectionView::new(Arc::clone(&store));
    let child =
        CollectionView::with_selector(Arc::clone(&store), Selector::range(0..0, 3).unwrap())
            .unwrap();
    let rel = parent.relative_selector(&child).unwrap();
    assert_eq!(rel.as_range(), Some(&(0..0)));
}
