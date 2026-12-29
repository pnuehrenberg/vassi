use columnar_store::*;
use ndarray::IxDyn;
use std::sync::Arc;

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

#[test]
fn partition_by_sorted_integration() {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("g", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("x", col_f64(&[1.0, 2.0, 3.0, 4.0]))
            .unwrap()
            .with_column("g", col_i64(&[1, 1, 2, 2]))
            .unwrap(),
    );
    let view = CollectionView::new(store);
    let groups = view.partition_by_sorted(&[ColumnKey::new("g")]).unwrap();

    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].1.len(), 2);
    assert_eq!(groups[1].1.len(), 2);

    // Verify to_store works on Range-based sub-views
    let store0 = groups[0].1.to_store().unwrap();
    assert_eq!(store0.len(), 2);
}

#[test]
fn partition_by_sorted_error_accessible() {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("g", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("x", col_f64(&[1.0, 2.0, 3.0]))
            .unwrap()
            .with_column("g", col_i64(&[1, 2, 1]))
            .unwrap(),
    );
    let view = CollectionView::new(store);
    let result = view.partition_by_sorted(&[ColumnKey::new("g")]);
    assert!(matches!(result, Err(Error::NotSortedByGroup { group }) if group == "g 1"));
}

#[test]
fn partition_by_sorted_multi_key_i64_and_categorical() {
    // Two-key partition where one key is I64 and the other is Categorical.
    let cat_dtype =
        Arc::new(CategoricalDtype::new(vec!["m1".to_string(), "m2".to_string()]).unwrap());

    let schema = Arc::new(
        Schema::new()
            .column("group", DType::I64, ColumnShape::Scalar)
            .unwrap()
            .column(
                "actor",
                DType::Categorical(Arc::clone(&cat_dtype)),
                ColumnShape::Scalar,
            )
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );

    // 6 rows: (g=1, a=m1) x2, (g=1, a=m2) x2, (g=2, a=m1) x2.
    let groups_col = col_i64(&[1, 1, 1, 1, 2, 2]);
    let mut cat_buf = ColumnBuffer::<u8>::new(&[6], None).unwrap();
    cat_buf.extend_from_slice(&[0u8, 0, 1, 1, 0, 0]).unwrap();
    let actors_col = cat_buf
        .into_categorical_column(IxDyn(&[6]), Arc::clone(&cat_dtype))
        .unwrap();

    let store = Arc::new(
        DataStore::new(schema)
            .with_column("group", groups_col)
            .unwrap()
            .with_column("actor", actors_col)
            .unwrap()
            .with_column("x", col_f64(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]))
            .unwrap(),
    );
    let view = CollectionView::new(store);
    let parts = view
        .partition_by_sorted(&[ColumnKey::new("group"), ColumnKey::new("actor")])
        .unwrap();

    assert_eq!(parts.len(), 3);
    assert_eq!(
        parts[0].0,
        vec![DiscreteScalar::I64(1), DiscreteScalar::Categorical(0)]
    );
    assert_eq!(
        parts[1].0,
        vec![DiscreteScalar::I64(1), DiscreteScalar::Categorical(1)]
    );
    assert_eq!(
        parts[2].0,
        vec![DiscreteScalar::I64(2), DiscreteScalar::Categorical(0)]
    );
    assert_eq!(parts[0].1.len(), 2);
    assert_eq!(parts[1].1.len(), 2);
    assert_eq!(parts[2].1.len(), 2);
}

#[test]
fn partition_by_sorted_rejects_multi_dim_discrete_key() {
    // A 2-D I64 column has several values per row, which cannot name one
    // partition: Error::NonScalarKeyColumn, neither a panic nor a single
    // partition.
    let schema = Arc::new(
        Schema::new()
            .column("group", DType::I64, ColumnShape::Fixed(vec![2]))
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let mut g_buf = ColumnBuffer::<i64>::new(&[4, 2], None).unwrap();
    g_buf.extend_from_slice(&[1, 1, 1, 1, 2, 2, 2, 2]).unwrap();
    let g_col = g_buf.into_column(IxDyn(&[4, 2])).unwrap();

    let store = Arc::new(
        DataStore::new(schema)
            .with_column("group", g_col)
            .unwrap()
            .with_column("x", col_f64(&[10.0, 20.0, 30.0, 40.0]))
            .unwrap(),
    );
    let view = CollectionView::new(store);
    let result = view.partition_by_sorted(&[ColumnKey::new("group")]);
    assert_eq!(
        result.unwrap_err(),
        Error::NonScalarKeyColumn {
            key: ColumnKey::new("group"),
        }
    );
}
