//! N-dimensional array integration tests.
//!
//! These tests verify multi-dimensional column support and operations.

use columnar_store::{
    CollectionView, Column, ColumnBuffer, ColumnKey, ColumnShape, ColumnWriter, DType, DataStore,
    F64, Schema, TypedKey,
};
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

/// Helper: build an N-D f64 Column from shape and data.
fn col_f64_nd(shape: &[usize], data: &[f64]) -> Column {
    let mut buf = ColumnBuffer::<f64>::new(shape, None).unwrap();
    buf.extend_from_slice(data).unwrap();
    buf.into_column(IxDyn(shape)).unwrap()
}

/// Integration test: N-D arrays with keypoints data.
#[test]
fn integration_nd_arrays() {
    let keypoints = TypedKey::<F64>::new("keypoints");

    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("keypoints", DType::F64, ColumnShape::Fixed(vec![17, 2]))
            .unwrap()
            .column("identity", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );

    // 4 timestamps x 17 keypoints x 2 coords
    let kp_data: Vec<f64> = (0..136).map(|i| i as f64).collect();
    let kp_col = col_f64_nd(&[4, 17, 2], &kp_data);

    let store = Arc::new(
        DataStore::new(schema)
            .with_column("timestamp", col_f64(&[0.0, 1.0, 2.0, 3.0]))
            .unwrap()
            .with_column("keypoints", kp_col)
            .unwrap()
            .with_column("identity", col_i64(&[1, 1, 1, 1]))
            .unwrap(),
    );

    assert_eq!(store.len(), 4);
    let kp = store.column(&ColumnKey::new("keypoints")).unwrap();
    assert_eq!(kp.shape(), &[4, 17, 2]);

    // Slicing preserves trailing dimensions
    let view = CollectionView::new(Arc::clone(&store));
    let sliced = view.slice(1..3).unwrap();
    let kp_slice = sliced.column(&keypoints).unwrap();
    assert_eq!(kp_slice.shape(), vec![2, 17, 2]);
}
