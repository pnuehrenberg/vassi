//! Integration tests for ColumnSlice::slice_rows.

mod common;

use columnar_store::{CollectionView, ColumnShape, DType, DataStore, F64, Schema, TypedKey};
use std::sync::Arc;

fn test_store() -> Arc<DataStore> {
    // 5 rows, 3 probability columns (simulating y_proba)
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("valid schema")
            .column("y_proba", DType::F64, ColumnShape::Fixed(vec![3]))
            .expect("valid schema"),
    );
    let proba_data: Vec<f64> = (0..15).map(|i| i as f64 * 0.1).collect();
    Arc::new(
        DataStore::new(schema)
            .with_column("timestamp", common::col_f64(&[0.0, 1.0, 2.0, 3.0, 4.0]))
            .expect("valid column")
            .with_column("y_proba", common::col_f64_shaped(&[5, 3], &proba_data))
            .expect("valid column"),
    )
}

/// Basic slice_rows on a 2D column from the full view.
#[test]
fn slice_rows_basic_2d() {
    let key = TypedKey::<F64>::new("y_proba");
    let view = CollectionView::new(test_store());
    let col = view.column(&key).expect("column exists");

    let sliced = col.slice_rows(1..4).expect("valid range");

    assert_eq!(sliced.shape(), vec![3, 3]);
    // row 1 of original: [0.1, 0.2, 0.3]
    // row 2 of original: [0.4, 0.5, 0.6]  (indices 3..6 * 0.1)
    // row 3 of original: [0.7, 0.8, 0.9]
    let arr = sliced.to_array();
    assert!((arr[[0, 0]] - 0.3).abs() < 1e-10);
    assert!((arr[[0, 1]] - 0.4).abs() < 1e-10);
    assert!((arr[[0, 2]] - 0.5).abs() < 1e-10);
    assert!((arr[[1, 0]] - 0.6).abs() < 1e-10);
    assert!((arr[[1, 1]] - 0.7).abs() < 1e-10);
    assert!((arr[[1, 2]] - 0.8).abs() < 1e-10);
    assert!((arr[[2, 0]] - 0.9).abs() < 1e-10);
    assert!((arr[[2, 1]] - 1.0).abs() < 1e-10);
    assert!((arr[[2, 2]] - 1.1).abs() < 1e-10);
}

/// slice_rows on a column from a view that was already sliced (Range selector).
#[test]
fn slice_rows_on_sliced_view() {
    let key = TypedKey::<F64>::new("y_proba");
    let view = CollectionView::new(test_store());
    // View now covers rows 1..5 of original (4 rows)
    let sliced_view = view.slice(1..5).expect("valid range");
    let col = sliced_view.column(&key).expect("column exists");

    // Take rows 0..2 of this sliced view, which maps to rows 1..3 of original
    let sliced = col.slice_rows(0..2).expect("valid range");

    assert_eq!(sliced.shape(), vec![2, 3]);
    let arr = sliced.to_array();
    // original row 1: [0.3, 0.4, 0.5]
    // original row 2: [0.6, 0.7, 0.8]
    assert!((arr[[0, 0]] - 0.3).abs() < 1e-10);
    assert!((arr[[0, 1]] - 0.4).abs() < 1e-10);
    assert!((arr[[0, 2]] - 0.5).abs() < 1e-10);
    assert!((arr[[1, 0]] - 0.6).abs() < 1e-10);
    assert!((arr[[1, 1]] - 0.7).abs() < 1e-10);
    assert!((arr[[1, 2]] - 0.8).abs() < 1e-10);
}

/// slice_rows on a column from a view with an Indices selector.
#[test]
fn slice_rows_on_indexed_view() {
    let key = TypedKey::<F64>::new("y_proba");
    let view = CollectionView::new(test_store());
    // Select original rows 0, 2, 4
    let indexed_view = view.select_indices(&[0, 2, 4]).expect("valid indices");
    let col = indexed_view.column(&key).expect("column exists");

    // Take rows 0..2 of the indexed view, which are original rows 0 and 2
    let sliced = col.slice_rows(0..2).expect("valid range");

    assert_eq!(sliced.shape(), vec![2, 3]);
    let arr = sliced.to_array();
    // original row 0: [0.0, 0.1, 0.2]
    // original row 2: [0.6, 0.7, 0.8]
    assert!((arr[[0, 0]] - 0.0).abs() < 1e-10);
    assert!((arr[[0, 1]] - 0.1).abs() < 1e-10);
    assert!((arr[[0, 2]] - 0.2).abs() < 1e-10);
    assert!((arr[[1, 0]] - 0.6).abs() < 1e-10);
    assert!((arr[[1, 1]] - 0.7).abs() < 1e-10);
    assert!((arr[[1, 2]] - 0.8).abs() < 1e-10);
}

/// slice_rows on a 1D column.
#[test]
fn slice_rows_1d() {
    let key = TypedKey::<F64>::new("timestamp");
    let view = CollectionView::new(test_store());
    let col = view.column(&key).expect("column exists");

    let sliced = col.slice_rows(2..4).expect("valid range");

    assert_eq!(sliced.shape(), vec![2]);
    assert_eq!(sliced.to_vec().unwrap(), vec![2.0, 3.0]);
}

/// slice_rows with a range exceeding the column length returns Err.
#[test]
fn slice_rows_out_of_bounds() {
    let key = TypedKey::<F64>::new("y_proba");
    let view = CollectionView::new(test_store());
    let col = view.column(&key).expect("column exists");

    // col has 5 rows; range.end = 6 exceeds that
    let result = col.slice_rows(0..6);
    assert!(result.is_err());
}
