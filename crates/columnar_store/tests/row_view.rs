mod common;

use columnar_store::{
    CellValue, ColumnKey, ColumnShape, DType, DataStore, OwnedCellValue, Row, RowRef, Scalar,
    Schema,
};
use std::collections::HashMap;
use std::sync::Arc;

#[test]
fn row_new_valid() {
    let schema = Arc::new(
        Schema::new()
            .column("a", DType::I64, ColumnShape::Scalar)
            .unwrap()
            .column("b", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let mut data = HashMap::new();
    data.insert(ColumnKey::new("a"), OwnedCellValue::Scalar(Scalar::I64(1)));
    data.insert(
        ColumnKey::new("b"),
        OwnedCellValue::Scalar(Scalar::F64(2.0)),
    );
    let row = Row::new(schema, data).unwrap();
    match row.get(&ColumnKey::new("a")) {
        Some(OwnedCellValue::Scalar(Scalar::I64(v))) => assert_eq!(*v, 1),
        other => panic!("expected OwnedCellValue::Scalar(I64(1)), got {other:?}"),
    }
}

#[test]
fn row_new_undefined_key() {
    let schema = Arc::new(
        Schema::new()
            .column("a", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let mut data = HashMap::new();
    data.insert(ColumnKey::new("a"), OwnedCellValue::Scalar(Scalar::I64(1)));
    data.insert(ColumnKey::new("z"), OwnedCellValue::Scalar(Scalar::I64(2)));
    let result = Row::new(schema, data);
    assert!(result.is_err());
}

#[test]
fn row_keys_sorted() {
    let schema = Arc::new(
        Schema::new()
            .column("b", DType::I64, ColumnShape::Scalar)
            .unwrap()
            .column("a", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let mut data = HashMap::new();
    data.insert(ColumnKey::new("a"), OwnedCellValue::Scalar(Scalar::I64(1)));
    data.insert(ColumnKey::new("b"), OwnedCellValue::Scalar(Scalar::I64(2)));
    let row = Row::new(schema, data).unwrap();
    let keys: Vec<&str> = row.keys().iter().map(|k| k.as_str()).collect();
    assert_eq!(keys, vec!["a", "b"]);
}

#[test]
fn row_ref_nd_column_included() {
    // N-D columns are included in values() and items() via CellValue
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("kp", DType::F64, ColumnShape::Fixed(vec![2]))
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&[1.0, 2.0]))
            .unwrap()
            .with_column("kp", common::col_f64_shaped(&[2, 2], &[1.0, 2.0, 3.0, 4.0]))
            .unwrap(),
    );

    let row = RowRef::new(&store, 0).unwrap();
    // Both x and kp should be in values
    let values = row.values();
    assert_eq!(values.len(), 2);

    // get() on N-D column succeeds and returns an array view
    let cell = row.get(&ColumnKey::new("kp")).unwrap();
    match cell {
        CellValue::F64Array(view) => {
            assert_eq!(view.shape(), &[2]);
            assert_eq!(view.as_slice().expect("contiguous"), &[1.0, 2.0]);
        }
        other => panic!("expected F64Array, got {other:?}"),
    }
}
