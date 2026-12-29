//! Shared test helpers for integration tests.

#![allow(dead_code)]

use columnar_store::{
    CategoricalColumnBuffer, CategoricalDtype, Column, ColumnBuffer, ColumnShape, ColumnWriter,
    DType, DataStore, Schema,
};
use ndarray::IxDyn;
use std::sync::Arc;

/// Creates a simple test schema with x column.
pub fn simple_schema() -> Arc<Schema> {
    Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    )
}

/// Creates a simple test store with timestamp and x columns.
pub fn simple_store() -> Arc<DataStore> {
    let schema = simple_schema();
    let mut ts_buf = ColumnBuffer::<f64>::new(&[3], None).unwrap();
    ts_buf.extend_from_slice(&[1.0, 2.0, 3.0]).unwrap();
    let mut x_buf = ColumnBuffer::<f64>::new(&[3], None).unwrap();
    x_buf.extend_from_slice(&[10.0, 20.0, 30.0]).unwrap();
    Arc::new(
        DataStore::new(schema)
            .with_column("timestamp", ts_buf.into_column(IxDyn(&[3])).unwrap())
            .unwrap()
            .with_column("x", x_buf.into_column(IxDyn(&[3])).unwrap())
            .unwrap(),
    )
}

// --- Column construction helpers ---

pub fn col_f64(values: &[f64]) -> Column {
    let len = values.len();
    let mut buf = ColumnBuffer::<f64>::new(&[len], None).expect("col_f64 buffer");
    buf.extend_from_slice(values).expect("col_f64 extend");
    buf.into_column(IxDyn(&[len])).expect("col_f64 finish")
}

pub fn col_i64(values: &[i64]) -> Column {
    let len = values.len();
    let mut buf = ColumnBuffer::<i64>::new(&[len], None).expect("col_i64 buffer");
    buf.extend_from_slice(values).expect("col_i64 extend");
    buf.into_column(IxDyn(&[len])).expect("col_i64 finish")
}

pub fn col_f64_shaped(shape: &[usize], data: &[f64]) -> Column {
    let mut buf = ColumnBuffer::<f64>::new(shape, None).expect("col_f64_shaped buffer");
    buf.extend_from_slice(data).expect("col_f64_shaped extend");
    buf.into_column(IxDyn(shape))
        .expect("col_f64_shaped finish")
}

pub fn col_i64_shaped(shape: &[usize], data: &[i64]) -> Column {
    let mut buf = ColumnBuffer::<i64>::new(shape, None).expect("col_i64_shaped buffer");
    buf.extend_from_slice(data).expect("col_i64_shaped extend");
    buf.into_column(IxDyn(shape))
        .expect("col_i64_shaped finish")
}

pub fn col_codes(codes: &[u8], dtype: Arc<CategoricalDtype>) -> Column {
    let len = codes.len();
    let mut buf = ColumnBuffer::<u8>::new(&[len], None).expect("col_codes buffer");
    buf.extend_from_slice(codes).expect("col_codes extend");
    buf.into_categorical_column(IxDyn(&[len]), dtype)
        .expect("col_codes finish")
}

/// Builds a 1D categorical Column from dtype and string labels.
pub fn col_cat(dtype: &Arc<CategoricalDtype>, labels: &[&str]) -> Column {
    let mut buf = CategoricalColumnBuffer::new(&[labels.len()], Arc::clone(dtype), None).unwrap();
    for &label in labels {
        buf.push_value(label).unwrap();
    }
    buf.into_column(IxDyn(&[labels.len()])).unwrap()
}

/// Creates a store of five rows with a column of each dtype and a shaped column.
pub fn mixed_store() -> Arc<DataStore> {
    let cat_dtype = Arc::new(CategoricalDtype::new(vec!["left".into(), "right".into()]).unwrap());
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("identity", DType::I64, ColumnShape::Scalar)
            .unwrap()
            .column(
                "side",
                DType::Categorical(cat_dtype.clone()),
                ColumnShape::Scalar,
            )
            .unwrap()
            .column("keypoints", DType::F64, ColumnShape::Fixed(vec![3, 2]))
            .unwrap(),
    );

    let kp_data: Vec<f64> = (0..30).map(|i| i as f64).collect();
    Arc::new(
        DataStore::new(schema)
            .with_column("timestamp", col_f64(&[1.0, 2.0, 3.0, 4.0, 5.0]))
            .unwrap()
            .with_column("x", col_f64(&[10.0, 20.0, 30.0, 40.0, 50.0]))
            .unwrap()
            .with_column("identity", col_i64(&[1, 1, 1, 1, 1]))
            .unwrap()
            .with_column(
                "side",
                col_cat(&cat_dtype, &["left", "right", "left", "right", "left"]),
            )
            .unwrap()
            .with_column("keypoints", col_f64_shaped(&[5, 3, 2], &kp_data))
            .unwrap(),
    )
}
