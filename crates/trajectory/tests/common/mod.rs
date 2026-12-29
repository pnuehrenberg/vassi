//! Shared test helpers for integration tests.

#![allow(dead_code)]

use columnar_store::{
    CategoricalDtype, Column, ColumnBuffer, ColumnShape, ColumnWriter, DType, DataStore,
};
use ndarray::IxDyn;
use std::sync::Arc;
use trajectory::{Schema, Timestep};

/// Scales that a sorted view refuses.
pub const INVALID_SCALES: [f64; 6] = [-2.0, 0.0, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

/// Timesteps that a schema and a trajectory refuse.
pub const INVALID_TIMESTEPS: [Timestep; 6] = [
    Timestep::Integer(0),
    Timestep::Integer(-1),
    Timestep::Float(0.0),
    Timestep::Float(-0.5),
    Timestep::Float(f64::NAN),
    Timestep::Float(f64::INFINITY),
];

/// Creates a simple test schema with timestamp and x columns.
pub fn simple_schema() -> Arc<Schema> {
    Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema"),
    )
}

/// Creates a simple test store with timestamp and x columns.
/// Returns (store, schema), since the `Schema` of a trajectory is separate from the one of the store.
pub fn simple_store() -> (Arc<DataStore>, Arc<Schema>) {
    let schema = simple_schema();
    let mut ts_buf = ColumnBuffer::<f64>::new(&[3], None).expect("buf");
    ts_buf.extend_from_slice(&[1.0, 2.0, 3.0]).expect("extend");
    let mut x_buf = ColumnBuffer::<f64>::new(&[3], None).expect("buf");
    x_buf
        .extend_from_slice(&[10.0, 20.0, 30.0])
        .expect("extend");
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", ts_buf.into_column(IxDyn(&[3])).expect("col"))
            .expect("col")
            .with_column("x", x_buf.into_column(IxDyn(&[3])).expect("col"))
            .expect("col"),
    );
    (store, schema)
}

/// Creates a schema with timestamp, x, y, and identity columns for trajectory tests.
pub fn trajectory_schema() -> Arc<Schema> {
    Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("y", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("identity", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("identity")
            .expect("schema"),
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

/// Trajectory Schema with every metadata slot populated
/// (timestamp/identity/group + given timestep) and a matching
/// 3-row DataStore seeded with `schema.to_store_metadata()`. Used by
/// IPC roundtrip tests to exercise every trajectory metadata field
/// through write -> load cycles.
pub fn full_trajectory_store(timestep: Timestep) -> (Arc<Schema>, Arc<DataStore>) {
    let schema = Arc::new(
        Schema::new()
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
            .timestep(timestep)
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_extra_metadata(schema.to_store_metadata())
            .with_column("timestamp", col_f64(&[0.0, 0.5, 1.0]))
            .expect("col")
            .with_column("x", col_f64(&[10.0, 20.0, 30.0]))
            .expect("col")
            .with_column("identity", col_i64(&[1, 1, 1]))
            .expect("col")
            .with_column("group", col_i64(&[0, 0, 0]))
            .expect("col"),
    );
    (schema, store)
}
