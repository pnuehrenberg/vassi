//! Shared test helpers for integration tests.

#![allow(dead_code)]

use std::collections::BTreeSet;
use std::sync::Arc;

use columnar_store::{CategoricalColumnBuffer, CategoricalDtype, Column, ColumnWriter, TypedKey};
use ndarray::IxDyn;
use tabular_intervals::{Integer, IntervalBound, IntervalTable};

pub fn column_from_strings(values: &[impl AsRef<str>]) -> Column {
    let unique: BTreeSet<&str> = values.iter().map(|s| s.as_ref()).collect();
    let labels: Vec<String> = unique.into_iter().map(String::from).collect();
    let dtype = Arc::new(CategoricalDtype::new(labels).unwrap());
    let n = values.len();
    let mut buf = CategoricalColumnBuffer::new(&[n], Arc::clone(&dtype), None).unwrap();
    for v in values {
        buf.push_value(v.as_ref()).unwrap();
    }
    buf.into_column(IxDyn(&[n])).unwrap()
}

/// Helper to create an integer IntervalTable with an optional string column.
pub fn make_integer_table(
    start: Vec<i64>,
    stop: Vec<i64>,
    columns: Vec<(&str, Column)>,
) -> IntervalTable<Integer> {
    let mut table = IntervalTable::<Integer>::new(start, stop).unwrap();
    for (name, data) in columns {
        table = table.with_column(name, data).unwrap();
    }
    table
}

/// Read a categorical column back as its string labels, one per row.
pub fn read_cat_column<S: IntervalBound>(table: &IntervalTable<S>, col: &str) -> Vec<String> {
    let slice = table
        .column(&TypedKey::<CategoricalDtype>::new(col))
        .unwrap();
    let dtype = slice.dtype();
    slice
        .codes_to_vec()
        .unwrap()
        .into_iter()
        .map(|code| dtype.decode(code).unwrap().to_string())
        .collect()
}

/// Check that `err` reports `key` as a missing column of the table.
pub fn assert_missing(err: tabular_intervals::Error, key: &str) {
    let message = format!("no column '{key}'; the table has the columns ");
    assert!(err.to_string().starts_with(&message), "{err}");
}
