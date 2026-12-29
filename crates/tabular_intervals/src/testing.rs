//! Shared helpers of the unit tests.

use std::collections::BTreeSet;
use std::sync::Arc;

use columnar_store::{CategoricalColumnBuffer, CategoricalDtype, Column, ColumnWriter};
use ndarray::IxDyn;

/// Build a categorical column whose labels are the distinct `values`, sorted.
pub(crate) fn column_from_strings(values: &[impl AsRef<str>]) -> Column {
    let unique: BTreeSet<&str> = values.iter().map(|s| s.as_ref()).collect();
    let labels: Vec<String> = unique.into_iter().map(String::from).collect();
    column_from_strings_with_dtype(values, Arc::new(CategoricalDtype::new(labels).unwrap()))
}

/// Build a categorical column with the labels of `dtype`.
pub(crate) fn column_from_strings_with_dtype(
    values: &[impl AsRef<str>],
    dtype: Arc<CategoricalDtype>,
) -> Column {
    let n = values.len();
    let mut buf = CategoricalColumnBuffer::new(&[n], dtype, None).unwrap();
    for v in values {
        buf.push_value(v.as_ref()).unwrap();
    }
    buf.into_column(IxDyn(&[n])).unwrap()
}
