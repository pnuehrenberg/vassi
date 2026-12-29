use std::collections::HashMap;

use columnar_store::{
    CollectionView, Column, ColumnBuffer, ColumnKey, ColumnWriter, F64, I64, Scalar, TypedKey,
};
use ndarray::IxDyn;

/// Marker type for integer-valued intervals (i64 start/stop).
#[derive(Clone, Copy, Debug, Default)]
pub struct Integer;

/// Marker type for float-valued intervals (f64 start/stop).
#[derive(Clone, Copy, Debug, Default)]
pub struct Float;

mod private {
    pub trait Sealed {}
    impl Sealed for super::Integer {}
    impl Sealed for super::Float {}
}

/// Sealed trait mapping phantom type to concrete interval value type.
///
/// Provides compile-time typed access to start/stop vectors from a `CollectionView`.
/// Call sites use `S::start(table.view())` instead of runtime type dispatch.
pub trait IntervalBound: private::Sealed + Send + Sync {
    type Value: Copy + PartialOrd + std::fmt::Display + Send + Sync;

    /// The expected DType for start/stop columns.
    const EXPECTED_DTYPE: columnar_store::DType;

    fn start(view: &CollectionView) -> crate::error::Result<Vec<Self::Value>>;
    fn stop(view: &CollectionView) -> crate::error::Result<Vec<Self::Value>>;

    /// Build a Column from a Vec of the bound's value type.
    fn column_from_values(values: Vec<Self::Value>) -> crate::error::Result<Column>;

    /// Returns true if `start` is past `cum_max_stop` with no adjacency.
    /// Integer: gap means `start > cum_max_stop + 1`.
    /// Float: gap means `start > cum_max_stop` (no adjacency concept).
    fn is_gap(start: Self::Value, cum_max_stop: Self::Value) -> bool;

    /// Returns true if the value is NaN. Integer bounds never are.
    fn is_nan(value: Self::Value) -> bool;
}

/// Condition for the merge operation.
#[derive(Clone, Debug)]
pub enum MergeCondition {
    /// Add columns to the effective group_by. All rows with the same value
    /// are grouped together; merge operates within each group independently.
    Equal(Vec<ColumnKey>),
}

/// Controls which priority value wins during resolve.
///
/// `Higher` (default): the row with the highest priority value wins.
/// `Lower`: the row with the lowest priority value wins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PriorityOrder {
    /// Higher value = higher priority (default).
    #[default]
    Higher,
    /// Lower value = higher priority.
    Lower,
}

/// Bounds specification for the clip operation.
#[derive(Clone, Debug)]
pub enum Bounds<S: IntervalBound> {
    /// Apply the same (bound_start, bound_stop) to all rows.
    Uniform(S::Value, S::Value),
    /// One row per group key with its own start/stop bounds.
    PerGroup(crate::table::IntervalTable<S>),
}

/// Default values for metadata columns in gap/padding rows.
///
/// All non-group, non-start/stop columns MUST have defaults when calling `densify`.
/// Each default's DType must match its column's DType.
#[derive(Clone, Debug, Default)]
pub struct ColumnDefaults {
    defaults: HashMap<ColumnKey, Scalar>,
}

impl ColumnDefaults {
    pub fn new() -> Self {
        Self {
            defaults: HashMap::new(),
        }
    }

    /// Add a default value for a column.
    pub fn with_default(mut self, key: impl Into<ColumnKey>, value: Scalar) -> Self {
        self.defaults.insert(key.into(), value);
        self
    }

    /// Look up the default for a column.
    pub fn get(&self, key: &ColumnKey) -> Option<&Scalar> {
        self.defaults.get(key)
    }

    /// True if no defaults have been set.
    pub fn is_empty(&self) -> bool {
        self.defaults.is_empty()
    }
}

/// Filter for identifying background rows in the aggregate operation.
///
/// Background rows are excluded from bout detection and receive `bout_id = -1`.
#[derive(Clone, Debug)]
pub enum BackgroundFilter {
    /// Rows where column == value are considered background.
    ColumnEquals(ColumnKey, Scalar),
}

impl IntervalBound for Integer {
    type Value = i64;
    const EXPECTED_DTYPE: columnar_store::DType = columnar_store::DType::I64;

    fn start(view: &CollectionView) -> crate::error::Result<Vec<i64>> {
        Ok(view.column_values(&TypedKey::<I64>::new("start"))?)
    }

    fn stop(view: &CollectionView) -> crate::error::Result<Vec<i64>> {
        Ok(view.column_values(&TypedKey::<I64>::new("stop"))?)
    }

    fn column_from_values(values: Vec<i64>) -> crate::error::Result<Column> {
        let n = values.len();
        Ok(ColumnBuffer::from_vec(values).into_column(IxDyn(&[n]))?)
    }

    fn is_gap(start: i64, cum_max_stop: i64) -> bool {
        start > cum_max_stop + 1
    }

    fn is_nan(_value: i64) -> bool {
        false
    }
}

impl IntervalBound for Float {
    type Value = f64;
    const EXPECTED_DTYPE: columnar_store::DType = columnar_store::DType::F64;

    fn start(view: &CollectionView) -> crate::error::Result<Vec<f64>> {
        Ok(view.column_values(&TypedKey::<F64>::new("start"))?)
    }

    fn stop(view: &CollectionView) -> crate::error::Result<Vec<f64>> {
        Ok(view.column_values(&TypedKey::<F64>::new("stop"))?)
    }

    fn column_from_values(values: Vec<f64>) -> crate::error::Result<Column> {
        let n = values.len();
        Ok(ColumnBuffer::from_vec(values).into_column(IxDyn(&[n]))?)
    }

    fn is_gap(start: f64, cum_max_stop: f64) -> bool {
        start > cum_max_stop
    }

    fn is_nan(value: f64) -> bool {
        value.is_nan()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::IntervalTable;

    #[test]
    fn integer_start() {
        let table = IntervalTable::<Integer>::new(vec![0, 10, 20], vec![5, 15, 25]).unwrap();
        assert_eq!(Integer::start(table.view()).unwrap(), vec![0, 10, 20]);
    }

    #[test]
    fn integer_stop() {
        let table = IntervalTable::<Integer>::new(vec![0, 10, 20], vec![5, 15, 25]).unwrap();
        assert_eq!(Integer::stop(table.view()).unwrap(), vec![5, 15, 25]);
    }

    #[test]
    fn float_start() {
        let table = IntervalTable::<Float>::new(vec![0.0, 1.0, 2.0], vec![0.5, 1.5, 2.5]).unwrap();
        assert_eq!(Float::start(table.view()).unwrap(), vec![0.0, 1.0, 2.0]);
    }

    #[test]
    fn float_stop() {
        let table = IntervalTable::<Float>::new(vec![0.0, 1.0, 2.0], vec![0.5, 1.5, 2.5]).unwrap();
        assert_eq!(Float::stop(table.view()).unwrap(), vec![0.5, 1.5, 2.5]);
    }
}
