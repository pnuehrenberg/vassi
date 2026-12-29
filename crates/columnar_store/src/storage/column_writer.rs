use ndarray::Dimension;

use crate::error::Result;
use crate::types::Column;

/// Unified finalization interface for column builders.
///
/// Implemented by `ColumnBuffer<f64>`, `ColumnBuffer<i64>`, and `CategoricalColumnBuffer`.
/// The write methods (`push`, `extend_from_slice`, `as_mut_slice`, `remaining`) are
/// inherent methods on each type — this trait unifies only the finalization step.
pub trait ColumnWriter {
    /// Consume the buffer and produce a `Column`.
    fn into_column<D: Dimension>(self, shape: D) -> Result<Column>;
}
