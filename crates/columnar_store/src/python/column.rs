use pyo3::prelude::*;

use crate::types::Column;

//  @pyi-doc:Column:python/vassi/columnar_store/store/__init__.pyi
/// Finished, immutable column from a ``ColumnBuffer``.
#[pyclass(name = "Column")]
pub struct PyColumn {
    pub(crate) inner: Column,
}

impl PyColumn {
    /// Clone the inner `Column`.
    pub fn inner_clone(&self) -> Column {
        self.inner.clone()
    }
}
