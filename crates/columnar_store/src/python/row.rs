use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error::{Error, MissingColumn};
use crate::types::ColumnKey;

use super::convert::owned_cell_to_python;
use super::schema::PySchema;

//  @pyi-doc:Row:python/vassi/columnar_store/view/__init__.pyi
/// Values of all columns in one row of a view.
#[pyclass(name = "Row", subclass)]
pub struct PyRow {
    pub(crate) inner: crate::row::Row,
}

impl PyRow {
    /// Construct from an owned `Row`, for other crates.
    pub fn from_row(row: crate::row::Row) -> Self {
        Self { inner: row }
    }
}

#[pymethods]
impl PyRow {
    //  @pyi-doc:Row.schema:python/vassi/columnar_store/view/__init__.pyi
    /// ``Schema`` with the names, element types and trailing shapes of the columns.
    #[getter]
    fn schema(&self) -> PySchema {
        PySchema::from_arc(&Arc::new(self.inner.schema().clone()))
    }

    //  @pyi-doc:Row.get:python/vassi/columnar_store/view/__init__.pyi
    /// Return the value of one column in this row.
    fn get(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        let col_key = ColumnKey::new(key);
        let cell = self.inner.get(&col_key).ok_or_else(|| {
            Error::MissingKey(MissingColumn {
                declared: self.inner.schema().keys.contains(&col_key),
                key: col_key,
                owner: "row",
                columns: self.inner.keys().into_iter().cloned().collect(),
            })
        })?;
        owned_cell_to_python(py, cell)
    }

    //  @pyi-doc:Row.keys:python/vassi/columnar_store/view/__init__.pyi
    /// Return the sorted names of all columns in this row.
    fn keys(&self) -> Vec<String> {
        self.inner
            .keys()
            .into_iter()
            .map(|k| k.as_str().to_owned())
            .collect()
    }

    //  @pyi-doc:Row.to_dict:python/vassi/columnar_store/view/__init__.pyi
    /// Return the values of all columns as a dictionary.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        for key in self.inner.keys() {
            let cell = self
                .inner
                .get(key)
                .expect("key returned by keys() must exist in row");
            let value = owned_cell_to_python(py, cell)?;
            dict.set_item(key.as_str(), value)?;
        }
        Ok(dict.into_any().unbind())
    }

    fn __repr__(&self) -> String {
        let keys: Vec<&str> = self.inner.keys().iter().map(|k| k.as_str()).collect();
        format!("Row(keys={keys:?})")
    }
}
